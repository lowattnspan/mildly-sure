//! `mildly-sure-jev serve`: the readout as a small HTTP server that speaks the System One wire format, in front of
//! llama.cpp's llama-server. `POST /v1/systemone` takes a state and typed questions and answers a probability for
//! every option. It is what the Decision Index kit's stock `http` engine talks to, so the readout can be scored on
//! that board's public suite without any Python of its own.
//!
//! How a request is answered follows AnyJev's Decision Index engine (Nokia Applied Research, Apache-2.0,
//! `examples/decision_index/anyjev_engine.py`), choice for choice, so the two can be set side by side:
//!
//!   L0       two cyclic rotations of the options (both phrasings for yes/no), averaged in log space, with the
//!            label-free running prior once a question has been seen 8 times
//!   labels   letters A..Z up to 26 options. Above 26 (up to 260) each option gets a letter and a digit, A0..A9,
//!            B0..B9, ..., and p(option) = p(letter) * p(digit | letter): one read for the letters in use, one per
//!            letter for the digits; two rotations half the list apart, no prior
//!   yes/no   the question with its criteria ("Yes means: ... No means: ...")
//!   options  shown by their description (the key when the description is empty, " [key]" added when two are equal)
//!
//! Nothing is cut to fit: a prompt longer than the model's window, or a choice with more than 260 options, is
//! refused with HTTP 422 and the reason. The questions of one request are read one after another on one server
//! slot, so they share the state's cached prefix; several requests at once go to several slots. For a model whose
//! cache llama-server can only reuse from a checkpoint (found by trying, at start), the state and each question's
//! text are computed once all the same: see "Stops" in `llama.rs`.

use crate::backend::LabelRead;
use crate::calibrate::{argmax, marginalize, Combine};
use crate::decider::{Decider, Level, Prior, Priors};
use crate::llama::{common, read_tops, LlamaServer, Unsupported};
use crate::question::{Kind, Question, MAX_OPTIONS};
use crate::readout::build_prompt;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const DIGITS: &str = "0123456789";
/// A letter and a digit name 26 * 10 options.
pub const MAX_TWO_LEVEL: usize = LETTERS.len() * DIGITS.len();
const MAX_REQUEST_BYTES: u64 = 256 << 20;
/// A stop costs one more request to the model server, about what computing this many tokens costs.
/// The default for `Options::min_stop_gain`.
pub const MIN_STOP_GAIN: usize = 32;

/// A request that is not a System One request (no questions, an unknown question type).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BadRequest(pub String);

impl std::fmt::Display for BadRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadRequest {}

fn bad(why: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(BadRequest(why.into()))
}

fn unsupported(why: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Unsupported(why.into()))
}

/// A state or an instruction as one string, as AnyJev's `render_state`: text as it is, a chat transcript as
/// "role: content" lines, anything else as indented JSON.
pub fn render_state(v: &Value) -> String {
    let plain = |x: &Value| x.as_str().map_or_else(|| x.to_string(), str::to_string);
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(a) if !a.is_empty() && a.iter().all(|m| m.as_object().is_some_and(|m| m.contains_key("role") && m.contains_key("content"))) => {
            a.iter().map(|m| format!("{}: {}", plain(&m["role"]), plain(&m["content"]))).collect::<Vec<_>>().join("\n")
        }
        other => serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string()),
    }
}

/// What the model is shown for each option, in the request's order: its description, its key when the description
/// is empty, and " [key]" added to descriptions that are equal.
pub fn shown(criteria: &Map<String, Value>) -> Vec<String> {
    let first: Vec<String> = criteria
        .iter()
        .map(|(k, v)| {
            let t = v.as_str().map_or_else(|| v.to_string(), str::to_string);
            if t.trim().is_empty() { k.clone() } else { t.trim().to_string() }
        })
        .collect();
    let mut count: HashMap<&str, usize> = HashMap::new();
    for s in &first {
        *count.entry(s.as_str()).or_default() += 1;
    }
    first.iter().zip(criteria.keys()).map(|(s, k)| if count[s.as_str()] > 1 { format!("{s} [{k}]") } else { s.clone() }).collect()
}

/// The order in which to read cyclic shifts when only a few are read: 0, k/2, k/4, 3k/4, k/8, ... (AnyJev's
/// `spread_order`). Neighbouring shifts are nearly the same layout; these put each option in well separated places.
pub fn spread_order(k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    let (mut order, mut seen, mut d) = (vec![0], HashSet::from([0]), 2);
    while order.len() < k && d <= 4 * k {
        for num in (1..d).step_by(2) {
            let s = (k * num / d) % k;
            if seen.insert(s) {
                order.push(s);
            }
        }
        d *= 2;
    }
    order.extend((0..k).filter(|s| !seen.contains(s)));
    order.truncate(k);
    order
}

/// Log-probabilities over the labels alone: a label the server left out takes the lowest value it did report, and
/// the row is renormalized. An error when no label came back at all.
fn restricted(read: &LabelRead) -> Result<Vec<f64>> {
    if read.logprobs.iter().all(|x| x.filter(|v| v.is_finite()).is_none()) {
        bail!("the model put none of the labels among its top tokens");
    }
    let floor = read.floor.filter(|f| f.is_finite()).unwrap_or(-30.0);
    let v: Vec<f64> = read.logprobs.iter().map(|x| x.filter(|y| y.is_finite()).unwrap_or(floor)).collect();
    let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let z = m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
    Ok(v.iter().map(|x| x - z).collect())
}

fn choice_answer(keys: &[&String], probs: &[f64]) -> Result<Value> {
    let s: f64 = probs.iter().sum();
    if keys.len() != probs.len() || !s.is_finite() || s <= 0.0 || probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
        bail!("the readout gave no usable distribution over {} options", keys.len());
    }
    let p: Vec<f64> = probs.iter().map(|x| x / s).collect();
    let dist: Map<String, Value> = keys.iter().zip(&p).map(|(k, x)| ((*k).clone(), json!(x))).collect();
    Ok(json!({"type": "choice", "choice": keys[argmax(&p)], "probabilities": dist}))
}

/// The token each letter A..Z is for the served model, to continue a prompt with. Each has to be one token.
pub fn letter_tokens(server: &LlamaServer) -> Result<Vec<u32>> {
    LETTERS
        .chars()
        .map(|c| {
            let ids = server.tokenize(&c.to_string())?;
            if ids.len() != 1 {
                bail!("the letter {c} is {} tokens for this model; the labels have to be one token each", ids.len());
            }
            Ok(ids[0])
        })
        .collect()
}

/// One slot's worth of the engine: a decider on its own connection, and the policy above.
pub struct Engine {
    pub decider: Decider<LlamaServer>,
    /// Rotations read for a choice with more than 26 options.
    pub big_rotations: usize,
    /// The name answers carry in "model".
    pub name: String,
    letters: Vec<u32>,
}

impl Engine {
    pub fn new(backend: LlamaServer, name: &str, letters: Vec<u32>) -> Self {
        let mut decider = Decider::new(backend);
        decider.max_permutations = Some(2);
        Engine { decider, big_rotations: 2, name: name.to_string(), letters }
    }

    /// One System One request: {"state": ..., "questions": {id: {"type", "instructions", "criteria"}}}.
    pub fn answer(&mut self, body: &Value) -> Result<Value> {
        let questions = body["questions"].as_object().filter(|q| !q.is_empty()).ok_or_else(|| bad("\"questions\" has to be an object with at least one typed question"))?;
        let st = render_state(&body["state"]);
        let heads = self.decider.backend.heads();
        if questions.len() > 1 {
            // every prompt of this request begins with the state: have it computed once (`build_prompt`'s first lines)
            let system = self.decider.system.clone();
            self.decider.backend.expect_head(&system, &format!("State:\n{}\n\nQuestion: ", if st.is_empty() { "(empty)" } else { &st }))?;
        }
        let out = self.answer_questions(questions, &st);
        self.decider.backend.keep_heads(heads);
        out
    }

    fn answer_questions(&mut self, questions: &Map<String, Value>, st: &str) -> Result<Value> {
        let before = self.decider.backend.prompt_tokens;
        let mut answers = Map::new();
        for (id, q) in questions {
            let mut instr = render_state(&q["instructions"]);
            let a = match q["type"].as_str() {
                Some("noul") => {
                    if let Some(c) = q["criteria"].as_object().filter(|c| c.contains_key("true") || c.contains_key("false")) {
                        let side = |k: &str| c.get(k).map(render_state).unwrap_or_default();
                        instr.push_str(&format!("\nYes means: {}\nNo means: {}", side("true"), side("false")));
                    }
                    let p = self.decider.decide(st, &Question::noul(&instr))?.p_yes();
                    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                        bail!("the readout gave {p} for a yes/no question");
                    }
                    json!({"type": "noul", "noul": p})
                }
                Some("choice") => {
                    let criteria = q["criteria"].as_object().ok_or_else(|| bad(format!("question {id:?}: \"criteria\" has to be an object of option to description")))?;
                    let keys: Vec<&String> = criteria.keys().collect();
                    if keys.len() < 2 {
                        return Err(unsupported(format!("a choice needs at least two options: question {id:?} has {}", keys.len())));
                    }
                    if keys.len() > MAX_TWO_LEVEL {
                        return Err(unsupported(format!("options per choice: {} above {MAX_TWO_LEVEL}", keys.len())));
                    }
                    let shown = shown(criteria);
                    let probs = if keys.len() <= MAX_OPTIONS {
                        let refs: Vec<&str> = shown.iter().map(String::as_str).collect();
                        self.decider.decide(st, &Question::choice(&instr, &refs)?)?.probs
                    } else {
                        self.two_level(st, &instr, shown)?
                    };
                    choice_answer(&keys, &probs)?
                }
                other => return Err(bad(format!("question {id:?}: type {other:?} is not answered here; choice and noul are"))),
            };
            answers.insert(id.clone(), a);
        }
        Ok(json!({"model": self.name, "answers": answers, "usage": {"input_tokens": self.decider.backend.prompt_tokens - before}}))
    }

    /// More than 26 options: p(position) = p(letter) * p(digit | letter), read from the prompt as it stands and from
    /// the prompt continued by each letter in use.
    fn two_level(&mut self, st: &str, instr: &str, shown: Vec<String>) -> Result<Vec<f64>> {
        let k = shown.len();
        let q = Question { kind: Kind::Choice, text: instr.to_string(), options: shown, centers: None, scale: (0.0, 1.0), ordered: false };
        let per = DIGITS.len();
        let codes: Vec<String> = (0..k).map(|j| format!("{}{}", &LETTERS[j / per..j / per + 1], &DIGITS[j % per..j % per + 1])).collect();
        let letters: Vec<String> = LETTERS.chars().take(k.div_ceil(per)).map(String::from).collect();
        let digits: Vec<String> = DIGITS.chars().map(String::from).collect();
        let shifts: Vec<usize> = if self.decider.level == Level::Raw { vec![0] } else { spread_order(k).into_iter().take(self.big_rotations.max(1)).collect() };
        let perms: Vec<Vec<usize>> = shifts.iter().map(|s| (0..k).map(|j| (j + s) % k).collect()).collect();
        let system = self.decider.system.clone();
        let backend = &mut self.decider.backend;
        let mut prompts = Vec::with_capacity(perms.len());
        for perm in &perms {
            let user = match build_prompt(st, &q, perm, &codes).strip_suffix("Answer with the letter only.") {
                Some(head) => format!("{head}Answer with the label only: its letter and its digit."),
                None => bail!("the choice prompt did not end as expected"),
            };
            prompts.push(backend.prompt_ids(&system, &user, 2)?);
        }
        let shared = (prompts.len() > 1).then(|| prompts[1..].iter().map(|p| common(&prompts[0], p)).min().unwrap_or(0));
        let mut p_pos = Vec::with_capacity(perms.len());
        for mut ids in prompts {
            let lp_letter = restricted(&read_tops(&backend.next_token_at(&ids, shared)?, &letters))?;
            let mut lp = vec![0.0; k];
            for (a, lp_a) in lp_letter.iter().enumerate() {
                let used = (k - a * per).min(per);
                ids.push(self.letters[a]);
                let read = read_tops(&backend.next_token(&ids)?, &digits[..used]);
                ids.pop();
                // a group none of whose digits came back keeps its letter's mass, spread evenly over its options
                let lp_digit = restricted(&read).unwrap_or_else(|_| vec![-(used as f64).ln(); used]);
                for (d, x) in lp_digit.iter().enumerate() {
                    lp[a * per + d] = lp_a + x;
                }
            }
            p_pos.push(lp.iter().map(|x| x.exp()).collect::<Vec<f64>>());
        }
        Ok(marginalize(&p_pos, &perms, Combine::LogMean))
    }
}

/// How `serve` is set up. The defaults are the settings of the Decision Index run.
#[derive(Clone, Debug)]
pub struct Options {
    /// llama-server's root: http://127.0.0.1:8080.
    pub llama: String,
    pub listen: String,
    /// The name answers carry in "model"; the model server's alias when not given.
    pub name: Option<String>,
    /// Requests answered at once, each on its own llama-server slot (its `-np`).
    pub slots: usize,
    /// Cyclic rotations read for a choice of up to 26 options; 0 reads every one.
    pub rotations: usize,
    pub big_rotations: usize,
    /// How many of the next token's most likely values to read.
    pub top: u32,
    /// The longest prompt taken, in tokens; the model server's slot window when not given.
    pub window: Option<usize>,
    pub level: Level,
    pub prior: Prior,
    /// Where the running priors are kept across restarts.
    pub priors_file: Option<PathBuf>,
    pub save_every: Duration,
    pub max_questions: usize,
    /// Place stops when the served model needs them (see `llama.rs`); false never does.
    pub stops: bool,
    /// The model server's physical batch (its -ub).
    pub ubatch: usize,
    /// A stop is placed only where it saves the coming prompts at least this many tokens. A stop is one more call to
    /// the server, and on a mixture-of-experts model a call of a few dozen tokens already reads most of the experts,
    /// so on such a model it should be about what that call costs, counted in tokens of reading.
    pub min_stop_gain: usize,
}

impl Options {
    pub fn new(llama: &str) -> Self {
        Options { llama: llama.to_string(), listen: "127.0.0.1:8090".into(), name: None, slots: 1, rotations: 2, big_rotations: 2,
                  top: 512, window: None, level: Level::L0, prior: Prior::Batch, priors_file: None,
                  save_every: Duration::from_secs(300), max_questions: 2_000_000, stops: true, ubatch: 512, min_stop_gain: MIN_STOP_GAIN }
    }
}

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    ok: AtomicU64,
    unsupported: AtomicU64,
    bad: AtomicU64,
    failed: AtomicU64,
    calls: AtomicU64,
    prompt_tokens: AtomicU64,
    computed_tokens: AtomicU64,
    stops: AtomicU64,
    busy_ms: AtomicU64,
}

/// A started server: where it listens, and the threads that answer.
pub struct Running {
    pub addr: SocketAddr,
    pub workers: Vec<std::thread::JoinHandle<()>>,
}

fn error_json(message: impl Into<String>, kind: &str) -> Value {
    json!({"error": {"message": message.into(), "type": kind}})
}

fn handle(rq: &mut tiny_http::Request, engine: &mut Engine, stats: &Stats) -> (u16, Value) {
    stats.requests.fetch_add(1, Ordering::Relaxed);
    let mut raw = Vec::new();
    if let Err(e) = rq.as_reader().take(MAX_REQUEST_BYTES + 1).read_to_end(&mut raw) {
        stats.bad.fetch_add(1, Ordering::Relaxed);
        return (400, error_json(format!("the request body could not be read: {e}"), "bad_request"));
    }
    if raw.len() as u64 > MAX_REQUEST_BYTES {
        stats.bad.fetch_add(1, Ordering::Relaxed);
        return (413, error_json(format!("the request body is larger than {} MB", MAX_REQUEST_BYTES >> 20), "bad_request"));
    }
    let body: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            stats.bad.fetch_add(1, Ordering::Relaxed);
            return (400, error_json(format!("the request body is not JSON: {e}"), "bad_request"));
        }
    };
    drop(raw);
    let t0 = Instant::now();
    let b = &engine.decider.backend;
    let (calls, prompt, computed, stops) = (b.calls, b.prompt_tokens, b.computed_tokens, b.stops);
    let answer = engine.answer(&body);
    let b = &engine.decider.backend;
    stats.stops.fetch_add(b.stops - stops, Ordering::Relaxed);
    stats.calls.fetch_add(b.calls - calls, Ordering::Relaxed);
    stats.prompt_tokens.fetch_add(b.prompt_tokens - prompt, Ordering::Relaxed);
    stats.computed_tokens.fetch_add(b.computed_tokens - computed, Ordering::Relaxed);
    stats.busy_ms.fetch_add(t0.elapsed().as_millis() as u64, Ordering::Relaxed);
    match answer {
        Ok(v) => {
            stats.ok.fetch_add(1, Ordering::Relaxed);
            (200, v)
        }
        Err(e) => {
            if let Some(u) = e.downcast_ref::<Unsupported>() {
                stats.unsupported.fetch_add(1, Ordering::Relaxed);
                (422, error_json(u.0.clone(), "unsupported"))
            } else if let Some(b) = e.downcast_ref::<BadRequest>() {
                stats.bad.fetch_add(1, Ordering::Relaxed);
                (400, error_json(b.0.clone(), "bad_request"))
            } else {
                stats.failed.fetch_add(1, Ordering::Relaxed);
                eprintln!("mildly-sure-jev serve: a request failed: {e:#}");
                (500, error_json(format!("{e:#}"), "engine_error"))
            }
        }
    }
}

fn respond(rq: tiny_http::Request, code: u16, out: Value) {
    let header = tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).expect("a fixed header");
    if let Err(e) = rq.respond(tiny_http::Response::from_string(out.to_string()).with_status_code(code).with_header(header)) {
        eprintln!("mildly-sure-jev serve: the answer could not be sent: {e}");
    }
}

/// Takes every request off the socket. Questions go to the slots' queue; /health, /stats and the rest are answered
/// here at once, so the server still says how it is doing while every slot is busy.
fn dispatch(server: Arc<tiny_http::Server>, slots: mpsc::Sender<tiny_http::Request>, name: String, stats: Arc<Stats>, info: Arc<Value>, priors: Priors, started: Instant) {
    use tiny_http::Method::{Get, Post};
    loop {
        let rq = match server.recv() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("mildly-sure-jev serve: accepting a request failed: {e}");
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
        };
        let (method, path) = (rq.method().clone(), rq.url().split('?').next().unwrap_or("").to_string());
        let (code, out) = match (&method, path.as_str()) {
            (Post, "/v1/systemone") => {
                if let Err(back) = slots.send(rq) {
                    respond(back.0, 503, error_json("no slot is answering any more", "engine_error"));
                }
                continue;
            }
            (Get, "/health") => (200, json!({"status": "ok"})),
            (Get, "/v1/models") => (200, json!({"object": "list", "data": [{"id": name, "object": "model"}]})),
            (Get, "/stats") => {
                let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
                (200, json!({"settings": *info, "up_seconds": started.elapsed().as_secs(), "requests": n(&stats.requests), "ok": n(&stats.ok),
                             "unsupported": n(&stats.unsupported), "bad": n(&stats.bad), "failed": n(&stats.failed),
                             "model_calls": n(&stats.calls), "prompt_tokens": n(&stats.prompt_tokens),
                             "computed_tokens": n(&stats.computed_tokens), "stops": n(&stats.stops), "busy_seconds": n(&stats.busy_ms) / 1000,
                             "questions_with_a_prior_entry": priors.len()}))
            }
            (_, "/v1/systemone") => (405, error_json("POST a System One request here", "bad_request")),
            _ => (404, error_json("no such path; the questions go to POST /v1/systemone", "not_found")),
        };
        respond(rq, code, out);
    }
}

/// One slot: takes the next waiting request, answers it, takes the next.
fn work(queue: Arc<Mutex<mpsc::Receiver<tiny_http::Request>>>, mut engine: Engine, stats: Arc<Stats>) {
    loop {
        // the lock is held only while waiting for a request, never while answering one
        let next = queue.lock().unwrap_or_else(|e| e.into_inner()).recv();
        let Ok(mut rq) = next else { return };
        let (code, out) = handle(&mut rq, &mut engine, &stats);
        respond(rq, code, out);
    }
}

fn save_priors(priors: &Priors, path: &PathBuf) -> Result<()> {
    // a question seen once has no prior worth keeping; written beside the target and renamed, so a crash
    // mid-write never leaves half a file
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec(&priors.to_json(2))?).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("rename {} to {}", tmp.display(), path.display()))
}

/// Checks the model server, binds the port and starts one answering thread per slot.
pub fn start(o: Options) -> Result<Running> {
    let mut probe = LlamaServer::new(&o.llama);
    let props = probe.props().with_context(|| format!("asking {} what it serves", o.llama))?;
    if o.slots == 0 || o.slots > props.slots {
        bail!("--slots {} but the model server has {} slot(s) (its -np)", o.slots, props.slots);
    }
    if o.window.is_some_and(|w| w == 0 || w > props.window) {
        bail!("--window has to be 1 to {}, what one slot of the model server holds", props.window);
    }
    let window = o.window.unwrap_or(props.window);
    let letters = letter_tokens(&probe)?;
    probe.slot = Some(0);
    let stops = o.stops && probe.needs_stops().context("finding out how the model server reuses its prompt cache")?;
    let name = o.name.clone().filter(|n| !n.is_empty()).unwrap_or(if props.model.is_empty() { "mildly-sure-jev".into() } else { props.model.clone() });
    let priors = Priors::default();
    let mut loaded = 0;
    if let Some(path) = &o.priors_file {
        if path.exists() {
            let v: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("read {}", path.display()))?)
                .with_context(|| format!("{} is not the priors file this server writes; move it away to start afresh", path.display()))?;
            loaded = priors.load_json(&v, o.max_questions);
        } else {
            // asked for before any request: a run whose priors cannot be saved should fail now
            save_priors(&priors, path)?;
        }
    }
    let server = Arc::new(tiny_http::Server::http(o.listen.as_str()).map_err(|e| anyhow!("cannot listen on {}: {e}", o.listen))?);
    let addr = server.server_addr().to_ip().context("not listening on an IP address")?;
    let info = Arc::new(json!({
        "engine": concat!("mildly-sure-jev ", env!("CARGO_PKG_VERSION")), "model": name, "model_server": o.llama, "model_server_build": props.build,
        "window": window, "slots": o.slots, "level": format!("{:?}", o.level), "prior": format!("{:?}", o.prior), "rotations": o.rotations,
        "big_rotations": o.big_rotations, "top": o.top, "priors_loaded": loaded,
        "prompt_cache": if stops { "from checkpoints only: stops placed" } else if o.stops { "from any token: no stops needed" } else { "stops switched off" },
    }));
    eprintln!("mildly-sure-jev serve: listening on http://{addr}  {info}");
    let (stats, started) = (Arc::new(Stats::default()), Instant::now());
    let (to_slots, queue) = mpsc::channel();
    let queue = Arc::new(Mutex::new(queue));
    let mut workers = Vec::with_capacity(o.slots + 2);
    for slot in 0..o.slots {
        let mut backend = LlamaServer::new(&o.llama);
        backend.top = o.top;
        backend.slot = Some(slot as u32);
        backend.window = window;
        backend.ubatch = o.ubatch.max(1);
        backend.min_stop_gain = stops.then_some(o.min_stop_gain);
        let mut engine = Engine::new(backend, &name, letters.clone());
        // every prompt begins with the system text and "State:" (`build_prompt`)
        let system = engine.decider.system.clone();
        engine.decider.backend.expect_head(&system, "State:\n")?;
        engine.big_rotations = o.big_rotations;
        engine.decider.level = o.level;
        engine.decider.prior = o.prior;
        engine.decider.max_permutations = (o.rotations > 0).then_some(o.rotations);
        engine.decider.max_questions = o.max_questions;
        engine.decider.priors = priors.clone();
        let (queue, stats) = (queue.clone(), stats.clone());
        workers.push(std::thread::spawn(move || work(queue, engine, stats)));
    }
    {
        let (stats, priors) = (stats.clone(), priors.clone());
        workers.push(std::thread::spawn(move || dispatch(server, to_slots, name, stats, info, priors, started)));
    }
    if let Some(path) = o.priors_file.clone() {
        let every = o.save_every.max(Duration::from_secs(1));
        workers.push(std::thread::spawn(move || loop {
            std::thread::sleep(every);
            if let Err(e) = save_priors(&priors, &path) {
                eprintln!("mildly-sure-jev serve: THE PRIORS WERE NOT SAVED: {e:#}");
            }
        }));
    }
    Ok(Running { addr, workers })
}

/// `start`, then answer until the process is stopped.
pub fn serve(o: Options) -> Result<()> {
    for w in start(o)?.workers {
        if w.join().is_err() {
            bail!("an answering thread panicked");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::tests::fake_llama;

    fn engine(base: &str) -> Engine {
        let mut backend = LlamaServer::new(base);
        backend.window = backend.props().unwrap().window;
        let letters = letter_tokens(&backend).unwrap();
        Engine::new(backend, "fake", letters)
    }

    #[test]
    fn spread_order_is_anyjevs() {
        assert_eq!(spread_order(8), vec![0, 4, 2, 6, 1, 3, 5, 7]);
        assert_eq!(spread_order(5), vec![0, 2, 1, 3, 4]);
        assert_eq!(spread_order(3), vec![0, 1, 2]);
        assert_eq!(spread_order(129)[..4], [0, 64, 32, 96]);
        assert_eq!(spread_order(1), vec![0]);
        let mut all = spread_order(77);
        all.sort();
        assert_eq!(all, (0..77).collect::<Vec<_>>(), "every shift exactly once");
    }

    #[test]
    fn a_state_is_text_a_transcript_or_indented_json() {
        assert_eq!(render_state(&json!("as it is")), "as it is");
        assert_eq!(render_state(&Value::Null), "");
        assert_eq!(render_state(&json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])), "user: hi\nassistant: hello");
        assert_eq!(render_state(&json!({"b": 1, "a": ["x"]})), "{\n  \"b\": 1,\n  \"a\": [\n    \"x\"\n  ]\n}", "keys stay in the order sent");
    }

    #[test]
    fn options_are_shown_by_description_and_told_apart_by_key() {
        let c = json!({"k1": "same", "k2": " same ", "k3": "", "k4": "other", "k5": 7});
        assert_eq!(shown(c.as_object().unwrap()), vec!["same [k1]", "same [k2]", "k3", "other", "7"]);
    }

    #[test]
    fn a_yes_no_question_is_asked_with_its_criteria() {
        let base = fake_llama(4096, |prompt| {
            assert!(prompt.contains("Question: Is it late?\nYes means: after nine\nNo means: before nine\nAnswer "), "{prompt}");
            vec![("Yes".into(), -0.3), ("No".into(), -1.5)]
        });
        let out = engine(&base).answer(&json!({"state": "It is ten.", "questions": {"late": {"type": "noul", "instructions": "Is it late?",
            "criteria": {"true": "after nine", "false": "before nine"}}}})).unwrap();
        let p = out["answers"]["late"]["noul"].as_f64().unwrap();
        assert!((p - (-0.3f64).exp() / ((-0.3f64).exp() + (-1.5f64).exp())).abs() < 1e-9, "{out}");
        assert_eq!(out["answers"]["late"]["type"], "noul");
        assert!(out["usage"]["input_tokens"].as_u64().unwrap() > 0);
    }

    /// A model that always knows which line holds the option it wants.
    fn wants(target: &'static str) -> impl Fn(&str) -> Vec<(String, f64)> {
        move |prompt| {
            let (body, said) = prompt.rsplit_once("<a>").unwrap();
            let code = body.lines().find_map(|l| l.strip_suffix(&format!(". {target}"))).expect("the option is listed");
            if said.is_empty() {
                // the first answer token: the letter of the wanted line, the rest far behind
                LETTERS.chars().map(|c| (c.to_string(), if code.starts_with(c) { -0.1 } else { -6.0 })).collect()
            } else if code.starts_with(said) {
                DIGITS.chars().map(|c| (format!(" {c}"), if code.ends_with(c) { -0.2 } else { -5.0 })).collect()
            } else {
                DIGITS.chars().map(|c| (c.to_string(), -2.3)).collect()
            }
        }
    }

    #[test]
    fn a_choice_comes_back_keyed_by_the_requests_options() {
        let base = fake_llama(4096, wants("the tech team"));
        let out = engine(&base).answer(&json!({"state": "My router is down.", "questions": {"team": {"type": "choice", "instructions": "Which team?",
            "criteria": {"billing": "the billing team", "tech": "the tech team", "sales": "the sales team"}}}})).unwrap();
        let a = &out["answers"]["team"];
        assert_eq!(a["choice"], "tech", "{out}");
        let p = a["probabilities"].as_object().unwrap();
        assert_eq!(p.keys().collect::<Vec<_>>(), vec!["billing", "tech", "sales"]);
        assert!((p.values().map(|x| x.as_f64().unwrap()).sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p["tech"].as_f64().unwrap() > 0.99);
    }

    #[test]
    fn more_than_26_options_are_read_as_a_letter_and_a_digit() {
        let base = fake_llama(1 << 20, |prompt| {
            assert!(prompt.rsplit_once("<a>").unwrap().0.ends_with("\nAnswer with the label only: its letter and its digit."), "{prompt}");
            wants("option 17")(prompt)
        });
        let criteria: Map<String, Value> = (0..31).map(|i| (format!("k{i}"), json!(format!("option {i}")))).collect();
        let mut e = engine(&base);
        let out = e.answer(&json!({"state": "s", "questions": {"q": {"type": "choice", "instructions": "Which?", "criteria": criteria}}})).unwrap();
        let a = &out["answers"]["q"];
        assert_eq!(a["choice"], "k17", "{out}");
        let p = a["probabilities"].as_object().unwrap();
        assert_eq!(p.len(), 31);
        assert!((p.values().map(|x| x.as_f64().unwrap()).sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p["k17"].as_f64().unwrap() > 0.9, "{}", p["k17"]);
        // two rotations, each one read for the letters and one per letter in use (A, B, C, D for 31 options)
        assert_eq!(e.decider.backend.calls, 2 * (1 + 4));
    }

    #[test]
    fn too_many_options_too_few_and_unknown_types_are_refused() {
        let base = fake_llama(4096, |_| vec![("A".into(), -0.1)]);
        let mut e = engine(&base);
        let many: Map<String, Value> = (0..261).map(|i| (format!("k{i}"), json!(format!("o{i}")))).collect();
        let err = e.answer(&json!({"state": "s", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": many}}})).unwrap_err();
        assert!(err.downcast_ref::<Unsupported>().is_some_and(|u| u.0 == "options per choice: 261 above 260"), "{err:#}");
        let err = e.answer(&json!({"state": "s", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {"only": "one"}}}})).unwrap_err();
        assert!(err.downcast_ref::<Unsupported>().is_some_and(|u| u.0.starts_with("a choice needs at least two options")), "{err:#}");
        let err = e.answer(&json!({"state": "s", "questions": {"q": {"type": "essay"}}})).unwrap_err();
        assert!(err.downcast_ref::<BadRequest>().is_some(), "{err:#}");
        assert!(e.answer(&json!({"state": "s"})).unwrap_err().downcast_ref::<BadRequest>().is_some());
        assert_eq!(e.decider.backend.calls, 0, "nothing was asked of the model");
    }

    #[test]
    fn the_server_answers_the_kits_requests_and_refuses_what_does_not_fit() {
        let base = fake_llama(600, wants("red"));
        let mut o = Options::new(&base);
        o.listen = "127.0.0.1:0".into();
        o.slots = 2;
        let priors = std::env::temp_dir().join(format!("msj-serve-test-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&priors);
        o.priors_file = Some(priors.clone());
        let running = start(o.clone()).unwrap();
        assert!(priors.exists(), "the priors file is made at start");
        let url = format!("http://{}", running.addr);
        // the kit's own warm-up request
        let warm = json!({"model": "default", "state": "The color is red.", "questions": {"warmup": {"type": "choice",
            "instructions": "Which color is named?", "criteria": {"red": "red", "blue": "blue"}}}});
        let v: Value = ureq::post(&format!("{url}/v1/systemone")).send_json(&warm).unwrap().into_json().unwrap();
        assert_eq!(v["model"], "fake");
        assert_eq!(v["answers"]["warmup"]["choice"], "red", "{v}");
        let p = v["answers"]["warmup"]["probabilities"].as_object().unwrap();
        assert!(p.len() == 2 && (p["red"].as_f64().unwrap() + p["blue"].as_f64().unwrap() - 1.0).abs() < 1e-9);

        let status = |r: Result<ureq::Response, ureq::Error>| match r {
            Err(ureq::Error::Status(code, r)) => (code, r.into_string().unwrap()),
            Ok(r) => (r.status(), r.into_string().unwrap()),
            Err(e) => panic!("{e}"),
        };
        let mut long = warm.clone();
        long["state"] = json!("red ".repeat(300));
        let (code, said) = status(ureq::post(&format!("{url}/v1/systemone")).send_json(&long));
        assert!(code == 422 && said.contains("maximum context length"), "{code} {said}");
        let (code, _) = status(ureq::post(&format!("{url}/v1/systemone")).send_string("not json"));
        assert_eq!(code, 400);
        assert_eq!(status(ureq::get(&format!("{url}/nowhere")).call()).0, 404);
        assert_eq!(status(ureq::get(&format!("{url}/v1/systemone")).call()).0, 405);
        let (code, said) = status(ureq::get(&format!("{url}/health")).call());
        assert!(code == 200 && said.contains("ok"));
        let stats: Value = ureq::get(&format!("{url}/stats")).call().unwrap().into_json().unwrap();
        assert_eq!((stats["requests"].as_u64(), stats["ok"].as_u64(), stats["unsupported"].as_u64(), stats["bad"].as_u64(), stats["failed"].as_u64()),
                   (Some(3), Some(1), Some(1), Some(1), Some(0)), "{stats}");
        assert_eq!(stats["model_calls"], 2, "two rotations of one question");

        // more slots than the model server has, or a window it cannot hold, never start
        o.slots = 9;
        o.listen = "127.0.0.1:0".into();
        assert!(start(o.clone()).is_err());
        o.slots = 1;
        o.window = Some(601);
        assert!(start(o).is_err());
        let _ = std::fs::remove_file(&priors);
    }
}
