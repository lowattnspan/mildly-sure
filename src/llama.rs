//! llama.cpp's llama-server through its own endpoints instead of the OpenAI ones: `/apply-template` renders the chat
//! with the served model's own template (thinking switched off), `/tokenize` turns it into token ids, and
//! `/completion` reads the next token's log-probabilities for as many of the most likely tokens as asked for. The
//! OpenAI route stops at 20; this one has no such limit, tells how long the prompt is before it is sent, and lets a
//! prompt be continued by one token, which a question with more than 26 options needs.
//!
//! A prompt longer than the window is refused, never cut.
//!
//! Stops. Some models (Qwen4 among them) have memory that llama.cpp cannot roll back to an arbitrary token, so the
//! server reuses its prompt cache only from a checkpoint, and it leaves those 4 and 4 + ubatch tokens before the end
//! of each prompt, not where the next prompt will part from this one. Read naively, every second prompt recomputes
//! about 500 tokens it already had. So before reading a prompt this client first has the server read the part the
//! coming prompts share plus 4 tokens, which leaves a checkpoint exactly at the end of the shared part ("a stop").
//! The prompts that follow start from there. The answers are the same; only the work differs.

use crate::backend::{Ask, Backend, LabelRead};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// A request the served model cannot take as it stands (a prompt longer than its window, too many options). It is
/// refused whole. The text starts with the reason in the words the Decision Index kit looks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

pub fn too_long(tokens: usize, window: usize) -> anyhow::Error {
    anyhow::Error::new(Unsupported(format!("maximum context length: prompt of {tokens} tokens, window {window}")))
}

/// One of the next token's most likely values.
#[derive(Clone, Debug, PartialEq)]
pub struct Top {
    pub text: String,
    pub logprob: f64,
}

/// What the server says about itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Props {
    /// Tokens one slot can hold.
    pub window: usize,
    pub slots: usize,
    pub model: String,
    pub build: String,
}

/// A long prompt's token ids come back as text; this is room for about ten million of them.
const MAX_ANSWER_BYTES: u64 = 128 << 20;

pub struct LlamaServer {
    /// The server's root, without /v1: http://127.0.0.1:8080.
    pub base: String,
    /// How many of the next token's most likely values to ask for. A label below that rank is given the lowest
    /// log-probability the server did report, which is an upper bound for it.
    pub top: u32,
    /// The server slot every request of this client goes to, so its prompt cache is this client's alone.
    pub slot: Option<u32>,
    /// The slot's window in tokens; 0 leaves the check to the server.
    pub window: usize,
    pub retries: u32,
    agent: ureq::Agent,
    /// Next-token reads answered.
    pub calls: u64,
    pub millis: u128,
    pub retried: u64,
    /// Tokens in the prompts read, and how many tokens the server had to compute for them, stops included (the rest
    /// came from its cache).
    pub prompt_tokens: u64,
    pub computed_tokens: u64,
    /// The fewest tokens a stop has to save the prompts after it to be worth its extra request. `None` places no
    /// stops, which is right for a model whose cache the server can reuse from any token (`needs_stops` tells).
    pub min_stop_gain: Option<usize>,
    /// llama-server's physical batch (its -ub); with it this client knows where the server's own checkpoints fall.
    pub ubatch: usize,
    /// Stops placed.
    pub stops: u64,
    /// What this client's slot holds, and where in it there is a checkpoint, as far as this client can tell.
    held: Vec<u32>,
    marks: Vec<usize>,
    /// How the prompts read next all begin, widest first (see `expect_head`).
    heads: Vec<Vec<u32>>,
}

/// How many tokens two prompts share from the start.
pub fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl LlamaServer {
    pub fn new(base: &str) -> Self {
        LlamaServer {
            base: base.trim_end_matches('/').trim_end_matches("/v1").to_string(),
            top: 512,
            slot: None,
            window: 0,
            retries: 2,
            agent: ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout(Duration::from_secs(1800)).build(),
            calls: 0,
            millis: 0,
            retried: 0,
            prompt_tokens: 0,
            computed_tokens: 0,
            min_stop_gain: None,
            ubatch: 512,
            stops: 0,
            held: Vec::new(),
            marks: Vec::new(),
            heads: Vec::new(),
        }
    }

    /// One request with its retries: tried again after no connection, a timeout, or a 429, 500, 502, 503 or 504.
    /// Returns the answer and how many tries failed first.
    fn send(&self, path: &str, body: Option<&Value>) -> Result<(Value, u64)> {
        let url = format!("{}{path}", self.base);
        let mut failed = 0u64;
        loop {
            let sent = match body {
                Some(b) => self.agent.post(&url).send_json(b),
                None => self.agent.get(&url).call(),
            };
            let err = match sent {
                Ok(r) => {
                    let v = serde_json::from_reader(std::io::Read::take(r.into_reader(), MAX_ANSWER_BYTES))
                        .with_context(|| format!("{path}: the server's answer was not JSON"))?;
                    return Ok((v, failed));
                }
                Err(ureq::Error::Status(code, r)) => {
                    let said: String = r.into_string().unwrap_or_default().chars().take(300).collect();
                    if code == 400 && (said.contains("exceed_context_size") || said.contains("exceeds the available context size")) {
                        return Err(anyhow::Error::new(Unsupported(format!("maximum context length: the model server refused the prompt as longer than its window ({said})"))));
                    }
                    let e = anyhow!("{path}: server said {code}: {said}");
                    if !matches!(code, 429 | 500 | 502 | 503 | 504) {
                        return Err(e);
                    }
                    e
                }
                Err(other) => anyhow!("{path}: server unreachable: {other}"),
            };
            if failed >= self.retries as u64 {
                return Err(if failed > 0 { err.context(format!("gave up after {} tries", failed + 1)) } else { err });
            }
            std::thread::sleep(Duration::from_millis(250u64 << failed.min(6)));
            failed += 1;
        }
    }

    pub fn props(&self) -> Result<Props> {
        let (v, _) = self.send("/props", None)?;
        let window = v["default_generation_settings"]["n_ctx"].as_u64().context("/props did not say n_ctx; is this llama.cpp's llama-server?")? as usize;
        Ok(Props {
            window,
            slots: v["total_slots"].as_u64().unwrap_or(1) as usize,
            model: v["model_alias"].as_str().or(v["model_path"].as_str()).unwrap_or("").to_string(),
            build: v["build_info"].as_str().unwrap_or("").to_string(),
        })
    }

    /// The chat as the served model's template writes it, ending where the answer begins, thinking switched off.
    pub fn render(&self, system: &str, user: &str) -> Result<String> {
        let body = json!({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                          "chat_template_kwargs": {"enable_thinking": false}});
        let (v, _) = self.send("/apply-template", Some(&body))?;
        v["prompt"].as_str().map(str::to_string).context("/apply-template sent no prompt")
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let (v, _) = self.send("/tokenize", Some(&json!({"content": text, "add_special": false, "parse_special": true})))?;
        v["tokens"].as_array().context("/tokenize sent no tokens")?.iter().map(|t| t.as_u64().map(|x| x as u32).context("a token id was not a number")).collect()
    }

    /// The token ids of one rendered chat. Refuses a prompt that would not leave room for `reserve` more tokens.
    pub fn prompt_ids(&self, system: &str, user: &str, reserve: usize) -> Result<Vec<u32>> {
        let ids = self.tokenize(&self.render(system, user)?)?;
        if self.window > 0 && ids.len() + reserve > self.window {
            return Err(too_long(ids.len(), self.window));
        }
        Ok(ids)
    }

    /// Whether the served model's cache can only be reused from a checkpoint, found by trying: one short prompt, then
    /// one that parts from it half way. A server that reuses exactly the shared half needs no stops.
    pub fn needs_stops(&mut self) -> Result<bool> {
        let a = self.tokenize(&self.render("probe", "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen")?)?;
        let b = self.tokenize(&self.render("probe", "one two three four five six seven eight 9 10 11 12 13 14 15 16 and on")?)?;
        let shared = common(&a, &b);
        if shared < 4 || shared + 6 > a.len() {
            bail!("the two probe prompts share {shared} of {} tokens; cannot tell how this server reuses its cache", a.len());
        }
        self.complete(&a, 0)?;
        let v = self.complete(&b, 0)?;
        self.held.clear();
        self.marks.clear();
        let computed = v["timings"]["prompt_n"].as_u64().context("the server sent no timings.prompt_n")? as usize;
        Ok(b.len().saturating_sub(computed) < shared)
    }

    /// Tells this client that the prompts it reads next all begin like this chat: the same system text and a user
    /// turn that starts with `user_head`. It leaves a stop at the end of what they share. Heads stack, widest first:
    /// every prompt of a run, then every question about one state.
    pub fn expect_head(&mut self, system: &str, user_head: &str) -> Result<()> {
        if self.min_stop_gain.is_some() {
            let ids = self.tokenize(&self.render(system, user_head)?)?;
            self.heads.push(ids);
        }
        Ok(())
    }

    /// Forgets all but the first `n` heads.
    pub fn keep_heads(&mut self, n: usize) {
        self.heads.truncate(n);
    }

    pub fn heads(&self) -> usize {
        self.heads.len()
    }

    /// One /completion request reading `ids` into this client's slot and predicting `predict` tokens.
    fn complete(&mut self, ids: &[u32], predict: u32) -> Result<Value> {
        let out = self.complete_once(ids, predict);
        if out.is_err() {
            // whatever the slot holds now, this client no longer knows it
            self.held.clear();
            self.marks.clear();
        }
        out
    }

    fn complete_once(&mut self, ids: &[u32], predict: u32) -> Result<Value> {
        let mut body = json!({"prompt": ids, "n_predict": predict, "temperature": 0, "cache_prompt": true});
        if predict > 0 {
            body["n_probs"] = json!(self.top.max(1));
        }
        if let Some(s) = self.slot {
            body["id_slot"] = json!(s);
        }
        let t0 = Instant::now();
        let sent = self.send("/completion", Some(&body));
        self.millis += t0.elapsed().as_millis();
        let (v, failed) = sent?;
        self.retried += failed;
        if v["truncated"].as_bool() == Some(true) {
            bail!("the server cut the prompt to fit its window; the answer is refused");
        }
        if let Some(n) = v["tokens_evaluated"].as_u64() {
            if n != ids.len() as u64 {
                bail!("the server read {n} prompt tokens where {} were sent", ids.len());
            }
        }
        // keep this client's picture of the slot in step with what the server just did
        let n = ids.len();
        let shared = common(ids, &self.held);
        let grew = shared == self.held.len();
        let computed = (v["timings"]["prompt_n"].as_u64().unwrap_or(n as u64) as usize).min(n);
        let from = v["timings"]["cache_n"].as_u64().map_or(n - computed, |c| (c as usize).min(n));
        // the server drops checkpoints past the shared part; one it did not start from although it could have is gone
        self.marks.retain(|m| *m <= shared && (grew || *m <= from));
        // and it leaves its own, 4 + ubatch and 4 tokens before the end, where it read through those places
        for back in [4 + self.ubatch, 4] {
            if n > back && n - back > from && !self.marks.contains(&(n - back)) {
                self.marks.push(n - back);
            }
        }
        self.held.clear();
        self.held.extend_from_slice(ids);
        self.computed_tokens += computed as u64;
        Ok(v)
    }

    /// Before `ids` is read: has the server stop where the coming prompts will part from this one, when that saves
    /// them enough. `shared` is how many first tokens the prompts of this group have in common.
    fn place_stops(&mut self, ids: &[u32], shared: Option<usize>) -> Result<()> {
        let Some(gain) = self.min_stop_gain else { return Ok(()) };
        let n = ids.len();
        let same = common(ids, &self.held);
        let mut stops: Vec<usize> = self.heads.iter().map(|h| common(ids, h)).chain(shared).collect();
        stops.sort_unstable();
        stops.dedup();
        // where the server would start as things stand: the slot itself when this prompt only adds to it, else its
        // last checkpoint inside the part the two prompts share
        let mut from = if same == self.held.len() { same } else { self.marks.iter().copied().filter(|m| *m <= same).max().unwrap_or(0) };
        for s in stops {
            // the checkpoint the server leaves by itself while reading this prompt may serve nearly as well
            let own = n.checked_sub(4 + self.ubatch).filter(|o| *o <= s && *o > from);
            if s + 4 >= n || s <= from || s - own.unwrap_or(from) < gain {
                continue;
            }
            self.complete(&ids[..s + 4], 0)?;
            self.stops += 1;
            from = s + 4;
        }
        Ok(())
    }

    /// The most likely next tokens after `ids`, most likely first.
    pub fn next_token(&mut self, ids: &[u32]) -> Result<Vec<Top>> {
        self.next_token_at(ids, None)
    }

    /// As `next_token`, for a prompt that is one of a group with the same first `shared` tokens (the rotations of
    /// one question): what the group shares is computed once.
    pub fn next_token_at(&mut self, ids: &[u32], shared: Option<usize>) -> Result<Vec<Top>> {
        if self.window > 0 && ids.len() + 1 > self.window {
            return Err(too_long(ids.len(), self.window));
        }
        self.place_stops(ids, shared.map(|s| s.min(ids.len())))?;
        let v = self.complete(ids, 1)?;
        let tops: Vec<Top> = v["completion_probabilities"][0]["top_logprobs"]
            .as_array()
            .context("the server sent no completion_probabilities; it has to be llama.cpp's llama-server")?
            .iter()
            .filter_map(|t| Some(Top { text: t["token"].as_str()?.to_string(), logprob: t["logprob"].as_f64()? }))
            .collect();
        if tops.is_empty() {
            bail!("the server sent an empty list of next tokens");
        }
        self.calls += 1;
        self.prompt_tokens += ids.len() as u64;
        Ok(tops)
    }
}

/// Every token whose text, trimmed, is exactly a label counts for that label ("Yes" and " Yes" are one answer), the
/// same rule as the OpenAI route's `read_labels`.
pub fn read_tops(tops: &[Top], labels: &[String]) -> LabelRead {
    let logprobs = labels
        .iter()
        .map(|lab| {
            let (mut m, mut any) = (f64::NEG_INFINITY, false);
            let hits = || tops.iter().filter(|t| t.text.trim() == lab.as_str()).map(|t| t.logprob);
            for x in hits() {
                m = m.max(x);
                any = true;
            }
            (any && m.is_finite()).then(|| m + hits().map(|x| (x - m).exp()).sum::<f64>().ln())
        })
        .collect();
    LabelRead { logprobs, floor: tops.iter().map(|t| t.logprob).filter(|x| x.is_finite()).reduce(f64::min) }
}

impl Backend for LlamaServer {
    fn label_logprobs(&mut self, system: &str, user: &str, labels: &[String]) -> Result<LabelRead> {
        let ids = self.prompt_ids(system, user, 1)?;
        Ok(read_tops(&self.next_token(&ids)?, labels))
    }

    /// One question's prompts, read one after another on this client's slot: what they share is computed once.
    fn label_logprobs_many(&mut self, system: &str, asks: &[Ask]) -> Vec<Result<LabelRead>> {
        let ids: Vec<Result<Vec<u32>>> = asks.iter().map(|a| self.prompt_ids(system, &a.user, 1)).collect();
        let fit: Vec<&Vec<u32>> = ids.iter().filter_map(|p| p.as_ref().ok()).collect();
        let shared = (fit.len() > 1).then(|| fit[1..].iter().map(|p| common(fit[0], p)).min().unwrap_or(0));
        ids.into_iter().zip(asks).map(|(p, a)| Ok(read_tops(&self.next_token_at(&p?, shared)?, &a.labels))).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;

    /// What each slot of the stand-in holds: its tokens, and where it has checkpoints.
    type FakeSlots = std::collections::HashMap<u64, (Vec<u32>, Vec<usize>)>;

    /// The stand-in's physical batch: it leaves checkpoints 4 + this and 4 tokens before the end of a prompt.
    pub(crate) const FAKE_UBATCH: usize = 16;

    /// A stand-in llama-server on a loopback port. Its tokens are characters, its chat template is
    /// "<s>{system}<u>{user}<a>", and `script` gives the next tokens for the prompt text it is asked about. Like a
    /// model with checkpoint-only memory, each slot reuses its cache only when a prompt adds to what it holds or
    /// from a checkpoint, and says in `timings` how much it reused.
    pub(crate) fn fake_llama(window: usize, script: impl Fn(&str) -> Vec<(String, f64)> + Send + Sync + 'static) -> String {
        fake_llama_with(window, true, script)
    }

    /// `checkpoints` false: the stand-in reuses its cache from any token, as an ordinary model does.
    pub(crate) fn fake_llama_with(window: usize, checkpoints: bool, script: impl Fn(&str) -> Vec<(String, f64)> + Send + Sync + 'static) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let script = Arc::new(script);
        let slots: Arc<std::sync::Mutex<FakeSlots>> = Arc::default();
        std::thread::spawn(move || {
            for conn in l.incoming() {
                let Ok(mut c) = conn else { continue };
                let (script, slots) = (script.clone(), slots.clone());
                std::thread::spawn(move || {
                    let mut r = BufReader::new(c.try_clone().unwrap());
                    loop {
                        let (mut len, mut line, mut path) = (0usize, String::new(), String::new());
                        loop {
                            line.clear();
                            if r.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
                            }
                            if path.is_empty() {
                                path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                            }
                            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                len = v.trim().parse().unwrap_or(0);
                            }
                            if line == "\r\n" {
                                break;
                            }
                        }
                        let mut body = vec![0u8; len];
                        if r.read_exact(&mut body).is_err() {
                            return;
                        }
                        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                        let (code, out) = match path.as_str() {
                            "/props" => (200, json!({"default_generation_settings": {"n_ctx": window}, "total_slots": 4,
                                                     "model_alias": "fake", "build_info": "test"})),
                            "/apply-template" => (200, json!({"prompt": format!("<s>{}<u>{}<a>", v["messages"][0]["content"].as_str().unwrap(),
                                                                                 v["messages"][1]["content"].as_str().unwrap())})),
                            "/tokenize" => (200, json!({"tokens": v["content"].as_str().unwrap().chars().map(|ch| ch as u32).collect::<Vec<_>>()})),
                            "/completion" => {
                                let ids: Vec<u32> = v["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
                                if ids.len() >= window {
                                    (400, json!({"error": {"type": "exceed_context_size_error", "message": "the request exceeds the available context size"}}))
                                } else {
                                    let n = ids.len();
                                    let from = {
                                        let mut all = slots.lock().unwrap();
                                        let (held, marks) = all.entry(v["id_slot"].as_u64().unwrap_or(0)).or_default();
                                        let shared = common(&ids, held);
                                        marks.retain(|m| *m <= shared);
                                        let from = if !checkpoints {
                                            shared.min(n - 1)
                                        } else if shared == held.len() && shared < n {
                                            shared
                                        } else {
                                            marks.iter().copied().filter(|m| *m < n).max().unwrap_or(0)
                                        };
                                        for back in [4 + FAKE_UBATCH, 4] {
                                            if checkpoints && n > back && n - back > from && !marks.contains(&(n - back)) {
                                                marks.push(n - back);
                                            }
                                        }
                                        *held = ids.clone();
                                        from
                                    };
                                    let timings = json!({"cache_n": from, "prompt_n": n - from});
                                    if v["n_predict"].as_u64() == Some(0) {
                                        (200, json!({"tokens_evaluated": n, "truncated": false, "timings": timings, "content": ""}))
                                    } else {
                                        let text: String = ids.iter().map(|x| char::from_u32(*x).unwrap()).collect();
                                        let tops: Vec<Value> = script(&text).into_iter().map(|(t, lp)| json!({"id": 0, "token": t, "logprob": lp})).collect();
                                        (200, json!({"tokens_evaluated": n, "truncated": false, "timings": timings,
                                                     "completion_probabilities": [{"top_logprobs": tops}]}))
                                    }
                                }
                            }
                            _ => (404, json!({"error": "no such path"})),
                        };
                        let out = out.to_string();
                        let _ = write!(c, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{out}", out.len());
                    }
                });
            }
        });
        base
    }

    #[test]
    fn spellings_add_up_and_the_floor_is_the_lowest_reported() {
        let tops = vec![Top { text: "Yes".into(), logprob: -1.0 }, Top { text: " Yes".into(), logprob: -3.0 },
                        Top { text: "No".into(), logprob: -1.5 }, Top { text: "yes".into(), logprob: -7.0 }];
        let got = read_tops(&tops, &["Yes".into(), "No".into(), "Maybe".into()]);
        assert!((got.logprobs[0].unwrap() - ((-1.0f64).exp() + (-3.0f64).exp()).ln()).abs() < 1e-12);
        assert_eq!(got.logprobs[1], Some(-1.5));
        assert_eq!(got.logprobs[2], None);
        assert_eq!(got.floor, Some(-7.0));
    }

    #[test]
    fn a_question_is_read_through_template_tokens_and_completion() {
        let base = fake_llama(4096, |prompt| {
            assert!(prompt.starts_with("<s>sys<u>") && prompt.ends_with("<a>"), "{prompt}");
            vec![("Yes".into(), -0.2), ("No".into(), -1.8)]
        });
        let mut s = LlamaServer::new(&format!("{base}/v1/"));
        assert_eq!(s.props().unwrap(), Props { window: 4096, slots: 4, model: "fake".into(), build: "test".into() });
        let got = s.label_logprobs("sys", "Is it?", &["Yes".into(), "No".into()]).unwrap();
        assert_eq!(got.logprobs, vec![Some(-0.2), Some(-1.8)]);
        assert_eq!((s.calls, s.prompt_tokens), (1, "<s>sys<u>Is it?<a>".len() as u64));
    }

    #[test]
    fn a_prompt_longer_than_the_window_is_refused_before_and_by_the_server() {
        let base = fake_llama(30, |_| vec![("Yes".into(), -0.1)]);
        let mut s = LlamaServer::new(&base);
        s.window = 30;
        let e = s.label_logprobs("sys", &"x".repeat(40), &["Yes".into()]).unwrap_err();
        let u = e.downcast_ref::<Unsupported>().expect("an Unsupported error");
        assert!(u.0.starts_with("maximum context length: prompt of 52 tokens, window 30"), "{u}");
        assert_eq!(s.calls, 0);
        s.window = 0; // not told the window: the server's own refusal is read as the same thing
        let e = s.label_logprobs("sys", &"x".repeat(40), &["Yes".into()]).unwrap_err();
        assert!(e.downcast_ref::<Unsupported>().is_some_and(|u| u.0.contains("maximum context length")), "{e:#}");
    }

    fn yes_no(_: &str) -> Vec<(String, f64)> {
        vec![("Yes".into(), -0.2), ("No".into(), -1.8)]
    }

    fn asks(state: &str, questions: &[&str]) -> Vec<Vec<Ask>> {
        questions
            .iter()
            .map(|q| ["Yes or No", "No or Yes"].iter().map(|o| Ask { user: format!("State:\n{state}\n\nQuestion: {q}\nAnswer {o}."), labels: vec!["Yes".into(), "No".into()] }).collect())
            .collect()
    }

    #[test]
    fn the_server_tells_whether_its_cache_needs_stops() {
        assert!(LlamaServer::new(&fake_llama_with(4096, true, yes_no)).needs_stops().unwrap());
        assert!(!LlamaServer::new(&fake_llama_with(4096, false, yes_no)).needs_stops().unwrap());
    }

    #[test]
    fn with_stops_a_state_and_each_question_are_computed_once() {
        let state = "the parcel left the depot on monday and has not been seen since. ".repeat(6);
        let questions = ["Is the parcel late, going by what the state says about the depot and the day it left?",
                         "Has anyone seen the parcel since it left, going by the same state as before?",
                         "Does the state say on which day of the week the parcel left the depot at all?"];
        let read = |stops: bool| {
            let mut s = LlamaServer::new(&fake_llama(1 << 20, yes_no));
            s.ubatch = FAKE_UBATCH;
            s.min_stop_gain = stops.then_some(8);
            s.expect_head("sys", "State:\n").unwrap();
            let before = s.heads();
            s.expect_head("sys", &format!("State:\n{state}\n\nQuestion: ")).unwrap();
            let mut got = Vec::new();
            for group in asks(&state, &questions) {
                got.extend(s.label_logprobs_many("sys", &group).into_iter().map(|r| r.unwrap().logprobs));
            }
            s.keep_heads(before);
            assert_eq!(s.heads(), if stops { 1 } else { 0 });
            (got, s.calls, s.computed_tokens, s.prompt_tokens, s.stops)
        };
        let (plain, calls, computed_plain, prompt, none) = read(false);
        let (stopped, calls2, computed, prompt2, stops) = read(true);
        assert_eq!(plain, stopped, "stops change the work, never the answers");
        assert_eq!((calls, calls2, prompt, none), (6, 6, prompt2, 0));
        let shared = "<s>sys<u>State:
".len() + state.len() + "

Question: ".len();
        let own: usize = questions.iter().map(|q| q.len() + "
Answer Yes or No.<a>".len()).sum();
        // the second reading of a question starts from the stand-in's own checkpoint, 4 + its batch before the end
        let seconds = questions.len() * (4 + FAKE_UBATCH);
        // without stops every question starts again from nothing: no checkpoint sits where two questions part
        assert_eq!(computed_plain as usize, questions.len() * shared + own + seconds);
        // with them the state is computed once, behind two stops: after "State:" and after "Question:"
        assert_eq!((computed as usize, stops), (shared + own + seconds, 2));
        assert!(computed * 2 < computed_plain);
    }

    #[test]
    fn a_stop_that_would_save_little_is_not_placed_and_a_failure_forgets_the_slot() {
        let mut s = LlamaServer::new(&fake_llama(400, yes_no));
        s.ubatch = FAKE_UBATCH;
        s.min_stop_gain = Some(1000);
        let group = &asks("short", &["Is it?"])[0];
        assert!(s.label_logprobs_many("sys", group).into_iter().all(|r| r.is_ok()));
        assert_eq!(s.stops, 0);
        s.min_stop_gain = Some(4);
        assert!(s.label_logprobs_many("sys", &asks("short", &["Is it really so, do you think?"])[0]).into_iter().all(|r| r.is_ok()));
        assert_eq!(s.stops, 1);
        // a prompt the server refuses: the client must not go on believing what it knew about the slot
        s.window = 0;
        assert!(s.label_logprobs("sys", &"x".repeat(500), &["Yes".into()]).is_err());
        assert!(s.held.is_empty() && s.marks.is_empty());
        assert!(s.label_logprobs_many("sys", group).into_iter().all(|r| r.is_ok()));
    }
}
