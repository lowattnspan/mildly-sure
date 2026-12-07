//! mildly-sure-jev: ask one typed question, or measure raw against L0 on a labelled set.
//!
//!   mildly-sure-jev ask   --base URL --model M --state TEXT (--noul Q | --choice Q --option A --option B ... | --score Q [--bins 5])
//!                [--level raw|l0] [--prior batch|cf|none]
//!   mildly-sure-jev bench --base URL --model M --data FILE.jsonl --out FILE.json [--chunk 25] [--limit N]
//!   both take [--parallel N] (requests in flight at once; match the server's slots) and [--retries N] (default 2)
//!   mildly-sure-jev serve --llama URL [--listen 127.0.0.1:8090] [--name NAME] [--slots 1] [--rotations 2] [--big-rotations 2]
//!                [--top 512] [--window TOKENS] [--level raw|l0] [--prior batch|none] [--priors FILE]
//!                [--stops on|off] [--ubatch 512] [--min-stop-gain 32]
//!   serve answers POST /v1/systemone (the Decision Index kit's `http` engine) in front of llama.cpp's llama-server;
//!   URL is that server's root, without /v1. GET /stats says what it has done. --stops on (the default) has a model
//!   whose cache can only be reused from a checkpoint compute each shared beginning once; --ubatch is that server's -ub;
//!   --min-stop-gain is the fewest tokens a stop has to save to be worth its extra call.
//!
//! A bench row: {"id": "...", "kind": "noul"|"choice", "state": "...", "question": "...", "options": [...], "answer": 0}
//! (for noul, answer 0 means yes). Exit 0 on success, 2 on bad arguments, 1 on a failure.

use anyhow::{bail, Context, Result};
use mildly_sure_jev::{calibrate::argmax, Decider, Decision, Kind, Level, OpenAiChat, Prior, Question};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("ask") => ask(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("serve") => serve(&args[1..]),
        _ => {
            eprintln!("usage: mildly-sure-jev ask ... | mildly-sure-jev bench ... | mildly-sure-jev serve ...   (see the top of src/bin/mildly-sure-jev.rs or README.md)");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("mildly-sure-jev: {e:#}");
        std::process::exit(1);
    }
}

struct Opts(Vec<String>);

impl Opts {
    fn one(&self, k: &str) -> Option<String> {
        self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1)).cloned()
    }
    fn all(&self, k: &str) -> Vec<String> {
        self.0.windows(2).filter(|w| w[0] == k).map(|w| w[1].clone()).collect()
    }
    fn need(&self, k: &str) -> Result<String> {
        self.one(k).with_context(|| format!("{k} is required"))
    }
}

fn decider(o: &Opts) -> Result<Decider<OpenAiChat>> {
    let mut chat = OpenAiChat::new(&o.need("--base")?, &o.one("--model").unwrap_or_default());
    if let Some(n) = o.one("--parallel") {
        chat.parallel = n.parse().ok().filter(|n| (1..=64).contains(n)).context("--parallel must be 1 to 64")?;
    }
    if let Some(n) = o.one("--retries") {
        chat.retries = n.parse().ok().filter(|n| *n <= 10).context("--retries must be 0 to 10")?;
    }
    let mut d = Decider::new(chat);
    d.level = match o.one("--level").as_deref() {
        None | Some("l0") | Some("L0") => Level::L0,
        Some("raw") => Level::Raw,
        Some(x) => bail!("--level must be raw or l0, not {x}"),
    };
    d.prior = match o.one("--prior").as_deref() {
        None | Some("batch") => Prior::Batch,
        Some("cf") | Some("content-free") => Prior::ContentFree,
        Some("none") => Prior::None,
        Some(x) => bail!("--prior must be batch, cf or none, not {x}"),
    };
    Ok(d)
}

fn ask(a: &[String]) -> Result<()> {
    let o = Opts(a.to_vec());
    let mut d = decider(&o)?;
    let q = if let Some(t) = o.one("--noul") {
        Question::noul(&t)
    } else if let Some(t) = o.one("--choice") {
        let opts = o.all("--option");
        Question::choice(&t, &opts.iter().map(String::as_str).collect::<Vec<_>>())?
    } else if let Some(t) = o.one("--score") {
        Question::score(&t, o.one("--bins").map_or(Ok(5), |b| b.parse())?, (0.0, 1.0))?
    } else {
        bail!("give --noul, --choice or --score");
    };
    let x = d.decide(&o.need("--state")?, &q)?;
    let mut out = x.to_json();
    out["options"] = json!(q.options);
    if q.kind == Kind::Score {
        out["value"] = json!(x.value(&q));
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn serve(a: &[String]) -> Result<()> {
    let o = Opts(a.to_vec());
    let mut s = mildly_sure_jev::serve::Options::new(&o.need("--llama")?);
    if let Some(x) = o.one("--listen") {
        s.listen = x;
    }
    s.name = o.one("--name");
    let num = |k: &str, lo: usize, hi: usize| -> Result<Option<usize>> {
        o.one(k).map(|x| x.parse().ok().filter(|n| (lo..=hi).contains(n)).with_context(|| format!("{k} must be {lo} to {hi}"))).transpose()
    };
    if let Some(n) = num("--slots", 1, 64)? {
        s.slots = n;
    }
    if let Some(n) = num("--rotations", 0, 26)? {
        s.rotations = n;
    }
    if let Some(n) = num("--big-rotations", 1, 260)? {
        s.big_rotations = n;
    }
    if let Some(n) = num("--top", 20, 1_000_000)? {
        s.top = n as u32;
    }
    s.window = num("--window", 1, usize::MAX)?;
    s.level = match o.one("--level").as_deref() {
        None | Some("l0") | Some("L0") => Level::L0,
        Some("raw") => Level::Raw,
        Some(x) => bail!("--level must be raw or l0, not {x}"),
    };
    s.prior = match o.one("--prior").as_deref() {
        None | Some("batch") => Prior::Batch,
        Some("none") => Prior::None,
        Some(x) => bail!("--prior must be batch or none, not {x}"),
    };
    s.priors_file = o.one("--priors").map(std::path::PathBuf::from);
    s.stops = match o.one("--stops").as_deref() {
        None | Some("on") => true,
        Some("off") => false,
        Some(x) => bail!("--stops must be on or off, not {x}"),
    };
    if let Some(n) = num("--min-stop-gain", 1, 1 << 20)? {
        s.min_stop_gain = n;
    }
    if let Some(n) = num("--ubatch", 1, 1 << 20)? {
        s.ubatch = n;
    }
    mildly_sure_jev::serve::serve(s)
}

#[derive(Default)]
struct Tally {
    n: usize,
    right: usize,
    brier: f64,
    bins: [(usize, f64, usize); 10], // (count, summed confidence, right)
    yes: f64,
}

impl Tally {
    fn add(&mut self, p: &[f64], answer: usize) {
        let top = argmax(p);
        self.n += 1;
        self.right += (top == answer) as usize;
        self.brier += p.iter().enumerate().map(|(i, x)| (x - (i == answer) as u8 as f64).powi(2)).sum::<f64>();
        let b = ((p[top] * 10.0) as usize).min(9);
        self.bins[b].0 += 1;
        self.bins[b].1 += p[top];
        self.bins[b].2 += (top == answer) as usize;
        self.yes += p[0];
    }
    /// Expected calibration error over ten equal-width confidence bins.
    fn ece(&self) -> f64 {
        self.bins.iter().filter(|b| b.0 > 0).map(|&(c, conf, right)| (c as f64 / self.n as f64) * (conf / c as f64 - right as f64 / c as f64).abs()).sum()
    }
    fn json(&self) -> Value {
        let r = |x: f64| (x * 1e4).round() / 1e4;
        json!({"n": self.n, "accuracy": r(self.right as f64 / self.n as f64), "ece": r(self.ece()),
               "brier": r(self.brier / self.n as f64), "mean_first_option": r(self.yes / self.n as f64)})
    }
}

fn bench(a: &[String]) -> Result<()> {
    let o = Opts(a.to_vec());
    let mut d = decider(&o)?;
    let chunk: usize = o.one("--chunk").map_or(Ok(25), |c| c.parse())?;
    // asked for before any model call: a run that cannot be saved should fail now, not after the last row
    let out_path = o.need("--out")?;
    std::fs::OpenOptions::new().create(true).append(true).open(&out_path).with_context(|| format!("cannot write {out_path}"))?;
    let limit: usize = o.one("--limit").map_or(Ok(usize::MAX), |c| c.parse())?;
    let data = o.need("--data")?;
    let rows: Vec<Value> = std::io::BufReader::new(std::fs::File::open(&data).with_context(|| format!("open {data}"))?)
        .lines()
        .collect::<Result<Vec<String>, _>>()
        .with_context(|| format!("read {data}"))?
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l))
        .collect::<Result<_, _>>()
        .context("a data row is not JSON")?;
    if rows.is_empty() {
        bail!("{data} has no rows");
    }
    let rows: Vec<Value> = rows.into_iter().take(limit).collect();
    let question = |r: &Value| -> Result<Question> {
        let text = r["question"].as_str().context("row without question")?;
        Ok(match r["kind"].as_str() {
            Some("noul") => Question::noul(text),
            Some("choice") => {
                let opts: Vec<&str> = r["options"].as_array().context("choice row without options")?.iter().filter_map(Value::as_str).collect();
                Question::choice(text, &opts)?
            }
            k => bail!("row kind must be noul or choice, not {k:?}"),
        })
    };
    let (mut raw, mut perm, mut l0) = (Tally::default(), Tally::default(), Tally::default());
    let (mut flips_raw, mut flips_l0, mut missing, mut items) = (0.0, 0.0, 0usize, Vec::new());
    let t0 = std::time::Instant::now();
    let mut i = 0;
    while i < rows.len() {
        // consecutive rows that ask the same question share one batch, so they share one prior
        let q = question(&rows[i])?;
        let mut j = i + 1;
        while j < rows.len() && j - i < chunk && question(&rows[j])? == q {
            j += 1;
        }
        let states: Vec<&str> = rows[i..j].iter().map(|r| r["state"].as_str().context("row without state")).collect::<Result<_>>()?;
        let out: Vec<Decision> = d.decide_batch(&states, &q)?;
        for (r, x) in rows[i..j].iter().zip(out) {
            let ans = r["answer"].as_u64().context("row without answer")? as usize;
            if ans >= x.probs.len() {
                bail!("row {} says answer {ans}, but the question has {} options", r["id"], x.probs.len());
            }
            raw.add(&x.raw, ans);
            perm.add(&x.perm_only, ans);
            l0.add(&x.probs, ans);
            flips_raw += x.flip_raw;
            flips_l0 += x.flip_l0;
            missing += x.missing_labels;
            items.push(json!({"id": r["id"], "answer": ans, "decision": x.to_json()}));
        }
        eprint!("\r{j}/{} rows", rows.len());
        let _ = std::io::stderr().flush();
        i = j;
    }
    eprintln!();
    let n = items.len() as f64;
    let res = json!({
        "model": o.one("--model"), "base": o.one("--base"), "data": data, "prior": format!("{:?}", d.prior),
        "strength": d.strength(), "calls": d.backend.calls, "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "parallel": d.backend.parallel, "retried": d.backend.retried,
        "ms_per_call": if d.backend.calls > 0 { d.backend.millis as f64 / d.backend.calls as f64 } else { 0.0 },
        "raw": raw.json(), "perm_only": perm.json(), "l0": l0.json(),
        "order_flip_raw": (flips_raw / n * 1e4).round() / 1e4, "order_flip_l0": (flips_l0 / n * 1e4).round() / 1e4,
        "labels_missing_from_top20": missing, "items": items,
    });
    // written beside the target and renamed, so a crash mid-write never leaves half a results file
    let tmp = format!("{out_path}.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&res)?).with_context(|| format!("write {tmp}"))?;
    std::fs::rename(&tmp, &out_path).with_context(|| format!("rename {tmp} to {out_path}"))?;
    let mut summary = res.clone();
    summary.as_object_mut().unwrap().remove("items");
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
