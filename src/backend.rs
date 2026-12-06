//! Where the log-probabilities come from: any OpenAI-compatible chat server that reports `top_logprobs` (llama.cpp's
//! llama-server, vLLM, LM Studio). One request per permutation, one token generated, thinking switched off.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// What one request says about the labels.
#[derive(Clone, Debug, PartialEq)]
pub struct LabelRead {
    /// The log-probability of each label as the model's first answer token, in the order asked. A label the server
    /// did not report among its top tokens is `None`.
    pub logprobs: Vec<Option<f64>>,
    /// The lowest log-probability the server did report: a label it left out is less likely than that.
    pub floor: Option<f64>,
}

/// One request: the prompt, and the labels to read in position order.
#[derive(Clone, Debug, PartialEq)]
pub struct Ask {
    pub user: String,
    pub labels: Vec<String>,
}

pub trait Backend {
    fn label_logprobs(&mut self, system: &str, user: &str, labels: &[String]) -> Result<LabelRead>;

    /// Several requests at once, answered in the order asked. The default sends them one after another; a backend
    /// that can talk to its server over several connections overrides this.
    fn label_logprobs_many(&mut self, system: &str, asks: &[Ask]) -> Vec<Result<LabelRead>> {
        asks.iter().map(|a| self.label_logprobs(system, &a.user, &a.labels)).collect()
    }
}

/// The most top tokens llama-server and vLLM will report.
pub const MAX_TOP: u32 = 20;
/// An answer larger than this is not a one-token answer; refuse it instead of reading it into memory.
const MAX_ANSWER_BYTES: u64 = 4 << 20;

pub struct OpenAiChat {
    pub base: String,
    pub model: String,
    /// How many top tokens to ask for, 1 to 20.
    pub top: u32,
    /// Refuse an answer whose "model" field names a different model (a server that swapped models under you).
    pub expect_model: Option<String>,
    /// How many requests to keep in flight at once. 1 sends them one after another. More than the server has
    /// slots (llama-server's `-np`) only queues them there.
    pub parallel: usize,
    /// How many times to try again after a failure that may pass: no connection, a timeout, or a 429, 500, 502,
    /// 503 or 504 (llama-server says 503 while it loads a model). Waits 0.25 s, then double each time.
    pub retries: u32,
    agent: ureq::Agent,
    pub calls: u64,
    /// Summed time of the requests themselves. With `parallel` above 1 this is more than the time on the clock.
    pub millis: u128,
    pub retried: u64,
}

impl OpenAiChat {
    /// `base` ends in /v1, for example http://127.0.0.1:8080/v1.
    pub fn new(base: &str, model: &str) -> Self {
        OpenAiChat {
            base: base.trim_end_matches('/').to_string(),
            model: model.to_string(),
            top: MAX_TOP,
            expect_model: None,
            parallel: 1,
            retries: 2,
            agent: ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout(Duration::from_secs(300)).build(),
            calls: 0,
            millis: 0,
            retried: 0,
        }
    }

    /// One request with its retries. Takes `&self` so several can run at once; returns the read, the time the
    /// answered request took, and how many tries failed first.
    fn request(&self, system: &str, user: &str, labels: &[String]) -> Result<(LabelRead, u128, u64)> {
        let body = json!({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": self.top.clamp(1, MAX_TOP),
            // Qwen 3.x / 4 and most open reasoning models: answer directly instead of opening a <think> block
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let url = format!("{}/chat/completions", self.base);
        let mut failed = 0u64;
        loop {
            let t0 = Instant::now();
            let err = match self.agent.post(&url).send_json(&body) {
                Ok(r) => {
                    let v: Value = serde_json::from_reader(std::io::Read::take(r.into_reader(), MAX_ANSWER_BYTES))
                        .context("server answer was not JSON")?;
                    let ms = t0.elapsed().as_millis();
                    if let (Some(want), Some(got)) = (&self.expect_model, v["model"].as_str()) {
                        if want != got {
                            bail!("the server is serving {got}, not {want}");
                        }
                    }
                    if top_tokens(&v).is_none() {
                        bail!("the server sent no top_logprobs; it has to support logprobs on chat completions");
                    }
                    return Ok((LabelRead { logprobs: read_labels(&v, labels), floor: reported_floor(&v) }, ms, failed));
                }
                Err(ureq::Error::Status(code, r)) => {
                    let said: String = r.into_string().unwrap_or_default().chars().take(200).collect();
                    let e = anyhow!("server said {code}: {said}");
                    if !matches!(code, 429 | 500 | 502 | 503 | 504) {
                        return Err(e);
                    }
                    e
                }
                Err(other) => anyhow!("server unreachable: {other}"),
            };
            if failed >= self.retries as u64 {
                return Err(if failed > 0 { err.context(format!("gave up after {} tries", failed + 1)) } else { err });
            }
            std::thread::sleep(Duration::from_millis(250u64 << failed.min(6)));
            failed += 1;
        }
    }

    fn count(&mut self, r: Result<(LabelRead, u128, u64)>) -> Result<LabelRead> {
        let (read, ms, failed) = r?;
        self.calls += 1;
        self.millis += ms;
        self.retried += failed;
        Ok(read)
    }
}

impl Backend for OpenAiChat {
    fn label_logprobs(&mut self, system: &str, user: &str, labels: &[String]) -> Result<LabelRead> {
        let r = self.request(system, user, labels);
        self.count(r)
    }

    /// `parallel` requests in flight at a time, each on its own thread and connection, answered in the order asked.
    fn label_logprobs_many(&mut self, system: &str, asks: &[Ask]) -> Vec<Result<LabelRead>> {
        let width = self.parallel.clamp(1, 64);
        let mut out = Vec::with_capacity(asks.len());
        for group in asks.chunks(width) {
            let done: Vec<Result<(LabelRead, u128, u64)>> = if group.len() == 1 {
                vec![self.request(system, &group[0].user, &group[0].labels)]
            } else {
                let me = &*self;
                std::thread::scope(|s| {
                    let hs: Vec<_> = group.iter().map(|a| s.spawn(move || me.request(system, &a.user, &a.labels))).collect();
                    hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("a request thread panicked")))).collect()
                })
            };
            let stop = done.iter().any(Result::is_err);
            out.extend(done.into_iter().map(|r| self.count(r)));
            if stop {
                break; // the caller fails on the first error; do not send the rest
            }
        }
        out
    }
}

fn top_tokens(v: &Value) -> Option<&Vec<Value>> {
    v["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array()
}

/// Every token whose text, trimmed, is exactly a label counts for that label ("Yes" and " Yes" are one answer).
pub fn read_labels(v: &Value, labels: &[String]) -> Vec<Option<f64>> {
    let tops: &[Value] = top_tokens(v).map_or(&[], Vec::as_slice);
    labels
        .iter()
        .map(|lab| {
            // log of the summed probability of the label's spellings, without leaving log space
            let (mut m, mut any) = (f64::NEG_INFINITY, false);
            let hits = || tops.iter().filter(|t| t["token"].as_str().map(str::trim) == Some(lab.as_str())).filter_map(|t| t["logprob"].as_f64());
            for x in hits() {
                m = m.max(x);
                any = true;
            }
            (any && m.is_finite()).then(|| m + hits().map(|x| (x - m).exp()).sum::<f64>().ln())
        })
        .collect()
}

pub fn reported_floor(v: &Value) -> Option<f64> {
    top_tokens(v)?.iter().filter_map(|t| t["logprob"].as_f64()).filter(|x| x.is_finite()).reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn spellings_of_one_label_add_up_and_case_does_not() {
        let v = json!({"choices": [{"logprobs": {"content": [{"top_logprobs": [
            {"token": "", "logprob": -0.92}, {"token": "Yes", "logprob": -1.0}, {"token": "No", "logprob": -1.49},
            {"token": " Yes", "logprob": -3.0}, {"token": "yes", "logprob": -6.77}]}]}}]});
        let got = read_labels(&v, &["Yes".into(), "No".into(), "Maybe".into()]);
        let yes = ((-1.0f64).exp() + (-3.0f64).exp()).ln();
        assert!((got[0].unwrap() - yes).abs() < 1e-12);
        assert_eq!(got[1], Some(-1.49));
        assert_eq!(got[2], None);
        assert_eq!(reported_floor(&v), Some(-6.77));
    }

    /// A server on a loopback port that answers each request with the next (status, body) the script gives for
    /// its number, on as many connections as arrive. Returns the base URL and the count of requests seen.
    fn serve(script: fn(usize, &str) -> (u16, String)) -> (String, Arc<AtomicUsize>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", l.local_addr().unwrap());
        let seen = Arc::new(AtomicUsize::new(0));
        let seen2 = seen.clone();
        std::thread::spawn(move || {
            for conn in l.incoming() {
                let Ok(mut c) = conn else { continue };
                let seen = seen2.clone();
                std::thread::spawn(move || {
                    let mut r = BufReader::new(c.try_clone().unwrap());
                    loop {
                        let (mut len, mut line) = (0usize, String::new());
                        loop {
                            line.clear();
                            if r.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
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
                        let (code, out) = script(seen.fetch_add(1, Ordering::SeqCst), &String::from_utf8_lossy(&body));
                        let _ = write!(c, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{out}", out.len());
                    }
                });
            }
        });
        (base, seen)
    }

    fn answer(yes: f64) -> String {
        json!({"model": "m", "choices": [{"logprobs": {"content": [{"top_logprobs": [
            {"token": "Yes", "logprob": yes}, {"token": "No", "logprob": -2.0}]}]}}]}).to_string()
    }

    #[test]
    fn a_503_is_tried_again_and_a_400_is_not() {
        let (base, seen) = serve(|n, _| if n == 0 { (503, "{\"error\":\"Loading model\"}".into()) } else { (200, answer(-0.5)) });
        let mut c = OpenAiChat::new(&base, "m");
        let got = c.label_logprobs("s", "u", &["Yes".into(), "No".into()]).unwrap();
        assert_eq!(got.logprobs, vec![Some(-0.5), Some(-2.0)]);
        assert_eq!((seen.load(Ordering::SeqCst), c.calls, c.retried), (2, 1, 1));

        let (base, seen) = serve(|_, _| (400, "{\"error\":\"bad\"}".into()));
        let e = OpenAiChat::new(&base, "m").label_logprobs("s", "u", &["Yes".into()]).unwrap_err();
        assert!(format!("{e:#}").contains("400"), "{e:#}");
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn retries_run_out_with_the_count_in_the_error() {
        let (base, seen) = serve(|_, _| (503, "{}".into()));
        let mut c = OpenAiChat::new(&base, "m");
        c.retries = 1;
        let e = c.label_logprobs("s", "u", &["Yes".into()]).unwrap_err();
        assert!(format!("{e:#}").contains("gave up after 2 tries"), "{e:#}");
        assert_eq!((seen.load(Ordering::SeqCst), c.calls), (2, 0));
    }

    #[test]
    fn many_at_once_come_back_in_the_order_asked() {
        // the server answers with the number it finds in the prompt, whatever order the requests land in
        let (base, seen) = serve(|_, body| {
            let v: Value = serde_json::from_str(body).unwrap();
            let n: f64 = v["messages"][1]["content"].as_str().unwrap().parse().unwrap();
            (200, answer(-n))
        });
        let mut c = OpenAiChat::new(&base, "m");
        c.parallel = 4;
        let asks: Vec<Ask> = (1..=9).map(|i| Ask { user: i.to_string(), labels: vec!["Yes".to_string()] }).collect();
        let got = c.label_logprobs_many("s", &asks);
        let lps: Vec<f64> = got.into_iter().map(|r| r.unwrap().logprobs[0].unwrap()).collect();
        assert_eq!(lps, (1..=9).map(|i| -(i as f64)).collect::<Vec<_>>());
        assert_eq!((seen.load(Ordering::SeqCst), c.calls), (9, 9));
    }

    #[test]
    fn a_server_without_logprobs_and_a_swapped_model_are_refused() {
        let (base, _) = serve(|_, _| (200, "{\"model\":\"m\",\"choices\":[{\"message\":{\"content\":\"Yes\"}}]}".into()));
        let e = OpenAiChat::new(&base, "m").label_logprobs("s", "u", &["Yes".into()]).unwrap_err();
        assert!(format!("{e:#}").contains("no top_logprobs"), "{e:#}");

        let (base, seen) = serve(|_, _| (200, answer(-0.1)));
        let mut c = OpenAiChat::new(&base, "other");
        c.expect_model = Some("other".into());
        let e = c.label_logprobs("s", "u", &["Yes".into()]).unwrap_err();
        assert!(format!("{e:#}").contains("serving m, not other"), "{e:#}");
        assert_eq!(seen.load(Ordering::SeqCst), 1, "a wrong model is not retried");
    }
}
