//! Where the log-probabilities come from: any OpenAI-compatible chat server that reports `top_logprobs` (llama.cpp's
//! llama-server, vLLM, LM Studio). One request per permutation, one token generated, thinking switched off.

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::time::Duration;

/// What one request says about the labels.
#[derive(Clone, Debug, PartialEq)]
pub struct LabelRead {
    /// The log-probability of each label as the model's first answer token, in the order asked. A label the server
    /// did not report among its top tokens is `None`.
    pub logprobs: Vec<Option<f64>>,
    /// The lowest log-probability the server did report: a label it left out is less likely than that.
    pub floor: Option<f64>,
}

pub trait Backend {
    fn label_logprobs(&mut self, system: &str, user: &str, labels: &[String]) -> Result<LabelRead>;
}

pub struct OpenAiChat {
    pub base: String,
    pub model: String,
    /// How many top tokens to ask for. vLLM and llama-server both allow 20.
    pub top: u32,
    /// Refuse an answer whose "model" field names a different model (a server that swapped models under you).
    pub expect_model: Option<String>,
    agent: ureq::Agent,
    pub calls: u64,
    pub millis: u128,
}

impl OpenAiChat {
    /// `base` ends in /v1, for example http://127.0.0.1:8080/v1.
    pub fn new(base: &str, model: &str) -> Self {
        OpenAiChat {
            base: base.trim_end_matches('/').to_string(),
            model: model.to_string(),
            top: 20,
            expect_model: None,
            agent: ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout(Duration::from_secs(300)).build(),
            calls: 0,
            millis: 0,
        }
    }
}

impl Backend for OpenAiChat {
    fn label_logprobs(&mut self, system: &str, user: &str, labels: &[String]) -> Result<LabelRead> {
        let body = json!({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": self.top,
            // Qwen 3.x / 4 and most open reasoning models: answer directly instead of opening a <think> block
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let t0 = std::time::Instant::now();
        let v: Value = self
            .agent
            .post(&format!("{}/chat/completions", self.base))
            .send_json(body)
            .map_err(|e| match e {
                ureq::Error::Status(code, r) => anyhow!("server said {code}: {}", r.into_string().unwrap_or_default().chars().take(200).collect::<String>()),
                other => anyhow!("server unreachable: {other}"),
            })?
            .into_json()
            .context("server answer was not JSON")?;
        self.calls += 1;
        self.millis += t0.elapsed().as_millis();
        if let (Some(want), Some(got)) = (&self.expect_model, v["model"].as_str()) {
            if want != got {
                return Err(anyhow!("the server is serving {got}, not {want}"));
            }
        }
        Ok(LabelRead { logprobs: read_labels(&v, labels), floor: reported_floor(&v) })
    }
}

/// Every token whose text, trimmed, is exactly a label counts for that label ("Yes" and " Yes" are one answer).
pub fn read_labels(v: &Value, labels: &[String]) -> Vec<Option<f64>> {
    let tops = v["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array().cloned().unwrap_or_default();
    labels
        .iter()
        .map(|lab| {
            let hits: Vec<f64> = tops
                .iter()
                .filter(|t| t["token"].as_str().map(str::trim) == Some(lab.as_str()))
                .filter_map(|t| t["logprob"].as_f64())
                .collect();
            if hits.is_empty() {
                None
            } else {
                let m = hits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                Some(m + hits.iter().map(|x| (x - m).exp()).sum::<f64>().ln())
            }
        })
        .collect()
}

pub fn reported_floor(v: &Value) -> Option<f64> {
    v["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        .as_array()?
        .iter()
        .filter_map(|t| t["logprob"].as_f64())
        .reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
