//! The three typed questions, as in AnyJev's question.py: a yes/no ("noul"), a choice among K options, and an
//! ordered score.

use anyhow::{bail, Result};

pub const MAX_OPTIONS: usize = 26; // one letter per option

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Noul,
    Choice,
    Score,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub kind: Kind,
    pub text: String,
    /// What the model sees: ("Yes", "No") for noul, the options for choice, the bin or level labels for score.
    pub options: Vec<String>,
    /// score only: the value each level stands for.
    pub centers: Option<Vec<f64>>,
    pub scale: (f64, f64),
    /// score levels keep their order: they are never permuted.
    pub ordered: bool,
}

impl Question {
    pub fn noul(text: &str) -> Self {
        Question { kind: Kind::Noul, text: text.into(), options: vec!["Yes".into(), "No".into()], centers: None,
                   scale: (0.0, 1.0), ordered: false }
    }

    pub fn choice(text: &str, options: &[&str]) -> Result<Self> {
        if options.len() < 2 {
            bail!("choice needs at least 2 options");
        }
        if options.len() > MAX_OPTIONS {
            bail!("choice supports at most {MAX_OPTIONS} options");
        }
        let mut seen = std::collections::HashSet::new();
        if !options.iter().all(|o| seen.insert(*o)) {
            bail!("choice options must be unique");
        }
        Ok(Question { kind: Kind::Choice, text: text.into(), options: options.iter().map(|s| s.to_string()).collect(),
                      centers: None, scale: (0.0, 1.0), ordered: false })
    }

    /// `bins` equal-width bins over `scale`.
    pub fn score(text: &str, bins: usize, scale: (f64, f64)) -> Result<Self> {
        if !(2..=10).contains(&bins) {
            bail!("score supports 2 to 10 bins");
        }
        #[allow(clippy::neg_cmp_op_on_partial_ord)] // written this way so a NaN bound is refused too
        if !(scale.1 > scale.0) {
            bail!("scale must be (lo, hi) with hi > lo");
        }
        let edge = |i: usize| scale.0 + (scale.1 - scale.0) * i as f64 / bins as f64;
        let options = (0..bins).map(|i| format!("{} to {}", g(edge(i)), g(edge(i + 1)))).collect();
        Ok(Question { kind: Kind::Score, text: text.into(), options, centers: None, scale, ordered: true })
    }

    /// Explicit ordered levels (descriptions); the value is the level's index.
    pub fn levels(text: &str, levels: &[&str]) -> Result<Self> {
        if !(2..=10).contains(&levels.len()) {
            bail!("score supports 2 to 10 levels");
        }
        Ok(Question { kind: Kind::Score, text: text.into(), options: levels.iter().map(|s| s.to_string()).collect(),
                      centers: Some((0..levels.len()).map(|i| i as f64).collect()),
                      scale: (0.0, (levels.len() - 1) as f64), ordered: true })
    }

    pub fn k(&self) -> usize {
        self.options.len()
    }

    /// A stable key for this question, used to keep its running prior.
    pub fn key(&self) -> String {
        let mut h: u64 = 0xcbf29ce484222325; // FNV-1a: stable across runs and machines
        let mut eat = |s: &str| {
            for b in s.bytes().chain(std::iter::once(0)) {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        eat(match self.kind { Kind::Noul => "noul", Kind::Choice => "choice", Kind::Score => "score" });
        eat(&self.text);
        for o in &self.options {
            eat(o);
        }
        format!("{h:016x}")
    }

    pub fn bin_centers(&self) -> Vec<f64> {
        if let Some(c) = &self.centers {
            return c.clone();
        }
        let n = self.k() as f64;
        (0..self.k()).map(|i| self.scale.0 + (self.scale.1 - self.scale.0) * (i as f64 + 0.5) / n).collect()
    }
}

/// Python's "{:g}" for the bin labels: 0.2 not 0.2000000001, 1 not 1.0.
fn g(x: f64) -> String {
    let r = (x * 1e6).round() / 1e6;
    if r == r.trunc() { format!("{}", r as i64) } else { format!("{r}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_bins_read_like_anyjev() {
        let q = Question::score("How sure?", 5, (0.0, 1.0)).unwrap();
        assert_eq!(q.options, vec!["0 to 0.2", "0.2 to 0.4", "0.4 to 0.6", "0.6 to 0.8", "0.8 to 1"]);
        let c = q.bin_centers();
        assert!(c.iter().zip([0.1, 0.3, 0.5, 0.7, 0.9]).all(|(x, y)| (x - y).abs() < 1e-12), "{c:?}");
    }

    #[test]
    fn bad_questions_are_refused() {
        assert!(Question::choice("x", &["a"]).is_err());
        assert!(Question::choice("x", &["a", "a"]).is_err());
        assert!(Question::score("x", 1, (0.0, 1.0)).is_err());
        assert!(Question::score("x", 3, (1.0, 1.0)).is_err());
    }

    #[test]
    fn keys_are_stable_and_distinct() {
        assert_eq!(Question::noul("Is it late?").key(), Question::noul("Is it late?").key());
        assert_ne!(Question::noul("Is it late?").key(), Question::noul("Is it early?").key());
    }
}
