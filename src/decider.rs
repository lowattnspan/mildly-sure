//! The pipeline from (state, question) to a decision with probabilities, at one of two levels, as AnyJev's Decider:
//!
//!   raw  one prompt, options in the order given, softmax over the label tokens only.
//!   L0   every permutation (both phrasings for yes/no, every cyclic shift for a choice), each divided by the model's
//!        label prior (batch by default, strength 0.75), combined by the geometric mean. Zero labels needed.

use crate::backend::{Ask, Backend, LabelRead};
use crate::calibrate::{apply_contextual, cyclic_shifts, flip_rate, marginalize, mean_prior, softmax, Combine};
use crate::question::{Kind, Question};
use crate::readout::{answer_labels, build_prompt, labels_for_perm, DEFAULT_SYSTEM};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Raw,
    L0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prior {
    /// The running mean over real inputs to the same question. Low variance; assumes the true answers are not all
    /// one way. AnyJev's default.
    Batch,
    /// The answer to content-free inputs ("N/A", "", "[MASK]"). Can hurt when the empty answer is an honest one.
    ContentFree,
    None,
}

/// What to do with a label the server left out of its top tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// Give it the lowest log-probability the server did report (an upper bound) and count it in the decision.
    Floor,
    /// Refuse, as AnyJev's vLLM backend does.
    Error,
}

#[derive(Clone, Debug)]
pub struct Decision {
    /// Probabilities by option, in the question's own order (for yes/no: [P(yes), P(no)]).
    pub probs: Vec<f64>,
    pub level: Level,
    /// The first permutation alone, softmax over the labels: what a plain readout would have said.
    pub raw: Vec<f64>,
    /// Every permutation, no prior: the order correction alone.
    pub perm_only: Vec<f64>,
    /// How much of the model's next-token mass sat on the labels at all (mean over permutations).
    pub answer_mass: f64,
    pub flip_raw: f64,
    pub flip_l0: f64,
    /// The prior divided out, per permutation, by position; None until the batch prior has enough inputs.
    pub prior: Option<Vec<Vec<f64>>>,
    pub missing_labels: usize,
    pub calls: usize,
}

impl Decision {
    pub fn p_yes(&self) -> f64 {
        self.probs[0]
    }
    pub fn top(&self) -> usize {
        crate::calibrate::argmax(&self.probs)
    }
    /// score questions: the expected value over the bins.
    pub fn value(&self, q: &Question) -> f64 {
        q.bin_centers().iter().zip(&self.probs).map(|(c, p)| c * p).sum()
    }
    pub fn to_json(&self) -> Value {
        let r = |v: &[f64]| v.iter().map(|x| (x * 1e4).round() / 1e4).collect::<Vec<_>>();
        json!({"probs": r(&self.probs), "level": format!("{:?}", self.level), "raw": r(&self.raw), "perm_only": r(&self.perm_only),
               "answer_mass": (self.answer_mass * 1e4).round() / 1e4, "flip_raw": self.flip_raw, "flip_l0": self.flip_l0,
               "prior_used": self.prior.is_some(), "missing_labels": self.missing_labels, "calls": self.calls})
    }
}

/// The running priors: question key -> (sum of position-space distributions [P][K], count). Behind a lock and cheap
/// to clone, so several deciders (a server's slots, each with its own connection) can keep one table between them.
#[derive(Clone, Default)]
pub struct Priors(Arc<Mutex<Table>>);

type Table = HashMap<String, (Vec<Vec<f64>>, usize)>;

impl Priors {
    fn lock(&self) -> MutexGuard<'_, Table> {
        // a thread that panicked while holding the lock left sums that are still sums: carry on with them
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every question seen at least `min_n` times, to keep across restarts.
    pub fn to_json(&self, min_n: usize) -> Value {
        json!(self.lock().iter().filter(|(_, e)| e.1 >= min_n).map(|(k, (sum, n))| (k.clone(), json!({"sum": sum, "n": n})))
            .collect::<serde_json::Map<_, _>>())
    }

    /// Loads what `to_json` wrote, up to `max` questions in the table. Returns how many were taken.
    pub fn load_json(&self, v: &Value, max: usize) -> usize {
        let (mut table, mut taken) = (self.lock(), 0);
        if let Some(m) = v.as_object() {
            for (k, e) in m {
                let sum: Option<Vec<Vec<f64>>> = serde_json::from_value(e["sum"].clone()).ok();
                if let (Some(sum), Some(n)) = (sum, e["n"].as_u64()) {
                    // a prior is sums of probabilities: a rectangle of finite numbers from 0 to n. Anything else
                    // (a file cut short, edited by hand, written by another program) is left out, not trusted.
                    let cols = sum.first().map_or(0, Vec::len);
                    let sane = n > 0 && cols >= 2 && sum.iter().all(|row| row.len() == cols && row.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= n as f64 + 1e-6));
                    if sane && table.len() < max.max(1) {
                        table.insert(k.clone(), (sum, n as usize));
                        taken += 1;
                    }
                }
            }
        }
        taken
    }
}

pub struct Decider<B: Backend> {
    pub backend: B,
    pub level: Level,
    pub prior: Prior,
    /// Exponent on the prior before dividing: 1 = full correction. Default 0.75 for batch, 1.0 for content-free
    /// (AnyJev's choice after 230 model and question pairs).
    pub strength: Option<f64>,
    /// The batch prior starts once this many inputs to a question have been seen.
    pub min_prior_n: usize,
    pub combine: Combine,
    pub system: String,
    pub max_permutations: Option<usize>,
    pub missing: Missing,
    pub cf_probes: Vec<String>,
    /// The most questions to keep a running prior for. A daemon that builds its question text from its input would
    /// otherwise grow this table for ever; past the limit the question seen least is dropped.
    pub max_questions: usize,
    /// The running priors. Give two deciders the same table (`b.priors = a.priors.clone()`) and they share it.
    pub priors: Priors,
    cf_cache: HashMap<String, Vec<Vec<f64>>>,
}

impl<B: Backend> Decider<B> {
    pub fn new(backend: B) -> Self {
        Decider {
            backend,
            level: Level::L0,
            prior: Prior::Batch,
            strength: None,
            min_prior_n: 8,
            combine: Combine::LogMean,
            system: DEFAULT_SYSTEM.to_string(),
            max_permutations: None,
            missing: Missing::Floor,
            cf_probes: vec!["N/A".into(), String::new(), "[MASK]".into()],
            max_questions: 4096,
            priors: Priors::default(),
            cf_cache: HashMap::new(),
        }
    }

    pub fn strength(&self) -> f64 {
        self.strength.unwrap_or(match self.prior {
            Prior::Batch => 0.75,
            Prior::ContentFree => 1.0,
            Prior::None => 0.0,
        })
    }

    pub fn perms(&self, q: &Question, level: Level) -> Vec<Vec<usize>> {
        if level == Level::Raw || q.ordered {
            return vec![(0..q.k()).collect()];
        }
        if q.kind == Kind::Noul {
            return vec![vec![0, 1], vec![1, 0]];
        }
        cyclic_shifts(q.k(), self.max_permutations)
    }

    /// Every (state, permutation) pair as one request each, sent through the backend together: for each state, the
    /// label log-probabilities in position order per permutation, and how many were filled from the floor.
    fn read_all(&mut self, states: &[&str], q: &Question, perms: &[Vec<usize>], labels: &[String]) -> Result<Vec<(Vec<Vec<f64>>, usize)>> {
        let asks: Vec<Ask> = states
            .iter()
            .flat_map(|st| perms.iter().map(move |perm| Ask { user: build_prompt(st, q, perm, labels), labels: labels_for_perm(q, labels, perm) }))
            .collect();
        let mut answers = self.backend.label_logprobs_many(&self.system, &asks).into_iter();
        let mut out = Vec::with_capacity(states.len());
        let mut asks = asks.iter();
        for _ in states {
            let (mut lps, mut missing_all) = (Vec::with_capacity(perms.len()), 0);
            for _ in perms {
                let in_pos = &asks.next().expect("one ask per state and permutation").labels;
                let LabelRead { logprobs, floor } = match answers.next() {
                    Some(r) => r?,
                    None => bail!("the backend answered fewer requests than were asked"),
                };
                if logprobs.len() != in_pos.len() {
                    bail!("the backend answered {} labels for {} asked", logprobs.len(), in_pos.len());
                }
                let missing = logprobs.iter().filter(|x| x.is_none()).count();
                if missing == logprobs.len() {
                    bail!("the model put none of the labels {in_pos:?} among its top tokens");
                }
                if missing > 0 && self.missing == Missing::Error {
                    bail!("{missing} label(s) of {in_pos:?} missing from the server's top tokens");
                }
                let floor = floor.filter(|f| f.is_finite()).unwrap_or(-30.0);
                lps.push(logprobs.iter().map(|x| x.filter(|v| v.is_finite()).unwrap_or(floor)).collect());
                missing_all += missing;
            }
            out.push((lps, missing_all));
        }
        Ok(out)
    }

    fn cf_prior(&mut self, q: &Question, perms: &[Vec<usize>], labels: &[String]) -> Result<Vec<Vec<f64>>> {
        if let Some(p) = self.cf_cache.get(&q.key()) {
            if p.len() == perms.len() && p.iter().all(|row| row.len() == q.k()) {
                return Ok(p.clone());
            }
        }
        let probes = self.cf_probes.clone();
        if probes.is_empty() {
            bail!("the content-free prior needs at least one probe");
        }
        let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
        let reads = self.read_all(&refs, q, perms, labels)?;
        let out: Vec<Vec<f64>> = (0..perms.len()).map(|s| mean_prior(&reads.iter().map(|(lps, _)| softmax(&lps[s])).collect::<Vec<_>>())).collect();
        if self.cf_cache.len() >= self.max_questions.max(1) {
            self.cf_cache.clear();
        }
        self.cf_cache.insert(q.key(), out.clone());
        Ok(out)
    }

    pub fn decide(&mut self, state: &str, q: &Question) -> Result<Decision> {
        self.decide_batch(&[state], q)?.pop().ok_or_else(|| anyhow::anyhow!("no decision came back"))
    }

    /// Every state is read first and folded into the question's running prior, so all of them are corrected by the
    /// same prior, as in AnyJev's decide_batch.
    pub fn decide_batch(&mut self, states: &[&str], q: &Question) -> Result<Vec<Decision>> {
        let level = self.level;
        let labels = answer_labels(q);
        let perms = self.perms(q, level);
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let reads = self.read_all(states, q, &perms, &labels)?;
        let mut prior_used = None;
        if level == Level::L0 {
            let (p, k) = (perms.len(), q.k());
            let key = q.key();
            let batch = {
                // the table is locked only for this fold; the model calls above and below run outside it
                let mut running = self.priors.lock();
                if !running.contains_key(&key) && running.len() >= self.max_questions.max(1) {
                    // full: drop the question seen least (a scan, but only when a new question arrives at the limit)
                    if let Some(least) = running.iter().min_by_key(|(_, e)| e.1).map(|(k, _)| k.clone()) {
                        running.remove(&least);
                    }
                }
                let entry = running.entry(key).or_insert_with(|| (vec![vec![0.0; k]; p], 0));
                if entry.0.len() != p || entry.0.iter().any(|row| row.len() != k) {
                    *entry = (vec![vec![0.0; k]; p], 0); // the shape changed (or a loaded prior was wrong): start again
                }
                for (lps, _) in &reads {
                    for (s, lp) in lps.iter().enumerate() {
                        for (acc, x) in entry.0[s].iter_mut().zip(softmax(lp)) {
                            *acc += x;
                        }
                    }
                    entry.1 += 1;
                }
                (entry.1 >= self.min_prior_n)
                    .then(|| entry.0.iter().map(|row| mean_prior(&[row.iter().map(|x| x / entry.1 as f64).collect()])).collect::<Vec<_>>())
            };
            prior_used = match self.prior {
                Prior::Batch => batch,
                Prior::ContentFree => Some(self.cf_prior(q, &perms, &labels)?),
                Prior::None => None,
            };
        }
        let strength = self.strength();
        Ok(reads
            .into_iter()
            .map(|(lps, missing)| {
                let p_raw: Vec<Vec<f64>> = lps.iter().map(|lp| softmax(lp)).collect();
                let answer_mass = lps.iter().map(|lp| lp.iter().map(|x| x.exp()).sum::<f64>()).sum::<f64>() / lps.len() as f64;
                let raw = marginalize(&p_raw[..1], &perms[..1], self.combine);
                let perm_only = marginalize(&p_raw, &perms, self.combine);
                let p_pos: Vec<Vec<f64>> = match &prior_used {
                    Some(pr) => p_raw.iter().zip(pr).map(|(p, pr)| apply_contextual(p, pr, strength)).collect(),
                    None => p_raw.clone(),
                };
                let probs = if level == Level::Raw { raw.clone() } else { marginalize(&p_pos, &perms, self.combine) };
                Decision { probs, level, raw, perm_only, answer_mass, flip_raw: flip_rate(&p_raw, &perms),
                           flip_l0: flip_rate(&p_pos, &perms), prior: prior_used.clone(), missing_labels: missing,
                           calls: perms.len() }
            })
            .collect())
    }

    /// The running priors, to keep across restarts (a daemon would otherwise start every question uncorrected).
    pub fn priors_json(&self) -> Value {
        self.priors.to_json(1)
    }

    pub fn load_priors_json(&mut self, v: &Value) {
        self.priors.load_json(v, self.max_questions);
    }

    pub fn seen(&self, q: &Question) -> usize {
        self.priors.lock().get(&q.key()).map_or(0, |e| e.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model with a fixed lean toward whatever is listed or phrased first, and a real preference underneath.
    struct Leaning {
        content: fn(&str) -> f64, // the state's true log-odds for yes
        first_bias: f64,
        calls: usize,
    }

    impl Backend for Leaning {
        fn label_logprobs(&mut self, _s: &str, user: &str, labels: &[String]) -> Result<LabelRead> {
            self.calls += 1;
            let state = user.lines().nth(1).unwrap_or("");
            let c = (self.content)(state);
            // position 0 gets the bias; "Yes" gets the content
            let lp: Vec<f64> = labels.iter().enumerate().map(|(j, l)| (if j == 0 { self.first_bias } else { 0.0 })
                                                            + if l == "Yes" { c } else { 0.0 }).collect();
            let m = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z = m + lp.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
            Ok(LabelRead { logprobs: lp.iter().map(|x| Some(x - z - 0.1)).collect(), floor: Some(-20.0) })
        }
    }

    #[test]
    fn both_phrasings_cancel_a_first_word_lean() {
        let mut d = Decider::new(Leaning { content: |_| 0.0, first_bias: 1.5, calls: 0 });
        d.prior = Prior::None;
        let q = Question::noul("Is it?");
        let x = d.decide("anything", &q).unwrap();
        assert!(x.raw[0] > 0.8, "raw believes the first word: {:?}", x.raw);
        assert!((x.probs[0] - 0.5).abs() < 1e-9, "L0 sees no preference: {:?}", x.probs);
        assert_eq!(x.calls, 2);
        assert_eq!(x.flip_raw, 1.0);
    }

    #[test]
    fn the_batch_prior_removes_a_lean_toward_yes() {
        // every state leans yes by +1.2 on top of its own content, which is +1 or -1
        let mut d = Decider::new(Leaning { content: |s| if s.starts_with('+') { 2.2 } else { 0.2 }, first_bias: 0.0, calls: 0 });
        d.strength = Some(1.0);
        let q = Question::noul("Is it?");
        let states: Vec<String> = (0..10).map(|i| if i % 2 == 0 { format!("+{i}") } else { format!("-{i}") }).collect();
        let refs: Vec<&str> = states.iter().map(String::as_str).collect();
        let out = d.decide_batch(&refs, &q).unwrap();
        assert!(out.iter().all(|x| x.prior.is_some()));
        assert!(out[1].raw[0] > 0.5, "raw says yes even to a no state: {}", out[1].raw[0]);
        assert!(out[1].probs[0] < 0.5 && out[0].probs[0] > 0.5, "corrected: {} {}", out[0].probs[0], out[1].probs[0]);
        let mean: f64 = out.iter().map(|x| x.probs[0]).sum::<f64>() / 10.0;
        assert!((mean - 0.5).abs() < 0.06, "a balanced batch comes out near balanced: {mean}");
    }

    #[test]
    fn no_prior_until_enough_inputs_and_priors_survive_a_restart() {
        let mut d = Decider::new(Leaning { content: |_| 1.0, first_bias: 0.0, calls: 0 });
        let q = Question::noul("Is it?");
        for i in 0..7 {
            assert!(d.decide(&format!("s{i}"), &q).unwrap().prior.is_none());
        }
        assert!(d.decide("s7", &q).unwrap().prior.is_some(), "the eighth input turns it on");
        let saved = d.priors_json();
        let mut e = Decider::new(Leaning { content: |_| 1.0, first_bias: 0.0, calls: 0 });
        e.load_priors_json(&saved);
        assert_eq!(e.seen(&q), 8);
        assert!(e.decide("s8", &q).unwrap().prior.is_some());
    }

    #[test]
    fn two_deciders_can_keep_one_table_of_priors() {
        let mut a = Decider::new(Leaning { content: |_| 1.0, first_bias: 0.0, calls: 0 });
        let mut b = Decider::new(Leaning { content: |_| 1.0, first_bias: 0.0, calls: 0 });
        b.priors = a.priors.clone();
        let q = Question::noul("Is it?");
        for i in 0..7 {
            let d = if i % 2 == 0 { &mut a } else { &mut b };
            assert!(d.decide(&format!("s{i}"), &q).unwrap().prior.is_none());
        }
        assert_eq!((a.seen(&q), b.seen(&q)), (7, 7));
        assert!(b.decide("s7", &q).unwrap().prior.is_some(), "the eighth input, whichever decider it came through");
        assert_eq!(a.priors.to_json(9).as_object().unwrap().len(), 0, "seen 8 times, not 9");
        assert_eq!(a.priors.to_json(8).as_object().unwrap().len(), 1);
    }

    #[test]
    fn a_damaged_saved_prior_is_left_out() {
        let q = Question::noul("Is it?");
        let mut d = Decider::new(Leaning { content: |_| 1.0, first_bias: 0.0, calls: 0 });
        let bad = [
            json!({"sum": [[4.0, 4.0], [4.0]], "n": 8}),        // not a rectangle
            json!({"sum": [[4.0, 4.0], [4.0, 4.0]], "n": 0}),   // no inputs behind it
            json!({"sum": [[-1.0, 9.0], [4.0, 4.0]], "n": 8}),  // not probabilities
            json!({"sum": [[900.0, 4.0], [4.0, 4.0]], "n": 8}), // more than was ever seen
            json!({"sum": "x", "n": 8}),
        ];
        for b in bad {
            d.load_priors_json(&json!({ q.key(): b }));
            assert_eq!(d.seen(&q), 0, "{b}");
        }
        // a prior saved for a three-option question under this question's key: loaded, then reset on first use
        d.load_priors_json(&json!({ q.key(): {"sum": [[3.0, 3.0, 2.0], [3.0, 3.0, 2.0]], "n": 8} }));
        let x = d.decide("s", &q).unwrap();
        assert!(x.prior.is_none() && d.seen(&q) == 1 && x.probs.len() == 2, "{x:?}");
    }

    #[test]
    fn the_prior_table_stops_growing_and_an_empty_batch_is_empty() {
        let mut d = Decider::new(Leaning { content: |_| 1.0, first_bias: 0.0, calls: 0 });
        d.max_questions = 3;
        let keep = Question::noul("kept");
        for _ in 0..5 {
            d.decide("s", &keep).unwrap();
        }
        for i in 0..20 {
            d.decide("s", &Question::noul(&format!("q{i}"))).unwrap();
        }
        assert_eq!(d.priors_json().as_object().unwrap().len(), 3);
        assert_eq!(d.seen(&keep), 5, "the question seen most stays");
        assert!(d.decide_batch(&[], &keep).unwrap().is_empty());
    }

    #[test]
    fn a_backend_that_answers_short_is_an_error_not_a_panic() {
        struct Short;
        impl Backend for Short {
            fn label_logprobs(&mut self, _: &str, _: &str, _: &[String]) -> Result<LabelRead> {
                Ok(LabelRead { logprobs: vec![Some(-0.1)], floor: None })
            }
        }
        assert!(Decider::new(Short).decide("s", &Question::noul("Is it?")).is_err());
    }

    #[test]
    fn a_choice_reads_every_shift_and_raw_reads_one() {
        let mut d = Decider::new(Leaning { content: |_| 0.0, first_bias: 0.7, calls: 0 });
        let q = Question::choice("Which?", &["a", "b", "c"]).unwrap();
        assert_eq!(d.decide("x", &q).unwrap().calls, 3);
        d.level = Level::Raw;
        assert_eq!(d.decide("x", &q).unwrap().calls, 1);
        assert_eq!(d.backend.calls, 4);
    }
}
