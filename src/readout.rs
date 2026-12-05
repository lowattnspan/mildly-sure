//! Prompts, word for word as AnyJev's readout.py builds them, so a decision here and a decision there read the same
//! text: a state, one question, the options (or "Answer Yes or No."), and the label the model must emit.

use crate::question::{Kind, Question};

pub const DEFAULT_SYSTEM: &str = "You are a decision function. You will be given a state and one question. \
Reply with the answer label only: no words, no punctuation, no explanation.";

const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// The strings the model must emit. For choice and score they name a position (A, B, C / 1, 2, 3); for noul they
/// name the option itself (Yes, No) and stay attached to it when the phrasing order changes.
pub fn answer_labels(q: &Question) -> Vec<String> {
    match q.kind {
        Kind::Noul => vec!["Yes".into(), "No".into()],
        // "10" is two tokens on tokenizers that split digits (Qwen), and one token is read: bin 10 would be read as
        // bin 1. Past nine bins the labels are letters, as upstream does when digits are not single tokens. 2026-12-05
        Kind::Score if q.k() > 9 => LETTERS.chars().take(q.k()).map(String::from).collect(),
        Kind::Score => (1..=q.k()).map(|i| i.to_string()).collect(),
        Kind::Choice => LETTERS.chars().take(q.k()).map(String::from).collect(),
    }
}

/// The labels in position order for one permutation, so index j always means "the option shown at position j".
pub fn labels_for_perm(q: &Question, labels: &[String], perm: &[usize]) -> Vec<String> {
    if q.kind == Kind::Noul { perm.iter().map(|&i| labels[i].clone()).collect() } else { labels.to_vec() }
}

/// perm[j] = index (into q.options) of the option shown at position j. Everything before the options is identical
/// across one state's permutations, so a server with prompt caching computes it once.
pub fn build_prompt(state: &str, q: &Question, perm: &[usize], labels: &[String]) -> String {
    let mut lines = vec!["State:".to_string(), if state.is_empty() { "(empty)".into() } else { state.to_string() },
                         String::new(), format!("Question: {}", q.text)];
    match q.kind {
        Kind::Noul => {
            let order: Vec<&str> = perm.iter().map(|&i| labels[i].as_str()).collect();
            lines.push(format!("Answer {} or {}.", order[0], order[1]));
        }
        Kind::Score => {
            if q.centers.is_some() {
                lines.push("Pick the level that applies (the levels are ordered):".into());
            } else {
                lines.push(format!("Answer on a scale from {} to {} by picking the closest bin:", g(q.scale.0), g(q.scale.1)));
            }
            for (j, &i) in perm.iter().enumerate() {
                lines.push(format!("{}. {}", labels[j], q.options[i]));
            }
            lines.push(if labels[0].chars().all(|c| c.is_ascii_digit()) { "Answer with the number only." } else {
                "Answer with the letter only." }.into());
        }
        Kind::Choice => {
            lines.push("Options:".into());
            for (j, &i) in perm.iter().enumerate() {
                lines.push(format!("{}. {}", labels[j], q.options[i]));
            }
            lines.push("Answer with the letter only.".into());
        }
    }
    lines.join("\n")
}

fn g(x: f64) -> String {
    if x == x.trunc() { format!("{}", x as i64) } else { format!("{x}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noul_prompt_matches_anyjev() {
        let q = Question::noul("Is the cable here?");
        let l = answer_labels(&q);
        assert_eq!(build_prompt("A package is at the mailroom.", &q, &[1, 0], &l),
                   "State:\nA package is at the mailroom.\n\nQuestion: Is the cable here?\nAnswer No or Yes.");
        assert_eq!(labels_for_perm(&q, &l, &[1, 0]), vec!["No", "Yes"], "noul labels travel with their option");
    }

    #[test]
    fn choice_prompt_matches_anyjev() {
        let q = Question::choice("Which team?", &["billing", "tech", "sales"]).unwrap();
        let l = answer_labels(&q);
        assert_eq!(build_prompt("", &q, &[2, 0, 1], &l),
                   "State:\n(empty)\n\nQuestion: Which team?\nOptions:\nA. sales\nB. billing\nC. tech\nAnswer with the letter only.");
        assert_eq!(labels_for_perm(&q, &l, &[2, 0, 1]), vec!["A", "B", "C"], "choice labels name positions");
    }

    #[test]
    fn ten_bins_use_single_token_labels() {
        let q = Question::score("How urgent?", 10, (0.0, 1.0)).unwrap();
        let l = answer_labels(&q);
        assert_eq!(l.len(), 10);
        assert!(l.iter().all(|x| x.chars().count() == 1), "every label must be one character: {l:?}");
        assert_eq!(l[9], "J");
        let perm: Vec<usize> = (0..10).collect();
        let p = build_prompt("x", &q, &perm, &l);
        assert!(p.contains("
J. 0.9 to 1
"), "{p}");
        assert!(p.ends_with("Answer with the letter only."), "{p}");
        let nine = Question::score("How urgent?", 9, (0.0, 9.0)).unwrap();
        assert_eq!(answer_labels(&nine)[8], "9", "nine bins keep digits, as before");
    }

    #[test]
    fn score_prompt_matches_anyjev() {
        let q = Question::score("How urgent?", 2, (0.0, 1.0)).unwrap();
        let l = answer_labels(&q);
        assert_eq!(build_prompt("x", &q, &[0, 1], &l), "State:\nx\n\nQuestion: How urgent?\nAnswer on a scale from 0 to 1 \
by picking the closest bin:\n1. 0 to 0.5\n2. 0.5 to 1\nAnswer with the number only.");
    }
}
