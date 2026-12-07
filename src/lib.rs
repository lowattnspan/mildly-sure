//! # mildly-sure-jev
//!
//! Typed decisions with real probabilities from any local LLM server, in Rust. Ask a yes/no, a choice or a score
//! question about a state; get back a probability for every option, read from the model's next-token log-probabilities.
//! Nothing is generated, parsed or trained.
//!
//! This is a port of the training-free readout of [AnyJev](https://github.com/nokia-applied-research/AnyJev) (Nokia
//! Applied Research, Apache-2.0): the same prompts, the same two label-free corrections (every permutation, then the
//! model's label prior divided out), the same defaults. It talks to an OpenAI-compatible server (llama.cpp's
//! llama-server, vLLM, LM Studio) instead of loading weights itself. Not affiliated with TypeSafe AI, whose Jev
//! defined the interface, or with Nokia.
//!
//! ```no_run
//! use mildly_sure_jev::{Decider, OpenAiChat, Question};
//! let mut d = Decider::new(OpenAiChat::new("http://127.0.0.1:8080/v1", "qwen4"));
//! let q = Question::noul("Does this email need a reply from me?");
//! let x = d.decide("From: Dana. Can you confirm Friday at 3?", &q).unwrap();
//! println!("P(yes) = {:.2}", x.p_yes());
//! ```

pub mod backend;
pub mod calibrate;
pub mod decider;
pub mod llama;
pub mod question;
pub mod readout;
pub mod serve;

pub use backend::{Ask, Backend, LabelRead, OpenAiChat};
pub use calibrate::Combine;
pub use decider::{Decider, Decision, Level, Missing, Prior, Priors};
pub use llama::{LlamaServer, Unsupported};
pub use question::{Kind, Question};
