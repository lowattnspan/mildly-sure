# mildly-sure

Ask a local model a yes/no, choice or score question and get a real probability back, in Rust. It tells you how
sure the model is, and most of the time the honest answer is mildly.

(Until 2026-12-05 this was called anyjev-rs. The old link still lands here.)

```
$ mildly-sure ask --base http://127.0.0.1:8080/v1 --state "From: Dana. Can you confirm Friday at 3?" \
    --choice "What does this email need?" --option "a reply" --option "nothing" --option "a payment"
{ "probs": [0.9916, 0.0081, 0.0003], "level": "L0", "calls": 3, ... }
```

Nothing is generated, parsed or trained. The model reads a state and one typed question, and the answer comes from
its next-token log-probabilities on the answer labels (A, B, C, or Yes and No), so you get a number you can set a
threshold on instead of a sentence you have to parse.

This is a Rust port of the training-free readout in [AnyJev](https://github.com/nokia-applied-research/AnyJev), the
open-source library from Nokia Applied Research (Apache-2.0). It uses the same prompts, word for word, the same two
corrections and the same defaults. The difference is where the numbers come from: AnyJev loads the model itself
(transformers, vLLM, llama-cpp-python), and this crate talks to a server you already run, such as llama.cpp's
`llama-server`, vLLM or LM Studio, through the OpenAI-style chat endpoint. It's one small binary with three
dependencies and no Python. Not affiliated with Nokia, or with TypeSafe AI, whose Jev model defined the interface.

## Why it exists

I run a small agent called dot that reads my mail and texts me when something needs me: a package that will be sent
back, a deadline I lost. Before a text goes out, dot asks the model five yes/no questions. Is this the same thing I
already told him? Is it already handled? Would he lose something without it? The first version read "yes" against
"no" off a single prompt. On real data the same question asked as "Yes or No" and as "No or Yes" gave different
answers (0.60 and 0.86 on one pair of package notices, from Swift). AnyJev already had the fix, in Python, and dot is Rust.
So this is that fix, ported.

## How it works

1. **The prompt.** A fixed system line ("You are a decision function..."), then `State:`, your text, `Question:`,
   and either the lettered options or `Answer Yes or No.` Thinking is switched off and one token is read.
2. **Raw readout.** Softmax over the label tokens only.
3. **L0, every order.** The options are shown in every cyclic shift (a yes/no is asked both as "Yes or No" and as
   "No or Yes"), and each option's log-probability is averaged across shifts. If the model's lean toward a position
   is additive in logit space, this removes it exactly (Zheng et al., ICLR 2024).
4. **L0, the prior.** The model's own lean toward a label is estimated without any labels, from the running mean of
   its answers to the same question (Zhou et al., ICLR 2024; the default, at strength 0.75) or from content-free
   inputs like "N/A" (Zhao et al., ICML 2021), and divided out.

The library keeps the running prior per question, can save and load it (`priors_json`, `load_priors_json`) so a
long-running daemon doesn't start over on every restart, and refuses an answer from a different model than the one
you named (`expect_model`), which matters when a server can swap models under you.

## Results

![Calibration error, one order against every order, for three models on two test sets](bench/results/chart.png)

300 BoolQ validation questions (a passage, then a yes/no question; 63% of the answers are yes) and 300 MMLU test
questions (four options, 30 from each of ten places spread across subjects). All three are uncensored
Q4 GGUFs served by llama.cpp: Qwen4-35B-A3B and its TLDR variant (a version tuned to think less, which is off here
anyway) on an Apple M5 Max, Swift (a Qwen3.8-27B fine-tune) on an RTX 5090. ECE is the expected
calibration error over ten bins: how far the stated confidence sits from how often the answer was right. Lower is
better, and so is a lower Brier score.

| Model | Set | Readout | Accuracy | ECE | Brier |
|---|---|---|---|---|---|
| Qwen4-35B-A3B uncensored | BoolQ, 300 yes/no | raw (one order) | 87.7% | 0.080 | 0.193 |
| Qwen4-35B-A3B uncensored | BoolQ, 300 yes/no | every order | 86.3% | 0.089 | 0.228 |
| Qwen4-35B-A3B uncensored | BoolQ, 300 yes/no | L0: every order + prior | 87.7% | 0.090 | 0.201 |
| Qwen4-35B-A3B uncensored | MMLU, 300 four-option | raw (one order) | 77.0% | 0.139 | 0.350 |
| Qwen4-35B-A3B uncensored | MMLU, 300 four-option | every order | 79.3% | 0.102 | 0.288 |
| Qwen4-35B-A3B uncensored | MMLU, 300 four-option | L0: every order + prior | 79.3% | 0.101 | 0.289 |
| Qwen4-35B-A3B TLDR uncensored | BoolQ, 300 yes/no | raw (one order) | 87.3% | 0.073 | 0.209 |
| Qwen4-35B-A3B TLDR uncensored | BoolQ, 300 yes/no | every order | 90.0% | 0.053 | 0.164 |
| Qwen4-35B-A3B TLDR uncensored | BoolQ, 300 yes/no | L0: every order + prior | 90.0% | 0.054 | 0.169 |
| Qwen4-35B-A3B TLDR uncensored | MMLU, 300 four-option | raw (one order) | 76.3% | 0.154 | 0.360 |
| Qwen4-35B-A3B TLDR uncensored | MMLU, 300 four-option | every order | 79.3% | 0.127 | 0.317 |
| Qwen4-35B-A3B TLDR uncensored | MMLU, 300 four-option | L0: every order + prior | 79.3% | 0.124 | 0.318 |
| Swift (Qwen3.8-27B) uncensored | BoolQ, 300 yes/no | raw (one order) | 90.7% | 0.060 | 0.168 |
| Swift (Qwen3.8-27B) uncensored | BoolQ, 300 yes/no | every order | 91.0% | 0.042 | 0.141 |
| Swift (Qwen3.8-27B) uncensored | BoolQ, 300 yes/no | L0: every order + prior | 90.7% | 0.050 | 0.148 |
| Swift (Qwen3.8-27B) uncensored | MMLU, 300 four-option | raw (one order) | 78.3% | 0.077 | 0.302 |
| Swift (Qwen3.8-27B) uncensored | MMLU, 300 four-option | every order | 81.0% | 0.076 | 0.271 |
| Swift (Qwen3.8-27B) uncensored | MMLU, 300 four-option | L0: every order + prior | 80.7% | 0.073 | 0.273 |

- Qwen4-35B-A3B uncensored, BoolQ, 300 yes/no: the raw answer changed when the order changed on 12.7% of reorderings; mean P(yes) raw 0.666; 600 calls, 419 ms each; 7 label reads outside the top 20
- Qwen4-35B-A3B uncensored, MMLU, 300 four-option: the raw answer changed when the order changed on 20.6% of reorderings; 1200 calls, 309 ms each; 68 label reads outside the top 20
- Qwen4-35B-A3B TLDR uncensored, BoolQ, 300 yes/no: the raw answer changed when the order changed on 8.7% of reorderings; mean P(yes) raw 0.539; 600 calls, 322 ms each; 0 label reads outside the top 20
- Qwen4-35B-A3B TLDR uncensored, MMLU, 300 four-option: the raw answer changed when the order changed on 15.6% of reorderings; 1200 calls, 308 ms each; 4 label reads outside the top 20
- Swift (Qwen3.8-27B) uncensored, BoolQ, 300 yes/no: the raw answer changed when the order changed on 6.7% of reorderings; mean P(yes) raw 0.542; 600 calls, 555 ms each; 0 label reads outside the top 20
- Swift (Qwen3.8-27B) uncensored, MMLU, 300 four-option: the raw answer changed when the order changed on 13.6% of reorderings; 1200 calls, 717 ms each; 0 label reads outside the top 20

What I take from it:

- **On four-option questions, asking in every order is worth it.** The plain readout changed its answer when the
  options were reordered on 13.6% to 20.6% of reorderings, depending on the model. Combining every order raised
  accuracy for all three models: Qwen4 from 77.0% to 79.3%, the TLDR variant from 76.3% to 79.3%, Swift from 78.3%
  to 81.0%. Calibration improved for both Qwen4s (0.139 to 0.102, 0.154 to 0.127) and stayed where it was for Swift
  (0.077 to 0.076). It costs four calls instead of one, about 0.3 to 0.7 seconds each here.
- **On yes/no it depends on the model.** Asking both ways made Swift and the TLDR variant better calibrated (0.060 to
  0.042, and 0.073 to 0.053, with TLDR's accuracy up from 87.3% to 90.0%) and base Qwen4 slightly worse (0.080 to
  0.089, accuracy 87.7% to 86.3%).
- **The prior didn't help here.** AnyJev's docs say the batch prior assumes the true answers aren't mostly one way.
  BoolQ is 63% yes, and adding the prior after every order left calibration the same or a little worse for all three
  models. On MMLU it rarely switched on, because most questions have their own options and the prior waits for eight
  inputs to the same question. For a question whose answer is almost always no, like dot's "is this a repeat?",
  I turn it off.
- **Few labels fall outside the top 20.** This crate reads the labels from the server's top 20 tokens, not the
  whole vocabulary. A label outside them gets the lowest probability the server did report and is counted. That
  happened on 79 of 18,000 label reads.

Every number above is printed by `bench/table.py` from the files in `bench/results/`. The same files are on Hugging Face at
[lowattnspan/mildly-sure-results](https://huggingface.co/datasets/lowattnspan/mildly-sure-results). To run it again:

```
python3 bench/prepare.py          # builds both sets from Hugging Face's datasets-server, prints their SHA-256
cargo build --release
bench/run.sh NAME http://127.0.0.1:8080/v1 MODEL
python3 bench/table.py
```

## Use it

As a command:

```
mildly-sure ask --base URL [--model M] --state TEXT --noul "Is this a refund?"
mildly-sure ask --base URL --state TEXT --choice "Which team?" --option billing --option tech --option sales
mildly-sure ask --base URL --state TEXT --score "How urgent?" --bins 5
           [--level raw|l0] [--prior batch|cf|none]
mildly-sure bench --base URL --model M --data rows.jsonl --out results.json
           [--parallel N] [--retries N]
```

`--parallel N` keeps N requests in flight at once, each on its own connection, and the answers still come back in
the order asked. `--retries N` (2 unless you say otherwise) tries again after a failure that may pass: no connection,
a timeout, or a 429, 500, 502, 503 or 504, which is what llama-server says while it's still loading a model.

As a library:

```rust
use mildly_sure::{Decider, OpenAiChat, Prior, Question};

let mut chat = OpenAiChat::new("http://127.0.0.1:8080/v1", "qwen4");
chat.expect_model = Some("qwen4".into());
let mut d = Decider::new(chat);
d.prior = Prior::None;                       // a question whose answer is almost always one way
let q = Question::noul("Is this the same thing as a text already sent?");
let x = d.decide("TOLD: ... NEW NOTICE: ...", &q)?;
if x.p_yes() >= 0.5 { /* skip it */ }
```

`Decision` also carries the raw readout, the every-order readout without the prior, how much of the model's
probability sat on the labels at all, and how often the order changed the raw answer, so you can see what each
correction did on your own data.

## Speed, memory and what goes wrong

The time is the model's. On 400 calls the program itself peaked at about 5 MB of memory, and the release binary is
2.5 MB. Each call here took 0.3 to 0.7 seconds, nearly all of it the server reading the prompt.

I tried two ways to make it faster and neither one worked on my machine, so here's what happened.

- **Two requests at once.** `--parallel 2` against a llama-server with two slots on one RTX 5090: 400 MMLU calls took
  152 seconds, against 148 one at a time, and 200 BoolQ calls took 92 against 87. The card was already busy, so
  each request just ran at half speed. The option is still there for a server with room to spare, and I haven't
  measured one.
- **The state as a message of its own.** My server only picks its prompt cache back up at a message boundary, so
  it re-reads the whole state for every ordering. Putting the state in its own message cut the second ordering
  from 222 tokens read to 26. But the full 300 BoolQ questions took 243 seconds that way against 200, and
  calibration got a little worse (ECE 0.048 to 0.058 with every order). So I took it back out.

Another job was interrupting that server while I timed it, so read those seconds as rough. On a shared server the
same question can also come back up to 0.03 different from one run to the next.

What it does when things go wrong, each with a test:

- A server that's unreachable, times out, or says 429, 500, 502, 503 or 504 is tried again (twice unless you say
  otherwise, waiting 0.25 seconds and then double). A 400 isn't. When it gives up, the error says how many tries.
- A server that sends no log-probabilities, or names a different model than `expect_model`, is refused.
- A saved prior that isn't a clean table of probabilities (cut short, edited, written for another question) is
  left out when loading, and a prior of the wrong shape starts over.
- The table of running priors stops at 4,096 questions (`max_questions`) and drops the one seen least, so a
  program that builds its question text from its input can't grow it forever.
- `mildly-sure bench` checks it can write its output before the first model call, and writes the file whole or not at
  all.

## What this port leaves out

AnyJev also has an adaptive mode that stops reading shifts early, the L1 and L2 levels (calibration from labelled
examples, and a small head trained on hidden states), its self-distilled Tacit models, and backends that load
weights directly. None of those are here. Labels are matched by their text after trimming spaces ("Yes" and " Yes"
count as one answer), where AnyJev reads exact token ids.

## Tests

`cargo test` runs 27 tests with no model and nothing beyond a loopback port, including the cases in AnyJev's own
`tests/test_calibrate.py` (the prior removes an additive bias exactly, the geometric mean removes an additive
position bias exactly and ignores the original listing order, the README's worked example gives 0.41). The rest
are the ways it can go wrong: a server that says 503 and then answers, one that never does, one that sends no
log-probabilities, one that swapped models, a saved prior file that was cut short or edited, and a backend that
answers fewer labels than it was asked for.

## License

Apache-2.0. See `LICENSE` and `NOTICE`. The prompt text and the method are AnyJev's; the Rust is new.
