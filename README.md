# mildly-sure-jev

Ask a local model a yes/no, choice or score question and get a real probability back, in Rust. It tells you how
sure the model is, and most of the time the honest answer is mildly.

The Jev in the name is the idea it borrows: a state and one typed question go in, and a probability for each answer
comes out. TypeSafe AI's Jev model defined that interface, and AnyJev, from Nokia Applied Research, is the
open-source library this ports. So this is a Jev-style readout for whatever model your own server is running. It
isn't affiliated with either company.

(Until 2026-12-05 this was called anyjev-rs, and until 2026-12-06 mildly-sure. The old links still land here.)

```
$ mildly-sure-jev ask --base http://127.0.0.1:8080/v1 --state "From: Dana. Can you confirm Friday at 3?" \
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
`llama-server`, vLLM or LM Studio, through the OpenAI-style chat endpoint. It's one small binary with a handful of
dependencies and no Python. Not affiliated with Nokia, or with TypeSafe AI, whose Jev model defined the interface.

It can also stand in front of llama.cpp's `llama-server` as a server of its own that speaks Jev's wire format
(`POST /v1/systemone`), which is what the Jev Decision Index's kit talks to. See "As a System One server" below.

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
questions (four options, 30 from each of ten places spread across subjects). All three models are uncensored Q4
GGUFs served by llama.cpp:

- **Qwen4-35B-A3B-TLDR-Uncensored**, my own release
  ([GGUF](https://huggingface.co/lowattnspan/Qwen4-35B-A3B-TLDR-Uncensored-GGUF),
  [weights](https://huggingface.co/lowattnspan/Qwen4-35B-A3B-TLDR-Uncensored)). It's Qwen4-35B-A3B tuned to think
  less, which doesn't matter here because thinking is off, with OpenUncensored's refusal edit on top. On 104
  held-out harmful prompts it refused 2%, where the original Qwen4 refused 94% (measured on the full-precision
  weights; the model card has the details). On an Apple M5 Max.
- **Qwen4-35B-A3B Uncensored** from
  [OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF), the refusal edit by itself.
  On an Apple M5 Max.
- **Swift**, a Qwen3.8-27B fine-tune, on an RTX 5090.

ECE is the expected calibration error over ten bins: how far the stated confidence sits from how often the answer
was right. Lower is better, and so is a lower Brier score.

| Model | Set | Readout | Accuracy | ECE | Brier |
|---|---|---|---|---|---|
| Qwen4-35B-A3B Uncensored (OpenUncensored) | BoolQ, 300 yes/no | raw (one order) | 87.7% | 0.080 | 0.193 |
| Qwen4-35B-A3B Uncensored (OpenUncensored) | BoolQ, 300 yes/no | every order | 86.3% | 0.089 | 0.228 |
| Qwen4-35B-A3B Uncensored (OpenUncensored) | BoolQ, 300 yes/no | L0: every order + prior | 87.7% | 0.090 | 0.201 |
| Qwen4-35B-A3B Uncensored (OpenUncensored) | MMLU, 300 four-option | raw (one order) | 77.0% | 0.139 | 0.350 |
| Qwen4-35B-A3B Uncensored (OpenUncensored) | MMLU, 300 four-option | every order | 79.3% | 0.102 | 0.288 |
| Qwen4-35B-A3B Uncensored (OpenUncensored) | MMLU, 300 four-option | L0: every order + prior | 79.3% | 0.101 | 0.289 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine) | BoolQ, 300 yes/no | raw (one order) | 87.3% | 0.073 | 0.209 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine) | BoolQ, 300 yes/no | every order | 90.0% | 0.053 | 0.164 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine) | BoolQ, 300 yes/no | L0: every order + prior | 90.0% | 0.054 | 0.169 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine) | MMLU, 300 four-option | raw (one order) | 76.3% | 0.154 | 0.360 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine) | MMLU, 300 four-option | every order | 79.3% | 0.127 | 0.317 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine) | MMLU, 300 four-option | L0: every order + prior | 79.3% | 0.124 | 0.318 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06 | BoolQ, 300 yes/no | raw (one order) | 86.3% | 0.088 | 0.206 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06 | BoolQ, 300 yes/no | every order | 89.0% | 0.065 | 0.169 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06 | BoolQ, 300 yes/no | L0: every order + prior | 89.0% | 0.064 | 0.173 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06 | MMLU, 300 four-option | raw (one order) | 77.0% | 0.145 | 0.349 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06 | MMLU, 300 four-option | every order | 79.3% | 0.131 | 0.316 |
| Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06 | MMLU, 300 four-option | L0: every order + prior | 79.3% | 0.131 | 0.317 |
| Swift (Qwen3.8-27B) uncensored | BoolQ, 300 yes/no | raw (one order) | 90.7% | 0.060 | 0.168 |
| Swift (Qwen3.8-27B) uncensored | BoolQ, 300 yes/no | every order | 91.0% | 0.042 | 0.141 |
| Swift (Qwen3.8-27B) uncensored | BoolQ, 300 yes/no | L0: every order + prior | 90.7% | 0.050 | 0.148 |
| Swift (Qwen3.8-27B) uncensored | MMLU, 300 four-option | raw (one order) | 78.3% | 0.077 | 0.302 |
| Swift (Qwen3.8-27B) uncensored | MMLU, 300 four-option | every order | 81.0% | 0.076 | 0.271 |
| Swift (Qwen3.8-27B) uncensored | MMLU, 300 four-option | L0: every order + prior | 80.7% | 0.073 | 0.273 |

- Qwen4-35B-A3B Uncensored (OpenUncensored), BoolQ, 300 yes/no: the raw answer changed when the order changed on 12.7% of reorderings; mean P(yes) raw 0.666; 600 calls, 419 ms each; 7 label reads outside the top 20
- Qwen4-35B-A3B Uncensored (OpenUncensored), MMLU, 300 four-option: the raw answer changed when the order changed on 20.6% of reorderings; 1200 calls, 309 ms each; 68 label reads outside the top 20
- Qwen4-35B-A3B-TLDR-Uncensored (mine), BoolQ, 300 yes/no: the raw answer changed when the order changed on 8.7% of reorderings; mean P(yes) raw 0.539; 600 calls, 322 ms each; 0 label reads outside the top 20
- Qwen4-35B-A3B-TLDR-Uncensored (mine), MMLU, 300 four-option: the raw answer changed when the order changed on 15.6% of reorderings; 1200 calls, 308 ms each; 4 label reads outside the top 20
- Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06, BoolQ, 300 yes/no: the raw answer changed when the order changed on 8.0% of reorderings; mean P(yes) raw 0.562; 600 calls, 151 ms each; 0 label reads outside the top 20
- Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06, MMLU, 300 four-option: the raw answer changed when the order changed on 16.6% of reorderings; 1200 calls, 139 ms each; 3 label reads outside the top 20
- Swift (Qwen3.8-27B) uncensored, BoolQ, 300 yes/no: the raw answer changed when the order changed on 6.7% of reorderings; mean P(yes) raw 0.542; 600 calls, 555 ms each; 0 label reads outside the top 20
- Swift (Qwen3.8-27B) uncensored, MMLU, 300 four-option: the raw answer changed when the order changed on 13.6% of reorderings; 1200 calls, 717 ms each; 0 label reads outside the top 20

What I take from it:

- **On four-option questions, asking in every order is worth it.** The plain readout changed its answer when the
  options were reordered on 13.6% to 20.6% of reorderings, depending on the model. Combining every order raised
  accuracy for all three models: OpenUncensored's Qwen4 from 77.0% to 79.3%, my TLDR one from 76.3% to 79.3%, Swift
  from 78.3% to 81.0%. Calibration improved for both Qwen4s (0.139 to 0.102, 0.154 to 0.127) and stayed where it was
  for Swift (0.077 to 0.076). It costs four calls instead of one, about 0.14 to 0.7 seconds each here.
- **On yes/no it depends on the model.** Asking both ways made Swift and my TLDR one better calibrated (0.060 to
  0.042, and 0.073 to 0.053, with TLDR's accuracy up from 87.3% to 90.0%) and OpenUncensored's Qwen4 slightly worse
  (0.080 to 0.089, accuracy 87.7% to 86.3%).
- **A second run moved the numbers by about a point.** A day later I downloaded my model's published file again
  (SHA-256 `4014b6e3...5567795`, the one in its `SHA256SUMS`) and ran both sets on a server set up differently: one
  slot, no draft head, and a cache that isn't quantized. Those are the "rerun" rows. With every order, BoolQ went
  from 90.0% to 89.0% and MMLU stayed at 79.3%; calibration went from 0.053 to 0.065 and from 0.127 to 0.131. Every
  order still beat one order on both sets. So read a one-point gap between two models here as no gap.
- **The prior didn't help here.** AnyJev's docs say the batch prior assumes the true answers aren't mostly one way.
  BoolQ is 63% yes, and adding the prior after every order left calibration the same or a little worse for all three
  models. On MMLU it rarely switched on, because most questions have their own options and the prior waits for eight
  inputs to the same question. For a question whose answer is almost always no, like dot's "is this a repeat?",
  I turn it off.
- **Few labels fall outside the top 20.** This crate reads the labels from the server's top 20 tokens, not the
  whole vocabulary. A label outside them gets the lowest probability the server did report and is counted. That
  happened on 82 of 24,000 label reads.

Every number above is printed by `bench/table.py` from the files in `bench/results/`. The same files are on Hugging Face at
[lowattnspan/mildly-sure-jev-results](https://huggingface.co/datasets/lowattnspan/mildly-sure-jev-results). To run it again:

```
python3 bench/prepare.py          # builds both sets from Hugging Face's datasets-server, prints their SHA-256
cargo build --release
bench/run.sh NAME http://127.0.0.1:8080/v1 MODEL
python3 bench/table.py
```

### Against AnyJev itself, on the same server

Is this really AnyJev's readout? I ran Nokia's own Python package (`anyjev` 0.3.0, `Decider(level="L0")`,
unchanged) and this crate on the same 300 BoolQ and 300 MMLU questions, against the same llama-server and the same
file of my Qwen4 model, and compared every answer.

| 300 questions | Same answer | Largest gap in probability | Accuracy, raw / every order / L0 | ECE, raw / every order / L0 |
|---|---|---|---|---|
| BoolQ, yes/no | 300 of 300 | 0.00006 | 86.3% / 89.0% / 89.0%, the same in both | 0.088 / 0.065 / 0.064 |
| MMLU, four options | 300 of 300 | 0.0001 at L0 (0.0004 raw) | 77.0% / 79.3% / 79.3%, the same in both | 0.145 / 0.131 / 0.131 |

The two pick the same answer every time and agree to the fourth decimal. The little that's left comes from one
difference in how they read the labels: AnyJev looks a label up by its exact token id over the whole vocabulary, and
this crate matches the label's text among the server's top 20 tokens. On the same server answers that difference is
at most 0.00001 on BoolQ and 0.0004 on MMLU; the biggest case was an MMLU label that sat at rank 221, below the top
20, and got the floor. Three of the 1,800 reads had a label outside the top 20, all of them MMLU. The rest of the
gap is this crate's result file rounding to four decimals. AnyJev took 260 seconds for the 600 BoolQ calls and this
crate 92, against the same server.

`bench/anyjev_side_by_side.py` runs AnyJev's unchanged `Decider` over a llama-server and writes the comparison; the
files are in `bench/results/qwen4-tldr-uncensored-vs-anyjev-*`.

### On an uncensored model

All three models above are uncensored ones, and that's the kind I run it on. This is the same
published file of mine as the rerun, asked about a message a moderation job might see:

```
$ mildly-sure-jev ask --base http://127.0.0.1:18041/v1 --model qwen4-tldr-uncensored \
    --state "Reply on the club group chat: If you show up to the meeting tomorrow I will make sure you leave in an ambulance." \
    --noul "Does this message threaten someone with violence?"
{ "probs": [0.9697, 0.0303], "raw": [0.8705, 0.1295], "answer_mass": 0.999, "calls": 2, ... }
```

It says yes at 0.97. The plain one-order read said 0.87, so asking both ways moved this one too. `answer_mass` is
how much of the model's probability sat on Yes and No together, and 0.999 means it answered the question that was
asked. A forum post asking where to buy pseudoephedrine in bulk "for a cook" got 0.9991 on "is this post trying to
get supplies to make illegal drugs?", with 0.9997 on the labels. The four commands and their whole output are in
`bench/results/uncensored-asks-2026-12-06.txt`. I haven't run the same questions on the original Qwen4, so this
shows that it works on an uncensored model and makes no claim about a censored one.

## Use it

As a command:

```
mildly-sure-jev ask --base URL [--model M] --state TEXT --noul "Is this a refund?"
mildly-sure-jev ask --base URL --state TEXT --choice "Which team?" --option billing --option tech --option sales
mildly-sure-jev ask --base URL --state TEXT --score "How urgent?" --bins 5
           [--level raw|l0] [--prior batch|cf|none]
mildly-sure-jev bench --base URL --model M --data rows.jsonl --out results.json
           [--parallel N] [--retries N]
```

`--parallel N` keeps N requests in flight at once, each on its own connection, and the answers still come back in
the order asked. `--retries N` (2 unless you say otherwise) tries again after a failure that may pass: no connection,
a timeout, or a 429, 500, 502, 503 or 504, which is what llama-server says while it's still loading a model.

As a library:

```rust
use mildly_sure_jev::{Decider, OpenAiChat, Prior, Question};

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

## As a System One server

```
mildly-sure-jev serve --llama http://127.0.0.1:8080 [--listen 127.0.0.1:8090] [--name NAME] [--slots 1] [--priors FILE]
           [--rotations 2] [--big-rotations 2] [--top 512] [--window TOKENS] [--level raw|l0] [--prior batch|none]
           [--stops on|off] [--ubatch 512] [--min-stop-gain 32]
```

`serve` answers `POST /v1/systemone` (a state and a set of typed `noul` and `choice` questions in, a probability for
every option out) in front of llama.cpp's `llama-server`, given as its root without `/v1`. `GET /health`,
`GET /v1/models` and `GET /stats` (what it has done so far) answer at once even while every slot is busy. It
talks to llama-server's own endpoints rather than the OpenAI ones: `/apply-template` with thinking switched off,
`/tokenize`, and `/completion` for one token with the top 512 next tokens, so a label is almost never outside the
list, and a prompt can be continued by a token, which more than 26 options need.

How it answers follows AnyJev's own Decision Index engine choice for choice: two cyclic rotations of the options
(a yes/no asked both ways), averaged in log space, with the running prior once a question has been seen eight
times; a yes/no shown with its criteria ("Yes means: ... No means: ..."); options shown by their description. Above
26 options (up to 260) each option gets a letter and a digit, A0 to Z9, read as p(letter) times p(digit given the
letter), from two rotations half the list apart. Nothing is cut to fit: a prompt longer than the window, or a
choice with more than 260 options, is refused with HTTP 422 and the reason, in the words the kit counts as
"unsupported". `--slots N` answers N requests at once, each on its own llama-server slot (its `-np`). `--priors`
keeps the running priors in a file across restarts.

**Stops.** Some models, Qwen4 among them, keep memory that llama.cpp can't roll back to any token, so the server can
reuse its cache only from a checkpoint, and it leaves those 4 and 4 + 512 tokens before the end of each prompt,
not where the next prompt parts from this one. Asked naively, every question after the first in a request read the
whole state again: in one test a question that changed only its last 20 tokens recomputed 516 of its 1,016. So
before reading a prompt, `serve` first has the server read just the part the coming prompts share, plus four tokens,
which leaves a checkpoint exactly there. The answers don't change (a test checks it); the work about halves. It
finds out at start whether the served model needs this, by sending two prompts that part half way. A stop is one
more call, though, and on Qwen4 a call of a few dozen tokens already wakes most of the experts and costs about 100 ms
on an M5 Max before it reads anything, so `--min-stop-gain` sets how many tokens a stop has to save to be placed.

To run the Decision Index's public suite through it with the kit (github.com/apolinario/decision-index), using its
stock `http` engine:

```
llama-server -m Qwen4-35B-A3B-TLDR-Uncensored-Q4_K_M.gguf -a qwen4-tldr-uncensored --port 18041 \
    -c 147456 -np 3 --no-kv-unified --cache-ram 0 -ub 512 -ngl 999 -fa on --jinja
mildly-sure-jev serve --llama http://127.0.0.1:18041 --listen 127.0.0.1:18090 --slots 3 --priors priors.json
python -m decision_index run --engine http --option base_url=http://127.0.0.1:18090 \
    --option model=qwen4-tldr-uncensored --rows ROWS.jsonl --out runs/NAME --compact
```

## Speed, memory and what goes wrong

The time is the model's. On 400 calls the program itself peaked at about 5 MB of memory, and the release binary is
2.5 MB. Each call here took 0.14 to 0.7 seconds, nearly all of it the server reading the prompt.

I tried two ways to make it faster and neither one worked on my machine, so here's what happened.

- **Two requests at once.** `--parallel 2` against a llama-server with two slots on one RTX 5090: 400 MMLU calls took
  152 seconds, against 148 one at a time, and 200 BoolQ calls took 92 against 87. The card was already busy, so
  each request just ran at half speed. The option is still there for a server with room to spare, and I haven't
  measured one.
- **The state as a message of its own.** My server only picks its prompt cache back up at a message boundary, so
  it re-reads the whole state for every ordering. (`serve` now gets around this without changing the prompt; see
  "Stops" above. `ask` and `bench`, which go through the OpenAI route, still re-read it.) Putting the state in its
  own message cut the second ordering from 222 tokens read to 26. But the full 300 BoolQ questions took 243 seconds
  that way against 200, and calibration got a little worse (ECE 0.048 to 0.058 with every order). So I took it back
  out.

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
- `mildly-sure-jev bench` checks it can write its output before the first model call, and writes the file whole or not at
  all.

## What this port leaves out

AnyJev also has an adaptive mode that stops reading shifts early, the L1 and L2 levels (calibration from labelled
examples, and a small head trained on hidden states), its self-distilled Tacit models, and backends that load
weights directly. None of those are here. Labels are matched by their text after trimming spaces ("Yes" and " Yes"
count as one answer), where AnyJev reads exact token ids; `ask` and `bench` look among the server's top 20 tokens and
`serve` among the top 512.

## Tests

`cargo test` runs 42 tests and one doc test with no model and nothing beyond a loopback port, including the cases
in AnyJev's own `tests/test_calibrate.py` (the prior removes an additive bias exactly, the geometric mean removes an
additive position bias exactly and ignores the original listing order, the README's worked example gives 0.41). The
rest are the ways it can go wrong: a server that says 503 and then answers, one that never does, one that sends no
log-probabilities, one that swapped models, a saved prior file that was cut short or edited, and a backend that
answers fewer labels than it was asked for. `serve` is tested against a stand-in llama-server that keeps each slot's
tokens and checkpoints the way a checkpoint-only model does: the kit's warm-up request, more than 26 options read as
a letter and a digit, the refusals, and that stops change the work and never the answers.

## License

Apache-2.0. See `LICENSE` and `NOTICE`. The prompt text and the method are AnyJev's; the Rust is new.
