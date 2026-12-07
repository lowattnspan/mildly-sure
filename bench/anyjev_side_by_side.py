#!/usr/bin/env python3
"""Side by side: Nokia's AnyJev (the Python `anyjev` package, unchanged) and mildly-sure-jev (this repo) on the same
rows, against the same running llama-server.

AnyJev's own `Decider` does everything above the wire: the prompt, the chat rendering, the label tokens, the
permutations, the batch prior. The only code here that is not AnyJev's is the transport, because AnyJev 0.3.0 has no
client for llama-server (its llama.cpp backend loads the GGUF in-process, its vLLM backend needs
`allowed_token_ids`). The transport does what AnyJev's backend contract asks: for each prompt, the log-probability
of each requested token id, from the full-vocabulary softmax at the last position.

  --read id      (AnyJev as it is) each label is one token id, read exactly.
  --read text20  (how mildly-sure-jev reads) among the server's 20 most likely tokens, every token whose trimmed
                 text is the label counts for it; a label that is not among the 20 gets the lowest reported value.

Both readings are computed from the same server answers, so the difference between them is the label reading and
nothing else. The script then compares both with what the Rust program wrote for the same rows.

  python bench/anyjev_side_by_side.py --server http://127.0.0.1:18041 --data bench/boolq300.jsonl \
      --port bench/results/NAME-boolq300.json --out bench/results/NAME-boolq300.agreement.json

Needs: pip install anyjev==0.3.0 (numpy comes with it). Exit 0 on success, 1 on a failure.
"""
import argparse
import json
import math
import sys
import time
import urllib.request

import numpy as np

import anyjev
from anyjev import Decider, Question
from anyjev.calibrate.permute import marginalize

FULL_VOCAB = 1_000_000  # more than any vocabulary: the server answers with every token it has


class Server:
    def __init__(self, base, timeout=300):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.calls = 0
        self.seconds = 0.0

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=self.timeout) as r:
            return json.load(r)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)


class ServerTokenizer:
    """The served GGUF's own vocabulary and chat template, through llama-server's /tokenize and /apply-template.
    AnyJev's GGUFTokenizer does the same in-process; this is the small interface anyjev.readout uses."""

    def __init__(self, server):
        self.s = server
        self.chat_template = server.get("/props").get("chat_template") or None
        self._rendered = {}
        self._encoded = {}
        self._piece = {}

    def encode(self, text, add_special_tokens=False):
        key = (text, bool(add_special_tokens))
        if key not in self._encoded:
            if len(self._encoded) > 20000:
                self._encoded.clear()
            self._encoded[key] = list(self.s.post("/tokenize", {"content": text, "add_special": bool(add_special_tokens),
                                                               "parse_special": True})["tokens"])
        return self._encoded[key]

    def piece(self, token_id):
        if token_id not in self._piece:
            self._piece[token_id] = self.s.post("/detokenize", {"tokens": [int(token_id)]})["content"]
        return self._piece[token_id]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, **_):
        if not add_generation_prompt:
            raise ValueError("llama-server's /apply-template always adds the generation prompt")
        key = json.dumps([messages, bool(enable_thinking)], ensure_ascii=False)
        if key not in self._rendered:
            if len(self._rendered) > 20000:
                self._rendered.clear()
            self._rendered[key] = self.s.post("/apply-template", {
                "messages": messages, "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}})["prompt"]
        text = self._rendered[key]
        return self.encode(text) if tokenize else text


class LlamaServerBackend:
    """AnyJev's Backend protocol over a running llama-server. One request per prompt, one token, nothing kept
    but the label values and the top 20."""

    def __init__(self, server, name, tokenizer, read="id", n_probs=5000, answers=None):
        self.s = server
        self.name = name
        self.tokenizer = tokenizer
        self.read = read
        self.n_probs = n_probs
        self.answers = answers if answers is not None else {}   # prompt -> {"top20": [...], "by_id": {...}}
        self.deep_reads = 0        # prompts where a label was below the first n_probs tokens

    def _ask(self, prompt, ids, n_probs):
        t0 = time.time()
        j = self.s.post("/completion", {"prompt": self.tokenizer.encode(prompt), "n_predict": 1, "temperature": 0,
                                        "n_probs": n_probs, "cache_prompt": True})
        self.s.calls += 1
        self.s.seconds += time.time() - t0
        tops = j["completion_probabilities"][0]["top_logprobs"]
        return tops

    def _answer(self, prompt, ids):
        got = self.answers.get(prompt)
        if got is not None and all(int(t) in got["by_id"] for t in ids):
            return got
        tops = self._ask(prompt, ids, self.n_probs)
        by_id = {int(t["id"]): float(t["logprob"]) for t in tops}
        if any(int(t) not in by_id for t in ids):
            self.deep_reads += 1
            deep = self._ask(prompt, ids, FULL_VOCAB)
            by_id = {int(t["id"]): float(t["logprob"]) for t in deep}
            tops = deep
        rank = {int(t["id"]): r for r, t in enumerate(tops)}
        got = {"top20": [(int(t["id"]), t["token"], float(t["logprob"])) for t in tops[:20]],
               "by_id": {int(t): by_id[int(t)] for t in ids}, "rank": {int(t): rank[int(t)] for t in ids}}
        self.answers[prompt] = got
        return got

    def next_token_logprobs(self, prompts, token_ids):
        prompts = list(prompts)
        token_ids = [list(x) for x in token_ids]
        if len(prompts) != len(token_ids):
            raise ValueError("prompts and label-id lists must pair up")
        out = []
        for prompt, ids in zip(prompts, token_ids):
            got = self._answer(prompt, ids)
            if self.read == "id":
                out.append(np.array([got["by_id"][int(t)] for t in ids], dtype=np.float64))
                continue
            # the Rust reader: trimmed text among the top 20, spellings added up, a missing label at the floor
            top = got["top20"]
            floor = min(lp for _, _, lp in top)
            vals = []
            for t in ids:
                label = self.tokenizer.piece(int(t)).strip()
                hits = [lp for _, tok, lp in top if tok.strip() == label]
                if hits:
                    m = max(hits)
                    vals.append(m + math.log(sum(math.exp(x - m) for x in hits)))
                else:
                    vals.append(None)
            if all(v is None for v in vals):
                raise RuntimeError("none of the labels is among the server's top 20 tokens")
            out.append(np.array([floor if v is None else v for v in vals], dtype=np.float64))
        return out


def question(row):
    if row["kind"] == "noul":
        return Question.noul(row["question"])
    if row["kind"] == "choice":
        return Question.choice(row["question"], row["options"])
    raise ValueError("row kind must be noul or choice, not %r" % row["kind"])


def decide_all(decider, rows, chunk):
    """The Rust bench's batching: consecutive rows that ask the same question share one batch, so one prior."""
    out, i = [], 0
    while i < len(rows):
        q = question(rows[i])
        j = i + 1
        while j < len(rows) and j - i < chunk and question(rows[j]) == q:
            j += 1
        for row, d in zip(rows[i:j], decider.decide_batch([r["state"] for r in rows[i:j]], q)):
            diag = d.diagnostics
            out.append({"id": row["id"], "answer": int(row["answer"]),
                        "probs": [float(x) for x in d.probs],
                        "raw": [float(x) for x in diag["raw_probs"]],
                        "perm_only": [float(x) for x in marginalize(diag["p_pos_raw"], diag["perms"], "logmean")],
                        "answer_mass": float(diag["answer_mass"]),
                        "prior_used": diag.get("prior") is not None})
        print("\r%d/%d rows" % (j, len(rows)), end="", file=sys.stderr, flush=True)
        i = j
    print(file=sys.stderr)
    return out


def tally(items, key):
    """Accuracy, Brier and ten-bin calibration error, as the Rust bench computes them."""
    n = len(items)
    right, brier, bins = 0, 0.0, [[0, 0.0, 0] for _ in range(10)]
    for it in items:
        p, a = it[key], it["answer"]
        top = int(np.argmax(p))
        right += top == a
        brier += sum((x - (i == a)) ** 2 for i, x in enumerate(p))
        b = min(int(p[top] * 10), 9)
        bins[b][0] += 1
        bins[b][1] += p[top]
        bins[b][2] += top == a
    ece = sum((c / n) * abs(conf / c - ok / c) for c, conf, ok in bins if c)
    return {"n": n, "accuracy": round(right / n, 4), "ece": round(ece, 4), "brier": round(brier / n, 4)}


def agreement(a, b, key_a, key_b):
    """Row by row: the largest gap between the two probability vectors, and whether the top option is the same."""
    gaps, same = [], 0
    for x, y in zip(a, b):
        assert x["id"] == y["id"], (x["id"], y["id"])
        pa, pb = np.asarray(x[key_a]), np.asarray(y[key_b])
        gaps.append(float(np.max(np.abs(pa - pb))))
        same += int(np.argmax(pa)) == int(np.argmax(pb))
    g = np.asarray(gaps)
    return {"same_answer": same, "n": len(gaps), "same_answer_share": round(same / len(gaps), 4),
            "gap_mean": round(float(g.mean()), 5), "gap_median": round(float(np.median(g)), 5),
            "gap_p95": round(float(np.percentile(g, 95)), 5), "gap_max": round(float(g.max()), 5),
            "rows_gap_over_0.01": int((g > 0.01).sum()), "rows_gap_over_0.05": int((g > 0.05).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="llama-server root, for example http://127.0.0.1:18041")
    ap.add_argument("--data", required=True)
    ap.add_argument("--port", required=True, help="what mildly-sure-jev bench wrote for the same rows (--out FILE.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gguf-sha256", default=None)
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.data) if line.strip()]
    if a.limit:
        rows = rows[: a.limit]
    port = json.load(open(a.port))
    port_items = [{"id": it["id"], "answer": it["answer"], "probs": it["decision"]["probs"], "raw": it["decision"]["raw"],
                   "perm_only": it["decision"]["perm_only"], "missing_labels": it["decision"]["missing_labels"]}
                  for it in port["items"]][: len(rows)]
    if [r["id"] for r in rows] != [p["id"] for p in port_items]:
        raise SystemExit("the Rust results file does not hold the same rows in the same order")

    server = Server(a.server)
    props = server.get("/props")
    tok = ServerTokenizer(server)
    answers = {}
    t0 = time.time()
    exact = decide_all(Decider(LlamaServerBackend(server, props.get("model_alias", ""), tok, "id", answers=answers), level="L0"), rows, a.chunk)
    seconds = time.time() - t0
    calls = server.calls
    b20 = LlamaServerBackend(server, props.get("model_alias", ""), tok, "text20", answers=answers)
    as_port = decide_all(Decider(b20, level="L0"), rows, a.chunk)
    if server.calls != calls:
        raise SystemExit("the second reading asked the server again; it must reuse the first reading's answers")

    worst_rank = max(max(v["rank"].values()) for v in answers.values())
    below_20 = sum(1 for v in answers.values() if max(v["rank"].values()) >= 20)
    res = {
        "what": "AnyJev's Decider at L0 and mildly-sure-jev on the same rows against the same llama-server",
        "data": a.data, "rows": len(rows), "chunk": a.chunk,
        "anyjev_version": anyjev.__version__, "numpy": np.__version__,
        "server": {"build_info": props.get("build_info"), "model_alias": props.get("model_alias"),
                   "model_ftype": props.get("model_ftype"), "gguf_sha256": a.gguf_sha256, "slots": props.get("total_slots")},
        "port": {"model": port.get("model"), "calls": port.get("calls"), "labels_missing_from_top20": port.get("labels_missing_from_top20")},
        "anyjev_calls": calls, "anyjev_seconds": round(seconds, 1),
        "prompts_with_a_label_below_the_top_20": below_20, "lowest_label_rank_seen": worst_rank + 1,
        "prompts_read": len(answers),
        "accuracy": {
            "anyjev_raw": tally(exact, "raw"), "anyjev_perm_only": tally(exact, "perm_only"), "anyjev_l0": tally(exact, "probs"),
            "port_raw": tally(port_items, "raw"), "port_perm_only": tally(port_items, "perm_only"), "port_l0": tally(port_items, "probs"),
        },
        # the headline: Nokia's code against Carl's program
        "anyjev_vs_port": {"l0": agreement(exact, port_items, "probs", "probs"), "raw": agreement(exact, port_items, "raw", "raw"),
                           "perm_only": agreement(exact, port_items, "perm_only", "perm_only")},
        # the gap split in two: the label reading (same answers from the server, read two ways) ...
        "label_reading_alone": {"l0": agreement(exact, as_port, "probs", "probs"), "raw": agreement(exact, as_port, "raw", "raw")},
        # ... and everything else (AnyJev's pipeline reading labels the Rust way, against the Rust program)
        "everything_else": {"l0": agreement(as_port, port_items, "probs", "probs"), "raw": agreement(as_port, port_items, "raw", "raw"),
                            "perm_only": agreement(as_port, port_items, "perm_only", "perm_only")},
        "items": [{"id": e["id"], "answer": e["answer"], "anyjev": {k: e[k] for k in ("probs", "raw", "perm_only", "answer_mass", "prior_used")},
                   "anyjev_read_as_port": {k: t[k] for k in ("probs", "raw", "perm_only")},
                   "port": {k: p[k] for k in ("probs", "raw", "perm_only", "missing_labels")}}
                  for e, t, p in zip(exact, as_port, port_items)],
    }
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    import os
    os.replace(tmp, a.out)
    summary = {k: v for k, v in res.items() if k != "items"}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # say it loudly, never exit 0 after failing
        print("anyjev_side_by_side: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        sys.exit(1)
