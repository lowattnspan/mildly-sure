#!/usr/bin/env python3
"""Build the two bench sets from public data, through Hugging Face's datasets-server (no login, no download of the
full sets). Writes bench/boolq300.jsonl and bench/mmlu300.jsonl and prints their SHA-256.

  BoolQ (google/boolq, validation): a passage and a yes/no question. The first 300 rows.
  MMLU (cais/mmlu, all, test): four-option exam questions. 30 rows from each of ten evenly spaced offsets, so the
  set spans subjects (the split is sorted by subject). Rows with repeated options are skipped.
"""
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://datasets-server.huggingface.co/rows"


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
        return [x["row"] for x in json.load(r)["rows"]]


def write(name, items):
    path = os.path.join(HERE, name)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(name, len(items), hashlib.sha256(open(path, "rb").read()).hexdigest())


boolq = []
for off in (0, 100, 200):
    for i, r in enumerate(rows("google/boolq", "default", "validation", off, 100)):
        boolq.append({"id": f"boolq-val-{off + i}", "kind": "noul",
                      "state": f"Passage: {r['passage']}\nQuestion: {r['question']}?",
                      "question": "Based on the passage, is the answer to the question yes?",
                      "answer": 0 if r["answer"] else 1})
write("boolq300.jsonl", boolq)

mmlu = []
for off in range(0, 14000, 1400):
    for i, r in enumerate(rows("cais/mmlu", "all", "test", off, 30)):
        if len(set(r["choices"])) != len(r["choices"]):
            continue
        mmlu.append({"id": f"mmlu-test-{off + i}", "kind": "choice",
                     "state": f"Subject: {r['subject'].replace('_', ' ')}\nQuestion: {r['question']}",
                     "question": "Which option answers the question in the state?",
                     "options": r["choices"], "answer": int(r["answer"])})
write("mmlu300.jsonl", mmlu)
sys.exit(0 if len(boolq) == 300 and len(mmlu) >= 290 else 1)
