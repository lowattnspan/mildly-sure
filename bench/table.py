#!/usr/bin/env python3
"""Print the README's results table from bench/results/*.summary.json. Every number in the README comes from here."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"qwen4-base": "Qwen4-35B-A3B Uncensored (OpenUncensored)",
         "qwen4-tldr": "Qwen4-35B-A3B-TLDR-Uncensored (mine)",
         "qwen4-tldr-uncensored-recheck": "Qwen4-35B-A3B-TLDR-Uncensored (mine), rerun 2026-12-06",
         "swift": "Swift (Qwen3.8-27B) uncensored"}
SETS = {"boolq300": "BoolQ, 300 yes/no", "mmlu300": "MMLU, 300 four-option"}
done = []
for path in sorted(glob.glob(os.path.join(HERE, "results", "*.summary.json"))):
    try:
        d = json.load(open(path))
    except ValueError:
        continue                                   # still running
    name, s = os.path.basename(path).replace(".summary.json", "").rsplit("-", 1)
    done.append((NAMES.get(name, name), SETS.get(s, s), d))
print("| Model | Set | Readout | Accuracy | ECE | Brier |")
print("|---|---|---|---|---|---|")
for model, s, d in done:
    for key, label in (("raw", "raw (one order)"), ("perm_only", "every order"), ("l0", "L0: every order + prior")):
        v = d[key]
        print(f"| {model} | {s} | {label} | {100 * v['accuracy']:.1f}% | {v['ece']:.3f} | {v['brier']:.3f} |")
print()
for model, s, d in done:
    lean = f"mean P(yes) raw {d['raw']['mean_first_option']:.3f}; " if "BoolQ" in s else ""
    print(f"- {model}, {s}: the raw answer changed when the order changed on {100 * d['order_flip_raw']:.1f}% of "
          f"reorderings; {lean}{d['calls']} calls, "
          f"{d['ms_per_call']:.0f} ms each; {d['labels_missing_from_top20']} label reads outside the top 20")
