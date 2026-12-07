#!/usr/bin/env python3
"""chart.py - one picture of the result, every number read from bench/results/*.summary.json.

A slope chart of calibration error (ECE, lower is better): the plain one-order readout on the left, every order on
the right, one line per model and test set. Colour is the model, the line style is the set, and every line is labelled
at its end, so nothing rests on colour alone. Colours are slots 1 to 3 of the dataviz reference palette, validated
(all pairs, light surface): aqua is under 3:1 contrast, hence the direct labels.
usage: chart.py OUT.png [--square]
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"qwen4-base": ("Qwen4 35B", "#2a78d6"), "swift": ("Swift 27B", "#eb6834"), "qwen4-tldr": ("Qwen4 TLDR", "#1baf7a")}
SETS = {"mmlu300": ("multiple choice (MMLU)", "-", "o"), "boolq300": ("yes/no (BoolQ)", "--", "s")}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def main():
    out = sys.argv[1]
    lines = []
    for path in sorted(glob.glob(os.path.join(HERE, "results", "*.summary.json"))):
        try:
            d = json.load(open(path))
        except ValueError:
            continue
        name, s = os.path.basename(path).replace(".summary.json", "").rsplit("-", 1)
        if name in MODELS and s in SETS:
            lines.append((name, s, d["raw"]["ece"], d["perm_only"]["ece"]))
    lines.sort(key=lambda x: (x[1] != "mmlu300", list(MODELS).index(x[0])))
    fig, ax = plt.subplots(figsize=(7.2, 9.0), dpi=150)            # 1080 x 1350, Instagram's 4:5
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    labels = []
    for name, s, a, b in lines:
        model, col = MODELS[name]
        sname, style, mk = SETS[s]
        ax.plot([0, 1], [a, b], color=col, linestyle=style, linewidth=2, marker=mk, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, solid_capstyle="round", zorder=3)
        labels.append([b, f"{model}, {sname}\n{a:.3f} to {b:.3f}"])
    # keep end labels from colliding: walk them apart in data units
    labels.sort(key=lambda x: x[0])
    gap = 0.095 * max(max(a, b) for _, _, a, b in lines)     # two text lines, as a share of the plot height
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + gap)
    for y, text in labels:
        ax.text(1.06, y, text, va="center", ha="left", fontsize=10.5, color=INK)
    ax.set_xlim(-0.12, 1.85)
    top = max(max(a, b) for _, _, a, b in lines)
    ax.set_ylim(0, top * 1.18)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["one order\n(plain readout)", "every order\n(mildly-sure-jev)"], fontsize=11, color=INK2)
    ax.set_ylabel("calibration error (ECE), lower is better", fontsize=11, color=INK2)
    ax.tick_params(axis="y", colors=INK2, labelsize=10)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#c9c8c2")
    fig.text(0.07, 0.955, "Ask in every order", fontsize=21, fontweight="bold", color=INK, ha="left")
    fig.text(0.07, 0.915, "Showing a local model the options in every order, then\naveraging, lifted accuracy on "
             "multiple choice for every\nmodel we tried. Calibration, below, depended on the model.",
             fontsize=11.5, color=INK2, ha="left", va="top", linespacing=1.35)
    from matplotlib.lines import Line2D
    seen_models = [n for n in MODELS if any(l[0] == n for l in lines)]
    handles = [Line2D([], [], color=MODELS[n][1], linewidth=2, label=MODELS[n][0]) for n in seen_models]
    handles += [Line2D([], [], color=INK2, linestyle=SETS[k][1], marker=SETS[k][2], markersize=6, linewidth=1.5, label=SETS[k][0])
                for k in SETS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.835), ncol=2, frameon=False, fontsize=9.5,
               labelcolor=INK2, handlelength=2.2, columnspacing=1.2)
    fig.text(0.07, 0.025, "300 questions per set, Q4 GGUFs on llama.cpp. github.com/lowattnspan/mildly-sure-jev",
             fontsize=9.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.76))
    fig.savefig(out, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
