"""Probe curves from probe.csv: probe accuracy per distance group over the positions (before the thoughts, G1, G2, ...).

python plot_welle.py laeufe/v6/r8_coconut_lr1e4_v6/probe.csv [--bis 8] [--out bilder/welle.png] [--en]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COLUMNS = ["e1", "e2", "e3-4", "e5-8", "e9-16", "e17-99"]
LABELS = ["1", "2", "3–4", "5–8", "9–16", "17+"]
TEXT = {
    False: dict(before="vor", prefix="G", x="Position (vor den Gedanken, dann Gedanke 1, 2, …)",
                y="Probe-Genauigkeit erreichbar/unerreichbar", legend="Entfernung zum Start"),
    True: dict(before="before", prefix="", x="Step (before the thoughts, then thought 1, 2, …)",
               y="Probe accuracy (reachable vs. unreachable)", legend="Distance from start"),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--bis", dest="last", type=int, default=8, help="letzter Gedanke auf der x-Achse")
    parser.add_argument("--out", default=None)
    parser.add_argument("--en", dest="english", action="store_true")
    args = parser.parse_args()
    text = TEXT[args.english]

    plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cccccc", "xtick.color": "#666666", "ytick.color": "#666666"})
    rows = list(csv.DictReader(open(args.csv)))[: args.last + 1]
    x = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(11, 6))

    # Ordered groups -> one color, light (near) to dark (far)
    colors = plt.cm.Blues([0.35 + 0.65 * i / (len(COLUMNS) - 1) for i in range(len(COLUMNS))])
    for column, label, color in zip(COLUMNS, LABELS, colors):
        ys = [float(row[column]) for row in rows]
        ax.plot(x, ys, marker="o", markersize=8, linewidth=2.5, color=color, label=label,
                markeredgecolor="white", markeredgewidth=1.5)

    ax.set_xticks(x, [text["before"]] + [f"{text['prefix']}{i}" for i in x[1:]])
    ax.set_xlabel(text["x"])
    ax.set_ylabel(text["y"])
    ax.set_ylim(0.3, 1.02)
    ax.grid(color="#ececec")
    ax.set_axisbelow(True)

    if args.english:
        formatter = lambda v, _: f"{v:.1f}"                         # noqa: E731
    else:
        formatter = lambda v, _: f"{v:.1f}".replace(".", ",")       # noqa: E731
    ax.yaxis.set_major_formatter(FuncFormatter(formatter))
    ax.legend(title=text["legend"], fontsize=13, title_fontsize=13, loc="lower right", frameon=False)
    fig.tight_layout()

    out = args.out or os.path.join(os.path.dirname(args.csv), "welle.png")
    fig.savefig(out, dpi=200)
    print("->", out)
