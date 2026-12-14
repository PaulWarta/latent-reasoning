"""Probe-Kurven aus probe.csv: Probe-Genauigkeit pro Entfernungsgruppe über die Positionen (vor den Gedanken, G1, G2, ...).
python plot_welle.py laeufe/v6/r8_coconut_lr1e4_v6/probe.csv [--bis 8] [--out bilder/welle.png] [--en]"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

KEYS = ["e1", "e2", "e3-4", "e5-8", "e9-16", "e17-99"]
NAMEN = ["1", "2", "3–4", "5–8", "9–16", "17+"]
TEXT = {
    False: dict(vor="vor", g="G", x="Position (vor den Gedanken, dann Gedanke 1, 2, …)",
                y="Probe-Genauigkeit erreichbar/unerreichbar", leg="Entfernung zum Start"),
    True: dict(vor="before", g="", x="Step (before the thoughts, then thought 1, 2, …)",
               y="Probe accuracy (reachable vs. unreachable)", leg="Distance from start"),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--bis", type=int, default=8, help="letzter Gedanke auf der x-Achse")
    p.add_argument("--out", default=None)
    p.add_argument("--en", action="store_true")
    a = p.parse_args()
    T = TEXT[a.en]
    plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cccccc", "xtick.color": "#666666", "ytick.color": "#666666"})
    zeilen = list(csv.DictReader(open(a.csv)))[: a.bis + 1]
    x = list(range(len(zeilen)))
    fig, ax = plt.subplots(figsize=(11, 6))
    # geordnete Gruppen → eine Farbe, hell (nah) bis dunkel (fern)
    farben = plt.cm.Blues([0.35 + 0.65 * i / (len(KEYS) - 1) for i in range(len(KEYS))])
    for k, name, f in zip(KEYS, NAMEN, farben):
        ys = [float(z[k]) for z in zeilen]
        ax.plot(x, ys, marker="o", markersize=8, linewidth=2.5, color=f, label=name,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(x, [T["vor"]] + [f"{T['g']}{i}" for i in x[1:]])
    ax.set_xlabel(T["x"])
    ax.set_ylabel(T["y"])
    ax.set_ylim(0.3, 1.02)
    ax.grid(color="#ececec")
    ax.set_axisbelow(True)
    fmt = (lambda v, _: f"{v:.1f}") if a.en else (lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    ax.legend(title=T["leg"], fontsize=13, title_fontsize=13, loc="lower right", frameon=False)
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(a.csv), "welle.png")
    fig.savefig(out, dpi=200)
    print("->", out)
