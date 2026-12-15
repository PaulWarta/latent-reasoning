"""Figures for slides 26 (perturbation test) and 30 (efficiency).

python plot_folien.py  →  bilder/folie26_stoerung.png, bilder/folie30_schritte.png, bilder/folie30_rechenaufwand.png
python plot_folien.py --en  →  the same figures in English with suffix _en.png
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ENGLISH = "--en" in sys.argv
SUFFIX = "_en" if ENGLISH else ""

TRANSLATION = {
    "normal": "normal", "ohne Gedanken": "no thoughts",
    "alle Gedanken\nvertauscht": "all thoughts\nswapped", "alle Gedanken\ngenullt": "all thoughts\nzeroed",
    "nur letzter\nvertauscht": "only last\nswapped", "Raten": "chance", "Genauigkeit": "Accuracy",
    "Labyrinth (eigenes Modell, 8 Gedanken)": "Maze (our model, 8 thoughts)",
    "ProsQA (Coconut-Checkpoint, 6 Gedanken)": "ProsQA (Coconut checkpoint, 6 thoughts)",
    "latent (Gedanken)": "latent (thoughts)",
    "explizit, 2 Felder pro Schritt": "explicit, 2 cells per step",
    "explizit, 4 Felder pro Schritt": "explicit, 4 cells per step",
    "explizit, 8 Felder pro Schritt": "explicit, 8 cells per step",
    "ohne\nReasoning": "no\nreasoning", "Anzahl Reasoning-Schritte": "Number of reasoning steps",
    "Ganze erreichbare Menge richtig": "Whole reachable set correct",
    "2 Layer": "2 layers", "3 Layer": "3 layers", "4 Layer": "4 layers", "8 Layer": "8 layers", "16 Layer": "16 layers",
    "2 Layer, 4 Gedanken": "2 layers, 4 thoughts", "2 Layer, 8 Gedanken": "2 layers, 8 thoughts",
    "4 Layer, 8 Gedanken": "4 layers, 8 thoughts", "2 Layer, 16 Schritte": "2 layers, 16 explicit steps",
    "ohne Reasoning": "no reasoning", "latente Gedanken": "latent thoughts", "explizites Reasoning": "explicit reasoning",
    "Rechenaufwand pro Labyrinth (relativ zu 2 Layer ohne Reasoning)": "Compute per maze (relative to 2 layers without reasoning)",
}


def tr(text):
    return TRANSLATION[text] if ENGLISH else text


def number(value, decimals):
    """German decimal comma unless --en."""
    s = f"{value:.{decimals}f}"
    return s if ENGLISH else s.replace(".", ",")


COMMA = FuncFormatter(lambda v, _: number(v, 1))

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_V6 = os.path.join(HERE, "laeufe", "v6")
IMAGES = os.path.join(HERE, "bilder")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#8a8a8a"
TEXT, TEXT2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 15, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100,
})


def read_generalization(run):
    """{number of steps: fraction whole set correct} on 8×8 mazes."""
    values = {}
    with open(os.path.join(RUNS_V6, run, "verallgemeinerung.csv")) as f:
        for row in csv.DictReader(f):
            if row["labyrinth"] == "8" and row["variante"].startswith("fest"):
                values[int(row["variante"].split()[1])] = float(row["exakt"])
    return values


def slide26():
    maze = {row["art"]: float(row["bal"])
            for row in csv.DictReader(open(os.path.join(RUNS_V6, "r8_coconut_lr1e4_v6", "stoerung.csv")))}
    prosqa = {row["variante"]: float(row["genauigkeit"])
              for row in csv.DictReader(open(os.path.join(HERE, "..", "repro_coconut", "stoerung_prosqa.csv")))}
    groups = [
        ("normal", maze["normal"], prosqa["normal"]),
        ("ohne Gedanken", maze["Q (vor Gedanken)"], prosqa["K=0"]),
        ("alle Gedanken\nvertauscht", maze["vertauscht"], prosqa["vertauscht"]),
        ("alle Gedanken\ngenullt", maze["null"], prosqa["null"]),
        ("nur letzter\nvertauscht", maze["nur_G8"], prosqa["nur Gedanke 6 vertauscht"]),
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    bar_width = 0.36
    for i, (_, maze_value, prosqa_value) in enumerate(groups):
        for x, value, color in ((i - bar_width / 2 - 0.01, maze_value, BLUE),
                                (i + bar_width / 2 + 0.01, prosqa_value, ORANGE)):
            ax.bar(x, value, width=bar_width, color=color, edgecolor="white", linewidth=2)
            ax.text(x, value + 0.015, number(value, 2), ha="center", va="bottom", fontsize=13, color=TEXT)

    ax.axhline(0.5, color=TEXT2, linestyle="--", linewidth=1.2)
    ax.set_xlim(-1.0, len(groups) - 0.5)
    ax.text(-0.98, 0.515, tr("Raten"), color=TEXT2, fontsize=13, ha="left")
    ax.set_xticks(range(len(groups)), [tr(g[0]) for g in groups])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(tr("Genauigkeit"))
    ax.grid(axis="x", visible=False)

    ax.bar(0, 0, color=BLUE, label=tr("Labyrinth (eigenes Modell, 8 Gedanken)"))       # legend entries only
    ax.bar(0, 0, color=ORANGE, label=tr("ProsQA (Coconut-Checkpoint, 6 Gedanken)"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=13)
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, f"folie26_stoerung{SUFFIX}.png"), dpi=200)
    plt.close(fig)


def slide30_steps():
    series = [
        ("latent (Gedanken)", read_generalization("coconut_var_lr1e4_v6"), BLUE),
        ("explizit, 2 Felder pro Schritt", read_generalization("cot_v6"), ORANGE),
        ("explizit, 4 Felder pro Schritt", read_generalization("cot4_v6"), AQUA),
        ("explizit, 8 Felder pro Schritt", read_generalization("cot8_v6"), YELLOW),
    ]
    without = read_generalization("ohne_var_lr1e4_v6")[0]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axhline(without, color=GREY, linestyle="--", linewidth=1.5)
    ax.text(16.6, without, tr("ohne\nReasoning"), color=TEXT2, fontsize=13, va="center")

    for name, values, color in series:
        xs = sorted(values)
        ys = [values[x] for x in xs]
        ax.plot(xs, ys, color=color, linewidth=2.5, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=tr(name))
        ax.text(xs[-1] + 0.3, ys[-1], number(ys[-1], 2), color=TEXT, fontsize=13, va="center")

    ax.set_xlabel(tr("Anzahl Reasoning-Schritte"))
    ax.set_ylabel(tr("Ganze erreichbare Menge richtig"))
    ax.set_xlim(-0.5, 18.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False, fontsize=13)
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, f"folie30_schritte{SUFFIX}.png"), dpi=200)
    plt.close(fig)


def slide30_compute():
    # Compute relative to 2 layers without reasoning (estimate for the forward pass, see UEBERGABE)
    without = [(1.0, read_generalization("ohne_var_lr1e4_v6")[0], "2 Layer"),
               (1.5, read_generalization("ohne_var_l3_v6")[0], "3 Layer"),
               (2.0, read_generalization("ohne_var_l4_v6")[0], "4 Layer"),
               (4.0, read_generalization("ohne_var_l8_v6")[0], "8 Layer"),
               (8.0, read_generalization("ohne_var_l16_v6")[0], "16 Layer")]
    latent_2_layers = read_generalization("coconut_var_lr1e4_v6")
    latent = [(1.06, latent_2_layers[4], "2 Layer, 4 Gedanken"), (1.12, latent_2_layers[8], "2 Layer, 8 Gedanken"),
              (2.24, read_generalization("coconut_var_l4_v6")[8], "4 Layer, 8 Gedanken")]
    explicit = [(1.25, read_generalization("cot_v6")[16], "2 Layer, 16 Schritte")]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xscale("log")
    for points, color, name in ((without, GREY, "ohne Reasoning"), (latent, BLUE, "latente Gedanken"),
                                (explicit, ORANGE, "explizites Reasoning")):
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=130, color=color,
                   edgecolor="white", linewidth=2, zorder=3, label=tr(name))
    ax.plot([p[0] for p in without], [p[1] for p in without], color=GREY, linewidth=1.5, zorder=2)

    label_offset = {"2 Layer": (-8, -26), "3 Layer": (10, -14), "4 Layer": (-62, 8), "8 Layer": (0, -22),
                    "16 Layer": (-10, -22), "2 Layer, 4 Gedanken": (10, 4), "2 Layer, 8 Gedanken": (-60, 12),
                    "4 Layer, 8 Gedanken": (10, -20), "2 Layer, 16 Schritte": (12, -10)}
    for x, y, name in without + latent + explicit:
        dx, dy = label_offset[name]
        ax.annotate(tr(name), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12, color=TEXT)

    ax.set_xticks([1, 1.5, 2, 4, 8], ["×1", "×" + number(1.5, 1), "×2", "×4", "×8"])
    ax.minorticks_off()
    ax.set_xlim(0.9, 10)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel(tr("Rechenaufwand pro Labyrinth (relativ zu 2 Layer ohne Reasoning)"))
    ax.set_ylabel(tr("Ganze erreichbare Menge richtig"))
    ax.legend(loc="lower right", frameon=False, fontsize=13)
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, f"folie30_rechenaufwand{SUFFIX}.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    slide26()
    slide30_steps()
    slide30_compute()
    print("fertig")
