"""Grafiken für die Folien 26 (Störungstest) und 30 (Effizienz).

python plot_folien.py  →  bilder/folie26_stoerung.png, bilder/folie30_schritte.png, bilder/folie30_rechenaufwand.png
python plot_folien.py --en  →  dieselben Grafiken auf Englisch mit Endung _en.png
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

EN = "--en" in sys.argv
ENDUNG = "_en" if EN else ""

UEBERSETZUNG = {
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


def t(text):
    return UEBERSETZUNG[text] if EN else text


def zahl(v, stellen):
    s = f"{v:.{stellen}f}"
    return s if EN else s.replace(".", ",")


KOMMA = FuncFormatter(lambda v, _: zahl(v, 1))

HIER = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HIER, "laeufe", "v6")
BILDER = os.path.join(HIER, "bilder")

BLAU, ORANGE, AQUA, GELB = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAU = "#8a8a8a"
TEXT, TEXT2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 15, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100,
})


def lies_verall(lauf):
    """{anzahl_schritte: anteil ganze menge richtig} auf 8×8-Labyrinthen."""
    werte = {}
    with open(os.path.join(V6, lauf, "verallgemeinerung.csv")) as f:
        for r in csv.DictReader(f):
            if r["labyrinth"] == "8" and r["variante"].startswith("fest"):
                werte[int(r["variante"].split()[1])] = float(r["exakt"])
    return werte


def folie26():
    lab = {r["art"]: float(r["bal"]) for r in csv.DictReader(open(os.path.join(V6, "r8_coconut_lr1e4_v6", "stoerung.csv")))}
    pros = {r["variante"]: float(r["genauigkeit"]) for r in csv.DictReader(open(os.path.join(HIER, "..", "repro_coconut", "stoerung_prosqa.csv")))}
    gruppen = [
        ("normal", lab["normal"], pros["normal"]),
        ("ohne Gedanken", lab["Q (vor Gedanken)"], pros["K=0"]),
        ("alle Gedanken\nvertauscht", lab["vertauscht"], pros["vertauscht"]),
        ("alle Gedanken\ngenullt", lab["null"], pros["null"]),
        ("nur letzter\nvertauscht", lab["nur_G8"], pros["nur Gedanke 6 vertauscht"]),
    ]
    fig, ax = plt.subplots(figsize=(12, 6))
    b = 0.36
    for i, (name, l, p) in enumerate(gruppen):
        for x, w, farbe in ((i - b / 2 - 0.01, l, BLAU), (i + b / 2 + 0.01, p, ORANGE)):
            ax.bar(x, w, width=b, color=farbe, edgecolor="white", linewidth=2)
            ax.text(x, w + 0.015, zahl(w, 2), ha="center", va="bottom", fontsize=13, color=TEXT)
    ax.axhline(0.5, color=TEXT2, linestyle="--", linewidth=1.2)
    ax.set_xlim(-1.0, len(gruppen) - 0.5)
    ax.text(-0.98, 0.515, t("Raten"), color=TEXT2, fontsize=13, ha="left")
    ax.set_xticks(range(len(gruppen)), [t(g[0]) for g in gruppen])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(t("Genauigkeit"))
    ax.grid(axis="x", visible=False)
    ax.bar(0, 0, color=BLAU, label=t("Labyrinth (eigenes Modell, 8 Gedanken)"))
    ax.bar(0, 0, color=ORANGE, label=t("ProsQA (Coconut-Checkpoint, 6 Gedanken)"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=13)
    ax.yaxis.set_major_formatter(KOMMA)
    fig.tight_layout()
    fig.savefig(os.path.join(BILDER, f"folie26_stoerung{ENDUNG}.png"), dpi=200)
    plt.close(fig)


def folie30_schritte():
    reihen = [
        ("latent (Gedanken)", lies_verall("coconut_var_lr1e4_v6"), BLAU),
        ("explizit, 2 Felder pro Schritt", lies_verall("cot_v6"), ORANGE),
        ("explizit, 4 Felder pro Schritt", lies_verall("cot4_v6"), AQUA),
        ("explizit, 8 Felder pro Schritt", lies_verall("cot8_v6"), GELB),
    ]
    ohne = lies_verall("ohne_var_lr1e4_v6")[0]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axhline(ohne, color=GRAU, linestyle="--", linewidth=1.5)
    ax.text(16.6, ohne, t("ohne\nReasoning"), color=TEXT2, fontsize=13, va="center")
    for name, w, farbe in reihen:
        xs = sorted(w)
        ys = [w[x] for x in xs]
        ax.plot(xs, ys, color=farbe, linewidth=2.5, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=t(name))
        ax.text(xs[-1] + 0.3, ys[-1], zahl(ys[-1], 2), color=TEXT, fontsize=13, va="center")
    ax.set_xlabel(t("Anzahl Reasoning-Schritte"))
    ax.set_ylabel(t("Ganze erreichbare Menge richtig"))
    ax.set_xlim(-0.5, 18.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False, fontsize=13)
    ax.yaxis.set_major_formatter(KOMMA)
    fig.tight_layout()
    fig.savefig(os.path.join(BILDER, f"folie30_schritte{ENDUNG}.png"), dpi=200)
    plt.close(fig)


def folie30_rechenaufwand():
    # Rechenaufwand relativ zu 2 Layer ohne Reasoning (Abschätzung Vorwärtsdurchlauf, siehe UEBERGABE)
    ohne = [(1.0, lies_verall("ohne_var_lr1e4_v6")[0], "2 Layer"),
            (1.5, lies_verall("ohne_var_l3_v6")[0], "3 Layer"),
            (2.0, lies_verall("ohne_var_l4_v6")[0], "4 Layer"),
            (4.0, lies_verall("ohne_var_l8_v6")[0], "8 Layer"),
            (8.0, lies_verall("ohne_var_l16_v6")[0], "16 Layer")]
    lat2 = lies_verall("coconut_var_lr1e4_v6")
    latent = [(1.06, lat2[4], "2 Layer, 4 Gedanken"), (1.12, lat2[8], "2 Layer, 8 Gedanken"),
              (2.24, lies_verall("coconut_var_l4_v6")[8], "4 Layer, 8 Gedanken")]
    explizit = [(1.25, lies_verall("cot_v6")[16], "2 Layer, 16 Schritte")]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xscale("log")
    for punkte, farbe, name in ((ohne, GRAU, "ohne Reasoning"), (latent, BLAU, "latente Gedanken"),
                                (explizit, ORANGE, "explizites Reasoning")):
        ax.scatter([p[0] for p in punkte], [p[1] for p in punkte], s=130, color=farbe,
                   edgecolor="white", linewidth=2, zorder=3, label=t(name))
    ax.plot([p[0] for p in ohne], [p[1] for p in ohne], color=GRAU, linewidth=1.5, zorder=2)
    versatz = {"2 Layer": (-8, -26), "3 Layer": (10, -14), "4 Layer": (-62, 8), "8 Layer": (0, -22), "16 Layer": (-10, -22),
               "2 Layer, 4 Gedanken": (10, 4), "2 Layer, 8 Gedanken": (-60, 12), "4 Layer, 8 Gedanken": (10, -20),
               "2 Layer, 16 Schritte": (12, -10)}
    for x, y, name in ohne + latent + explizit:
        dx, dy = versatz[name]
        ax.annotate(t(name), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12, color=TEXT)
    ax.set_xticks([1, 1.5, 2, 4, 8], ["×1", "×" + zahl(1.5, 1), "×2", "×4", "×8"])
    ax.minorticks_off()
    ax.set_xlim(0.9, 10)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel(t("Rechenaufwand pro Labyrinth (relativ zu 2 Layer ohne Reasoning)"))
    ax.set_ylabel(t("Ganze erreichbare Menge richtig"))
    ax.legend(loc="lower right", frameon=False, fontsize=13)
    ax.yaxis.set_major_formatter(KOMMA)
    fig.tight_layout()
    fig.savefig(os.path.join(BILDER, f"folie30_rechenaufwand{ENDUNG}.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    folie26()
    folie30_schritte()
    folie30_rechenaufwand()
    print("fertig")
