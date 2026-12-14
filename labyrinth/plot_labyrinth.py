"""Beispiel-Labyrinthe für die Folien 2, 24 und 35 (englisch beschriftet).

python plot_labyrinth.py [--seed 3]
  → bilder/maze_question_en.png  (Folie 2/35: Start S, zwei Ziele A und B, keine Lösung)
  → bilder/maze_task_en.png      (Folie 24: Eingabe | Lernziel = vom Start erreichbare Felder)
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from heatmap_raster import waende  # noqa: E402
from raster import lade  # noqa: E402

HIER = os.path.dirname(os.path.abspath(__file__))
BILDER = os.path.join(HIER, "bilder")
N = 8
BLAU, GRUEN_FLAECHE, TEXT = "#257de0", "#bfe8d9", "#191919"


def zeichne_rahmen(ax):
    ax.set_xlim(-.1, N + .1); ax.set_ylim(N + .1, -.1); ax.set_aspect("equal"); ax.axis("off")


def buchstabe(ax, feld, text, farbe, groesse=26):
    z, s = divmod(int(feld), N)
    ax.text(s + .5, z + .5, text, ha="center", va="center", fontsize=groesse, color=farbe, weight="bold")


def dicke_waende(ax, wand):
    waende(ax, wand, N)
    for line in ax.lines:
        line.set_linewidth(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    val = lade(N, 2000, 1, 10, seed=123456)
    # lange Wege und Ziele nicht direkt neben dem Start (sonst ist die Publikumsfrage trivial)
    zs, ss = np.divmod(val["start"], N)
    zz, sz = np.divmod(val["ziel"], N)
    abstand = np.abs(zs - zz) + np.abs(ss - sz)
    kandidaten = np.nonzero((val["dist_feld"].max(1) >= 16) & (val["dist"] >= 10) & (abstand >= 4))[0]
    i = np.random.default_rng(a.seed).choice(kandidaten)
    wand, start, ziel, gegen = val["wand"][i], val["start"][i], val["ziel"][i], val["gegen"][i]
    erreich = (val["dist_feld"][i] >= 0).reshape(N, N)

    # Folie 2/35: Frage ans Publikum. Reihenfolge der Ziele zufällig, damit A nicht immer das erreichbare ist.
    fig, ax = plt.subplots(figsize=(6, 6))
    dicke_waende(ax, wand)
    buchstabe(ax, start, "S", BLAU)
    a_feld, b_feld = (ziel, gegen) if a.seed % 2 else (gegen, ziel)
    buchstabe(ax, a_feld, "A", "#f47230")
    buchstabe(ax, b_feld, "B", "#f47230")
    zeichne_rahmen(ax)
    fig.savefig(os.path.join(BILDER, "maze_question_en.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"reachable from S: {'A' if a_feld == ziel else 'B'}")

    # Folie 24: Eingabe und Lernziel
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    for ax, titel, flaeche in ((axes[0], "Input: walls + start", False),
                               (axes[1], "Training target: reachable from S?", True)):
        if flaeche:
            ax.imshow(np.where(erreich, 1.0, 0.0), cmap=matplotlib.colors.ListedColormap(["white", GRUEN_FLAECHE]),
                      vmin=0, vmax=1, extent=(0, N, N, 0))
        dicke_waende(ax, wand)
        buchstabe(ax, start, "S", BLAU)
        zeichne_rahmen(ax)
        ax.set_title(titel, fontsize=17, color=TEXT, pad=12)
    fig.text(0.5, 0.03, "one label per cell, only at the end – never a path, never an intermediate step",
             ha="center", fontsize=14, color="#666666")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, wspace=0.08)
    fig.savefig(os.path.join(BILDER, "maze_task_en.png"), dpi=200)
    plt.close(fig)
    print("-> bilder/maze_question_en.png, bilder/maze_task_en.png")


if __name__ == "__main__":
    main()
