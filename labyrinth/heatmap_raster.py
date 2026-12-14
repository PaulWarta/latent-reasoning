"""
v6-Heatmap: Was hält das Modell an Q und nach jedem Gedanken für erreichbar?
Auslesen wie im Training: Score(Feld) = h . F[feld] + b, gezeigt als Wahrscheinlichkeit sigmoid(Score).

Pro Beispiel eine Zeile: links das Labyrinth (Wände, S, Z, X, wahre erreichbare Menge grün, Zahl = BFS-Entfernung),
dann eine Karte pro Position (Q, G1, ..., GC). Rot umrandet = falsch vorhergesagt.

  python heatmap_raster.py laeufe/v6/r8_coconut_any_v6/letzter.pt [--anzahl 4] [--C 8] [--seed 0] [--min_e 10] [--auswahl verbessert]
--auswahl verbessert: nur Beispiele, bei denen die Gedanken >= 6 Felder korrigieren (sonst zufällig).
--min_e: nur Beispiele, deren erreichbarer Bereich mindestens so weit reicht (interessanter: lange Wege).
Schreibt heatmap.png in den Lauf-Ordner.
"""
import argparse
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from modell_raster import RasterModell  # noqa: E402
from raster import RICHTUNGEN, lade  # noqa: E402
from train import geraet  # noqa: E402
from train_raster import vorhersagen  # noqa: E402


def waende(ax, wand, n):
    for f in range(n * n):
        z, s = divmod(f, n)
        for bit, (dz, ds) in enumerate(RICHTUNGEN):
            if wand[f] >> bit & 1:
                continue                     # offen
            if (dz, ds) == (0, 1):
                ax.plot([s + 1, s + 1], [z, z + 1], "k", lw=1.5)
            elif (dz, ds) == (1, 0):
                ax.plot([s, s + 1], [z + 1, z + 1], "k", lw=1.5)
            elif (dz, ds) == (-1, 0) and z == 0:
                ax.plot([s, s + 1], [0, 0], "k", lw=1.5)
            elif (dz, ds) == (0, -1) and s == 0:
                ax.plot([0, 0], [z, z + 1], "k", lw=1.5)


EN = False


def markiere(ax, val, i, n):
    for name, f, c in [("S", val["start"][i], "blue"), ("T" if EN else "Z", val["ziel"][i], "green"), ("X", val["gegen"][i], "red")]:
        z, s = divmod(int(f), n)
        ax.text(s + .5, z + .5, name, ha="center", va="center", fontsize=10, color=c, weight="bold")


def rahmen(ax, n, titel):
    ax.set_xlim(-.05, n + .05); ax.set_ylim(n + .05, -.05); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(titel, fontsize=9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--anzahl", type=int, default=4)
    p.add_argument("--C", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min_e", type=int, default=10)
    p.add_argument("--auswahl", choices=["zufall", "verbessert"], default="zufall")
    p.add_argument("--out", default=None)
    p.add_argument("--en", action="store_true", help="englische Beschriftung, ohne Laufnamen (für Folien)")
    a = p.parse_args()
    global EN
    EN = a.en
    dev = geraet()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    n, C = cfg["n"], (a.C if a.C is not None else ck.get("gedanken", 0))
    m = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    m.load_state_dict(ck["model"], strict=False)
    m.to(dev)
    val = lade(cfg.get("labyrinth_n", n), 2000, cfg.get("d_min", 1), cfg["d_max"], seed=123456, variabel=cfg.get("variabel", False), rahmen=n)
    lg = vorhersagen(m, val, n, cfg["modus"], C, dev, ziele=cfg.get("ziele", False))                       # (2000, C+1, n*n)
    fehler = ((lg > 0) != torch.from_numpy(val["dist_feld"] >= 0)[:, None]).sum(2).numpy()
    print("Fehler pro Labyrinth (Mittel) an Q, G1, ...:", fehler.mean(0).round(2))
    ok = val["dist_feld"].max(1) >= a.min_e
    if a.auswahl == "verbessert":                 # Gedanken korrigieren viel: >= 6 Felder weniger falsch als an Q
        ok &= fehler[:, 0] - fehler[:, -1] >= 6
    kandidaten = np.nonzero(ok)[0]
    print(f"{len(kandidaten)} Kandidaten ({a.auswahl})")
    wahl = np.random.default_rng(a.seed).choice(kandidaten, a.anzahl, replace=False)
    teil = {k: v[wahl] for k, v in val.items()}
    prob = torch.sigmoid(lg[wahl]).numpy()                                   # (anzahl, C+1, n*n)
    K = prob.shape[1]

    fig, axes = plt.subplots(a.anzahl, K + 1, figsize=(1.9 * (K + 1), 2.0 * a.anzahl), squeeze=False)
    for r in range(a.anzahl):
        dist = teil["dist_feld"][r]
        erreich = (dist >= 0).reshape(n, n)
        ax = axes[r, 0]
        ax.imshow(erreich, cmap="Greens", vmin=0, vmax=2.5, extent=(0, n, n, 0))
        for f in range(n * n):
            if dist[f] > 0:
                ax.text(f % n + .5, f // n + .8, str(dist[f]), ha="center", fontsize=5, color="gray")
        waende(ax, teil["wand"][r], n)
        markiere(ax, teil, r, n)
        rahmen(ax, n, f"Maze (max. distance {dist.max()})" if EN else f"Labyrinth (max. Entf. {dist.max()})")
        for k in range(K):
            ax = axes[r, k + 1]
            pk = prob[r, k].reshape(n, n)
            ax.imshow(pk, cmap="viridis", vmin=0, vmax=1, extent=(0, n, n, 0))
            falsch = (pk > 0.5) != erreich
            for z, s in zip(*np.nonzero(falsch)):
                ax.add_patch(plt.Rectangle((s + .05, z + .05), .9, .9, fill=False, ec="red", lw=1))
            waende(ax, teil["wand"][r], n)
            markiere(ax, teil, r, n)
            if EN:
                rahmen(ax, n, ("Before thoughts" if k == 0 else f"Thought {k}") + f"  ({int(falsch.sum())} wrong)")
            else:
                rahmen(ax, n, ("Q" if k == 0 else f"Gedanke {k}") + f"  ({int(falsch.sum())} falsch)")
    if EN:
        fig.suptitle("P(reachable) read out after each step  (yellow = 1, purple = 0, red box = wrong;  S = start, T = target, X = decoy)", fontsize=10)
    else:
        fig.suptitle(f"{cfg['name']}: P(erreichbar) nach jeder Position (gelb = 1, lila = 0, rot = falsch)", fontsize=10)
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "heatmap.png")
    fig.savefig(out, dpi=200 if EN else 110)
    print("->", out)


if __name__ == "__main__":
    main()
