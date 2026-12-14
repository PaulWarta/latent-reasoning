"""
Was "denken" die Gedanken? Für jeden Gedanken h_i: Skalarprodukt mit jedem Symbol-Embedding E[c].
Weil Eingabe- und Ausgabe-Embeddings geteilt sind, ist <h_i, E[c]> das Logit, das der Gedanke dem Symbol c gibt.
Ab Daten v4 haben die Felder pro Labyrinth zufällige Namen; über perm[feld] = Symbol wird zurück aufs Raster abgebildet.

  1. Bild: Heatmap jedes Gedankens über dem Labyrinth (Softmax über die n*n Felder) für mehrere Beispiele
  2. Gruppen (wie Zhu et al. Tab. 5), mittleres Skalarprodukt pro Gedanke i (verglichen mit Entfernung i):
       erreicht     = Entfernung <= i (ohne Ziel)
       Front        = Entfernung == i (ohne Ziel)
       Weg          = Feld auf dem Weg zum Ziel nach i Schritten (ohne Ziel)
       später       = erreichbar, aber weiter als i (ohne Ziel)
       unerreichbar = anderer Bereich (ohne Gegen-Ziel)
       Ziel / Gegen-Ziel = die beiden Felder aus der Frage (stehen im Prompt, daher getrennt)

Aufruf (aus labyrinth/):
    python heatmap.py laeufe/coconut_v4_s0/letzter.pt --d 4 --gruppen 1000
"""
import argparse
import json

import numpy as np
import torch

from daten import name_fuer, praefix_laenge
from generator import feld, pos
from modell import baue_modell, vorwaerts

GRUPPEN = ["erreicht", "Front", "Weg", "später", "unerreichbar", "Ziel", "Gegen-Ziel"]


def lade_modell(pfad, dev):
    ck = torch.load(pfad, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    n_max = max(cfg["groessen"]) if "groessen" in cfg else cfg["n"]
    n_pos = cfg.get("n_positions", praefix_laenge(n_max, cfg.get("daten_version", 3)) + cfg["gedanken"] + 8)
    m = baue_modell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_positions=n_pos)
    m.load_state_dict(ck["model"])
    cfg = dict(cfg, gedanken=ck.get("gedanken", cfg["gedanken"]))   # Gedanken-Curriculum: C der letzten Stufe
    return m.to(dev).eval(), cfg, ck["schritt"]


def lade_val(cfg, n=None):
    if "groessen" in cfg:
        n = n or max(cfg["groessen"])
        d_test_max = cfg["groessen"][n]["d_test_max"]
    else:
        n, d_test_max = cfg["n"], cfg["d_test_max"]
    version = cfg.get("daten_version", 3 if "groessen" in cfg else 2)
    name = "data/" + name_fuer(n, cfg["val_anzahl"], 1, d_test_max, 123456, version)
    z = np.load(name + ".npz")
    val = {k: z[k] for k in z.files}
    bsp = json.load(open(name + ".json"))
    if "perm" not in val:
        val["perm"] = np.tile(np.arange(64), (len(bsp), 1))
    for b, p in zip(bsp, val["perm"]):
        b.setdefault("perm", [int(x) for x in p])
    return val, bsp


@torch.no_grad()
def gedanken_scores(model, ids, cfg, dev):
    """-> scores (B, C, 64) = <h_i, E[symbol]>, Logits der Antwort (B, VOCAB)"""
    t = torch.from_numpy(ids.astype(np.int64)).to(dev)
    logits, ged = vorwaerts(model, t, "coconut", cfg["gedanken"], mit_a=cfg.get("antwort_token", True))
    E = model.transformer.wte.weight[:64]
    return (ged @ E.T).float().cpu().numpy(), logits.float().cpu().numpy()


def entfernungen(bsp):
    return {f: int(k) for k, felder in bsp["reachable_k"].items() for f in felder}


def zeichne_waende(ax, bsp):
    n = bsp["n"]
    offen = {tuple(sorted(e)) for e in bsp["edges"]}
    for z in range(n):
        for s in range(n):
            f = feld(z, s)
            if s + 1 < n and tuple(sorted((f, feld(z, s + 1)))) not in offen:
                ax.plot([s + .5, s + .5], [z - .5, z + .5], "w", lw=2.5)
            if z + 1 < n and tuple(sorted((f, feld(z + 1, s)))) not in offen:
                ax.plot([s - .5, s + .5], [z + .5, z + .5], "w", lw=2.5)


def richtig(logits_1, bsp):
    p = bsp["perm"]
    return logits_1[p[bsp["target"]]] > logits_1[p[bsp["neg_target"]]]


def bild(liste, cfg, schritt, pfad):
    """liste = [(scores_1 (C,64), logits_1, bsp), ...] -> eine Zeile pro Beispiel"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = cfg["gedanken"]
    fig, axs = plt.subplots(len(liste), C, figsize=(2.2 * C, 2.4 * len(liste)), squeeze=False)
    for r, (sc, lg, bsp) in enumerate(liste):
        n, perm = bsp["n"], bsp["perm"]
        felder = [feld(z, s) for z in range(n) for s in range(n)]
        dist = entfernungen(bsp)
        for i in range(C):
            ax = axs[r][i]
            s = sc[i, [perm[f] for f in felder]]
            p = np.exp(s - s.max()); p /= p.sum()
            ax.imshow(p.reshape(n, n), cmap="viridis", vmin=0)
            zeichne_waende(ax, bsp)
            for f, d in dist.items():
                if d == i + 1:
                    z, sp = pos(f); ax.plot(sp, z, "o", color="orange", ms=5, mfc="none", mew=1.5)
            for name, f, c in [("S", bsp["root"], "cyan"), ("Z", bsp["target"], "lime"), ("X", bsp["neg_target"], "red")]:
                z, sp = pos(f); ax.text(sp, z, name, ha="center", va="center", color=c, fontsize=10, weight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Gedanke {i + 1}", fontsize=9)
        axs[r][0].set_ylabel(f"d={bsp['dist']}, {'richtig' if richtig(lg, bsp) else 'falsch'}", fontsize=9)
    fig.suptitle(f"Schritt {schritt} – Softmax über die Felder von <Gedanke, Feld-Embedding>; "
                 f"orange = Felder mit Entfernung = Gedankennummer", fontsize=10)
    fig.tight_layout()
    fig.savefig(pfad, dpi=110)
    print("Bild ->", pfad)


def gruppen(scores, alle_bsp, cfg):
    C = cfg["gedanken"]
    summe = np.zeros((C, len(GRUPPEN))); anzahl = np.zeros((C, len(GRUPPEN)))
    for b, bsp in enumerate(alle_bsp):
        n, perm = bsp["n"], bsp["perm"]
        dist = entfernungen(bsp)
        weg = {int(k): v[0] for k, v in bsp["neighbor_k"].items()}
        Z, X = bsp["target"], bsp["neg_target"]
        for i in range(C):
            t = i + 1
            for f in (feld(z, s) for z in range(n) for s in range(n)):
                d = dist.get(f)
                if f == Z:
                    grp = [5]
                elif f == X:
                    grp = [6]
                elif d is None:
                    grp = [4]
                else:
                    grp = ([0] if d <= t else []) + ([1] if d == t else []) + ([3] if d > t else []) \
                          + ([2] if weg.get(t) == f else [])
                for g in grp:
                    summe[i, g] += scores[b, i, perm[f]]; anzahl[i, g] += 1
    mittel = summe / np.maximum(anzahl, 1)
    print("\nMittleres Skalarprodukt <Gedanke, Feld-Embedding> (wie Zhu et al. Tab. 5)")
    print("Gedanke " + "".join(f"{nm:>13}" for nm in GRUPPEN))
    for i in range(C):
        print(f"{i + 1:>7} " + "".join(f"{mittel[i, g]:>13.2f}" if anzahl[i, g] else f"{'–':>13}" for g in range(len(GRUPPEN))))
    return mittel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--n", type=int, default=None, help="Labyrinthgröße (Standard: die größte)")
    ap.add_argument("--d", type=int, default=4, help="Bilder für Beispiele mit dieser Entfernung")
    ap.add_argument("--anzahl", type=int, default=4, help="so viele Beispiele im Bild (die ersten richtig beantworteten)")
    ap.add_argument("--gruppen", type=int, default=1000, help="so viele Val-Beispiele für die Gruppen (0 = aus)")
    ap.add_argument("--geraet", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.geraet)

    model, cfg, schritt = lade_modell(args.checkpoint, dev)
    assert cfg["modus"] == "coconut", "Heatmaps gibt es nur im Coconut-Modus"
    val, alle = lade_val(cfg, args.n)
    ordner = args.checkpoint.rsplit("/", 1)[0]
    n = alle[0]["n"]

    liste = []
    for k in [i for i, b in enumerate(alle) if b["dist"] == args.d]:
        sc, lg = gedanken_scores(model, val["ids"][k:k + 1], cfg, dev)
        if richtig(lg[0], alle[k]):
            liste.append((sc[0], lg[0], alle[k]))
        if len(liste) == args.anzahl:
            break
    if liste:
        bild(liste, cfg, schritt, f"{ordner}/heatmap_s{schritt}_{n}x{n}_d{args.d}.png")

    if args.gruppen:
        m = min(args.gruppen, len(alle))
        teile = [gedanken_scores(model, val["ids"][s:min(s + 100, m)], cfg, dev)[0] for s in range(0, m, 100)]
        mittel = gruppen(np.concatenate(teile), alle[:m], cfg)
        np.savetxt(f"{ordner}/gruppen_s{schritt}_{n}x{n}.csv", mittel, delimiter=",", header=",".join(GRUPPEN), fmt="%.4f")


if __name__ == "__main__":
    main()
