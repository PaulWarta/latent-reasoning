"""
Was "denken" die Gedanken? Für jeden Gedanken h_i: Skalarprodukt mit jedem Feld-Embedding E[c].
Weil Eingabe- und Ausgabe-Embeddings geteilt sind, ist <h_i, E[c]> genau das Logit, das der Gedanke
dem Feld c geben würde. Softmax über die Felder des Labyrinths -> Heatmap pro Gedanke.

Zwei Auswertungen:
  1. Bild: Heatmap jedes Gedankens über einem Labyrinth (+ Wände, S/Z/X, Front der BFS als Punkte)
  2. Gruppen (wie Zhu et al. Tab. 5): mittleres Skalarprodukt pro Gedanke für
       erreicht   = Entfernung <= i      (schon "besuchte" Felder)
       Front      = Entfernung == i      (genau i Schritte vom Start)
       Weg        = Feld auf dem Weg zum Ziel nach i Schritten
       später     = erreichbar, aber weiter als i
       unerreichbar = anderer Bereich
Gedanke i (1..C) wird mit Entfernung i verglichen.

Aufruf (aus labyrinth/):
    python heatmap.py laeufe/coconut_6x6_s0/letzter.pt --d 6 --gruppen 500
"""
import argparse
import json

import numpy as np
import torch

from daten import VERSION, praefix_laenge
from generator import N_MAX, feld, pos
from modell import baue_modell, vorwaerts


def lade_modell(pfad, dev):
    ck = torch.load(pfad, map_location="cpu")
    cfg = ck["cfg"]
    n_max = max(cfg["groessen"]) if "groessen" in cfg else cfg["n"]
    m = baue_modell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"],
                    n_positions=praefix_laenge(n_max) + cfg["gedanken"] + 8)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), cfg, ck["schritt"]


def lade_val(cfg, n=None):
    if "groessen" in cfg:   # v3-Config
        n = n or max(cfg["groessen"])
        d_test_max = cfg["groessen"][n]["d_test_max"]
    else:
        n, d_test_max = cfg["n"], cfg["d_test_max"]
    name = f"data/maze{n}_v{VERSION}_d1-{d_test_max}_N{cfg['val_anzahl']}_s123456"
    return np.load(name + ".npz"), json.load(open(name + ".json"))


@torch.no_grad()
def gedanken_scores(model, ids, cfg, dev):
    """-> scores (B, C, 64) = <h_i, E[c]>, Logits der Antwort (B, VOCAB)"""
    t = torch.from_numpy(ids.astype(np.int64)).to(dev)
    logits, ged = vorwaerts(model, t, "coconut", cfg["gedanken"])
    E = model.transformer.wte.weight[: N_MAX * N_MAX]          # (64, D) Feld-Embeddings
    return (ged @ E.T).float().cpu().numpy(), logits.float().cpu().numpy()


def entfernungen(bsp):
    """Feld -> BFS-Entfernung vom Start (nur erreichbare Felder)"""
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


def bild(scores_1, logits_1, bsp, cfg, schritt, pfad):
    import matplotlib                  # erst hier laden, damit stoerung.py ohne matplotlib läuft
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n, C = bsp["n"], cfg["gedanken"]
    felder = [feld(z, s) for z in range(n) for s in range(n)]
    dist = entfernungen(bsp)
    spalten = min(C, 4)
    zeilen = int(np.ceil(C / spalten))
    fig, axs = plt.subplots(zeilen, spalten, figsize=(3.2 * spalten, 3.4 * zeilen), squeeze=False)
    for i in range(C):
        ax = axs[i // spalten][i % spalten]
        s = scores_1[i, felder]
        p = np.exp(s - s.max()); p /= p.sum()                   # Softmax über die n*n Felder
        ax.imshow(p.reshape(n, n), cmap="viridis", vmin=0)
        zeichne_waende(ax, bsp)
        for f, d in dist.items():                              # Front der BFS nach i+1 Schritten
            if d == i + 1:
                z, sp = pos(f); ax.plot(sp, z, "o", color="orange", ms=6, mfc="none", mew=2)
        for name, f, c in [("S", bsp["root"], "cyan"), ("Z", bsp["target"], "lime"), ("X", bsp["neg_target"], "red")]:
            z, sp = pos(f); ax.text(sp, z, name, ha="center", va="center", color=c, fontsize=13, weight="bold")
        ax.set_title(f"Gedanke {i + 1}"); ax.set_xticks([]); ax.set_yticks([])
    for j in range(C, zeilen * spalten):
        axs[j // spalten][j % spalten].axis("off")
    antwort = int(np.argmax(logits_1))
    ok = "richtig" if antwort == bsp["target"] else "falsch"
    fig.suptitle(f"Schritt {schritt}, Entfernung S→Z = {bsp['dist']}, Antwort {antwort} ({ok})   "
                 f"orange Kreise = Felder mit Entfernung = Gedankennummer")
    fig.tight_layout()
    fig.savefig(pfad, dpi=110)
    print("Bild ->", pfad)


def gruppen(scores, alle_bsp, cfg):
    C = cfg["gedanken"]
    namen = ["erreicht", "Front", "Weg", "später", "unerreichbar"]
    summe = np.zeros((C, len(namen))); anzahl = np.zeros((C, len(namen)))
    for b, bsp in enumerate(alle_bsp):
        n = bsp["n"]
        dist = entfernungen(bsp)
        weg = {int(k): v[0] for k, v in bsp["neighbor_k"].items()}
        for i in range(C):
            t = i + 1
            for f in (feld(z, s) for z in range(n) for s in range(n)):
                d = dist.get(f)
                grp = []
                if d is None:
                    grp.append(4)
                else:
                    if d <= t: grp.append(0)
                    if d == t: grp.append(1)
                    if d > t: grp.append(3)
                    if weg.get(t) == f: grp.append(2)
                for g in grp:
                    summe[i, g] += scores[b, i, f]; anzahl[i, g] += 1
    mittel = summe / np.maximum(anzahl, 1)
    print("\nMittleres Skalarprodukt <Gedanke, Feld-Embedding> (wie Zhu et al. Tab. 5)")
    print("Gedanke  " + "".join(f"{nm:>14}" for nm in namen))
    for i in range(C):
        print(f"{i + 1:>7}  " + "".join(f"{mittel[i, g]:>14.2f}" if anzahl[i, g] else f"{'–':>14}" for g in range(len(namen))))
    return mittel, namen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--d", type=int, default=6, help="Bild für ein Beispiel mit dieser Entfernung")
    ap.add_argument("--nr", type=int, default=0, help="das wievielte Beispiel mit dieser Entfernung")
    ap.add_argument("--gruppen", type=int, default=500, help="so viele Val-Beispiele für die Gruppen (0 = aus)")
    ap.add_argument("--geraet", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.geraet)

    model, cfg, schritt = lade_modell(args.checkpoint, dev)
    assert cfg["modus"] == "coconut", "Heatmaps gibt es nur für den Coconut-Modus (andere haben keine Gedanken)"
    val, alle = lade_val(cfg)

    kandidaten = [i for i, b in enumerate(alle) if b["dist"] == args.d]
    k = kandidaten[args.nr]
    sc, lg = gedanken_scores(model, val["ids"][k:k + 1], cfg, dev)
    ordner = args.checkpoint.rsplit("/", 1)[0]
    bild(sc[0], lg[0], alle[k], cfg, schritt, f"{ordner}/heatmap_s{schritt}_d{args.d}_nr{args.nr}.png")

    if args.gruppen:
        m = min(args.gruppen, len(alle))
        teile = [gedanken_scores(model, val["ids"][s:min(s + 100, m)], cfg, dev)[0] for s in range(0, m, 100)]
        mittel, namen = gruppen(np.concatenate(teile), alle[:m], cfg)
        np.savetxt(f"{ordner}/gruppen_s{schritt}.csv", mittel, delimiter=",", header=",".join(namen), fmt="%.4f")


if __name__ == "__main__":
    main()
