"""
Verallgemeinerungstest (v6): Wie schneidet ein Modell auf schwereren Labyrinthen ab als im Training?
  A: größere Labyrinthe (z. B. 10x10, 12x12 im 12x12-Raster; Training nur 8x8)       --labyrinthe 8 10 12
  B: größere erreichbare Mengen (Training nur <= 25 Felder, Test alle Größen 3..61)   Gruppen nach Mengengröße
Pro Testset:
  - Selbststopp (falls ponder): Stopp am Median der Stopp-Verteilung, Gedanken nach Mengengröße
  - feste Gedankenzahl k (Auslesen an Position k): Genauigkeit gesamt und nach Entfernung
Ausgabe: Tabelle + verallgemeinerung.csv im Lauf-Ordner.

  python verallgemeinerung.py laeufe/v6/ga_p16b_coconut_v6/letzter.pt --labyrinthe 8 10 12
  python verallgemeinerung.py laeufe/v6/vb_p16b_coconut_v6/letzter.pt
"""
import argparse
import csv
import os

import numpy as np
import torch

from modell_raster import RasterModell
from raster import lade
from train import geraet
from train_raster import stopp_verteilung, zu_torch

ENTF = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 200)]
MENGE = [(1, 10), (11, 25), (26, 45), (46, 64), (65, 100), (101, 144)]


def kennzahlen(lg, dist):
    """lg: (N, R) Logits, dist: (N, R) BFS-Entfernung (-1 = unerreichbar)"""
    erreich = dist >= 0
    richtig = (lg > 0) == erreich
    erg = {"bal": 0.5 * (richtig[erreich].float().mean() + richtig[~erreich].float().mean()).item(),
           "exakt": richtig.all(1).float().mean().item()}
    for a, b in ENTF:
        m = (dist >= a) & (dist <= b)
        if m.sum() >= 20:
            erg[f"e{a}" if a == b else f"e{a}-{b}"] = richtig[m].float().mean().item()
    return erg


@torch.no_grad()
def auswerten(m, daten, n, C, modus, ponder, dev, bs=250):
    lgs, ps = [], []
    for s in range(0, len(daten["start"]), bs):
        w, st, _ = zu_torch(daten, dev, slice(s, s + bs))
        lg, _ = m(w, st, n, modus, C)
        lgs.append(lg.float().cpu())
        if ponder:
            ps.append(stopp_verteilung(m.halt(m.letzte_h)).cpu())
    return torch.cat(lgs), (torch.cat(ps) if ponder else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--labyrinthe", type=int, nargs="*", help="Labyrinthgrößen (Standard: wie im Training)")
    p.add_argument("--anzahl", type=int, default=2000)
    p.add_argument("--k", type=int, nargs="*", default=[0, 2, 4, 8, 16], help="feste Gedankenzahlen")
    a = p.parse_args()
    dev = geraet()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    n, modus, ponder = cfg["n"], cfg["modus"], cfg.get("ponder", False)
    C = 0 if modus == "ohne" else int(ck.get("gedanken", 0))
    m = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    m.load_state_dict(ck["model"], strict=False)
    m.uhr.fill_(bool(cfg.get("uhr", True)))
    m.to(dev).eval()
    zeilen = []
    for lab in a.labyrinthe or [cfg.get("labyrinth_n", n)]:
        daten = lade(lab, a.anzahl, 1, 3, seed=424242, variabel=True, rahmen=n)   # eigener Test-Seed
        dist = torch.from_numpy(daten["dist_feld"].astype(np.int64))
        groesse = (dist >= 0).sum(1)
        lg, p_st = auswerten(m, daten, n, C, modus, ponder, dev)
        print(f"\n=== {os.path.dirname(a.ckpt)} | Labyrinth {lab}x{lab} im {n}x{n}-Raster | {len(dist)} Labyrinthe, "
              f"erreichbar {groesse.min()}-{groesse.max()} (Median {groesse.median()}), Entfernung bis {dist.max()}")
        varianten = []
        if ponder:
            stopp = (p_st.cumsum(1) >= 0.5).float().argmax(1)
            varianten.append(("Selbststopp", lg[torch.arange(len(lg)), stopp], stopp))
        for k in a.k:
            if k <= C:
                varianten.append((f"fest {k}", lg[:, k], None))
        for name, l, stopp in varianten:
            erg = kennzahlen(l, dist)
            zeile = {"labyrinth": lab, "variante": name, **erg}
            for g_a, g_b in MENGE:
                sel = (groesse >= g_a) & (groesse <= g_b)
                if sel.sum() >= 20:
                    rr = ((l[sel] > 0) == (dist[sel] >= 0))
                    er = dist[sel] >= 0
                    zeile[f"bal_m{g_a}-{g_b}"] = 0.5 * (rr[er].float().mean() + rr[~er].float().mean()).item()
                    if stopp is not None:
                        zeile[f"gedanken_m{g_a}-{g_b}"] = stopp[sel].float().mean().item()
            if stopp is not None:
                zeile["gedanken"] = stopp.float().mean().item()
            zeilen.append(zeile)
            print(f"{name:12s} " + " ".join(f"{k}:{v:.2f}" for k, v in zeile.items() if k not in ("labyrinth", "variante")))
    pfad = os.path.join(os.path.dirname(a.ckpt), "verallgemeinerung.csv")
    felder = sorted({k for z in zeilen for k in z}, key=lambda k: (k not in ("labyrinth", "variante"), k))
    with open(pfad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=felder)
        w.writeheader()
        w.writerows(zeilen)
    print(f"-> {pfad}")


if __name__ == "__main__":
    main()
