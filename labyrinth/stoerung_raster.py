"""
v6-Störungstest: Benutzt Coconut seine Gedanken? Ausgelesen wird an der letzten Position (nach Gedanke C).

Arten (betreffen ALLE Gedanken, bevor sie eingespeist werden):
  normal      keine Störung
  null        Gedanke = 0 (nur noch Schritt-Embedding)
  rauschen    Zufallsvektor mit gleicher Norm
  mittel      Mittelwert der Gedanken über alle Labyrinthe (je Gedanken-Nummer) -> "typischer" Gedanke ohne Bezug
  vertauscht  saubere Gedanken eines ANDEREN Labyrinths (sauberster Test: echte Gedanken, falscher Inhalt)
Zusätzlich "nur_Gk": nur Gedanke k vertauscht, alle anderen echt -> welcher Gedanke trägt?
Referenz "Q": Auslesen an Q (vor allen Gedanken).

  python stoerung_raster.py laeufe/v6/r8_coconut_any_v6/letzter.pt [--C 8]
Schreibt stoerung.csv in den Lauf-Ordner.
"""
import argparse
import csv
import os

import numpy as np
import torch

from modell_raster import RasterModell
from raster import lade
from train import geraet
from train_raster import kennzahlen, zu_torch, ziele_torch


@torch.no_grad()
def lauf(m, val, n, C, dev, art, bs=500, k_einzeln=None, ziele=False):
    g = torch.Generator().manual_seed(0)
    teile = []
    for s in range(0, len(val["start"]), bs):
        wand, start, _ = zu_torch(val, dev, slice(s, s + bs))
        B = wand.shape[0]
        zg = ziele_torch(val, dev, slice(s, s + bs)) if ziele else None
        _, sauber = m(wand, start, n, "coconut", C, ziele=zg)                  # (B, C, D) echte Gedanken
        perm = (torch.arange(B) + 1) % B                             # Labyrinth i bekommt Gedanken von i+1
        mittel = sauber.mean(0, keepdim=True)

        def stoer(k, h):
            if art == "null":
                return torch.zeros_like(h)
            if art == "rauschen":
                r = torch.randn(h.shape, generator=g).to(dev)
                return r / r.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True)
            if art == "mittel":
                return mittel[:, k:k + 1].expand_as(h)
            if art == "vertauscht" or (art == "einzeln" and k == k_einzeln):
                return sauber[perm, k:k + 1]
            return h

        lg, _ = m(wand, start, n, "coconut", C, stoerung=None if art == "normal" else stoer, ziele=zg)
        teile.append(lg.float().cpu())
    return torch.cat(teile)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--C", type=int, default=None)
    a = p.parse_args()
    dev = geraet()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    assert cfg["modus"] == "coconut"
    n, C = cfg["n"], (a.C if a.C is not None else ck.get("gedanken", 0))
    m = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    m.load_state_dict(ck["model"], strict=False)
    m.to(dev).eval()
    val = lade(cfg.get("labyrinth_n", n), 2000, cfg.get("d_min", 1), cfg["d_max"], seed=123456, variabel=cfg.get("variabel", False), rahmen=n)

    zl = cfg.get("ziele", False)
    zeilen = []
    normal = lauf(m, val, n, C, dev, "normal", ziele=zl)
    for name, lg in [("Q (vor Gedanken)", normal[:, 0]), ("normal", normal[:, -1])]:
        zeilen.append({"art": name, **kennzahlen(lg, val)})
    for art in ["null", "rauschen", "mittel", "vertauscht"]:
        zeilen.append({"art": art, **kennzahlen(lauf(m, val, n, C, dev, art, ziele=zl)[:, -1], val)})
    for k in range(C):
        zeilen.append({"art": f"nur_G{k + 1}", **kennzahlen(lauf(m, val, n, C, dev, "einzeln", k_einzeln=k, ziele=zl)[:, -1], val)})
    for z in zeilen:
        print(f"{z['art']:>17}  " + " ".join(f"{x}:{v:.2f}" for x, v in z.items() if x != "art"), flush=True)
    pfad = os.path.join(os.path.dirname(a.ckpt), "stoerung.csv")
    with open(pfad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()))
        w.writeheader()
        w.writerows(zeilen)
    print("->", pfad)


if __name__ == "__main__":
    main()
