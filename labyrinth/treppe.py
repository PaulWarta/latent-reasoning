"""
v6: Was weiß das Modell nach jedem Gedanken? Liest an Q und nach jedem Gedanken die erreichbare Menge aus
(Score = h . F[feld]) und wertet pro Entfernungs-Gruppe aus. Eine "Treppe" (weiter entfernte Felder werden
mit jedem Gedanken richtig) wäre der Beleg für einen wiederholten Suchschritt.

  python treppe.py laeufe/v6/r8_coconut_any_v6/letzter.pt [--C 8] [--anzahl 2000]
Schreibt treppe.csv in den Lauf-Ordner.
"""
import argparse
import csv
import os

import torch

from modell_raster import RasterModell
from raster import lade
from train import geraet
from train_raster import kennzahlen, richtung, vorhersagen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--C", type=int, default=None, help="Anzahl Gedanken (Standard: aus dem Checkpoint)")
    p.add_argument("--anzahl", type=int, default=2000)
    a = p.parse_args()
    dev = geraet()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    C = a.C if a.C is not None else ck.get("gedanken", 0)
    m = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    m.load_state_dict(ck["model"], strict=False)   # strict=False: ältere Checkpoints ohne g_skala
    m.to(dev)
    val = lade(cfg.get("labyrinth_n", cfg["n"]), a.anzahl, cfg.get("d_min", 1), cfg["d_max"], seed=123456, variabel=cfg.get("variabel", False), rahmen=cfg["n"])
    lg = vorhersagen(m, val, cfg["n"], cfg["modus"], C, dev, ziele=cfg.get("ziele", False))
    zeilen = []
    for k in range(lg.shape[1]):
        e = {**kennzahlen(lg[:, k], val), **richtung(lg[:, k], val, cfg["n"])}   # richtung: Weg S->Z vs. Seitenäste
        name = "Q" if k == 0 else f"G{k}"
        print(f"{name:>3}  " + " ".join(f"{x}:{v:.2f}" for x, v in e.items()))
        zeilen.append({"position": name, **e})
    pfad = os.path.join(os.path.dirname(a.ckpt), "treppe.csv")
    with open(pfad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()))
        w.writeheader()
        w.writerows(zeilen)
    print("->", pfad)


if __name__ == "__main__":
    main()
