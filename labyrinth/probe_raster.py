"""
v6: Linearer Probe pro Position (Q, G1, ..., GC). Unabhängig vom eingebauten Auslesen h . F[feld]:
Bei End-Loss-Läufen wurden die Zwischenpositionen nie ausgelesen trainiert, das eingebaute Auslesen kann dort also
"falsch ausgerichtet" sein, obwohl die Information im Gedanken steckt. Der Probe (Linear 768 -> n*n, BCE) wird pro
Position auf eigenen Labyrinthen trainiert und auf den Val-Labyrinthen ausgewertet (kennzahlen + richtung).

  python probe_raster.py laeufe/v6/r8_coconut_v6/letzter.pt [--train 20000] [--epochen 30]
Schreibt probe.csv in den Lauf-Ordner.
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from modell_raster import RasterModell
from raster import lade
from train import geraet
from train_raster import kennzahlen, richtung, zu_torch, ziele_torch


@torch.no_grad()
def zustaende(m, daten, n, C, dev, ziele, bs=500, modus="coconut"):
    """Ausgaben nach ln_f an Q, G1..GC: (N, C+1, D) auf der CPU (Hook auf ln_f; das Raster ruft ln_f nicht auf)."""
    gesammelt, teile = [], []
    hook = m.ln_f.register_forward_hook(lambda mod, inp, out: gesammelt.append(out))
    for s in range(0, len(daten["start"]), bs):
        wand, start, _ = zu_torch(daten, dev, slice(s, s + bs))
        zg = ziele_torch(daten, dev, slice(s, s + bs)) if ziele else None
        gesammelt.clear()
        m(wand, start, n, modus, C, ziele=zg)
        teile.append(torch.cat(gesammelt, 1).float().cpu())
    hook.remove()
    return torch.cat(teile)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--epochen", type=int, default=30)
    p.add_argument("--zufall", action="store_true", help="Kontrolle: gleiche Architektur, untrainierte Gewichte")
    a = p.parse_args()
    dev = geraet()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    n, C, zl = cfg["n"], ck.get("gedanken", 0), cfg.get("ziele", False)
    m = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    if a.zufall:
        torch.manual_seed(0)
        m = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))   # Init wie beim Training, nichts gelernt
    else:
        m.load_state_dict(ck["model"], strict=False)
    m.to(dev).eval()
    modus = cfg["modus"]
    tr = lade(cfg.get("labyrinth_n", n), a.train, cfg.get("d_min", 1), cfg["d_max"], seed=777, variabel=cfg.get("variabel", False), rahmen=n)          # eigene Probe-Trainingsdaten (nicht Train, nicht Val)
    val = lade(cfg.get("labyrinth_n", n), 2000, cfg.get("d_min", 1), cfg["d_max"], seed=123456, variabel=cfg.get("variabel", False), rahmen=n)
    H_tr, H_val = zustaende(m, tr, n, C, dev, zl, modus=modus), zustaende(m, val, n, C, dev, zl, modus=modus)
    y_tr = torch.from_numpy((tr["dist_feld"] >= 0).astype(np.float32))
    zeilen = []
    for k in range(C + 1):
        torch.manual_seed(0)
        lin = torch.nn.Linear(H_tr.shape[2], n * n).to(dev)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
        X, Y = H_tr[:, k].to(dev), y_tr.to(dev)
        for _ in range(a.epochen):
            for idx in torch.randperm(len(X), device=dev).split(512):
                loss = F.binary_cross_entropy_with_logits(lin(X[idx]), Y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            lg = lin(H_val[:, k].to(dev)).cpu()
        e = {**kennzahlen(lg, val), **richtung(lg, val, n)}
        name = "Q" if k == 0 else f"G{k}"
        print(f"{name:>3}  " + " ".join(f"{x}:{v:.2f}" for x, v in e.items()), flush=True)
        zeilen.append({"position": name, **e})
    pfad = os.path.join(os.path.dirname(a.ckpt), "probe_zufall.csv" if a.zufall else "probe.csv")
    with open(pfad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()))
        w.writeheader()
        w.writerows(zeilen)
    print("->", pfad)


if __name__ == "__main__":
    main()
