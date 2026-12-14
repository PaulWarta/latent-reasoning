"""
Störungsexperiment: Braucht das Coconut-Modell seine Gedanken?
Jeder Gedanke wird vor dem Einspeisen ersetzt durch
  normal     : nichts geändert
  null       : Nullvektor
  rauschen   : Zufallsvektor mit gleicher Länge
  mittel     : Durchschnitt aller Gedanken im Batch an dieser Stelle (beispielspezifische Info weg)
  vertauscht : Gedanken eines ANDEREN Labyrinths aus dem Batch
Wenn die Accuracy bei den Störungen kaum fällt, ignoriert das Modell seine Gedanken.

Aufruf (aus labyrinth/):   python stoerung.py laeufe/coconut_v3_s0/letzter.pt
"""
import argparse
import math

import numpy as np
import torch

from heatmap import lade_modell, lade_val
from modell import vorwaerts


def mache_stoerung(art, gen):
    if art == "normal":
        return None
    def f(i, h):                                        # h: (B, 1, D)
        if art == "null":
            return torch.zeros_like(h)
        if art == "rauschen":
            r = torch.randn(h.shape, generator=gen, device="cpu").to(h.device)
            return r / r.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True)
        if art == "mittel":
            return h.mean(dim=0, keepdim=True).expand_as(h)
        if art == "vertauscht":
            return torch.roll(h, shifts=1, dims=0)
        raise ValueError(art)
    return f


@torch.no_grad()
def acc_pro_d(model, daten, cfg, dev, stoerung, bs=250):
    m = len(daten["dist"])
    richtig = np.zeros(m, dtype=bool)
    for s in range(0, m, bs):
        ids = torch.from_numpy(daten["ids"][s:s + bs].astype(np.int64)).to(dev)
        tgt = torch.from_numpy(daten["target"][s:s + bs]).to(dev)
        neg = torch.from_numpy(daten["neg"][s:s + bs]).to(dev)
        logits, _ = vorwaerts(model, ids, "coconut", cfg["gedanken"], stoerung=stoerung,
                              mit_a=cfg.get("antwort_token", True))
        richtig[s:s + bs] = (logits.gather(1, tgt[:, None]) > logits.gather(1, neg[:, None])).squeeze(1).cpu().numpy()
    return richtig.mean(), {int(d): richtig[daten["dist"] == d].mean() for d in np.unique(daten["dist"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--geraet", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.geraet)
    model, cfg, schritt = lade_modell(args.checkpoint, dev)
    assert cfg["modus"] == "coconut"
    gen = torch.Generator().manual_seed(0)
    ordner = args.checkpoint.rsplit("/", 1)[0]
    zeilen = []
    for n in sorted(cfg["groessen"]):
        val, _ = lade_val(cfg, n)
        print(f"\n{n}x{n} (Schritt {schritt}), Accuracy pro Entfernung:")
        ds = sorted(np.unique(val["dist"]))
        print(f"{'Störung':<11} {'gesamt':>7} " + " ".join(f"{'d' + str(d):>5}" for d in ds))
        for art in ["normal", "null", "rauschen", "mittel", "vertauscht"]:
            ges, pro = acc_pro_d(model, val, cfg, dev, mache_stoerung(art, gen))
            print(f"{art:<11} {ges:>7.3f} " + " ".join(f"{pro[d]:>5.2f}" for d in ds), flush=True)
            zeilen.append([n, art, ges] + [pro[d] for d in ds])
    with open(f"{ordner}/stoerung_s{schritt}.csv", "w") as f:
        for z in zeilen:
            f.write(",".join(str(x) for x in z) + "\n")
    print(f"\n-> {ordner}/stoerung_s{schritt}.csv")


if __name__ == "__main__":
    main()
