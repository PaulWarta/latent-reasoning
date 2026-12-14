"""
Kontroll-Strategien ohne neuronales Netz, auf denselben Validierungsdaten wie die Modelle.

  tokens  : kennt NUR die Tokens von Start und den zwei Zielen, keine einzige Kante. Für jede Kombination
            wird in den Trainingsdaten gezählt, welches Ziel häufiger erreichbar war (Bayes-optimal geschätzt).
            Misst, wie viel die Namen allein verraten (v3: Feldnummer = Lage -> Geometrie-Leck; v4 sollte 50 % sein).
  k-Hop   : schlägt Wege bis Länge 2k exakt nach, sonst Raten (was ein flaches Modell mit wenigen Schritten schafft).

Aufruf:  python baselines.py --version 4
"""
import argparse
import collections
import json

import numpy as np

from daten import lade, name_fuer


def einzel(ids):
    return ids[..., 0] if ids.ndim == 3 else ids     # v5: Spalte 0 = Token


def token_baseline(train, val):
    zaehler = collections.defaultdict(lambda: [0, 0])
    ti, vi = einzel(train["ids"]), einzel(val["ids"])
    s, a, b = ti[:, -1], ti[:, -4], ti[:, -3]
    for si, ai, bi, t in zip(s, a, b, train["target"]):
        lo, hi = min(ai, bi), max(ai, bi)
        zaehler[(si, lo, hi)][int(t == lo)] += 1
    s, a, b = vi[:, -1], vi[:, -4], vi[:, -3]
    r = []
    for si, ai, bi, t in zip(s, a, b, val["target"]):
        lo, hi = min(ai, bi), max(ai, bi)
        c = zaehler.get((si, lo, hi))
        if c is None or c[0] == c[1]:
            r.append(0.5)
        else:
            r.append(float((c[1] > c[0]) == (t == lo)))
    return np.array(r)


def pro_d(r, dist):
    return " ".join(f"d{d}:{r[dist == d].mean():.2f}" for d in np.unique(dist))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=5)
    args = ap.parse_args()
    v = args.version
    for n, d_train, d_test, n_train in [(4, 6, 6, 100000), (6, 8, 10, 200000)]:
        train = lade(n, n_train, 1, d_train, 0, version=v)
        val = lade(n, 2000, 1, d_test, 123456, version=v)
        print(f"\n== {n}x{n}, Daten v{v}")
        r = token_baseline(train, val)
        print(f"nur Tokens (keine Kanten): {r.mean():.3f} | {pro_d(r, val['dist'])}")
        for k in [1, 2, 3]:
            r = np.where(val["dist"] <= 2 * k, 1.0, 0.5)
            print(f"Wege bis {2 * k} exakt, sonst raten: {r.mean():.3f} | {pro_d(r, val['dist'])}")


if __name__ == "__main__":
    main()
