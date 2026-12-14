"""
v6: Labyrinth als RASTER statt als Kantenliste, Ziel = erreichbare Menge statt 1 Bit.

Eingabe: eine Position pro Feld (n*n Positionen, Zeilen-major). Pro Feld:
  wand   = 4 Bits, welche Seiten offen sind (Bit 0 oben, 1 rechts, 2 unten, 3 links) -> 16 Typen
  dazu im Modell: Feld-Embedding (2D-Position) + Zeilen- + Spalten-Embedding, Start-Markierung am Start-Feld.
Ziel:  für jedes Feld "vom Start erreichbar ja/nein" (dist_feld >= 0). Nie ein Weg oder Zwischenschritt.
Zum Vergleich mit v5 bleibt die Z/X-Frage erhalten (ziel, gegen, dist aus generator.ein_beispiel).

Gespeichert (alle Indizes lokal: zeile * n + spalte):
  wand (N, n*n) int8, start (N,), dist_feld (N, n*n) int8 (BFS-Entfernung zu S, -1 = unerreichbar),
  ziel, gegen, dist (N,)
"""
import os
import random

import numpy as np

import generator
from generator import ein_beispiel, pos

RICHTUNGEN = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # oben, rechts, unten, links


def id_breite(n):
    """Feld-IDs im Generator: zeile * N_MAX + spalte. Für n <= 8 bleibt N_MAX = 8 (alte Daten bitgleich),
    größere Labyrinthe (Verallgemeinerungstest) brauchen breitere IDs."""
    generator.N_MAX = 8 if n <= 8 else 16


def kodiere(b, n, R=None, oz=0, os_=0):
    """R = Rastergröße (Rahmen). Das n x n Labyrinth liegt bei Versatz (oz, os_) im R x R Raster;
    Felder außerhalb haben keine offenen Seiten und sind unerreichbar. R = n: wie bisher."""
    R = R or n
    N_MAX = generator.N_MAX
    offen = {(min(a, c), max(a, c)) for a, c in b["edges"]}

    def lokal(f):
        z, s = pos(f)
        return (z + oz) * R + (s + os_)

    wand = np.zeros(R * R, dtype=np.int8)
    for z in range(n):
        for s in range(n):
            f, bits = z * N_MAX + s, 0
            for bit, (dz, ds) in enumerate(RICHTUNGEN):
                z2, s2 = z + dz, s + ds
                if 0 <= z2 < n and 0 <= s2 < n:
                    g = z2 * N_MAX + s2
                    if (min(f, g), max(f, g)) in offen:
                        bits |= 1 << bit
            wand[(z + oz) * R + (s + os_)] = bits
    dist = np.full(R * R, -1, dtype=np.int8 if R <= 8 else np.int16)
    for k, felder in b["reachable_k"].items():
        for f in felder:
            dist[lokal(f)] = int(k)
    return wand, dist, lokal(b["root"]), lokal(b["target"]), lokal(b["neg_target"]), b["dist"]


PARALLEL_AB, BLOCK = 200_000, 50_000


def _block(args):
    return erzeuge(*args)


def erzeuge(n, anzahl, dmin, dmax, seed, variabel=False, rahmen=None):
    R = rahmen or n
    id_breite(n)
    if anzahl > PARALLEL_AB:
        from multiprocessing import Pool
        bloecke = [(n, min(BLOCK, anzahl - s), dmin, dmax, seed * 1_000_003 + i, variabel, rahmen)
                   for i, s in enumerate(range(0, anzahl, BLOCK))]
        with Pool(min(10, os.cpu_count() or 1)) as pool:
            teile = pool.map(_block, bloecke)
        return {k: np.concatenate([t[k] for t in teile]) for k in teile[0]}
    rng = random.Random(seed)
    wand = np.zeros((anzahl, R * R), dtype=np.int8)
    dist_feld = np.zeros((anzahl, R * R), dtype=np.int8 if R <= 8 else np.int16)
    start, ziel, gegen, dist = (np.zeros(anzahl, dtype=np.int64) for _ in range(4))
    for i in range(anzahl):
        b = ein_beispiel(n, dmin, dmax, rng, min_anteil=0.45, variabel=variabel)
        oz, os_ = (rng.randrange(R - n + 1), rng.randrange(R - n + 1)) if R > n else (0, 0)
        wand[i], dist_feld[i], start[i], ziel[i], gegen[i], dist[i] = kodiere(b, n, R, oz, os_)
    return {"wand": wand, "dist_feld": dist_feld, "start": start, "ziel": ziel, "gegen": gegen, "dist": dist}


def dist_von(wand, n, quelle):
    """BFS-Entfernung jedes Feldes zu `quelle` über die offenen Seiten (wand-Bits); -1 = unerreichbar."""
    dist = np.full(n * n, -1, dtype=np.int64)
    dist[quelle] = 0
    front = [int(quelle)]
    while front:
        neu = []
        for f in front:
            z, s = divmod(f, n)
            for bit, (dz, ds) in enumerate(RICHTUNGEN):
                if wand[f] >> bit & 1:
                    g = (z + dz) * n + (s + ds)
                    if dist[g] < 0:
                        dist[g] = dist[f] + 1
                        neu.append(g)
        front = neu
    return dist


def lade(n, anzahl, dmin, dmax, seed, ordner="data", variabel=False, rahmen=None):
    """variabel=True: erreichbare Menge 4..60 Felder (siehe generator.ein_beispiel), eigener Cache-Name"""
    os.makedirs(ordner, exist_ok=True)
    pfad = os.path.join(ordner, f"maze{n}_v6_d{dmin}-{dmax}_N{anzahl}_s{seed}{'_var' if variabel else ''}{f'_r{rahmen}' if rahmen and rahmen != n else ''}.npz")
    if os.path.exists(pfad):
        z = np.load(pfad)
        return {k: z[k] for k in z.files}
    print(f"erzeuge {pfad} ...", flush=True)
    daten = erzeuge(n, anzahl, dmin, dmax, seed, variabel, rahmen)
    np.savez_compressed(pfad, **daten)
    return daten


if __name__ == "__main__":
    # Selbsttest: Erreichbarkeit aus den Wand-Bits nachrechnen
    from collections import deque
    n = 4
    d = erzeuge(n, 300, 1, 6, 0)
    for i in range(300):
        w, s = d["wand"][i], int(d["start"][i])
        gesehen, q = {s: 0}, deque([s])
        while q:
            u = q.popleft()
            z, sp = divmod(u, n)
            for bit, (dz, ds) in enumerate(RICHTUNGEN):
                if w[u] >> bit & 1:
                    v = (z + dz) * n + sp + ds
                    if v not in gesehen:
                        gesehen[v] = gesehen[u] + 1
                        q.append(v)
        ref = np.full(n * n, -1)
        for v, k in gesehen.items():
            ref[v] = k
        assert (ref == d["dist_feld"][i]).all(), i
        assert d["dist_feld"][i][d["ziel"][i]] == d["dist"][i] and d["dist_feld"][i][d["gegen"][i]] == -1
    e = (d["dist_feld"] >= 0).mean()
    print(f"ok: 300/300 konsistent, Anteil erreichbarer Felder {e:.2f}")
