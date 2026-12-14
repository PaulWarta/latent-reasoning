"""
Labyrinth-Generator für Aufgabe (b): "Welches von zwei Zielen ist vom Start aus erreichbar?"

Ablauf pro Beispiel:
  1. Perfektes Labyrinth auf einem n x n Raster (zufällige Tiefensuche) -> ein Baum,
     jedes Feld ist von jedem anderen auf genau einem Weg erreichbar.
  2. Eine Kante (offener Durchgang) schneiden -> zwei getrennte Bereiche.
  3. Start im einen Bereich, Ziel im selben Bereich mit BFS-Entfernung d,
     Gegen-Ziel im anderen Bereich, in gleicher Lage relativ zum Start (gleiche Abstände).
  4. Export im Format des Superposition-Repos (edges, root, target, neg_target, neighbor_k).

Feldnummer = zeile * N_MAX + spalte, mit N_MAX = 8. So hat jedes Feld in jeder Labyrinthgröße
dieselbe Nummer (Vokabular 0..63), und die Heatmap lässt sich direkt aufs Raster legen.

Aufruf:  python generator.py --n 6 --anzahl 1000 --dmin 1 --dmax 3 --seed 0 --out data/maze_6_d1-3.json
         python generator.py --bild beispiel.png          (ein Beispiel zeichnen)
"""
import argparse
import json
import random
from collections import deque

N_MAX = 8  # größtes Raster; bestimmt das Vokabular (64 Feld-Tokens)


def feld(zeile, spalte):
    return zeile * N_MAX + spalte


def pos(f):
    return divmod(f, N_MAX)  # -> (zeile, spalte)


def rasternachbarn(f, n):
    z, s = pos(f)
    for dz, ds in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        if 0 <= z + dz < n and 0 <= s + ds < n:
            yield feld(z + dz, s + ds)


def perfektes_labyrinth(n, rng):
    """Zufällige Tiefensuche ('recursive backtracker'): liefert die offenen Durchgänge eines Baums."""
    start = feld(rng.randrange(n), rng.randrange(n))
    besucht, stapel, kanten = {start}, [start], []
    while stapel:
        aktuell = stapel[-1]
        frei = [m for m in rasternachbarn(aktuell, n) if m not in besucht]
        if not frei:
            stapel.pop()          # Sackgasse -> zurückgehen
            continue
        nxt = rng.choice(frei)
        kanten.append((aktuell, nxt))  # Wand zwischen aktuell und nxt einreißen
        besucht.add(nxt)
        stapel.append(nxt)
    return kanten  # n*n - 1 Kanten


def adjazenz(kanten):
    adj = {}
    for a, b in kanten:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    return adj


def bfs(adj, start):
    """Entfernung und Vorgänger jedes erreichbaren Feldes."""
    dist, vor = {start: 0}, {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v], vor[v] = dist[u] + 1, u
                q.append(v)
    return dist, vor


def ein_beispiel(n, dmin, dmax, rng, min_anteil=0.3, versuche=500, variabel=False):
    """variabel=True (v6 Ponder): kleinerer Bereich hat zufällige Größe t (gleichverteilt 4..n*n/2, ±1), Start liegt
    mit Wahrscheinlichkeit 1/2 im kleinen oder großen Bereich -> erreichbare Menge 4..60 Felder (leichte und schwere
    Labyrinthe). Sonst wie bisher: beide Bereiche >= min_anteil, Start gleichverteilt über alle Felder."""
    for _ in range(versuche):
        baum = perfektes_labyrinth(n, rng)
        t = rng.randint(4, n * n // 2) if variabel else None
        # Kante schneiden: nur solche, die zwei ähnlich große Bereiche ergeben (bzw. kleineren Bereich ~ t)
        rng.shuffle(baum)
        for i, schnitt in enumerate(baum):
            rest = baum[:i] + baum[i + 1:]
            adj = adjazenz(rest)
            bereich_a, _ = bfs(adj, schnitt[0])
            klein = min(len(bereich_a), n * n - len(bereich_a))
            if (abs(klein - t) <= 1) if variabel else (klein >= min_anteil * n * n):
                break
        else:
            continue
        alle = [feld(z, s) for z in range(n) for s in range(n)]
        for f in alle:
            adj.setdefault(f, [])
        if variabel:
            seite_a = rng.random() < 0.5
            root = rng.choice([f for f in alle if (f in bereich_a) == seite_a])
        else:
            root = rng.choice(alle)
        dist, vor = bfs(adj, root)
        d = rng.randint(dmin, dmax)
        kandidaten = [f for f, dd in dist.items() if dd == d]
        if not kandidaten:
            continue
        target = rng.choice(kandidaten)
        # Gegen-Ziel: anderer Bereich, GLEICHE Lage relativ zum Start wie das Ziel (gleiches Paar |dZeile|, |dSpalte|).
        # Dann sind Manhattan-, Luftlinien- und Schachbrett-Abstand identisch -> keine Abkürzung über Geometrie.
        # (v1 erlaubte Manhattan +-1; das Modell konnte dann oft einfach das nähere Ziel wählen: 89 % bei d=1.)
        def versatz(a, b):
            (za, sa), (zb, sb) = pos(a), pos(b)
            return tuple(sorted((abs(za - zb), abs(sa - sb))))
        vz = versatz(root, target)
        neg = [f for f in alle if f not in dist and versatz(root, f) == vz]
        if not neg:
            continue
        neg_target = rng.choice(neg)
        # eindeutiger kürzester Weg (Baum!) -> neighbor_k wie im Superposition-Repo
        weg, f = [], target
        while f is not None:
            weg.append(f)
            f = vor[f]
        weg.reverse()
        schichten = {}
        for f, dd in dist.items():
            schichten.setdefault(dd, []).append(f)
        # beide Richtungen, weil Durchgänge ungerichtet sind
        edges = [[a, b] for a, b in rest] + [[b, a] for a, b in rest]
        rng.shuffle(edges)
        return {
            "n": n,
            "edges": edges,
            "root": root,
            "target": target,
            "neg_target": neg_target,
            "dist": d,
            "cut": list(schnitt),
            "neighbor_k": {str(k): [f] for k, f in enumerate(weg)},          # Knoten auf dem Weg
            "reachable_k": {str(k): sorted(v) for k, v in sorted(schichten.items())},  # BFS-Front
            "idx_to_symbol": [str(i) for i in range(N_MAX * N_MAX)],
        }
    raise RuntimeError(f"kein Beispiel gefunden für n={n}, d={dmin}-{dmax}")


def zeichne(bsp, pfad):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = bsp["n"]
    offen = {tuple(sorted(e)) for e in bsp["edges"]}
    fig, ax = plt.subplots(figsize=(5, 5))
    # Wände: zwischen Rasternachbarn ohne offenen Durchgang
    for z in range(n):
        for s in range(n):
            f = feld(z, s)
            if s + 1 < n and tuple(sorted((f, feld(z, s + 1)))) not in offen:
                ax.plot([s + 1, s + 1], [z, z + 1], "k", lw=2)
            if z + 1 < n and tuple(sorted((f, feld(z + 1, s)))) not in offen:
                ax.plot([s, s + 1], [z + 1, z + 1], "k", lw=2)
    ax.plot([0, n, n, 0, 0], [0, 0, n, n, 0], "k", lw=3)
    a, b = bsp["cut"]
    (za, sa), (zb, sb) = pos(a), pos(b)
    ax.plot([sa + .5, sb + .5], [za + .5, zb + .5], "r--", lw=2, label="geschnittene Kante")
    weg = [bsp["neighbor_k"][str(k)][0] for k in range(len(bsp["neighbor_k"]))]
    ax.plot([pos(f)[1] + .5 for f in weg], [pos(f)[0] + .5 for f in weg], "g-", lw=3, alpha=.5, label="Weg")
    for name, f, c in [("S", bsp["root"], "blue"), ("Z", bsp["target"], "green"), ("X", bsp["neg_target"], "red")]:
        z, s = pos(f)
        ax.text(s + .5, z + .5, name, ha="center", va="center", fontsize=16, color=c, weight="bold")
    ax.set_xlim(-.1, n + .1); ax.set_ylim(n + .1, -.1); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 0), ncol=2)
    ax.set_title(f"{n}x{n}, Entfernung S→Z = {bsp['dist']}  (X nicht erreichbar)")
    fig.savefig(pfad, dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--anzahl", type=int, default=1)
    p.add_argument("--dmin", type=int, default=1)
    p.add_argument("--dmax", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--bild", default=None)
    args = p.parse_args()
    assert args.n <= N_MAX
    rng = random.Random(args.seed)
    daten = [ein_beispiel(args.n, args.dmin, args.dmax, rng) for _ in range(args.anzahl)]
    if args.out:
        json.dump(daten, open(args.out, "w"))
        print(f"{len(daten)} Beispiele -> {args.out}")
    if args.bild:
        zeichne(daten[0], args.bild)
        print(f"Bild -> {args.bild}")
