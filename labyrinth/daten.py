"""
Labyrinthe -> Token-Folgen (als NumPy-Arrays, auf der Festplatte zwischengespeichert).

Eingabe-Folge (Präfix), alle Beispiele einer Größe n sind gleich lang:
  v2-v4:  <bos> a b | c d | ... | y z [Q] ziel1 ziel2 [R] start            (3 Tokens pro Kante, beide Richtungen)
  v5:     <bos> {a,b} {c,d} ... {y,z} [Q] ziel1 ziel2 [R] start            (1 Position pro Kante, jede Kante einmal)
Danach hängt das Modell C Gedanken und das Token [A] an und muss das erreichbare Ziel vorhersagen.

Versionen:
  v2: Gegen-Ziel in exakt gleicher Lage relativ zum Start wie das Ziel
  v3: + beide Bereiche fast gleich groß (kleinerer >= 45 %)
  v4: + ZUFÄLLIGE NAMEN: Jedes Labyrinth bekommt eine eigene zufällige Zuordnung Feld -> Symbol (0..63),
        wie die erfundenen Wörter bei ProsQA. Die Tokens verraten damit nichts mehr über die Lage im Raster;
        einzige Informationsquelle sind die Kanten. (v3 hatte noch ein Geometrie-Leck von ~60 %.)
        Die Zuordnung wird als `perm` gespeichert (perm[feld] = symbol), für Heatmaps.
  v5: + KANTE = EINE POSITION: ids hat die Form (anzahl, L, 2). Spalte 0 ist das Token, Spalte 1 ist bei
        Kanten-Positionen das zweite Feld, sonst -1. Das Modell bettet eine Kante als E[a] + E[b] + E[[K]] ein
        (modell.einbetten). So steht an einer Position, welche zwei Felder verbunden sind; das Nachschlagen
        eines Nachbarn ist ein einzelner Attention-Schritt statt einer Induction-Head-Schaltung über
        Nachbarpositionen. Folge: 4x4 20 statt 89 Positionen, 6x6 40 statt 209.
"""
import json
import os
import random

import numpy as np

from generator import N_MAX, ein_beispiel

TOK = {"|": 64, "[Q]": 65, "[R]": 66, "[A]": 67, "<bos>": 68, "<pause>": 69, "[K]": 70}
VOCAB = 72
VERSION = 5


def praefix_laenge(n, version=VERSION):
    kanten = n * n - 2                       # Baum hat n²-1 Kanten, eine ist geschnitten
    if version >= 5:
        return 1 + kanten + 5
    return 1 + 3 * (2 * kanten) - 1 + 5      # beide Richtungen, je "a b" + Trenner


def tokenisiere(bsp, rng, perm, version=VERSION):
    """perm[feld] = Symbol-Token. Für v<=3 ist perm die Identität.
    v<=4: Liste von Token-IDs. v5: Liste von Paaren (token, zweites_feld oder -1)."""
    ziele = [perm[bsp["target"]], perm[bsp["neg_target"]]]
    rng.shuffle(ziele)
    frage = [TOK["[Q]"], ziele[0], ziele[1], TOK["[R]"], perm[bsp["root"]]]
    if version >= 5:
        # jede ungerichtete Kante genau einmal (generator speichert beide Richtungen, gemischt)
        gesehen, kanten = set(), []
        for a, b in bsp["edges"]:
            k = (min(a, b), max(a, b))
            if k not in gesehen:
                gesehen.add(k)
                kanten.append([perm[a], perm[b]] if rng.random() < 0.5 else [perm[b], perm[a]])
        return [[TOK["<bos>"], -1]] + kanten + [[t, -1] for t in frage]
    ids = [TOK["<bos>"]]
    for i, (a, b) in enumerate(bsp["edges"]):
        if i > 0:
            ids.append(TOK["|"])
        ids += [perm[a], perm[b]]
    return ids + frage


PARALLEL_AB = 200_000   # größere Sätze werden in Blöcken parallel erzeugt (kleinere bleiben bitgleich zu früher)
BLOCK = 50_000


def _block(args):
    n, anzahl, dmin, dmax, seed, version = args
    return erzeuge(n, anzahl, dmin, dmax, seed, version)[0]


def erzeuge(n, anzahl, dmin, dmax, seed, version=VERSION):
    if anzahl > PARALLEL_AB:
        # Block i bekommt den Seed seed * 1_000_003 + i -> reproduzierbar, unabhängig von der Kernzahl
        from multiprocessing import Pool
        bloecke = [(n, min(BLOCK, anzahl - s), dmin, dmax, seed * 1_000_003 + i, version)
                   for i, s in enumerate(range(0, anzahl, BLOCK))]
        with Pool(min(10, os.cpu_count() or 1)) as pool:
            teile = pool.map(_block, bloecke)
        return {k: np.concatenate([t[k] for t in teile]) for k in teile[0]}, []
    rng = random.Random(seed)
    min_anteil = 0.45 if version >= 3 else 0.3
    L = praefix_laenge(n, version)
    form = (anzahl, L, 2) if version >= 5 else (anzahl, L)
    ids = np.zeros(form, dtype=np.int16)
    perms = np.zeros((anzahl, N_MAX * N_MAX), dtype=np.int16)
    target, neg, dist = (np.zeros(anzahl, dtype=np.int64) for _ in range(3))
    beispiele = []
    for i in range(anzahl):
        b = ein_beispiel(n, dmin, dmax, rng, min_anteil=min_anteil)
        perm = list(range(N_MAX * N_MAX))
        if version >= 4:
            rng.shuffle(perm)
        folge = tokenisiere(b, rng, perm, version)
        assert len(folge) == L, (len(folge), L)
        ids[i], perms[i] = folge, perm
        target[i], neg[i], dist[i] = perm[b["target"]], perm[b["neg_target"]], b["dist"]
        b["perm"] = perm
        beispiele.append(b)
    return {"ids": ids, "target": target, "neg": neg, "dist": dist, "perm": perms}, beispiele


def name_fuer(n, anzahl, dmin, dmax, seed, version=VERSION):
    return f"maze{n}_v{version}_d{dmin}-{dmax}_N{anzahl}_s{seed}"


def lade(n, anzahl, dmin, dmax, seed, ordner="data", version=VERSION):
    """Lädt aus dem Cache oder erzeugt. target/neg sind Symbol-Tokens. Kleine Sätze auch als JSON (Analyse)."""
    os.makedirs(ordner, exist_ok=True)
    name = name_fuer(n, anzahl, dmin, dmax, seed, version)
    pfad = os.path.join(ordner, name + ".npz")
    if os.path.exists(pfad):
        z = np.load(pfad)
        d = {k: z[k] for k in z.files}
        if "perm" not in d:  # alte Caches (v<=3): Identität
            d["perm"] = np.tile(np.arange(N_MAX * N_MAX, dtype=np.int16), (len(d["dist"]), 1))
        return d
    print(f"erzeuge {name} ...", flush=True)
    daten, beispiele = erzeuge(n, anzahl, dmin, dmax, seed, version)
    np.savez_compressed(pfad, **daten)
    if anzahl <= 5000:
        json.dump(beispiele, open(os.path.join(ordner, name + ".json"), "w"))
    return daten
