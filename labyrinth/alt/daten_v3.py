"""
Labyrinthe -> Token-Folgen (als NumPy-Arrays, auf der Festplatte zwischengespeichert).

Eingabe-Folge (Präfix), alle Beispiele einer Größe n sind gleich lang:
    <bos> a b | c d | ... | y z [Q] ziel1 ziel2 [R] start
Danach hängt das Modell C Gedanken und das Token [A] an und muss das erreichbare Ziel vorhersagen.
Die Reihenfolge von ziel1/ziel2 ist zufällig, damit die Position nichts verrät.
"""
import json
import os
import random

import numpy as np

from generator import N_MAX, ein_beispiel

# Vokabular: Token 0..63 = Felder, danach Sondertokens
TOK = {"|": 64, "[Q]": 65, "[R]": 66, "[A]": 67, "<bos>": 68, "<pause>": 69}
VOCAB = 72  # etwas Reserve
VERSION = 3  # Daten-Version (v2: Gegen-Ziel mit exakt gleicher Lage zum Start; v3: Bereiche fast gleich groß)
MIN_ANTEIL = 0.45  # kleinerer Bereich >= 45 % der Felder (v1/v2: 30 %)


def praefix_laenge(n):
    kanten = 2 * (n * n - 2)               # Baum hat n*n-1 Kanten, eine geschnitten, beide Richtungen
    return 1 + 3 * kanten - 1 + 5          # <bos> + "a b |"*k (ohne letztes |) + [Q] z z [R] s


def tokenisiere(bsp, rng):
    ids = [TOK["<bos>"]]
    for i, (a, b) in enumerate(bsp["edges"]):
        if i > 0:
            ids.append(TOK["|"])
        ids += [a, b]
    ziele = [bsp["target"], bsp["neg_target"]]
    rng.shuffle(ziele)
    ids += [TOK["[Q]"], ziele[0], ziele[1], TOK["[R]"], bsp["root"]]
    return ids


def erzeuge(n, anzahl, dmin, dmax, seed):
    rng = random.Random(seed)
    L = praefix_laenge(n)
    ids = np.zeros((anzahl, L), dtype=np.int16)
    target = np.zeros(anzahl, dtype=np.int64)
    neg = np.zeros(anzahl, dtype=np.int64)
    dist = np.zeros(anzahl, dtype=np.int64)
    beispiele = []
    for i in range(anzahl):
        b = ein_beispiel(n, dmin, dmax, rng, min_anteil=MIN_ANTEIL)
        folge = tokenisiere(b, rng)
        assert len(folge) == L
        ids[i] = folge
        target[i], neg[i], dist[i] = b["target"], b["neg_target"], b["dist"]
        beispiele.append(b)
    return {"ids": ids, "target": target, "neg": neg, "dist": dist}, beispiele


def lade(n, anzahl, dmin, dmax, seed, ordner="data"):
    """Lädt den Datensatz aus dem Cache oder erzeugt ihn. Kleine Sätze (Val/Test) auch als JSON für die Analyse."""
    os.makedirs(ordner, exist_ok=True)
    name = f"maze{n}_v{VERSION}_d{dmin}-{dmax}_N{anzahl}_s{seed}"
    pfad = os.path.join(ordner, name + ".npz")
    if os.path.exists(pfad):
        z = np.load(pfad)
        return {k: z[k] for k in z.files}
    print(f"erzeuge {name} ...", flush=True)
    daten, beispiele = erzeuge(n, anzahl, dmin, dmax, seed)
    np.savez_compressed(pfad, **daten)
    if anzahl <= 5000:
        json.dump(beispiele, open(os.path.join(ordner, name + ".json"), "w"))
    return daten


if __name__ == "__main__":
    import time
    t = time.time()
    d = lade(6, 2000, 1, 10, seed=999, ordner="/tmp/testdaten")
    print("Zeit:", round(time.time() - t, 2), "s; Form:", d["ids"].shape)
    print("Entfernungen:", np.bincount(d["dist"]))
    print("Beispiel:", d["ids"][0][:12], "...", d["ids"][0][-6:], "Ziel:", d["target"][0], "Gegen:", d["neg"][0])
