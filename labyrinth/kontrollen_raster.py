"""
v6-Kontrollen: Gibt es eine Abkürzung, mit der man "erreichbar?" ohne Suche beantworten kann?

1. Überschneidung Train/Val (identische Labyrinthe mit gleichem Start?)
2. Geometrie-Regel: pro (|dZeile|, |dSpalte|) zu S die häufigste Antwort aus dem Training (bestmögliche Regel,
   die nur die Lage kennt, nicht die Wände)
3. Lokale Wand-Regel: pro (Lage, eigene Wand-Bits) die häufigste Antwort (Lage + lokales Aussehen des Feldes)
4. Exakte Suche über k Schritte: Felder mit Entfernung <= k richtig "erreichbar", alle anderen "unerreichbar"
   (= was ein Modell schafft, das genau k BFS-Schichten rechnet und sonst nichts weiß)
5. Z/X nur mit Geometrie: Z und X liegen per Konstruktion gleich zu S -> sollte 0,50 sein

  python kontrollen_raster.py
"""
import numpy as np

from raster import lade
from train_raster import GRUPPEN


def bewerte(vorhersage, dist):
    erreich = dist >= 0
    richtig = vorhersage == erreich
    erg = {"bal": 0.5 * (richtig[erreich].mean() + richtig[~erreich].mean())}
    for a, b in GRUPPEN:
        m = (dist >= a) & (dist <= b)
        erg[f"e{a}" if a == b else f"e{a}-{b}"] = richtig[m].mean()
    erg["un"] = richtig[~erreich].mean()
    return erg


def zeige(name, erg):
    print(f"{name:<38}" + " ".join(f"{k}:{v:.2f}" for k, v in erg.items()))


def main():
    n = 8
    tr = lade(n, 2000000, 1, 10, seed=0)
    va = lade(n, 2000, 1, 10, seed=123456)

    # 1. Überschneidung
    def schluessel(d):
        return {d["wand"][i].tobytes() + bytes([d["start"][i]]) for i in range(len(d["start"]))}
    s_va = schluessel(va)
    s_tr = set()
    for i in range(len(tr["start"])):
        k = tr["wand"][i].tobytes() + bytes([tr["start"][i]])
        if k in s_va:
            s_tr.add(k)
    print(f"1. Val-Labyrinthe, die (mit gleichem Start) auch im Training vorkommen: {len(s_tr)} von {len(s_va)}")

    z, s = np.divmod(np.arange(n * n), n)

    def lage(d):
        sz, ss = np.divmod(d["start"].astype(np.int64), n)
        return np.abs(z[None] - sz[:, None]) * n + np.abs(s[None] - ss[:, None])        # (N, 64) Index 0..63

    # 2. Geometrie-Regel (gelernt auf 200k Trainings-Labyrinthen)
    sub = {k: v[:200000] for k, v in tr.items()}
    L_tr, L_va = lage(sub), lage(va)
    y_tr = sub["dist_feld"] >= 0
    p = np.bincount(L_tr.ravel(), y_tr.ravel(), 64) / np.maximum(np.bincount(L_tr.ravel(), None, 64), 1)
    zeige("2. nur Lage zu S", bewerte(p[L_va] > 0.5, va["dist_feld"]))

    # 3. Lage + eigene Wand-Bits
    K_tr = L_tr * 16 + sub["wand"].astype(np.int64)
    K_va = L_va * 16 + va["wand"].astype(np.int64)
    p = np.bincount(K_tr.ravel(), y_tr.ravel(), 1024) / np.maximum(np.bincount(K_tr.ravel(), None, 1024), 1)
    zeige("3. Lage + eigene Wände", bewerte(p[K_va] > 0.5, va["dist_feld"]))

    # 4. Exakte Suche über k Schritte
    for k in [2, 4, 8, 12, 16]:
        d = va["dist_feld"]
        zeige(f"4. exakte BFS bis {k}, sonst 'nein'", bewerte((d >= 0) & (d <= k), d))

    # 2b. stärkste reine Positions-Regel: Tabelle (absolute Startposition, absolute Feldposition) -> P(erreichbar)
    A_tr = sub["start"].astype(np.int64)[:, None] * 64 + np.arange(64)[None]
    A_va = va["start"].astype(np.int64)[:, None] * 64 + np.arange(64)[None]
    pa = np.bincount(A_tr.ravel(), y_tr.ravel(), 4096) / np.maximum(np.bincount(A_tr.ravel(), None, 4096), 1)
    zeige("2b. Tabelle Start x Feld (absolut)", bewerte(pa[A_va] > 0.5, va["dist_feld"]))

    # 5. Z/X nur mit Geometrie
    i = np.arange(2000)
    sz, ss = np.divmod(va["start"].astype(np.int64), n)
    def vz(f):
        fz, fs = np.divmod(va[f].astype(np.int64), n)
        return np.sort(np.stack([np.abs(fz - sz), np.abs(fs - ss)], 1), 1)
    print(f"5. Z und X mit gleichem Abstandspaar zu S: {(vz('ziel') == vz('gegen')).all(1).mean():.3f}")
    sc_z, sc_x = pa[A_va[i, va["ziel"]]], pa[A_va[i, va["gegen"]]]
    zx = np.where(sc_z == sc_x, 0.5, (sc_z > sc_x).astype(float)).mean()
    print(f"   Z/X mit Tabelle Start x Feld (wählt das Feld mit höherem P(erreichbar)): {zx:.3f}")


if __name__ == "__main__":
    main()
