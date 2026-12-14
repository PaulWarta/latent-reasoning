# Labyrinth-Experiment

Frage: Baut ein Modell latente Gedanken auf, wenn es **nie** einen Lösungsweg sieht (nur das Antwort-Token),
und sind sie nützlich? Aufgabe: „Welches von zwei Zielen ist vom Start erreichbar?“

## Ordner

```
labyrinth/
├── generator.py   Labyrinth bauen: Baum → eine Kante schneiden → S, Z (Entfernung d), X (gleiche Lage, anderer Bereich)
├── daten.py       Labyrinth → Token-Folge, Cache in data/  (Version wählbar, Standard v5)
├── modell.py      GPT-2 (2 Layer, 768 Dim.), Modi coconut | pause | ohne, Summen-Embedding für Kanten (v5)
├── train.py       Training mit Curriculum, schreibt laeufe/vN/<name>/verlauf.csv + letzter.pt
│
├── baselines.py   Kontrollen ohne Netz („nur Namen“, „Wege bis k exakt“) – VOR jedem neuen Datenformat laufen lassen
├── heatmap.py     Was steht in den Gedanken? Bild + Gruppentabelle (Zhu et al. Tab. 5)
├── stoerung.py    Benutzt das Modell seine Gedanken? (null / rauschen / mittel / vertauscht)
│
├── configs/vN/    Configs pro Datenversion (coconut, ohne, pause, smoke, kurz4x4)
├── laeufe/vN/     Ergebnisse pro Datenversion
├── logs/          Konsolen-Logs der Läufe
├── bilder/        Einzelbilder (z. B. Beispiel-Labyrinth)
├── alt/           Skripte der Versionen v2/v3 (nur zum Nachlesen; nicht mehr lauffähig ohne Anpassung)
├── data/          Daten-Cache (wird bei Bedarf neu erzeugt)
└── wandb/         Offline-Runs (später `wandb sync`)
```

## Versionen

| | Datenformat | Ergebnis / Stand |
|---|---|---|
| v1 | Feldnummer = Lage, Gegen-Ziel Manhattan ±1 | Leck „näheres Ziel“ (d1 89 %) |
| v2 | Gegen-Ziel in exakt gleicher Lage | lernt nichts (~58 %), d1 nie |
| v3 | + Größen-Curriculum, gleich große Bereiche | Coconut = Ohne = Pause (6×6 ≈ 0,72); Geometrie-Leck 0,61 |
| v4 | + zufällige Feldnamen pro Labyrinth, Positions-Offset | Leck weg (0,50); großer Lauf noch nicht gestartet |
| v5 | + **eine Position pro Kante**: Eingabe E[a] + E[b] + E[[K]] statt `a b \|` | lernt nur ~2 Sprünge (Antwort-Bit reicht nicht für Suche) |
| v6 | **Raster** (Feld = Position, 2D-Embedding + Wand-Bits), Ziel = **erreichbare Menge** (BCE pro Feld); `raster.py`, `modell_raster.py`, `train_raster.py`, `treppe.py` | 4×4/6×6 löst schon Ohne; 8×8-Hauptlauf läuft |

Kontrollen (v4 = v5): nur Namen 0,50 · Wege bis 4 exakt: 4×4 0,91, 6×6 0,70 · bis 6 exakt: 6×6 0,81.

## Befehle (aus `labyrinth/`, conda-Env `latent`)

```sh
python baselines.py --version 5
WANDB_MODE=offline python train.py configs/v5/smoke_v5.yaml           # Smoke-Test, ~1 min
WANDB_MODE=offline nohup caffeinate -i sh -c "python train.py configs/v5/coconut_v5.yaml; python train.py configs/v5/ohne_v5.yaml; python train.py configs/v5/pause_v5.yaml" > logs/lauf_v5.log 2>&1 &
grep -E "== Eval|###" logs/lauf_v5.log | tail -6                      # Fortschritt
pkill -f "sh -c python train.py"; pkill -f train.py                   # abbrechen (Reihenfolge wichtig)
python stoerung.py laeufe/v5/coconut_v5_s0/letzter.pt
python heatmap.py laeufe/v5/coconut_v5_s0/letzter.pt --d 4 --gruppen 1000
python generator.py --n 6 --bild bilder/beispiel.png
python train_raster.py configs/v6/r8_coconut_any_v6.yaml                  # v6
python treppe.py laeufe/v6/r8_coconut_any_v6/letzter.pt               # Auslesen nach jedem Gedanken
```
