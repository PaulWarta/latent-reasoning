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
└── wandb/         Offline-Runs v1–v5 (nicht hochgeladen); v6-Runs liegen in laeufe/v6/<lauf>/wandb/ (hochgeladen)
```

## Versionen

| | Datenformat | Ergebnis / Stand |
|---|---|---|
| v1 | Feldnummer = Lage, Gegen-Ziel Manhattan ±1 | Leck „näheres Ziel“ (d1 89 %) |
| v2 | Gegen-Ziel in exakt gleicher Lage | lernt nichts (~58 %), d1 nie |
| v3 | + Größen-Curriculum, gleich große Bereiche | Coconut = Ohne = Pause (6×6 ≈ 0,72); Geometrie-Leck 0,61 |
| v4 | + zufällige Feldnamen pro Labyrinth, Positions-Offset | Leck weg (0,50); großer Lauf noch nicht gestartet |
| v5 | + **eine Position pro Kante**: Eingabe E[a] + E[b] + E[[K]] statt `a b \|` | lernt nur ~2 Sprünge (Antwort-Bit reicht nicht für Suche) |
| v6 | **Raster** (Feld = Position, 2D-Embedding + Wand-Bits), Ziel = **erreichbare Menge** (BCE pro Feld); `raster.py`, `modell_raster.py`, `train_raster.py`, `treppe.py` | 8×8: Coconut > Ohne (ganze Menge 0,76 vs. 0,57, 3 Seeds); Läufe siehe unten |

Kontrollen (v4 = v5): nur Namen 0,50 · Wege bis 4 exakt: 4×4 0,91, 6×6 0,70 · bis 6 exakt: 6×6 0,81.

## v6-Läufe (alle in wandb, Projekt `latent-reasoning-labyrinth`)

Projekt: https://forge.coreweave.com/wandb/paul-warta-heinrich-heine-university-d-sseldorf/latent-reasoning-labyrinth
(72 Läufe, hochgeladen 15.12.; Ordner `laeufe/v6/<lauf>/`, Server-Läufe in `laeufe/server/<lauf>/`).
Läufe mit Tag `nachgetragen` haben nur Validierungskurven, Störung/Probe/Verallgemeinerung als Tabellen.

Kennzahlen: **Genauigkeit** = Mittel aus Trefferquote erreichbarer und unerreichbarer Felder (Raten 0,50) ·
**ganze Menge** = Anteil Labyrinthe, bei denen *jedes* Feld stimmt · **Felder 17+** = Genauigkeit auf Feldern
mit BFS-Entfernung ≥ 17 vom Start. Standard: 8×8, 2 Layer, 2 Mio. Labyrinthe, 20k Schritte, 8 Gedanken,
Ziel nur nach dem letzten Gedanken (End-Loss), Gedanken-Curriculum 0/1/2/4/8. Zahlen 1 Seed, wenn nicht anders angegeben.

### Kern: Läufe hinter den Vortragsaussagen (faire Lernrate 1e-4)

| Läufe | Frage | Ergebnis |
|---|---|---|
| `r8_coconut_lr1e4_v6`, `_s1`, `_s2` | Hauptmodell: Coconut mit erreichbarer Menge als Ziel, nie ein Lösungsweg | Genauigkeit 0,99 · ganze Menge 0,74 / 0,80 / 0,75 (Ø 0,76) · Felder 17+ 0,97–0,98. Störung: alle Gedanken vertauscht 0,51, nur Ausgabe vor den Gedanken 0,75. Probe Felder 17+: 0,44 → 0,98 über 8 Gedanken (`probe_mittel_r8_coconut_lr1e4_3seeds.csv`) |
| `r8_ohne_lr1e4_v6`, `_s1`, `_s2` | Kontrolle: gleiches Modell ohne Gedanken | Genauigkeit 0,98 · ganze Menge 0,56 / 0,64 / 0,51 (Ø 0,57) · Felder 17+ 0,94–0,96 |
| `r8_pause_lr1e4_v6` | 8 Pause-Tokens statt Gedanken: mehr Rechenzeit, aber kein Rückkanal | 0,98 · ganze Menge 0,57 · 0,95 = Niveau Ohne → Vorteil kommt aus dem Rückkanal |
| `r8_coconut_ab0_lr1e4_v6` | Ist das Gedanken-Curriculum nötig? (8 Gedanken ab Schritt 0) | 0,99 · ganze Menge 0,80 · 0,98 → nein, nur langsamerer Start |
| `coconut_var_lr1e4_v6` | Coconut auf variablen Labyrinthen (Bereichsgröße 4–32 Felder, Wege bis ~48), Feintuning von `r8_coconut_lr1e4_v6` | Test (Seed 424242), Genauigkeit / ganze Menge: 0 Gedanken 0,73 / 0,00 · 2: 0,88 / 0,18 · 4: 0,96 / 0,48 · 8: 0,99 / 0,81 |
| `ohne_var_lr1e4_v6` | Ohne Gedanken, gleiches Feintuning | 0,97 / 0,47 |
| `cot_v6`, `cot4_v6`, `cot8_v6` | Explizites Reasoning (sichtbare Zwischenmengen, Teacher Forcing) mit 2 / 4 / 8 Feldern Entfernung pro Token; variable Labyrinthe, von `r8_coconut_v6` | 2 Felder/Token (16 Tokens) 0,96 / 0,80 · 4 Felder/Token (14 Tokens) 0,96 / 0,62 · 8 Felder/Token (7 Tokens) 0,93 / 0,32 → 8 latente Gedanken schlagen 7 und 14 explizite Tokens |
| `r8_ohne_l3_v6`, `_l4_`, `_l8_`, `_l16_v6` (+ Feintuning `ohne_var_l3/l4/l8/l16_v6`) | Mehr Layer statt Gedanken (Rechenaufwand ×1,5 / ×2 / ×4 / ×8; 8 Gedanken: ×1,12) | variabel: 3 L 0,99 / 0,82 · 4 L 1,00 / 0,94 · 8 L 1,00 / 0,97 · 16 L 1,00 / 0,97 |
| `r8_coconut_l4_v6` (+ `coconut_var_l4_v6`) | 4 Layer mit Gedanken | 1,00 / 0,93; Arbeit in 2 Gedanken, danach Fixpunkt (Störung G3–G8 ohne Wirkung) |
| `z8s_coconut_v6` | Reicht ein dünnes Ziel? Nur „Z erreichbar, X nicht“ (2 Bit) statt ganzer Menge, von Grund auf | Z/X nur 0,78; Gedanken-Skala → 0,007, Störung ohne Wirkung → Rückkanal abgeschaltet. Dichtes Ziel nötig |

### Ältere Läufe mit Lernrate 3e-4 (überholt, Aussage „Coconut > Ohne“ hier noch nicht fair)

| Läufe | Frage | Ergebnis |
|---|---|---|
| `r8_coconut_v6`, `_s1`, `_s2` | Coconut, End-Loss | Genauigkeit 0,91 / 0,95 / 0,90; Probe zeigt schrittweise Ausbreitung. Startpunkt vieler Feintunings |
| `r8_coconut_any_v6`, `_s1`, `_s2` | Coconut, Loss nach jedem Gedanken (Anytime) | 0,95 / 0,94 / 0,92; Plateau ab Gedanke 3–4 (Fixpunkt) |
| `r8_ohne_v6`, `_s1`, `_s2` | Ohne Gedanken | 0,90 / 0,88 / 0,84 |
| `r8_pause_any_v6`, `server/r8_pause_v6` | Pause mit Anytime- bzw. End-Loss | 0,89 / 0,87 = Niveau Ohne |
| `ohne_var_v6` | Ohne, variable Labyrinthe | 0,85 / ganze Menge 0,07 |

### Nebenversuche

| Läufe | Frage | Ergebnis |
|---|---|---|
| `z8_coconut_v6` | Zielgerichtete Suche? Feintuning von `r8_coconut_v6` mit Z/X markiert, Loss nur auf Z/X | Z/X 0,96 → 0,98, Probe: Gedanken enthalten weiter die ganze Menge → keine gerichtete Suche |
| `z8m_coconut_v6` | Z/X markiert ab Schritt 0, voller Mengen-Loss | 0,88; Markierung gelernt, aber nicht genutzt (Weg ≈ abseits) |
| `zb3m_coconut_v6` / `zb3k_coconut_v6` | Knappes Budget (3 Gedanken, weite Ziele) mit / ohne Markierung | identisch (±0,01) → Markierung ungenutzt |
| `p16_coconut_v6`, `p16b_coconut_v6`, `_s1`, `_s2` | Selbststopp (PonderNet, 0–16 Gedanken), Preis 0,002 bzw. 0,01 | Preis 0,002: immer 16 Gedanken. Preis 0,01 (Seed 0): Ø 3,75 Gedanken, 3,1 → 4,1 je nach Größe der erreichbaren Menge. Seeds 1/2: immer 3 bzw. 2 → nicht robust |
| `va_coconut_v6` → `va_p16b_coconut_v6` | Kontrolle zu vb: alle Mengengrößen trainiert, dann Selbststopp | Selbststopp 0,94 / ganze Menge 0,28 (Ø 4,1 Gedanken) |
| `vb_coconut_v6` → `vb_p16b_coconut_v6` | Verallgemeinerung auf größere erreichbare Mengen (Training nur ≤ 25 Felder) | 0,85; ferne Felder kaum (Entfernung 33–64: 0,04) → keine Verallgemeinerung |
| `ga_coconut_v6` → `ga_p16b_coconut_v6`, `ga_ohne_v6` → `ga_ohne_var_v6` | Verallgemeinerung auf größere Labyrinthe (8×8 im 12×12-Rahmen trainiert, Test 8/10/12) | schon 8×8 im Rahmen schlecht gelernt (0,73), 10/12: 0,61 / 0,54, mit und ohne Gedanken gleich → nicht aussagekräftig |
| `server/g16_ohne_v6`, `g16_coconut_v6`, `g16_ohne_l8_v6` | 16×16 von Grund auf | alle Plateau ~0,63–0,67 → Lernproblem |
| `server/g16c_*_{a,b,c}` | 16×16 mit Größen-Curriculum 8 → 12 → 16 (2 L ohne, 2 L Coconut, 8 L ohne) | 8 L ohne 1,00 / ganze Menge 0,94; 2 L Coconut 0,63, 2 L ohne 0,66 |
| `v8u_coconut_v6` | Gedanken ohne Positions-Embeddings | verworfen, abgebrochen |
| `smoke_v6`, `q4_*`, `q6_ohne_v6`, `q8_*` | Smoke- und Kurztests (3000 Schritte) | 4×4 / 6×6 löst schon Ohne, erst 8×8 schwer genug; Gedanken-Skala nötig gegen Kollaps |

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
