# Übersicht aller trainierten Modelle – Labyrinth-Experiment

Stand: 9.12.2026 mittags. Werte = Endstand des jeweiligen Laufs, 1 Lauf, wenn nicht anders angegeben.
Laufnamen (in `code`) nur als Verweis auf den Ordner `laeufe/vN/<name>/` (dort `verlauf.csv`, `letzter.pt`).

## Messgrößen

| Name | Bedeutung |
|---|---|
| Genauigkeit gesamt | Mittel aus „Anteil richtig bei erreichbaren Feldern“ und „Anteil richtig bei unerreichbaren Feldern“. Raten = 0,50 |
| ganze Menge richtig | Anteil Labyrinthe, bei denen alle 64 Felder richtig sind |
| Ziel-Frage | Ziel (erreichbar) bekommt höheren Wert als Gegen-Ziel (unerreichbar, gleiche Lage relativ zum Start). Raten = 0,50, reine Positions-Tabelle ohne Suche schafft schon 0,62 → nur Nebenmetrik |
| Felder 9–16 / 17+ | Anteil richtig erkannter erreichbarer Felder mit BFS-Entfernung 9–16 bzw. ≥ 17 vom Start – der härteste Teil |
| Störungstest | Gedanken durch die eines anderen Labyrinths ersetzen („vertauscht“), Genauigkeit danach. Fällt sie, werden die Gedanken benutzt |
| Probe | linearer Klassifikator pro Position (768 → 64 Felder), auf eigenen Labyrinthen trainiert: Was ist in Gedanke k linear lesbar? Zeigt die „Welle“ |

**Achtung beim Vergleichen:** Die Gruppen B2–B4 sind auf Labyrinthen ausgewertet, deren erreichbarer Bereich immer etwa die Hälfte ist; B5–B7 auf unterschiedlich großen Bereichen (3–61 Felder). Zahlen zwischen diesen Gruppen nicht direkt vergleichen.

---

## A. Phase 1: Labyrinth als Token-Folge (30.11.–1.12.) – abgeschlossen

**Aufbau, gemeinsam:** GPT-2 von Grund auf, 2 Layer, 8 Köpfe, 768 Dim. (14,4 M). Eingabe = Kantenliste als Token-Folge, dann die zwei Ziele, dann Start. **Ziel:** ein Antwort-Token „welches der zwei Ziele ist erreichbar“ (1 Bit pro Labyrinth). Varianten: Coconut (kontinuierliche Gedanken), Pause-Tokens, ohne Gedanken.

| Version | Was neu war | Ergebnis | Lehre |
|---|---|---|---|
| v1 (6×6) | Gegen-Ziel nur ±1 Feld vom Ziel entfernt | Coconut 73 %, flach über alle Entfernungen | **Leck:** „näheres Ziel wählen“ reicht für 89 % bei Entfernung 1. Modell hat geschummelt |
| v2 (6×6) | Gegen-Ziel in exakt gleicher Lage relativ zum Start | ~58 % Plateau, nicht mal Entfernung 1 gelernt | Aus 1 Bit lernt es nicht einmal Kanten-Nachschlagen |
| v3 (4×4 → 6×6) | Größen-Curriculum, Loss nur über die zwei Ziele | Coconut 0,90 / 0,72, Pause 0,86 / 0,70, ohne 0,88 / 0,72 (4×4 / 6×6) | Alle gleich; erklärbar durch Geometrie-Leck + kurzes Nachschlagen. Störungstest: Gedanken werden benutzt (vertauscht 6×6 0,54), aber nicht gebraucht |
| v4 | zufällige Feldnamen pro Labyrinth | nur Kurztest (0,50) | Leck weg, aber Lernen auch |
| v5 (4×4) | eine Position pro Kante; ohne Antwort-Token; Gedanken-Curriculum | Coconut 0,66–0,67 (Entfernung 1 0,97, 2 0,77, 3 0,56, ab 4 Raten); ohne 0,63; Pause bricht beim ersten Pause-Token auf 0,50 ein | Format-Detail (Antwort-Token ohne Startinfo) verhinderte jedes Lernen. Gedanken halten das 2-Sprung-Niveau, mehr nicht |

**Fazit Phase 1:** Mit 1 Bit Lernsignal pro Labyrinth entsteht keine Suche.

---

## B. Phase 2: Labyrinth als Raster (v6, ab 2.12.)

**Aufbau, gemeinsam (falls nicht anders angegeben):**
- Eigener Transformer wie GPT-2 (Pre-LayerNorm, GELU), **2 Layer, 8 Köpfe, 768 Dim., 14,3 M Parameter**.
- **Eingabe:** 64 Positionen, eine pro Feld des 8×8-Labyrinths: Feld-ID + Zeile + Spalte + 4 Wand-Bits + Start-Markierung. Felder sehen sich gegenseitig.
- Dahinter eine **Frage-Position** und ggf. **Reasoning-Positionen**, jeweils mit normalem gelerntem Positions-Embedding; sie sehen das ganze Labyrinth und alle früheren Reasoning-Positionen.
- **Ausgabe:** an jeder Position für jedes Feld „erreichbar ja/nein“ (Skalarprodukt mit dem Feld-Embedding). Gewertet wird die letzte Position.
- **Ziel (Loss):** erreichbare Menge, binäre Kreuzentropie über alle 64 Felder. **Nie ein Lösungsweg** (Ausnahme B6).
- 2 Mio. Trainingslabyrinthe, 2000 Testlabyrinthe, Batch 256, AdamW.
- **Coconut:** Gedanke = letzter Zustand (nach der letzten LayerNorm) × lernbarer Faktor → nächste Eingabe. Ohne den Faktor brach das Training zusammen.
- **Gedanken-Curriculum** (wie im Coconut-Paper, aber ohne Sprachschritte): 0 → 1 → 2 → 4 → 8 Gedanken (2000/3000/3000/3000/Rest Schritte).
- **End-Loss** = Loss nur an der letzten Position. **Anytime** = derselbe Loss zusätzlich an jeder Zwischenposition (kein Lösungsweg, aber dichteres Signal).

### B1. Kurztests (3000 Schritte, 200k Labyrinthe) – Größe der Aufgabe festlegen

| Modell | Genauigkeit gesamt | ganze Menge | Felder 17+ | Lehre |
|---|---|---|---|---|
| ohne Reasoning, 4×4 | 1,00 | 1,00 | – | zu leicht |
| Coconut, 4×4 | 0,99 | 0,95 | – | zu leicht |
| ohne Reasoning, 6×6 | 0,95 | 0,44 | 0,76 | fast zu leicht |
| ohne Reasoning, 8×8 | 0,73 | 0,00 | 0,42 | erst 8×8 ist schwer genug |
| Coconut End-Loss, 8×8 | 0,69 | 0,00 | 0,35 | anfangs langsamer als ohne |
| Coconut Anytime, 8×8 | 0,76 | 0,00 | 0,47 | knapp über ohne |

### B2. Hauptvergleich 8×8 (20.000 Schritte) – Kern des Experiments

| Modell | Lauf | Genauigkeit gesamt | Ziel-Frage | Felder 9–16 | Felder 17+ | Störungstest (vertauscht) | Probe / Welle |
|---|---|---|---|---|---|---|---|
| Ohne Reasoning (3 Seeds) | `r8_ohne_v6`, `_s1`, `_s2` | 0,90 / 0,88 / 0,84 (Ø 0,87) | 0,95 / 0,94 / 0,89 | 0,88 / 0,86 / 0,78 | 0,76 / 0,73 / 0,63 (Ø 0,71) | – | keine Gedanken |
| Pause-Tokens + Anytime (8 Pausen) | `r8_pause_any_v6` | 0,89 | 0,95 | 0,88 | 0,74 | – | keine Welle: Frage-Pos. 0,71 → 1. Pause 0,74 → flach |
| **Coconut + Anytime** (3 Seeds) | `r8_coconut_any_v6`, `_s1`, `_s2` | 0,95 / 0,94 / 0,92 | 0,98 / 0,98 / 0,97 | 0,94 / 0,94 / 0,91 | 0,87 / 0,86 / 0,82 | 0,95 → **0,75**; nur Gedanke 8 vertauscht 0,75, Gedanken 1–4 ohne Wirkung | **keine Welle**: alle Entfernungen gleichzeitig besser, Plateau ab Gedanke 3–4 (Fixpunkt) |
| **Coconut End-Loss** (3 Seeds) – Hauptmodell | `r8_coconut_v6`, `_s1`, `_s2` | 0,91 / 0,95 / 0,90 (Ø 0,92) | 0,96 / 0,99 / 0,95 | 0,89 / 0,94 / 0,87 | 0,77 / 0,90 / 0,76 (Ø 0,81) | 0,91 → **0,56**; jeder Gedanke trägt (nur Gedanke 1 vertauscht 0,91 … nur Gedanke 8 0,56) | **Welle in allen 3 Seeds**: nahe Felder früh fertig, ferne später, Schritt für Schritt wie BFS |

**Aussagen:** Coconut > ohne (vor allem bei fernen Feldern), Gedanken werden benutzt (Störung), Pause = ohne → der Vorteil kommt vom Rückkanal, nicht von zusätzlicher Rechenzeit. Welle nur bei End-Loss; Anytime erzwingt „sofort bestmöglich“.
**Kontrollen:** untrainiertes Modell im Probe 0,50 überall; beste Positions-Regel ohne Suche: Genauigkeit 0,64, Felder 17+ 0,28; exakte BFS bis Tiefe 8, sonst „nein“: 0,76.

### B3. Ziel-Tests – entsteht eine gerichtete Suche, wenn das Modell die Ziele kennt?

| Modell | Lauf | Aufbau / Training | Ergebnis | Probe |
|---|---|---|---|---|
| Ziele markiert, nur Ziel-Frage als Loss, Nachtraining | `z8_coconut_v6` | vom Hauptmodell, Ziel + Gegen-Ziel im Raster markiert, Loss nur auf diesen 2 Feldern, 5000 Schritte | Ziel-Frage 0,96 → 0,98 | Menge bleibt drin, keine gerichtete Suche (Felder auf dem Weg = abseits) |
| Ziele markiert, nur Ziel-Frage, **von Grund auf** | `z8s_coconut_v6` | wie Hauptmodell, aber nur 2 Bit Loss, 20.000 Schritte | **Ziel-Frage nur 0,78**, Gedanken abgeschaltet (Faktor 0,007, Störung wirkungslos) | nur Nahbereich, keine Welle |
| Ziele markiert, ganze Menge als Loss, von Grund auf | `z8m_coconut_v6` | wie Hauptmodell + Markierung | 0,88 / Ziel-Frage 0,94 / Felder 17+ 0,71 | Welle wie ohne Markierung, keine gerichtete Suche; Störung 0,57 |
| Knappes Budget, Ziele markiert | `zb3m_coconut_v6` | vom Hauptmodell, nur 3 Gedanken, weite Ziele (Entfernung 12–30), Loss Ziel-Frage, 5000 Schritte | Ziel-Frage 0,95 (Basis mit 3 Gedanken 0,76) | identisch zur Kontrolle → Markierung ungenutzt |
| Knappes Budget, ohne Markierung (Kontrolle) | `zb3k_coconut_v6` | wie oben ohne Markierung | Ziel-Frage 0,96 | – |

**Aussagen:** In keiner Variante nutzt das Modell Zielwissen für die Suche; die breite Welle ist robust (Breite ist in Superposition gratis). Mit nur 2 Bit Lernsignal entsteht keine Suche → „kein Lösungsweg nötig, aber ein dichtes Ziel“. Knappes Budget: Modell lernt, mehr pro Gedanke zu rechnen (3 Gedanken nach Nachtraining besser als vorher 8).

### B4. Mehr Gedanken als trainiert (Auswertung ohne Training, 8.12.)

- Coconut + Anytime: ab Gedanke 9 Einbruch (0,95 → 0,66), weil Positions-Embeddings 9+ nie trainiert. End-Loss: Optimum genau bei 8 (0,91), danach 0,89–0,90.
- Lehre: Mehr Gedanken als trainiert geht nicht ohne Weiteres → für Selbststopp das Limit von Anfang an mittrainieren.

### B5. Modell bestimmt selbst, wie lange es denkt (8.–9.12.)

**Aufbau:** Hauptmodell (Coconut End-Loss, mit Positions-Embeddings) + kleiner Stopp-Klassifikator nach jeder Position („fertig/weiter“). Loss = Antwort-Loss gewichtet mit der Stopp-Wahrscheinlichkeit an jeder Position + Preis × erwartete Zahl Gedanken (PonderNet). Test: Stopp dort, wo die Stopp-Wahrscheinlichkeit 50 % erreicht. **Training:** Nachtraining 6000 Schritte, Lernrate 1e-4, Labyrinthe mit unterschiedlich großem erreichbarem Bereich (3–61 Felder), Obergrenze 16 Gedanken.

| Modell | Lauf | Gedanken (Ø) | nach Mengengröße 1–10 / 11–25 / 26–45 / 46–64 | Genauigkeit gesamt | Ziel-Frage | Felder 17+ |
|---|---|---|---|---|---|---|
| Preis 0,002 | `p16_coconut_v6` | 16 (immer alle) | 16 / 16 / 16 / 16 | 0,89 | 0,98 | 0,66 |
| **Preis 0,01** | `p16b_coconut_v6` | **3,75** | 3,1 / 3,8 / 4,0 / 4,1 | **0,90** | 0,98 | **0,69** |

**Probe (Preis 0,01):** Welle bleibt, gestaucht auf ~5 Gedanken (Entfernung 1 fertig vor dem 1. Gedanken, 2 nach Gedanke 1, 3–4 nach 2, 5–8 nach 4; Felder 17+: 0,16 → 0,33 → 0,46 → 0,57 → 0,65 → 0,68). Keine gerichtete Suche.
**Aussagen:** Mit Preis stoppt das Modell nach ~4 Gedanken ohne Genauigkeitsverlust und denkt bei großen Labyrinthen etwas länger (Unterschied kommt aus dem Inhalt, Positionen sind für alle gleich). Preis 0,002 zu klein: Gewinn pro Gedanke war 0,008–0,1.
**Verworfen:** `v8u_coconut_v6` / Ponder ohne Positions-Embeddings – entsprach nicht dem gewünschten Standard-Setup, nicht verwenden.

### B6. Vergleich gleiche Bedingungen wie B5 (9.12.)

Alle: Nachtraining 6000 Schritte, Lernrate 1e-4, unterschiedlich große erreichbare Bereiche, dieselben 2000 Testlabyrinthe.

| Modell | Lauf | Lösungsweg im Training | Reasoning-Tokens | Genauigkeit gesamt | Ziel-Frage | Felder 9–16 | Felder 17+ |
|---|---|---|---|---|---|---|---|
| Ohne Reasoning | `ohne_var_v6` (von `r8_ohne_v6`) | nein | 0 | 0,85 | 0,97 | 0,74 | 0,53 |
| **Explizites Reasoning** | `cot_v6` (von `r8_coconut_v6`) | **ja** | 28 | 0,78 | 0,94 | 0,46 | 0,17 |
| Coconut, fest 16 | `p16_coconut_v6` | nein | 16 | 0,89 | 0,98 | 0,82 | 0,66 |
| Coconut mit Selbststopp | `p16b_coconut_v6` | nein | Ø 3,75 | **0,90** | 0,98 | **0,83** | **0,69** |

**Explizites Reasoning, Aufbau:** Jedes Token ist eine sichtbare, diskrete Menge „bisher erreichte Felder“ (Token k = alle Felder mit Entfernung ≤ 2k; 28 Tokens, weil die längste Entfernung 57 ist). Eingabe = Summe der Feld-Embeddings der Menge / √Größe + Positions-Embedding. Training mit der richtigen Kette als Eingabe (Teacher Forcing), Loss auf jedem Token. Test: Modell schreibt eigene Mengen (Wert > 0) und liest sie wieder ein.
**Ergebnis:** Mit richtiger Kette als Eingabe pro Schritt fast fehlerfrei (Loss 0,016), im Test schaukeln sich Fehler auf: übersehene Felder fehlen in allen Folgeschritten (unerreichbar 0,93 richtig, ferne erreichbare nur 0,17). **Noch nicht austrainiert** (0,72 → 0,78 in den letzten 2000 Schritten).

### B7. Größe statt Reasoning (läuft seit 9.12. 12:50, fertig ca. 10.12. 5 Uhr)

| Modell | Lauf | Layer | Parameter | serielle Tiefe | Training |
|---|---|---|---|---|---|
| Ohne Reasoning, groß | `r8_ohne_l8_v6` → `ohne_var_l8_v6` | 8 | 56,8 M | 8 Layer | 20.000 Schritte wie B2 + 6000 wie B6, **Lernrate 1e-4** |
| Ohne Reasoning, sehr groß | `r8_ohne_l16_v6` → `ohne_var_l16_v6` | 16 | 113,5 M | 16 Layer | ebenso |
| zum Vergleich: Coconut mit Selbststopp | `p16b_coconut_v6` | 2 | 14,3 M | ~10 Layer (2 × ~5 Durchläufe) | – |

**Lernrate:** Mit 3e-4 (wie beim 2-Layer-Modell) hing das 8-Layer-Modell ab Schritt 1000 auf einem Plateau (0,68 bei Schritt 9600). Test mit 1e-4: 0,81 nach 3000 Schritten (2 Layer zum Vergleich ~0,73) → Kette mit 1e-4 neu gestartet.
**Frage:** Schlägt Coconut (14 M) auch gleich tiefe oder tiefere Modelle mit 4–8× so vielen Parametern?

---

## Offene Punkte je Modell

| Modell | Offen |
|---|---|
| Explizites Reasoning | länger trainieren (~1 h), damit das Ergebnis nicht an zu kurzem Training hängt |
| Coconut mit Selbststopp | Störungstest; weitere Seeds; ggf. Preis zwischen 0,002 und 0,01 für stärkere Abstufung nach Größe |
| B6 / B7 allgemein | je nur 1 Seed |
| Hauptvergleich B2 | Heatmap-Bilder für die Folien (`bilder/heatmap_endloss_v6.png` existiert für Seed 0) |
| ProsQA-Checkpoint (Coconut-Reproduktion, 98,0 %) | Störungstest zum Vergleich mit dem Labyrinth (Bug in `run_mac.py` zuerst beheben) |
