# Reasoning in Continuous Latent Space – Seminar (Paul Warta)

Vortrag am 15.12.2026. Fokus: Coconut (Hao et al.), dazu Reasoning by Superposition (Zhu et al.) und CODI (Shen et al.).

| Ordner | Inhalt |
| --- | --- |
| `repro_coconut/` | Konfigurationen, Logs und Ergebnisse der Coconut-Reproduktion (GPT-2, ProsQA) |
| `repro_superposition/` | 2-Layer-Modell, Coconut-BFS, Analysen (Fig. 5/6, Tab. 1), NumPy-Konstruktion |
| `e1_collapse/` | Erweiterung E1: Continuous Thoughts zur Laufzeit kollabieren/projizieren |
| `e2_codi_prosqa/` | Erweiterung E2: CODI-Training auf ProsQA + Superpositions-Analyse |

Die Original-Repos liegen daneben (`../coconut`, `../reasoning-by-superposition`, `../codi`) und bleiben unverändert;
eigene Patches werden hier dokumentiert.

## Öffentliche Checkpoints
- `Shibo-UCSD/coconut-theory` (`checkpoint_300`): 2-Layer-Coconut auf ProsQA-Subset, laut Autoren nur Beispielmodell
- `zen-E/CODI-gpt2`: CODI, GPT-2, GSM8k-Aug
