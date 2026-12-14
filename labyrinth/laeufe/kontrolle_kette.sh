#!/bin/sh
# 13.12.: Kontroll-Läufe Pause (Lernrate 1e-4) und Coconut ohne Gedanken-Curriculum
cd ~/Documents/Universität/DeepLearningSeminar.nosync/latent-reasoning/labyrinth
export WANDB_MODE=offline
export PATH=/opt/miniconda3/envs/latent/bin:$PATH
python train_raster.py configs/v6/r8_pause_lr1e4_v6.yaml
python probe_raster.py laeufe/v6/r8_pause_lr1e4_v6/letzter.pt
python train_raster.py configs/v6/r8_coconut_ab0_lr1e4_v6.yaml
python stoerung_raster.py laeufe/v6/r8_coconut_ab0_lr1e4_v6/letzter.pt
python probe_raster.py laeufe/v6/r8_coconut_ab0_lr1e4_v6/letzter.pt
