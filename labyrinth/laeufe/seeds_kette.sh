#!/bin/sh
# 14.12. abends: Seeds 1+2 für den fairen Vergleich Coconut vs. Ohne (Lernrate 1e-4)
cd ~/Documents/Universität/DeepLearningSeminar.nosync/latent-reasoning/labyrinth
export WANDB_MODE=offline
export PATH=/opt/miniconda3/envs/latent/bin:$PATH
python train_raster.py configs/v6/r8_coconut_lr1e4_v6_s1.yaml
python train_raster.py configs/v6/r8_ohne_lr1e4_v6_s1.yaml
python train_raster.py configs/v6/r8_coconut_lr1e4_v6_s2.yaml
python train_raster.py configs/v6/r8_ohne_lr1e4_v6_s2.yaml
python stoerung_raster.py laeufe/v6/r8_coconut_lr1e4_v6_s1/letzter.pt
python stoerung_raster.py laeufe/v6/r8_coconut_lr1e4_v6_s2/letzter.pt
python probe_raster.py laeufe/v6/r8_coconut_lr1e4_v6_s1/letzter.pt
python probe_raster.py laeufe/v6/r8_coconut_lr1e4_v6_s2/letzter.pt
echo "### seeds_kette fertig"
