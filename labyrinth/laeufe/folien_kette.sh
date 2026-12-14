#!/bin/sh
# 11.12. früh: Läufe für die Experiment-Folien (alles Mac, ein Seed)
cd ~/Documents/Universität/DeepLearningSeminar.nosync/latent-reasoning/labyrinth
export WANDB_MODE=offline
export PATH=/opt/miniconda3/envs/latent/bin:$PATH
V="--labyrinthe 8"
# 1) faires Modell mit Gedanken auf variablen Labyrinthen -> gemeinsame Tabelle
python train_raster.py configs/v6/coconut_var_lr1e4_v6.yaml
python verallgemeinerung.py laeufe/v6/coconut_var_lr1e4_v6/letzter.pt $V --k 0 2 4 8 16
python verallgemeinerung.py laeufe/v6/ohne_var_lr1e4_v6/letzter.pt $V --k 0
# 3a) explizites Reasoning, 8 Felder pro Token
python train_raster.py configs/v6/cot8_v6.yaml
python verallgemeinerung.py laeufe/v6/cot8_v6/letzter.pt $V --k 0 1 2 3 4 5 6 7
# 5) 4 Layer mit Gedanken
python train_raster.py configs/v6/r8_coconut_l4_v6.yaml
python stoerung_raster.py laeufe/v6/r8_coconut_l4_v6/letzter.pt
python probe_raster.py laeufe/v6/r8_coconut_l4_v6/letzter.pt
python train_raster.py configs/v6/coconut_var_l4_v6.yaml
python verallgemeinerung.py laeufe/v6/coconut_var_l4_v6/letzter.pt $V --k 0 2 4 8
# 4) 3 Layer ohne
python train_raster.py configs/v6/r8_ohne_l3_v6.yaml
python train_raster.py configs/v6/ohne_var_l3_v6.yaml
python verallgemeinerung.py laeufe/v6/ohne_var_l3_v6/letzter.pt $V --k 0
# 3b) explizites Reasoning, 4 Felder pro Token
python train_raster.py configs/v6/cot4_v6.yaml
python verallgemeinerung.py laeufe/v6/cot4_v6/letzter.pt $V --k 0 2 4 7 10 14
# klein: Störungstest Selbststopp-Modell bei 4 Gedanken
python stoerung_raster.py laeufe/v6/p16b_coconut_v6/letzter.pt --C 4
echo "### folien_kette fertig"
