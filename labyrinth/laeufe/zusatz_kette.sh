#!/bin/sh
# Zusatz (9.12.): 4-Layer-Zwischenstufe + Probes auf den neuen Seeds; läuft nach screen "verall"
cd ~/Documents/Universität/DeepLearningSeminar.nosync/latent-reasoning/labyrinth
export WANDB_MODE=offline
# zuerst (10.12.): Hauptmodell mit fairer Lernrate 1e-4, danach Störungstest und Probe
python train_raster.py configs/v6/r8_coconut_lr1e4_v6.yaml
python stoerung_raster.py laeufe/v6/r8_coconut_lr1e4_v6/letzter.pt
python probe_raster.py laeufe/v6/r8_coconut_lr1e4_v6/letzter.pt
python train_raster.py configs/v6/r8_ohne_l4_v6.yaml
python train_raster.py configs/v6/ohne_var_l4_v6.yaml
for l in p16b_coconut_v6_s1 p16b_coconut_v6_s2 vb_p16b_coconut_v6 va_p16b_coconut_v6; do
  python probe_raster.py laeufe/v6/$l/letzter.pt
done
python verallgemeinerung.py laeufe/v6/ohne_var_v6/letzter.pt
python verallgemeinerung.py laeufe/v6/ohne_var_l4_v6/letzter.pt
python verallgemeinerung.py laeufe/v6/ohne_var_l8_v6/letzter.pt
python verallgemeinerung.py laeufe/v6/ohne_var_l16_v6/letzter.pt
python verallgemeinerung.py laeufe/v6/cot_v6/letzter.pt
