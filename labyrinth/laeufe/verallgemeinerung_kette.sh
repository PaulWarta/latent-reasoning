#!/bin/sh
# Verallgemeinerung A und B (gebaut 9.12.), läuft nach screen "nacht"
cd ~/Documents/Universität/DeepLearningSeminar.nosync/latent-reasoning/labyrinth
export WANDB_MODE=offline
for c in vb_coconut_v6 vb_p16b_coconut_v6 ga_coconut_v6 ga_p16b_coconut_v6 ga_ohne_v6 ga_ohne_var_v6 va_coconut_v6 va_p16b_coconut_v6; do
  python train_raster.py configs/v6/$c.yaml
done
python verallgemeinerung.py laeufe/v6/vb_p16b_coconut_v6/letzter.pt
python verallgemeinerung.py laeufe/v6/va_p16b_coconut_v6/letzter.pt
python verallgemeinerung.py laeufe/v6/ga_p16b_coconut_v6/letzter.pt --labyrinthe 8 10 12
python verallgemeinerung.py laeufe/v6/ga_ohne_var_v6/letzter.pt --labyrinthe 8 10 12
