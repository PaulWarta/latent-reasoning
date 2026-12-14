#!/bin/bash
#SBATCH --job-name=g16c_daten
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
cd ~/seminar/latent-reasoning/labyrinth
source ~/venvs/latent/bin/activate
set -e
python -c 'import raster; [raster.lade(l, a, 1, d, seed=s, rahmen=16) for l, d in ((8, 10), (12, 20)) for a, s in ((2000, 123456), (2000000, 0))]; print("fertig")'
