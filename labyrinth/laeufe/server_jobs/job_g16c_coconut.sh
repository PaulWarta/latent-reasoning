#!/bin/bash
#SBATCH --job-name=g16c_coconut
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --exclude=rema
cd ~/seminar/latent-reasoning/labyrinth
source ~/venvs/latent/bin/activate
set -e
python train_raster.py configs/v6/g16c/g16c_coconut_v6_a.yaml
python train_raster.py configs/v6/g16c/g16c_coconut_v6_b.yaml
python train_raster.py configs/v6/g16c/g16c_coconut_v6_c.yaml
