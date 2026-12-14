#!/bin/bash
#SBATCH --job-name=g16c_ohne_l8
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:rtxpro6000:1
cd ~/seminar/latent-reasoning/labyrinth
source ~/venvs/latent/bin/activate
set -e
python train_raster.py configs/v6/g16c/g16c_ohne_l8_v6_a.yaml
python train_raster.py configs/v6/g16c/g16c_ohne_l8_v6_b.yaml
python train_raster.py configs/v6/g16c/g16c_ohne_l8_v6_c.yaml
