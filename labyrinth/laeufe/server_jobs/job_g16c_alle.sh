#!/bin/bash
#SBATCH --job-name=g16c_alle
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtxpro6000:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# Alle drei Curriculum-Ketten parallel auf einer GPU (96 GB; 8 Layer brauchen ~44 GB).
cd ~/seminar/latent-reasoning/labyrinth
source ~/venvs/latent/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
kette() { for st in a b c; do python train_raster.py configs/v6/g16c/g16c_$1_v6_$st.yaml || return 1; done; }
kette ohne_l8 > logs/g16c_ohne_l8.log 2>&1 &
kette coconut > logs/g16c_coconut.log 2>&1 &
kette ohne    > logs/g16c_ohne.log 2>&1 &
wait
nvidia-smi
