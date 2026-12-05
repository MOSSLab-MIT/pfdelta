#!/bin/bash

#SBATCH -p mit_normal_gpu,pi_donti_gpu
#SBATCH --mem=64G
#SBATCH -G 1
#SBATCH --output=generalization_inference_%j.out
#SBATCH --time=05:59:00

source ~/.bashrc
python scripts/generalization_inference.py
