#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH -p pi_donti
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=128G

python main.py --config generalization/preprocess/preprocess_task3_pfnet

