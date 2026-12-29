#!/bin/bash -l
#SBATCH --job-name=gm1-data
#SBATCH --account=sm115
#SBATCH --nodes=1
#SBATCH --time=23:59:59
#SBATCH --partition=normal
#SBATCH --output=slurm-%x-%j.out

# usage: sbatch scripts/00-build-dataset.sh VARIANT
source scripts/env.sh

cd dataset/shakemovie_paired_waveforms
srun --ntasks=1 tfds build --config="$VARIANT" --data_dir="$WORKDIR/data"
