#!/bin/bash -l
#SBATCH --job-name=gm1-ae
#SBATCH --account=sm115
#SBATCH --nodes=1
#SBATCH --time=23:59:59
#SBATCH --partition=normal
#SBATCH --output=slurm-%x-%j.out

# usage: sbatch scripts/01-train-autoencoder.sh VARIANT target|context [FLAGS...]
source scripts/env.sh
MODEL="${2:?usage: 01-train-autoencoder.sh VARIANT target|context}"
shift 2

srun --ntasks=1 python ../amatrice/main.py \
  --experiment=autoencoder \
  --mode=train \
  --config="configs/config-autoencoder.py:$VARIANT" \
  --config.model_type="${MODEL}_encoder" \
  --run_name="${MODEL}_encoder-$VARIANT" \
  --workdir="$WORKDIR" \
  --usewand \
  --wandb_project=highfem-gm1-shakemovie-autoencoder \
  "$@"
