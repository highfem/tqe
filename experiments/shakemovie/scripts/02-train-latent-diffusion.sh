#!/bin/bash -l
#SBATCH --job-name=gm1-ddm
#SBATCH --nodes=1
#SBATCH --time=23:59:59
#SBATCH --partition=normal
#SBATCH --output=slurm-%x-%j.out

# usage: sbatch scripts/02-train-latent-diffusion.sh VARIANT [FLAGS...]
source scripts/env.sh
shift

# export AUTOENCODERS to use other checkpoints from $WORKDIR/checkpoints
AUTOENCODERS="${AUTOENCODERS:-target_encoder-$VARIANT,context_encoder-$VARIANT}"

srun --ntasks=1 python ../amatrice/main.py \
  --experiment=latent_diffusion \
  --mode=train \
  --config="configs/config-ddm-fm-dit.py:$VARIANT" \
  --autoencoder_checkpoints="$AUTOENCODERS" \
  --autoencoder_checkpoints_steps=latest,latest \
  --run_name="latent_diffusion-$VARIANT" \
  --workdir="$WORKDIR" \
  --usewand \
  --wandb_project=highfem-gm1-shakemovie-latent_diffusion \
  "$@"
