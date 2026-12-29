#!/bin/bash
# Submit the data build and the latent diffusion model of one variant as a chain
# of dependent jobs. A backup job copies the checkpoints after each training job. The autoencoders are pretrained, see scripts/env.sh.
#
# usage: bash scripts/submit.sh VARIANT
#
# A job is limited to 24 h, so training gets several jobs that resume from the
# last checkpoint. Jobs left over after training has finished exit at once.
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:?usage: bash scripts/submit.sh VARIANT}"
DDM_JOBS="${DDM_JOBS:-7}"

data=$(sbatch --parsable scripts/00-build-dataset.sh "$VARIANT")
data="${data%%;*}"
echo "data: $data"

# every job needs the data and waits for its predecessor
dependency="afterok:$data"
for _ in $(seq "$DDM_JOBS"); do
  id=$(sbatch --parsable --kill-on-invalid-dep=yes \
    --dependency="$dependency" scripts/02-train-latent-diffusion.sh "$VARIANT")
  id="${id%%;*}"
  dependency="afterok:$data,afterany:$id"
  sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterany:$id" \
    scripts/03-backup-checkpoints.sh "$VARIANT" > /dev/null
done
echo "latent diffusion (last job): $id"
