#!/bin/bash
# Submit data build, both autoencoders and the latent diffusion model of one
# variant as a chain of dependent jobs.
#
# usage: bash scripts/submit.sh VARIANT
#
# A job is limited to 24 h, so every model gets several jobs that resume from
# the last checkpoint. Jobs left over after training has finished exit at once.
# Export AUTOENCODERS to skip autoencoder training and use existing ones.
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:?usage: bash scripts/submit.sh VARIANT}"
AE_JOBS="${AE_JOBS:-3}"
DDM_JOBS="${DDM_JOBS:-7}"

# chain N REQUIREMENT SCRIPT [ARGS...]: prints the id of the last job.
# Every job waits for its predecessor and needs REQUIREMENT, so no job starts
# from incomplete data or unfinished autoencoders.
chain() {
  local n="$1" requirement="$2" dependency="$2" id
  shift 2
  for _ in $(seq "$n"); do
    id=$(sbatch --parsable --kill-on-invalid-dep=yes \
      --dependency="$dependency" "$@")
    id="${id%%;*}"
    dependency="$requirement,afterany:$id"
  done
  echo "$id"
}

data=$(sbatch --parsable scripts/00-build-dataset.sh "$VARIANT")
data="${data%%;*}"
ready="afterok:$data"
echo "data: $data"
if [ -z "${AUTOENCODERS:-}" ]; then
  target=$(chain "$AE_JOBS" "$ready" scripts/01-train-autoencoder.sh "$VARIANT" target)
  context=$(chain "$AE_JOBS" "$ready" scripts/01-train-autoencoder.sh "$VARIANT" context)
  echo "autoencoders (last jobs): $target $context"
  # the last job only succeeds once training has reached the final step
  ready="afterok:$target:$context"
fi
ddm=$(chain "$DDM_JOBS" "$ready" scripts/02-train-latent-diffusion.sh "$VARIANT")
echo "latent diffusion (last job): $ddm"
