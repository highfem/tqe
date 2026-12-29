# Shared settings, sourced by all jobs. Override by exporting the variables.
export SHAKEMOVIE_RAW_DIR="${SHAKEMOVIE_RAW_DIR:-/capstor/store/cscs/sdsc/sd28/migrated_store_16_01_2025/data-raw/gm1/raw_waveforms_shakemovie-v3}"
# One autoencoder pair for all variants: the one used by the November 2025 runs.
# Absolute paths, or names of checkpoints in $WORKDIR/checkpoints.
AE_DIR="${AE_DIR:-/capstor/store/cscs/sdsc/sd28/migrated_store_16_01_2025/users/simon/gm1-shakemovie/weights}"
AUTOENCODERS="${AUTOENCODERS:-$AE_DIR/target_encoder,$AE_DIR/context_encoder}"
ROOT=/capstor/scratch/cscs/$USER/gm1-shakemovie
export WORKDIR="${WORKDIR:-$ROOT/workdir}"
CONDA_ENV="${CONDA_ENV:-$ROOT/env}"  # name or path
# Permanent copy of the checkpoints: files on scratch are deleted automatically.
BACKUP_DIR="${BACKUP_DIR:-/capstor/store/cscs/sdsc/sd28/migrated_store_16_01_2025/kadek/gm1-shakemovie/checkpoints}"
export PYTHONNOUSERSITE=1  # ignore packages in ~/.local

VARIANT="${1:?usage: <script> VARIANT}"
case "$VARIANT" in
  ray_l2|ray_env|data_ratio|filter_ray_l2|filter_ray_env|filter_data_ratio) ;;
  *) echo "unknown variant '$VARIANT'" >&2; exit 1 ;;
esac

# jobs are submitted from experiments/shakemovie
if [ ! -f configs/config-ddm-fm-dit.py ]; then
  echo "submit from experiments/shakemovie" >&2; exit 1
fi
export PYTHONPATH="$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORKDIR/data" "$WORKDIR/wandb"

if [ -z "${NO_CONDA:-}" ]; then
  source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
fi
set -euo pipefail
