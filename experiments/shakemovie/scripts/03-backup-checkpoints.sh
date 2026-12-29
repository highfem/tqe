#!/bin/bash -l
#SBATCH --job-name=gm1-backup
#SBATCH --account=sm115
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --partition=xfer
#SBATCH --output=slurm-%x-%j.out

# Copy the best and the two latest checkpoints of a variant to $BACKUP_DIR.
# Can run while the variant is training, and also without Slurm.
#
# usage: sbatch scripts/03-backup-checkpoints.sh VARIANT
NO_CONDA=1
source scripts/env.sh

RUN="latent_diffusion-$VARIANT"
SRC="$WORKDIR/checkpoints/$RUN"
DST="$BACKUP_DIR/$RUN"
KEEP=2

# finished checkpoints are folders named by their step, unfinished ones have a suffix
steps() { { ls "$1" 2>/dev/null || true; } | { grep -E '^[0-9]+$' || true; } | sort -n; }

latest=$(steps "$SRC/last" | tail -n 1)
if [ -z "$latest" ]; then
  echo "no checkpoint in $SRC/last, nothing to back up" >&2; exit 1
fi
saved=$(steps "$DST/last" | tail -n 1)
if [ "${saved:-0}" -gt "$latest" ]; then
  echo "the backup (step $saved) is ahead of $SRC (step $latest)." >&2
  echo "Restore it, or set BACKUP_DIR to another folder. Nothing was copied." >&2
  exit 1
fi

mkdir -p "$DST/last"
for step in $(steps "$SRC/last" | tail -n "$KEEP"); do
  [ -d "$DST/last/$step" ] && continue
  rsync -a --delete "$SRC/last/$step/" "$DST/last/$step.incoming/"
  mv "$DST/last/$step.incoming" "$DST/last/$step"
done

# training may replace the best checkpoint during the copy, so check and repeat
if [ -d "$SRC/best" ]; then
  copied=""
  for _ in 1 2 3; do
    before=$(stat -c '%i %y %z' "$SRC/best" 2>/dev/null || true)
    if rsync -a --delete "$SRC/best/" "$DST/best.incoming/" &&
      [ -n "$before" ] && [ "$before" = "$(stat -c '%i %y %z' "$SRC/best" 2>/dev/null)" ]; then
      copied=1; break
    fi
    sleep "${RETRY_SECONDS:-60}"
  done
  if [ -z "$copied" ]; then
    echo "best checkpoint changed during every copy, kept the previous backup" >&2; exit 1
  fi
  rm -rf "$DST/best.old"
  if [ -d "$DST/best" ]; then mv "$DST/best" "$DST/best.old"; fi
  mv "$DST/best.incoming" "$DST/best"
  rm -rf "$DST/best.old"
fi
cp "$SRC/config.pkl" "$DST/config.pkl"

# older steps are removed only now, after the newer ones have been copied
for step in $(steps "$DST/last" | head -n "-$KEEP"); do
  rm -rf "${DST:?}/last/$step"
done
echo "backup of $RUN in $DST: steps $(steps "$DST/last" | tr '\n' ' ')"
