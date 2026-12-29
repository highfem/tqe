# Shakemovie experiment

Training inputs for a latent flow matching model that maps global Shakemovie
synthetics (context) to observed seismograms (target). The training code is
shared with [Amatrice](../amatrice/); this directory only holds the dataset
builder, configs and Slurm scripts.

## Variants

The variants differ in the data and in the size of the transformer. All other
hyperparameters are the same.

| Variant | Traces kept if the best component has |
|---------|---------------------------------------|
| `ray_l2` | Rayleigh-window L2 misfit <= 1 |
| `ray_env` | Rayleigh-window envelope misfit <= 2 |
| `data_ratio` | 0.6 < `data_ratio` <= 5 |
| `filter_ray_l2`, `filter_ray_env`, `filter_data_ratio` | the same rules, with observations filtered to 0.005-2 Hz and synthetics to 0.005-0.05 Hz |

- `data_ratio` and `filter_data_ratio` use the large transformer (16 blocks, 1024
  channels, 16 heads, batch size 8 per GPU), as in the November 2025 runs. The
  other variants use the base one (12 blocks, 768 channels, 12 heads, batch size
  16 per GPU). Differences between these two groups are therefore not only due to
  the data.
- Undefined (NaN) misfits count as 0 and therefore pass, as in the November
  2025 runs.
- The kept traces are split 90/10 into train and test at random, so test traces
  come from earthquakes that also occur in the training set.
- Some observed records contain about 12 min of extra samples before their
  documented start time. The builder removes them; the November 2025 datasets
  did not, which left these pairs misaligned.

## Running on Daint

Create the conda environment on scratch, since it has too many files for the
quota of the home folder:

```bash
conda env create -p /capstor/scratch/cscs/$USER/gm1-shakemovie/env \
  -f ../amatrice/envs/environment.yaml
```

Jobs are charged to project `sm115`; export `SBATCH_ACCOUNT` to use another one.
Submit everything for one variant from this directory:

```bash
bash scripts/submit.sh ray_l2
```

This chains the dataset build and the latent diffusion model, and backs up the
checkpoints after each training job. To run the steps yourself:

```bash
sbatch scripts/00-build-dataset.sh ray_l2
sbatch scripts/02-train-latent-diffusion.sh ray_l2
sbatch scripts/03-backup-checkpoints.sh ray_l2
```

Resubmitting a training script resumes from its last checkpoint. Extra
arguments are passed on to `main.py`, e.g. `--config.training.n_steps=100`.

| Variable | Default | Description |
|----------|---------|-------------|
| `WORKDIR` | `/capstor/scratch/cscs/$USER/gm1-shakemovie/workdir` | Data, checkpoints and logs of all variants |
| `SHAKEMOVIE_RAW_DIR` | `raw_waveforms_shakemovie-v3` on `/capstor/store` | Raw SeisBench data |
| `BACKUP_DIR` | `kadek/gm1-shakemovie/checkpoints` on `/capstor/store` (sd28) | Permanent copy of the checkpoints |
| `CONDA_ENV` | `/capstor/scratch/cscs/$USER/gm1-shakemovie/env` | Conda environment, name or path |
| `AE_DIR` | Simon's `gm1-shakemovie/weights` on `/capstor/store` | Folder with `target_encoder` and `context_encoder` |
| `AUTOENCODERS` | the pair in `AE_DIR` | `<target>,<context>`, absolute paths or names in `$WORKDIR/checkpoints` |
| `DDM_JOBS` | `7` | Number of chained 24 h training jobs (`submit.sh`) |

A built dataset takes up to about 145 GB. Checkpoints are written to
`$WORKDIR/checkpoints/<model>-<variant>`.

## Checkpoint backup

Files on scratch are deleted automatically, which is how the weights of the
November 2025 runs were lost. `03-backup-checkpoints.sh` therefore copies the best
and the two latest checkpoints of a variant to `BACKUP_DIR`, about 18 GB for the
large and 8 GB for the base transformer. It stops without copying if the backup
is ahead of the checkpoints on scratch. To restore a backup:

```bash
rsync -a "$BACKUP_DIR/latent_diffusion-data_ratio" "$WORKDIR/checkpoints/"
```

Autoencoders trained with `01-train-autoencoder.sh` are not backed up.

## Autoencoders

All variants share one pretrained pair, a target and a context encoder, which is
also the pair the November 2025 runs used (`target_encoder-481396d8...` and
`context_encoder-a74e9f38...`, 200,000 steps). It is read in place from `AE_DIR`.
It was not trained on the splits built here, so it may have seen test traces.

To train a new pair instead, pick the variant whose data it should use, and
export the result for all later submissions:

```bash
sbatch scripts/00-build-dataset.sh ray_l2  # must finish first
sbatch scripts/01-train-autoencoder.sh ray_l2 target
sbatch scripts/01-train-autoencoder.sh ray_l2 context
export AUTOENCODERS=target_encoder-ray_l2,context_encoder-ray_l2
```
