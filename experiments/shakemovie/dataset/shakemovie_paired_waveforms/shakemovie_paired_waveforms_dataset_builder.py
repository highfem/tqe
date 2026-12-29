"""TFDS builder for paired observed/synthetic Shakemovie waveforms.

One builder config per experiment. Build a config with:

  tfds build --config=ray_l2 --data_dir=<WORKDIR>/data
"""

import dataclasses
import os
import pathlib

import numpy as np
import pandas as pd
import tensorflow_datasets as tfds
from h5py import File
from scipy.signal import butter, sosfiltfilt

RAW_DIR = os.environ.get(
  "SHAKEMOVIE_RAW_DIR",
  "/capstor/store/cscs/sdsc/sd28/migrated_store_16_01_2025/data-raw/gm1/"
  "raw_waveforms_shakemovie-v3",
)
N_SAMPLES = 30006
SAMPLING_RATE = 5.0
PAIR_KEYS = ["source_id", "station_network_code", "station_code"]
META_COLUMNS = [
  "station_longitude_deg",
  "station_latitude_deg",
  "source_latitude_deg",
  "source_longitude_deg",
  "source_magnitude",
  "source_depth_m",
]
# corner frequencies in Hz of the `filter_*` configs
TARGET_BAND = (0.005, 2.0)
CONTEXT_BAND = (0.005, 0.05)


def _component_minimum(metadata, prefix):
  # A trace is kept if its best component passes. NaNs count as 0, i.e.,
  # traces with an undefined misfit pass, as in the November 2025 runs.
  columns = [f"{prefix}_{i}" for i in range(3)]
  return np.nan_to_num(metadata[columns].to_numpy(float)).min(axis=1)


def _data_ratio_minimum(metadata):
  ratios = metadata["data_ratio"].str.strip("[]").str.split(",", expand=True)
  return np.nan_to_num(ratios.to_numpy(float)).min(axis=1)


def _select_ray_l2(metadata):
  return _component_minimum(metadata, "misfit_l2_rayleigh") <= 1.0


def _select_ray_env(metadata):
  return _component_minimum(metadata, "misfit_env_rayleigh") <= 2.0


def _select_data_ratio(metadata):
  ratio = _data_ratio_minimum(metadata)
  return (ratio > 0.6) & (ratio <= 5.0)


SELECTIONS = {
  "ray_l2": _select_ray_l2,
  "ray_env": _select_ray_env,
  "data_ratio": _select_data_ratio,
}


def split_indices(metadata, selection):
  """Select traces, then split them 90/10 into train and test rows."""
  indices = np.flatnonzero(SELECTIONS[selection](metadata))
  indices = np.random.default_rng(seed=42).permutation(indices)
  num_train_samples = int(len(indices) * 0.9)
  # tfds shuffles by example key, so rows can be read in file order
  return {
    "train": np.sort(indices[:num_train_samples]),
    "test": np.sort(indices[num_train_samples:]),
  }


def bandpass(waveform, band):
  """Zero-phase fourth-order Butterworth band-pass over the last axis."""
  sos = butter(4, band, btype="bandpass", fs=SAMPLING_RATE, output="sos")
  return sosfiltfilt(sos, waveform, axis=-1)


def preprocess(target, context, target_npts, do_filter):
  """Align, trim and optionally filter a pair; None if it is unusable."""
  # Some observed records hold ~12 min of extra samples before the documented
  # start time, so the last `target_npts` samples are the ones that align.
  target = target[:, -target_npts:]
  target, context = target[:, :N_SAMPLES], context[:, :N_SAMPLES]
  if target.shape != (3, N_SAMPLES) or context.shape != (3, N_SAMPLES):
    return None
  target = np.nan_to_num(target, posinf=0.0, neginf=0.0)
  context = np.nan_to_num(context, posinf=0.0, neginf=0.0)
  if np.any(np.ptp(target, axis=1) == 0.0):
    return None
  if do_filter:
    target = bandpass(target, TARGET_BAND)
    context = bandpass(context, CONTEXT_BAND)
  return target.T.astype(np.float32), context.T.astype(np.float32)


@dataclasses.dataclass(kw_only=True)
class ShakemovieConfig(tfds.core.BuilderConfig):
  selection: str
  do_filter: bool


class ShakemoviePairedWaveforms(tfds.core.GeneratorBasedBuilder):
  VERSION = tfds.core.Version("2.0.0")
  RELEASE_NOTES = {
    "2.0.0": "One config per experiment; align over-long observed records.",
  }
  BUILDER_CONFIGS = [
    ShakemovieConfig(
      name=f"{prefix}{selection}", selection=selection, do_filter=bool(prefix)
    )
    for prefix in ("", "filter_")
    for selection in SELECTIONS
  ]

  def _info(self) -> tfds.core.DatasetInfo:
    """Returns the dataset metadata."""
    return self.dataset_info_from_configs(
      features=tfds.features.FeaturesDict(
        {
          "target": tfds.features.Tensor(shape=(None, 3), dtype=np.float32),
          "context": tfds.features.Tensor(shape=(None, 3), dtype=np.float32),
          "meta": tfds.features.Tensor(shape=(None,), dtype=np.float32),
        }
      ),
    )

  def _split_generators(self, dl_manager: tfds.download.DownloadManager):
    raw_dir = pathlib.Path(RAW_DIR)
    observed = pd.read_csv(raw_dir / "observed/metadata.csv", low_memory=False)
    synthetic = pd.read_csv(
      raw_dir / "synthetic/metadata.csv", low_memory=False
    )
    # trace names differ between the files where start times round to different
    # seconds, hence pairs are matched by row
    if not observed[PAIR_KEYS].equals(synthetic[PAIR_KEYS]):
      raise ValueError("observed and synthetic metadata rows do not match")
    splits = split_indices(observed, self.builder_config.selection)
    return {
      name: self._generate_examples(raw_dir, observed, synthetic, indices)
      for name, indices in splits.items()
    }

  def _generate_examples(self, raw_dir, observed, synthetic, indices):
    target_names = observed["trace_name"].to_numpy()
    context_names = synthetic["trace_name"].to_numpy()
    target_npts = observed["trace_ntps"].to_numpy()
    meta = observed[META_COLUMNS].to_numpy(np.float32)
    with (
      File(raw_dir / "observed/waveforms.hdf5", "r") as targets,
      File(raw_dir / "synthetic/waveforms.hdf5", "r") as contexts,
    ):
      for idx in indices:
        pair = preprocess(
          targets["data"][target_names[idx]][()],
          contexts["data"][context_names[idx]][()],
          target_npts[idx],
          self.builder_config.do_filter,
        )
        if pair is None:
          continue
        target, context = pair
        yield (
          int(idx),
          {"target": target, "context": context, "meta": meta[idx]},
        )
