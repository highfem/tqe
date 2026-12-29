import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shakemovie_paired_waveforms_dataset_builder as builder

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
VARIANTS = [c.name for c in builder.ShakemoviePairedWaveforms.BUILDER_CONFIGS]


def _metadata(misfits, ratios=None):
  metadata = pd.DataFrame(
    {
      f"{prefix}_{i}": np.asarray(misfits, dtype=float)[:, i]
      for prefix in ("misfit_l2_rayleigh", "misfit_env_rayleigh")
      for i in range(3)
    }
  )
  if ratios is not None:
    metadata["data_ratio"] = ratios
  return metadata


def _waveform(n, seed=0):
  return np.random.default_rng(seed).normal(size=(3, n))


def test_misfit_selection_uses_best_component_and_passes_nans():
  metadata = _metadata([[1.0, 9, 9], [1.1, 9, 9], [np.nan, 9, 9], [3, 3, 3]])
  np.testing.assert_array_equal(
    builder.SELECTIONS["ray_l2"](metadata), [True, False, True, False]
  )
  np.testing.assert_array_equal(
    builder.SELECTIONS["ray_env"](metadata), [True, True, True, False]
  )


def test_data_ratio_selection_bounds():
  ratios = ["[0.6, 1, 1]", "[0.601, 1, 99]", "[nan, 1, 1]", "[6, 6, inf]"]
  metadata = _metadata(np.zeros((4, 3)), ratios)
  np.testing.assert_array_equal(
    builder.SELECTIONS["data_ratio"](metadata), [False, True, False, False]
  )


def test_split_is_disjoint_and_complete():
  metadata = _metadata(np.tile([[0.5], [5.0]], (50, 3)))
  splits = builder.split_indices(metadata, "ray_l2")
  assert (len(splits["train"]), len(splits["test"])) == (45, 5)
  kept = np.sort(np.concatenate(list(splits.values())))
  np.testing.assert_array_equal(kept, np.arange(0, 100, 2))


def test_preprocess_drops_samples_before_the_documented_start():
  npts = builder.N_SAMPLES + 1
  signal, context = _waveform(npts), _waveform(npts, seed=1)
  padded = np.concatenate([_waveform(3594, seed=2), signal], axis=1)
  target, _ = builder.preprocess(padded, context, npts, do_filter=False)
  np.testing.assert_allclose(
    target, signal[:, : builder.N_SAMPLES].T, rtol=1e-6
  )


@pytest.mark.parametrize("problem", ["short", "dead", "nan"])
def test_preprocess_rejects_unusable_targets(problem):
  n = builder.N_SAMPLES - (problem == "short")
  target = _waveform(n)
  if problem == "dead":
    target[1] = 0.0
  elif problem == "nan":
    target[:] = np.nan
  context = _waveform(builder.N_SAMPLES)
  assert builder.preprocess(target, context, n, do_filter=False) is None


@pytest.mark.parametrize(
  ("band", "frequency", "gain"),
  [
    (builder.TARGET_BAND, 0.5, 1.0),
    (builder.TARGET_BAND, 0.001, 0.0),
    (builder.CONTEXT_BAND, 0.02, 1.0),
    (builder.CONTEXT_BAND, 0.2, 0.0),
  ],
)
def test_bandpass_gain(band, frequency, gain):
  time = np.arange(builder.N_SAMPLES) / builder.SAMPLING_RATE
  signal = np.sin(2 * np.pi * frequency * time)
  middle = slice(10_000, 20_000)
  filtered = builder.bandpass(signal, band)[middle]
  np.testing.assert_allclose(filtered, gain * signal[middle], atol=0.01)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
  "name", ["config-autoencoder.py", "config-ddm-fm-dit.py"]
)
def test_training_configs(name, variant):
  spec = importlib.util.spec_from_file_location("config", CONFIGS / name)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  config = module.get_config(variant)
  assert config.data.dataset == f"shakemovie_paired_waveforms/{variant}"
  assert config.data.image_size == (128, 928)
  assert config.representation.max_len <= builder.N_SAMPLES
  if "ddm" in name:
    assert config.data.condition_length == len(builder.META_COLUMNS)


@pytest.mark.parametrize("variant", VARIANTS)
def test_transformer_size(variant):
  path = CONFIGS / "config-ddm-fm-dit.py"
  spec = importlib.util.spec_from_file_location("config", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  config = module.get_config(variant)
  net = config.model.nn.dit_score_net
  size = (net.n_blocks, net.n_channels, net.n_heads, config.training.batch_size)
  large = variant in ("data_ratio", "filter_data_ratio")
  assert size == ((16, 1024, 16, 32) if large else (12, 768, 12, 64))
