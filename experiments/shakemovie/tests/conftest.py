import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "dataset" / "shakemovie_paired_waveforms"))

os.environ.setdefault("JAX_PLATFORMS", "cpu")
