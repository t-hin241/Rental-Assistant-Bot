"""Runtime helpers for training scripts (CPU debug or Kaggle GPU).

`scripts/kaggle_setup.py` exports `TRAIN_DEADLINE_TS`, `TRAIN_SEED`,
`TRAIN_PRECISION` and `OUTPUTS_DIR`. When a script starts in a fresh process
(not from the same kernel), `load_run_env()` reads them back from
`outputs/run_env.json`.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def outputs_dir() -> Path:
    raw = os.environ.get("OUTPUTS_DIR")
    if raw:
        return Path(raw)
    kaggle = Path("/kaggle/working")
    return (kaggle if kaggle.is_dir() else REPO_ROOT) / "outputs"


def load_run_env(path: Path | None = None) -> dict[str, str]:
    """Fill missing variables from `run_env.json`; existing env wins."""
    path = path or outputs_dir() / "run_env.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in data.items():
        os.environ.setdefault(key, str(value))
    return data


def seed_everything(seed: int | None = None) -> int:
    seed = seed if seed is not None else int(os.environ.get("TRAIN_SEED", "42"))
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
