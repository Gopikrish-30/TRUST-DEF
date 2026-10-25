"""Shared pytest fixtures: synthetic NF-ToN-IoT-v2-shaped data + config."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from trust_def.config_loader import Config  # noqa: E402


@pytest.fixture(scope="session")
def config() -> Config:
    return Config.load(REPO / "configs" / "nf_ton_iot_v2.yaml")


@pytest.fixture
def synthetic_df(config: Config) -> pd.DataFrame:
    """Build a small frame with the exact NF-v2 columns + labels.

    Includes a few host pairs so grouped-split leakage tests are meaningful,
    and all 10 classes so splitting/stratification exercises every branch.
    """
    rng = np.random.default_rng(0)
    n = 4000
    classes = list(config["dataset"]["classes"].keys())
    data: dict[str, np.ndarray] = {}
    for f in config.all_features:
        if f in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR"):
            # limited set of host pairs to create groups
            data[f] = rng.integers(0, 50, size=n)
        else:
            data[f] = rng.gamma(2.0, 2.0, size=n).astype("float64")
    df = pd.DataFrame(data)
    attack = rng.choice(classes, size=n, p=_class_probs(len(classes)))
    df[config.multiclass_label_col] = attack
    df[config.binary_label_col] = (attack != config.benign_class_name).astype(int)
    return df


def _class_probs(k: int) -> list[float]:
    w = np.linspace(3.0, 1.0, k)
    return (w / w.sum()).tolist()
