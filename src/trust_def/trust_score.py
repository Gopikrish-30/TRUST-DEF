"""Phase 7 — trust score.

Combines calibrated confidence, normalised uncertainty, drift, and OOD into a
single trust value, OR exposes the components for a simpler two-stage policy.

Normalisation ranges are derived from TRAIN/VALIDATION statistics only (never
test), stored, and reused — so the score is not tuned on test data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .uncertainty import max_softmax_probability, predictive_entropy


@dataclass
class Normaliser:
    """Min-max normaliser fit on reference scores; clips to [0, 1]."""

    lo: float
    hi: float

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normaliser":
        return cls(lo=float(np.min(x)), hi=float(np.max(x)))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        rng = self.hi - self.lo
        if rng <= 0:
            return np.zeros_like(x, dtype="float64")
        return np.clip((x - self.lo) / rng, 0.0, 1.0)

    def to_dict(self) -> dict[str, float]:
        return {"lo": self.lo, "hi": self.hi}


def fit_normalisers(proba_ref: np.ndarray) -> dict[str, Normaliser]:
    """Fit uncertainty normalisers on a reference (validation) partition."""
    return {
        "entropy": Normaliser.fit(predictive_entropy(proba_ref)),
        "confidence": Normaliser.fit(max_softmax_probability(proba_ref)),
    }


def weighted_trust_score(
    proba: np.ndarray,
    normalisers: dict[str, Normaliser],
    drift_norm: np.ndarray | None,
    ood_norm: np.ndarray | None,
    weights: dict[str, float],
) -> np.ndarray:
    """T = w_c*C + w_u*(1-U~) + w_d*(1-D~) + w_o*(1-O~), components in [0,1]."""
    conf = normalisers["confidence"](max_softmax_probability(proba))
    unc = normalisers["entropy"](predictive_entropy(proba))
    n = len(proba)
    d = drift_norm if drift_norm is not None else np.zeros(n)
    o = ood_norm if ood_norm is not None else (1.0 - max_softmax_probability(proba))
    T = (
        weights.get("w_confidence", 0.4) * conf
        + weights.get("w_uncertainty", 0.3) * (1.0 - unc)
        + weights.get("w_drift", 0.15) * (1.0 - d)
        + weights.get("w_ood", 0.15) * (1.0 - o)
    )
    total = sum(
        weights.get(k, 0.0) for k in ("w_confidence", "w_uncertainty", "w_drift", "w_ood")
    )
    return T / total if total > 0 else T
