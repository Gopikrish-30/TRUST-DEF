"""Non-probability OOD baselines and drift-aware selective gating.

Addresses two core reviewer critiques from TRUST-DEF Stage 3:
  1. Adds non-probability OOD detectors (Mahalanobis distance, Energy score,
     Isolation Forest) alongside entropy and 1-MSP.
  2. Connects feature-space OOD/drift directly to the selective gate so binary
     entropy cannot saturate silently near ln(2) under cross-network PSI shift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Helmholtz free energy OOD score (Liu et al., NeurIPS 2020).

    Higher returned score => more out-of-distribution (negated energy).
    """
    z = np.asarray(logits, dtype=np.float64)
    return -(temperature * logsumexp(z / temperature, axis=1))


@dataclass
class MahalanobisOOD:
    """Class-conditional or global regularized Mahalanobis distance detector."""

    means: np.ndarray
    precision: np.ndarray

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray | None = None,
        max_fit_rows: int = 200_000,
        reg: float = 1e-4,
        seed: int = 42,
    ) -> "MahalanobisOOD":
        X = np.asarray(X, dtype=np.float64)
        if len(X) > max_fit_rows:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), size=max_fit_rows, replace=False)
            X = X[idx]
            y = np.asarray(y)[idx] if y is not None else None

        if y is None:
            lw = LedoitWolf(assume_centered=False).fit(X)
            cov = lw.covariance_ + reg * np.eye(X.shape[1])
            means = lw.location_[None, :]
        else:
            y = np.asarray(y)
            uniq = np.unique(y)
            means = np.stack([X[y == c].mean(axis=0) for c in uniq], axis=0)
            # Pooled within-class residuals -> shared precision matrix.
            res = np.empty_like(X)
            for i, c in enumerate(uniq):
                mask = y == c
                res[mask] = X[mask] - means[i]
            lw = LedoitWolf(assume_centered=True).fit(res)
            cov = lw.covariance_ + reg * np.eye(X.shape[1])

        precision = np.linalg.pinv(cov)
        return cls(means=means, precision=precision)

    def score(self, X: np.ndarray, batch_size: int = 50_000) -> np.ndarray:
        """Minimum squared Mahalanobis distance across fitted class centroids."""
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            xb = X[start : start + batch_size]
            dists = []
            for mu in self.means:
                diff = xb - mu
                # (diff @ precision) * diff summed row-wise
                d2 = np.sum((diff @ self.precision) * diff, axis=1)
                dists.append(d2)
            out[start : start + batch_size] = np.min(np.stack(dists, axis=1), axis=1)
        return out


@dataclass
class IsolationForestOOD:
    """Memory-bounded Isolation Forest wrapper returning higher = more anomalous."""

    model: IsolationForest

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        max_fit_rows: int = 100_000,
        n_estimators: int = 100,
        seed: int = 42,
    ) -> "IsolationForestOOD":
        X = np.asarray(X, dtype=np.float32)
        if len(X) > max_fit_rows:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), size=max_fit_rows, replace=False)
            X = X[idx]
        iso = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(256, len(X)),
            random_state=seed,
            n_jobs=-1,
        )
        iso.fit(X)
        return cls(model=iso)

    def score(self, X: np.ndarray, batch_size: int = 50_000) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            # Negate decision_function so higher => more anomalous/OOD.
            out[start : start + batch_size] = -self.model.decision_function(X[start : start + batch_size])
        return out


def evaluate_ood_separation(
    score_known: np.ndarray,
    score_ood: np.ndarray,
    score_val_known: np.ndarray,
    target_fpr: float = 0.05,
) -> dict[str, float]:
    sk = np.asarray(score_known, dtype=np.float64)
    so = np.asarray(score_ood, dtype=np.float64)
    sv = np.asarray(score_val_known, dtype=np.float64)
    labels = np.concatenate([np.zeros(len(sk)), np.ones(len(so))])
    scores = np.concatenate([sk, so])
    thr = float(np.quantile(sv, 1.0 - target_fpr))
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "val_threshold": thr,
        "ood_recall_at_val_fpr": float((so > thr).mean()),
        "known_fpr_realised": float((sk > thr).mean()),
    }


@dataclass
class DriftAwareGate:
    """Two-signal selective gate combining MSP confidence and feature-space OOD.

    Accepts a flow iff BOTH:
      * calibrated MSP >= tau_msp   (in-distribution confidence bound)
      * feature OOD score <= tau_ood (prevents silent binary-entropy saturation)
    """

    tau_msp: float
    tau_ood: float

    @classmethod
    def fit(
        cls,
        msp_val: np.ndarray,
        correct_val: np.ndarray,
        ood_val: np.ndarray,
        target_risk: float = 0.01,
        ood_fpr: float = 0.05,
    ) -> "DriftAwareGate":
        from .conformal import select_val_threshold

        sel = select_val_threshold(msp_val, correct_val, target_risk=target_risk)
        tau_ood = float(np.quantile(np.asarray(ood_val, dtype=np.float64), 1.0 - ood_fpr))
        return cls(tau_msp=float(sel["tau_val"]), tau_ood=tau_ood)

    def decide(self, msp: np.ndarray, ood: np.ndarray) -> np.ndarray:
        """Return boolean accept mask (True = ACCEPT, False = DEFER)."""
        return (np.asarray(msp) >= self.tau_msp) & (np.asarray(ood) <= self.tau_ood)

    def evaluate(
        self, msp: np.ndarray, ood: np.ndarray, correct: np.ndarray | None = None
    ) -> dict[str, Any]:
        accept = self.decide(msp, ood)
        res: dict[str, Any] = {
            "tau_msp": self.tau_msp,
            "tau_ood": self.tau_ood,
            "coverage": float(accept.mean()),
            "defer_rate": float((~accept).mean()),
            "defer_by_msp_only": float((np.asarray(msp) < self.tau_msp).mean()),
            "defer_by_ood_only": float((np.asarray(ood) > self.tau_ood).mean()),
            "defer_by_ood_rescued": float(((np.asarray(msp) >= self.tau_msp) & (np.asarray(ood) > self.tau_ood)).mean()),
        }
        if correct is not None:
            c = np.asarray(correct, dtype=np.float64)
            res["accepted_risk"] = float(1.0 - c[accept].mean()) if accept.any() else None
            res["deferred_error_rate"] = float(1.0 - c[~accept].mean()) if (~accept).any() else None
        return res
