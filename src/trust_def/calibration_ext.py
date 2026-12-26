"""Extended post-hoc probability calibration (zero-retraining upgrade).

Reads saved probability arrays (and true pre-softmax logits when available,
e.g. from neural models) and benchmarks four calibrators strictly fitted on
the dedicated calibration partition (never test):
  * temperature   -- scalar T > 0 minimizing NLL (Guo et al., 2017)
  * isotonic      -- per-class isotonic regression + renormalization
  * beta          -- Beta calibration for binary tasks (Kull et al., 2017)
  * dirichlet     -- regularized ODIR Dirichlet calibration (Kull et al., 2019)

Also reports 15-bin Equal-Width ECE, Equal-Mass Adaptive ECE (AECE), NLL,
and multiclass Brier score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression

from .calibration import brier_score, expected_calibration_error, nll
from .config_loader import Config
from .utils import get_logger, read_json, write_json

LOG = get_logger("trust_def.calibration_ext")

_EPS = 1e-12


def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - z.max(axis=1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.clip(e.sum(axis=1, keepdims=True), _EPS, None)


def _to_logits(proba: np.ndarray, logits: np.ndarray | None = None) -> np.ndarray:
    if logits is not None:
        return np.asarray(logits, dtype=np.float64)
    return np.log(np.clip(np.asarray(proba, dtype=np.float64), _EPS, 1.0))


def adaptive_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Equal-mass quantile-binned Expected Calibration Error (AECE)."""
    n = len(confidences)
    if n == 0:
        return 0.0
    order = np.argsort(confidences)
    conf_s = confidences[order]
    corr_s = correct[order]
    splits = np.array_split(np.arange(n), min(n_bins, n))
    aece = 0.0
    for idx in splits:
        if len(idx) == 0:
            continue
        aece += (len(idx) / n) * abs(float(corr_s[idx].mean()) - float(conf_s[idx].mean()))
    return float(aece)


def compute_calibration_metrics(
    proba: np.ndarray, y_idx: np.ndarray, n_bins: int = 15
) -> dict[str, float]:
    proba = np.asarray(proba, dtype=np.float64)
    conf = proba.max(axis=1)
    preds = proba.argmax(axis=1)
    correct = (preds == y_idx).astype(np.float64)
    ece, _ = expected_calibration_error(conf, correct, n_bins=n_bins)
    return {
        "ece": float(ece),
        "aece": adaptive_ece(conf, correct, n_bins=n_bins),
        "nll": float(nll(proba, y_idx)),
        "brier": float(brier_score(proba, y_idx, n_classes=proba.shape[1])),
        "accuracy": float(correct.mean()),
    }


# ---------------------------------------------------------------------------
# 1. Temperature scaling (true logits when available, else log(p))
# ---------------------------------------------------------------------------
def fit_temperature_logits(
    proba_cal: np.ndarray,
    y_cal_idx: np.ndarray,
    logits_cal: np.ndarray | None = None,
    t_bounds: tuple[float, float] = (0.05, 50.0),
) -> float:
    z = _to_logits(proba_cal, logits_cal)
    n = len(y_cal_idx)
    lo, hi = np.log(t_bounds[0]), np.log(t_bounds[1])

    def obj(log_t: float) -> float:
        p = _softmax(z / np.exp(log_t))
        return float(-np.log(np.clip(p[np.arange(n), y_cal_idx], _EPS, 1.0)).mean())

    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
    return float(np.exp(res.x))


def apply_temperature_logits(
    proba: np.ndarray, temperature: float, logits: np.ndarray | None = None
) -> np.ndarray:
    z = _to_logits(proba, logits)
    return _softmax(z / float(temperature))


# ---------------------------------------------------------------------------
# 2. Isotonic regression (one-vs-rest + renormalization)
# ---------------------------------------------------------------------------
def fit_isotonic(proba_cal: np.ndarray, y_cal_idx: np.ndarray) -> list[IsotonicRegression]:
    proba_cal = np.asarray(proba_cal, dtype=np.float64)
    n_classes = proba_cal.shape[1]
    models: list[IsotonicRegression] = []
    if n_classes == 2:
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        ir.fit(proba_cal[:, 1], (y_cal_idx == 1).astype(np.float64))
        models.append(ir)
    else:
        for k in range(n_classes):
            ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            ir.fit(proba_cal[:, k], (y_cal_idx == k).astype(np.float64))
            models.append(ir)
    return models


def apply_isotonic(proba: np.ndarray, models: list[IsotonicRegression]) -> np.ndarray:
    proba = np.asarray(proba, dtype=np.float64)
    n_classes = proba.shape[1]
    if n_classes == 2:
        p1 = np.clip(models[0].predict(proba[:, 1]), _EPS, 1.0 - _EPS)
        return np.column_stack([1.0 - p1, p1])
    out = np.column_stack([np.clip(m.predict(proba[:, k]), _EPS, 1.0) for k, m in enumerate(models)])
    row_sums = out.sum(axis=1, keepdims=True)
    # Guard rows where all OvR calibrators output 0.
    bad = (row_sums[:, 0] <= _EPS * n_classes)
    if bad.any():
        out[bad] = 1.0 / n_classes
        row_sums = out.sum(axis=1, keepdims=True)
    return out / row_sums


# ---------------------------------------------------------------------------
# 3. Beta calibration (binary only; Kull et al., AISTATS 2017)
#    logit(p_cal) = a * log(p) - b * log(1 - p) + c, with a >= 0, b >= 0
# ---------------------------------------------------------------------------
def fit_beta_calibration(proba_cal: np.ndarray, y_cal_idx: np.ndarray) -> np.ndarray:
    p1 = np.clip(np.asarray(proba_cal, dtype=np.float64)[:, 1], _EPS, 1.0 - _EPS)
    y = (y_cal_idx == 1).astype(np.float64)
    lp = np.log(p1)
    l1p = np.log(1.0 - p1)

    def obj(params: np.ndarray) -> float:
        a, b, c = params
        z = np.clip(a * lp - b * l1p + c, -40.0, 40.0)
        q = 1.0 / (1.0 + np.exp(-z))
        loss = -(y * np.log(np.clip(q, _EPS, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - q, _EPS, 1.0))).mean()
        return float(loss)

    res = minimize(
        obj,
        x0=np.array([1.0, 1.0, 0.0]),
        bounds=[(0.0, 20.0), (0.0, 20.0), (-20.0, 20.0)],
        method="L-BFGS-B",
    )
    return res.x.astype(np.float64)


def apply_beta_calibration(proba: np.ndarray, params: np.ndarray) -> np.ndarray:
    p1 = np.clip(np.asarray(proba, dtype=np.float64)[:, 1], _EPS, 1.0 - _EPS)
    a, b, c = params
    z = np.clip(a * np.log(p1) - b * np.log(1.0 - p1) + c, -40.0, 40.0)
    q1 = np.clip(1.0 / (1.0 + np.exp(-z)), _EPS, 1.0 - _EPS)
    return np.column_stack([1.0 - q1, q1])


# ---------------------------------------------------------------------------
# 4. Dirichlet calibration with ODIR regularization (Kull et al., NeurIPS 2019)
#    z_cal = W @ log(p) + b
# ---------------------------------------------------------------------------
def fit_dirichlet_calibration(
    proba_cal: np.ndarray,
    y_cal_idx: np.ndarray,
    lam_offdiag: float = 1e-3,
    mu_bias: float = 1e-3,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    lp = np.log(np.clip(np.asarray(proba_cal, dtype=np.float64), _EPS, 1.0))
    n, k = lp.shape
    offdiag_mask = 1.0 - np.eye(k)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return theta[: k * k].reshape(k, k), theta[k * k :]

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W, b = unpack(theta)
        z = lp @ W.T + b
        p = _softmax(z)
        nll_val = -np.log(np.clip(p[np.arange(n), y_cal_idx], _EPS, 1.0)).mean()
        reg_W = lam_offdiag * float(((W * offdiag_mask) ** 2).sum()) / k
        reg_b = mu_bias * float((b ** 2).sum()) / k
        loss = float(nll_val + reg_W + reg_b)

        diff = p
        diff[np.arange(n), y_cal_idx] -= 1.0
        diff /= n
        gW = diff.T @ lp + (2.0 * lam_offdiag / k) * (W * offdiag_mask)
        gb = diff.sum(axis=0) + (2.0 * mu_bias / k) * b
        return loss, np.concatenate([gW.ravel(), gb])

    theta0 = np.concatenate([np.eye(k).ravel(), np.zeros(k)])
    res = minimize(
        obj_and_grad,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    W_opt, b_opt = unpack(res.x)
    return W_opt.astype(np.float64), b_opt.astype(np.float64)


def apply_dirichlet_calibration(
    proba: np.ndarray, W: np.ndarray, b: np.ndarray
) -> np.ndarray:
    lp = np.log(np.clip(np.asarray(proba, dtype=np.float64), _EPS, 1.0))
    return _softmax(lp @ W.T + b)


def evaluate_all_calibrators(
    classes: list[str],
    proba_cal: np.ndarray,
    y_cal: np.ndarray,
    proba_test: np.ndarray,
    y_test: np.ndarray,
    logits_cal: np.ndarray | None = None,
    logits_test: np.ndarray | None = None,
    n_bins: int = 15,
    max_fit_rows: int = 500_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare uncalibrated, temperature, isotonic, beta (binary), and Dirichlet."""
    cls_index = {str(c): i for i, c in enumerate(classes)}
    y_cal_idx = np.array([cls_index[str(c)] for c in y_cal], dtype=np.int64)
    y_test_idx = np.array([cls_index[str(c)] for c in y_test], dtype=np.int64)
    n_classes = len(classes)

    # Optional deterministic subsample solely for expensive L-BFGS/isotonic fits.
    if len(y_cal_idx) > max_fit_rows:
        rng = np.random.default_rng(seed)
        fit_idx = rng.choice(len(y_cal_idx), size=max_fit_rows, replace=False)
        p_fit, y_fit = proba_cal[fit_idx], y_cal_idx[fit_idx]
        z_fit = logits_cal[fit_idx] if logits_cal is not None else None
    else:
        p_fit, y_fit, z_fit = proba_cal, y_cal_idx, logits_cal

    out: dict[str, Any] = {
        "n_cal_fit": int(len(y_fit)),
        "n_test": int(len(y_test_idx)),
        "used_true_logits": bool(logits_cal is not None and logits_test is not None),
        "methods": {},
    }
    out["methods"]["uncalibrated"] = compute_calibration_metrics(proba_test, y_test_idx, n_bins)

    T = fit_temperature_logits(p_fit, y_fit, logits_cal=z_fit)
    p_temp = apply_temperature_logits(proba_test, T, logits=logits_test)
    m_temp = compute_calibration_metrics(p_temp, y_test_idx, n_bins)
    m_temp["temperature"] = T
    out["methods"]["temperature"] = m_temp

    iso_models = fit_isotonic(p_fit, y_fit)
    p_iso = apply_isotonic(proba_test, iso_models)
    out["methods"]["isotonic"] = compute_calibration_metrics(p_iso, y_test_idx, n_bins)

    if n_classes == 2:
        beta_params = fit_beta_calibration(p_fit, y_fit)
        p_beta = apply_beta_calibration(proba_test, beta_params)
        m_beta = compute_calibration_metrics(p_beta, y_test_idx, n_bins)
        m_beta["params"] = {"a": float(beta_params[0]), "b": float(beta_params[1]), "c": float(beta_params[2])}
        out["methods"]["beta"] = m_beta
    else:
        W, b = fit_dirichlet_calibration(p_fit, y_fit)
        p_dir = apply_dirichlet_calibration(proba_test, W, b)
        out["methods"]["dirichlet"] = compute_calibration_metrics(p_dir, y_test_idx, n_bins)

    # Identify best calibrator by ECE and by NLL.
    out["best_by_ece"] = min(out["methods"], key=lambda k: out["methods"][k]["ece"])
    out["best_by_nll"] = min(out["methods"], key=lambda k: out["methods"][k]["nll"])
    return out


def run(config: Config) -> Path:
    ds_name = config["dataset"]["name"]
    manifest_path = config.path("metrics_dir") / f"train_manifest_{ds_name}.json"
    manifest = read_json(manifest_path)
    n_bins = int(config.get("calibration", {}).get("ece_bins", 15))
    results: dict[str, Any] = {"dataset": ds_name, "models": []}

    for art in manifest["runs"]:
        if "error" in art:
            continue
        parts = art.get("partitions", {})
        if "calibration" not in parts or "test" not in parts:
            continue
        with np.load(parts["calibration"], allow_pickle=False) as d_cal:
            p_cal, y_cal = d_cal["proba"], d_cal["y_true"]
            z_cal = d_cal["logits"] if "logits" in d_cal.files else None
        with np.load(parts["test"], allow_pickle=False) as d_te:
            p_te, y_te = d_te["proba"], d_te["y_true"]
            z_te = d_te["logits"] if "logits" in d_te.files else None
        res = evaluate_all_calibrators(
            art["classes"], p_cal, y_cal, p_te, y_te,
            logits_cal=z_cal, logits_test=z_te, n_bins=n_bins, seed=int(art["seed"]),
        )
        res.update({"model": art["model"], "task": art["task"], "seed": int(art["seed"])})
        results["models"].append(res)
        LOG.info(
            "%s/%s/seed%s best_ECE=%s (%.4f) best_NLL=%s (%.4f)",
            art["model"], art["task"], art["seed"],
            res["best_by_ece"], res["methods"][res["best_by_ece"]]["ece"],
            res["best_by_nll"], res["methods"][res["best_by_nll"]]["nll"],
        )

    out = config.path("metrics_dir") / f"calibration_ext_{ds_name}.json"
    write_json(results, out)
    LOG.info("Extended calibration metrics -> %s", out)
    return out
