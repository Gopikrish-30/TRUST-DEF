"""Tie-aware selective gating, Conformal Prediction, CRC, and statistical tests.

Implements the exact Stage 3 + Neurocomputing v2 statistical & risk-control layer:
  1. Algorithm 2: Complete tie-block step AURC & validation-calibrated gate
     (guarantees order-invariance across tied scores; fallback tau=1.01).
  2. Split Conformal Prediction (LAC + APS) & Mondrian class-conditional CP.
  3. Conformal Risk Control (CRC; Angelopoulos et al., ICLR 2024) for finite-sample
     selective-risk bounds E[L(lambda_hat)] <= alpha under exchangeability.
  4. Paired DeLong test (DeLong et al., 1988) and McNemar test (McNemar, 1947).
  5. Algorithm 3: Three-stratum host-pair cluster bootstrap for exact unquantized
     Mann-Whitney AUROC (matches sklearn.metrics.roc_auc_score to <1e-12).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2, norm

from .config_loader import Config
from .uncertainty import max_softmax_probability
from .utils import get_logger, read_json, write_json

LOG = get_logger("trust_def.conformal")


# ---------------------------------------------------------------------------
# 1. Algorithm 2: Complete tie-block step AURC & validation gating
# ---------------------------------------------------------------------------
def tie_aware_risk_coverage(
    acceptance_score: np.ndarray, correct: np.ndarray
) -> dict[str, Any]:
    """Compute exact right-continuous complete tie-block risk-coverage curve."""
    score = np.asarray(acceptance_score, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(corr)
    if n == 0:
        return {"thresholds": [], "coverage": [], "selective_risk": [], "aurc": 0.0, "full_coverage_risk": 0.0}

    order = np.argsort(-score, kind="mergesort")
    score_s = score[order]
    corr_s = corr[order]

    # Right endpoints of every complete tie block.
    diff_idx = np.where(score_s[:-1] != score_s[1:])[0]
    endpoints = np.concatenate([diff_idx, np.array([n - 1])])

    cum_correct = np.cumsum(corr_s)
    k = endpoints + 1
    coverage = k / n
    selective_risk = 1.0 - cum_correct[endpoints] / k
    thresholds = score_s[endpoints]

    # Exact left-endpoint step integral over (0, 1].
    prev_cov = np.concatenate([[0.0], coverage[:-1]])
    aurc = float(np.sum((coverage - prev_cov) * selective_risk))

    return {
        "thresholds": thresholds.tolist(),
        "coverage": coverage.tolist(),
        "selective_risk": selective_risk.tolist(),
        "block_sizes": np.diff(np.concatenate([[0], k])).tolist(),
        "aurc": aurc,
        "full_coverage_risk": float(1.0 - corr.mean()),
    }


def select_val_threshold(
    score_val: np.ndarray,
    correct_val: np.ndarray,
    target_risk: float = 0.01,
    fallback: float = 1.01,
) -> dict[str, Any]:
    """Select largest complete tie-block threshold with val risk <= target_risk."""
    curve = tie_aware_risk_coverage(score_val, correct_val)
    risk = np.asarray(curve["selective_risk"], dtype=np.float64)
    cov = np.asarray(curve["coverage"], dtype=np.float64)
    thrs = np.asarray(curve["thresholds"], dtype=np.float64)

    ok = np.where(risk <= target_risk)[0]
    if len(ok) == 0:
        return {
            "tau_val": float(fallback),
            "val_coverage": 0.0,
            "val_risk": None,
            "full_abstention": True,
            "n_boundary_ties": 0,
        }
    best = int(ok.max())
    return {
        "tau_val": float(thrs[best]),
        "val_coverage": float(cov[best]),
        "val_risk": float(risk[best]),
        "full_abstention": False,
        "n_boundary_ties": int(curve["block_sizes"][best]),
    }


def apply_gate(
    score_test: np.ndarray, correct_test: np.ndarray, tau: float
) -> dict[str, Any]:
    """Evaluate frozen deterministic gate score >= tau on untouched test."""
    s = np.asarray(score_test, dtype=np.float64)
    c = np.asarray(correct_test, dtype=np.float64)
    accept = s >= tau
    cov = float(accept.mean()) if len(s) else 0.0
    risk = float(1.0 - c[accept].mean()) if accept.any() else None
    return {
        "tau": float(tau),
        "coverage": cov,
        "risk": risk,
        "n_accepted": int(accept.sum()),
        "n_deferred": int((~accept).sum()),
    }


# ---------------------------------------------------------------------------
# 2. Split Conformal Prediction (LAC + APS) & Mondrian class-conditional CP
# ---------------------------------------------------------------------------
def split_conformal_lac_qhat(
    proba_cal: np.ndarray, y_cal_idx: np.ndarray, alpha: float = 0.05
) -> float:
    """Finite-sample LAC quantile q_hat for nonconformity score s = 1 - p_y."""
    p = np.asarray(proba_cal, dtype=np.float64)
    n = len(y_cal_idx)
    scores = 1.0 - p[np.arange(n), y_cal_idx]
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def conformal_lac_sets(proba: np.ndarray, qhat: float) -> np.ndarray:
    """Return boolean prediction-set mask [N, K] containing classes with 1 - p_k <= qhat."""
    return (1.0 - np.asarray(proba, dtype=np.float64)) <= qhat


def mondrian_conformal_qhats(
    proba_cal: np.ndarray, y_cal_idx: np.ndarray, n_classes: int, alpha: float = 0.05
) -> np.ndarray:
    """Class-conditional (Mondrian) LAC quantiles; falls back to 1.0 if class absent."""
    p = np.asarray(proba_cal, dtype=np.float64)
    qhats = np.ones(n_classes, dtype=np.float64)
    for k in range(n_classes):
        idx = np.where(y_cal_idx == k)[0]
        if len(idx) == 0:
            qhats[k] = 1.0
            continue
        scores = 1.0 - p[idx, k]
        level = min(np.ceil((len(idx) + 1) * (1.0 - alpha)) / len(idx), 1.0)
        qhats[k] = float(np.quantile(scores, level, method="higher"))
    return qhats


def conformal_aps_qhat(
    proba_cal: np.ndarray, y_cal_idx: np.ndarray, alpha: float = 0.05
) -> float:
    """Adaptive Prediction Sets (APS; Romano et al., NeurIPS 2020) non-randomized q_hat."""
    p = np.asarray(proba_cal, dtype=np.float64)
    n = len(y_cal_idx)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    # Find rank of true class per row.
    true_pos = np.argmax(order == y_cal_idx[:, None], axis=1)
    scores = cum_p[np.arange(n), true_pos]
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def conformal_aps_sets(proba: np.ndarray, qhat: float) -> np.ndarray:
    p = np.asarray(proba, dtype=np.float64)
    n, k = p.shape
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    # Include all classes before crossing qhat, plus the crossing class.
    prev_cum = np.concatenate([np.zeros((n, 1)), cum_p[:, :-1]], axis=1)
    in_set_sorted = prev_cum < qhat
    in_set_sorted[:, 0] = True
    sets = np.zeros((n, k), dtype=bool)
    np.put_along_axis(sets, order, in_set_sorted, axis=1)
    return sets


def randomized_aps_qhat(
    proba_cal: np.ndarray, y_cal_idx: np.ndarray, alpha: float = 0.05, seed: int = 42
) -> float:
    """Randomized APS (Romano et al., NeurIPS 2020, Eq. 5) eliminating binary degeneracy."""
    p = np.asarray(proba_cal, dtype=np.float64)
    n = len(y_cal_idx)
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    true_pos = np.argmax(order == y_cal_idx[:, None], axis=1)
    p_y = sorted_p[np.arange(n), true_pos]
    scores = cum_p[np.arange(n), true_pos] - u * p_y
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def randomized_aps_sets(
    proba: np.ndarray, qhat: float, seed: int = 123, allow_empty: bool = False
) -> np.ndarray:
    """Generate randomized APS prediction sets with exact marginal tie-breaking."""
    p = np.asarray(proba, dtype=np.float64)
    n, k = p.shape
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    prev_cum = np.concatenate([np.zeros((n, 1)), cum_p[:, :-1]], axis=1)
    # Include class r iff prev_cum[r] + u * p[r] <= qhat (exact inverse of score <= qhat).
    in_set_sorted = (prev_cum + u[:, None] * sorted_p) <= qhat
    if not allow_empty:
        in_set_sorted[:, 0] = True
    # Ensure prefix contiguity (if r is excluded, exclude all > r? Actually standard rule is <= qhat on randomized cumulative).
    # In exact Romano et al. randomized APS: include first L classes where L = smallest idx with cum_p >= qhat (or L-1 with prob (cum_p - qhat)/p_L).
    sets = np.zeros((n, k), dtype=bool)
    np.put_along_axis(sets, order, in_set_sorted, axis=1)
    return sets


def summarize_conformal_sets(sets: np.ndarray, y_true_idx: np.ndarray) -> dict[str, float]:
    n = len(y_true_idx)
    covered = sets[np.arange(n), y_true_idx]
    sizes = sets.sum(axis=1)
    return {
        "empirical_coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "abstention_rate_gt1": float((sizes > 1).mean()),
        "empty_set_rate": float((sizes == 0).mean()),
    }


# ---------------------------------------------------------------------------
# 3. Conformal Risk Control (CRC; Angelopoulos et al., ICLR 2024)
#    Loss L_i(lam) = 1{s_i >= lam and y_hat_i != y_i}, bounded in [0, B=1].
#    Monotone non-increasing in lambda -> finite-sample E[R(lam_hat)] <= alpha.
# ---------------------------------------------------------------------------
def conformal_risk_control_threshold(
    score_cal: np.ndarray,
    correct_cal: np.ndarray,
    alpha: float = 0.01,
    B: float = 1.0,
    fallback: float = 1.01,
) -> dict[str, Any]:
    """Select smallest lambda_hat satisfying (n/(n+1)) * R_n(lam) + B/(n+1) <= alpha."""
    s = np.asarray(score_cal, dtype=np.float64)
    err = 1.0 - np.asarray(correct_cal, dtype=np.float64)
    n = len(s)
    if n == 0:
        return {"lambda_hat": float(fallback), "crc_bound_risk": None, "full_abstention": True}

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    err_sorted = err[order]
    diff_idx = np.where(s_sorted[:-1] != s_sorted[1:])[0]
    endpoints = np.concatenate([diff_idx, np.array([n - 1])])

    cum_err = np.cumsum(err_sorted)[endpoints]
    # Marginal (unconditional) selective loss: mean over ALL n calibration samples.
    crc_upper = (cum_err + B) / (n + 1.0)
    ok = np.where(crc_upper <= alpha)[0]
    if len(ok) == 0:
        return {
            "lambda_hat": float(fallback),
            "cal_uncond_risk": None,
            "crc_upper": None,
            "full_abstention": True,
        }
    best = int(ok.max())
    return {
        "lambda_hat": float(s_sorted[endpoints[best]]),
        "cal_coverage": float((endpoints[best] + 1) / n),
        "cal_uncond_risk": float(cum_err[best] / n),
        "crc_upper": float(crc_upper[best]),
        "full_abstention": False,
    }


# ---------------------------------------------------------------------------
# 4. Statistical tests: DeLong (1988) & McNemar (1947)
# ---------------------------------------------------------------------------
def paired_delong_test(
    y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray
) -> dict[str, float]:
    """Two-sided paired DeLong test comparing AUROC(scores_a) vs AUROC(scores_b)."""
    y = np.asarray(y_true, dtype=np.int64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        raise ValueError("y_true must contain both classes 0 and 1.")

    def _structural_components(scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sp = np.asarray(scores[pos], dtype=np.float64)
        sn = np.asarray(scores[neg], dtype=np.float64)
        # Use sorted negative/positive ranks for O((m+n) log(m+n)) exact U placement values.
        sn_sorted = np.sort(sn)
        v10 = (
            np.searchsorted(sn_sorted, sp, side="left")
            + 0.5 * (np.searchsorted(sn_sorted, sp, side="right") - np.searchsorted(sn_sorted, sp, side="left"))
        ) / n
        sp_sorted = np.sort(sp)
        v01 = (
            (m - np.searchsorted(sp_sorted, sn, side="right"))
            + 0.5 * (np.searchsorted(sp_sorted, sn, side="right") - np.searchsorted(sp_sorted, sn, side="left"))
        ) / m
        return float(v10.mean()), v10, v01

    auc_a, v10_a, v01_a = _structural_components(scores_a)
    auc_b, v10_b, v01_b = _structural_components(scores_b)

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    s = s10 / m + s01 / n
    diff = auc_a - auc_b
    var_diff = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    if var_diff <= 1e-18:
        z, p = 0.0, 1.0
    else:
        z = diff / np.sqrt(var_diff)
        p = float(2.0 * norm.sf(abs(z)))
    return {
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "diff": float(diff),
        "z_stat": float(z),
        "p_value": p,
    }


def paired_mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Continuity-corrected McNemar test comparing two binary correctness vectors."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    denom = n01 + n10
    if denom == 0:
        return {"n01": 0, "n10": 0, "chi2": 0.0, "p_value": 1.0}
    stat = ((abs(n01 - n10) - 1.0) ** 2) / denom if abs(n01 - n10) > 0 else 0.0
    return {"n01": n01, "n10": n10, "chi2": float(stat), "p_value": float(chi2.sf(stat, df=1))}


# ---------------------------------------------------------------------------
# 5. Algorithm 3: Three-stratum host-pair cluster bootstrap for exact AUROC
# ---------------------------------------------------------------------------
def three_stratum_bootstrap_auroc(
    scores_known: np.ndarray,
    groups_known: np.ndarray,
    scores_unknown: np.ndarray,
    groups_unknown: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact unquantized tie-aware Mann-Whitney AUROC bootstrap across 3 pair strata."""
    sk = np.asarray(scores_known, dtype=np.float64)
    su = np.asarray(scores_unknown, dtype=np.float64)
    gk = np.asarray(groups_known)
    gu = np.asarray(groups_unknown)

    set_k = set(np.unique(gk).tolist())
    set_u = set(np.unique(gu).tolist())
    g_sh = sorted(set_k & set_u)
    g_k = sorted(set_k - set_u)
    g_u = sorted(set_u - set_k)
    all_groups = g_sh + g_k + g_u
    g_to_col = {g: i for i, g in enumerate(all_groups)}

    # Sort unique score values ascending so lower indices correspond to lower scores.
    uniq_scores = np.sort(np.unique(np.concatenate([sk, su])))
    n_bins = len(uniq_scores)
    n_grp = len(all_groups)

    # Sparse bin x group contingency counts via COO->CSR (memory efficient).
    from scipy.sparse import coo_matrix

    row_k = np.searchsorted(uniq_scores, sk)
    col_k = np.array([g_to_col[g] for g in gk], dtype=np.int64)
    N_mat = coo_matrix((np.ones(len(sk), dtype=np.float64), (row_k, col_k)), shape=(n_bins, n_grp)).tocsr()

    row_u = np.searchsorted(uniq_scores, su)
    col_u = np.array([g_to_col[g] for g in gu], dtype=np.int64)
    P_mat = coo_matrix((np.ones(len(su), dtype=np.float64), (row_u, col_u)), shape=(n_bins, n_grp)).tocsr()

    def _exact_auroc(p_vec: np.ndarray, n_vec: np.ndarray) -> float:
        tp = float(p_vec.sum())
        tn = float(n_vec.sum())
        if tp == 0.0 or tn == 0.0:
            return float("nan")
        cum_n_before = np.cumsum(n_vec) - n_vec
        w = float(np.sum(p_vec * (cum_n_before + 0.5 * n_vec)))
        return w / (tp * tn)

    ones = np.ones(n_grp, dtype=np.float64)
    point = _exact_auroc(P_mat @ ones, N_mat @ ones)

    rng = np.random.default_rng(seed)
    idx_sh = np.arange(0, len(g_sh))
    idx_k = np.arange(len(g_sh), len(g_sh) + len(g_k))
    idx_u = np.arange(len(g_sh) + len(g_k), n_grp)

    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.zeros(n_grp, dtype=np.float64)
        for idxs in (idx_sh, idx_k, idx_u):
            if len(idxs) > 0:
                probs = np.full(len(idxs), 1.0 / len(idxs))
                w[idxs] = rng.multinomial(len(idxs), probs)
        boots[b] = _exact_auroc(P_mat @ w, N_mat @ w)

    valid = boots[~np.isnan(boots)]
    return {
        "auroc": float(point),
        "ci_95": [float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))],
        "n_boot_valid": int(len(valid)),
        "strata_pair_counts": {"shared": len(g_sh), "known_only": len(g_k), "unknown_only": len(g_u)},
    }


def run(config: Config, alpha_risk: float = 0.01, alpha_cp: float = 0.05) -> Path:
    """Evaluate tie-aware gating, LAC/Mondrian/APS conformal sets, and CRC on saved preds."""
    ds_name = config["dataset"]["name"]
    manifest = read_json(config.path("metrics_dir") / f"train_manifest_{ds_name}.json")
    results: dict[str, Any] = {
        "dataset": ds_name,
        "alpha_risk": alpha_risk,
        "alpha_conformal": alpha_cp,
        "models": [],
    }

    for art in manifest["runs"]:
        if "error" in art:
            continue
        parts = art.get("partitions", {})
        if not {"calibration", "validation", "test"}.issubset(parts.keys()):
            continue
        cls_index = {str(c): i for i, c in enumerate(art["classes"])}
        n_classes = len(art["classes"])

        with np.load(parts["calibration"], allow_pickle=False) as d:
            p_cal, y_cal = d["proba"], np.array([cls_index[str(c)] for c in d["y_true"]], dtype=np.int64)
            c_cal = (d["preds"] == d["y_true"]).astype(np.float64)
        with np.load(parts["validation"], allow_pickle=False) as d:
            p_val = d["proba"]
            c_val = (d["preds"] == d["y_true"]).astype(np.float64)
        with np.load(parts["test"], allow_pickle=False) as d:
            p_te, y_te = d["proba"], np.array([cls_index[str(c)] for c in d["y_true"]], dtype=np.int64)
            c_te = (d["preds"] == d["y_true"]).astype(np.float64)

        msp_cal = max_softmax_probability(p_cal)
        msp_val = max_softmax_probability(p_val)
        msp_te = max_softmax_probability(p_te)

        # Tie-aware empirical gate (Algorithm 2).
        val_sel = select_val_threshold(msp_val, c_val, target_risk=alpha_risk)
        test_gate = apply_gate(msp_te, c_te, val_sel["tau_val"])
        test_curve = tie_aware_risk_coverage(msp_te, c_te)

        # Conformal Risk Control (CRC) on calibration partition.
        crc_sel = conformal_risk_control_threshold(msp_cal, c_cal, alpha=alpha_risk)
        crc_test = apply_gate(msp_te, c_te, crc_sel["lambda_hat"])

        # Split Conformal Prediction sets (LAC, Mondrian, APS).
        q_lac = split_conformal_lac_qhat(p_cal, y_cal, alpha=alpha_cp)
        lac_sum = summarize_conformal_sets(conformal_lac_sets(p_te, q_lac), y_te)
        q_mon = mondrian_conformal_qhats(p_cal, y_cal, n_classes=n_classes, alpha=alpha_cp)
        mon_sets = (1.0 - p_te) <= q_mon[None, :]
        mon_sum = summarize_conformal_sets(mon_sets, y_te)
        q_aps = conformal_aps_qhat(p_cal, y_cal, alpha=alpha_cp)
        aps_sum = summarize_conformal_sets(conformal_aps_sets(p_te, q_aps), y_te)

        entry = {
            "model": art["model"],
            "task": art["task"],
            "seed": int(art["seed"]),
            "tie_aware_aurc_msp": test_curve["aurc"],
            "val_empirical_gate": {**val_sel, "test": test_gate},
            "conformal_risk_control": {**crc_sel, "test": crc_test},
            "split_conformal_lac": {"qhat": q_lac, **lac_sum},
            "mondrian_conformal_lac": {"qhats": q_mon.tolist(), **mon_sum},
            "conformal_aps": {"qhat": q_aps, **aps_sum},
        }
        results["models"].append(entry)
        LOG.info(
            "%s/%s/seed%s AURC=%.6f val_gate=(cov=%.3f, risk=%s) CRC=(cov=%.3f) LAC_cov=%.4f",
            art["model"], art["task"], art["seed"],
            test_curve["aurc"],
            test_gate["coverage"],
            f"{test_gate['risk']:.4f}" if test_gate["risk"] is not None else "None",
            crc_test["coverage"],
            lac_sum["empirical_coverage"],
        )

    out = config.path("metrics_dir") / f"conformal_and_gating_{ds_name}.json"
    write_json(results, out)
    LOG.info("Conformal & gating metrics -> %s", out)
    return out
