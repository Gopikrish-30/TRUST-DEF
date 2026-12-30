"""Cluster-Exchangeable & Shift-Weighted Conformal Risk Control (CE-CRC / SW-CE-CRC).

Provides mathematically valid finite-sample selective-risk control when flows are
grouped into *dependent host-pair clusters* (violating standard flow-level i.i.d.
conformal assumptions) and under covariate shift (Barber et al., Annals of Stats 2023;
Angelopoulos et al., ICLR 2024).

Theorem (Host-Pair-Exchangeable Conformal Risk Control, CE-CRC):
  Let g_1, ..., g_G, g_{G+1} be exchangeable host-pair clusters with arbitrary
  within-cluster flow dependence. For any deterministic threshold lambda in [0, 1]
  and bounded monotone non-increasing cluster loss L_g(lambda) in [0, B]:
      L_g(lambda) = (1 / |I_g|) * sum_{i in I_g} 1[s(x_i) >= lambda and y_hat_i != y_i]
  setting:
      lambda_hat = inf { lambda : (sum_{g=1}^G L_g(lambda) + B) / (G + 1) <= alpha }
  guarantees:
      E[L_{G+1}(lambda_hat)] <= alpha
  over a newly drawn exchangeable host pair g_{G+1}, with NO assumption of
  flow-level independence or identical cluster sizes.

Note: Under non-exchangeable covariate shift (P_cal != P_target), SW-CE-CRC
replaces uniform pair weights with clipped label-free density-ratio weights w_g
estimated at the host-pair level (plus reporting empirical violation slack).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


def compute_pair_losses(
    scores: np.ndarray,
    correct: np.ndarray,
    pairs: np.ndarray,
    lambdas: np.ndarray,
    mode: str = "pair_mean",
    max_size_weight: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute monotone cluster loss matrix [G, L] for each unique host pair and threshold.

    mode:
      * "pair_mean": equal weight per host pair, L_g(lam) = mean_{i in g} err_i(lam) in [0, 1].
      * "size_capped": flow-weighted with cap max_size_weight * mean_size, bounded in [0, B].
    """
    s = np.asarray(scores, dtype=np.float64)
    err = 1.0 - np.asarray(correct, dtype=np.float64)
    uniq_p, inv = np.unique(np.asarray(pairs), return_inverse=True)
    n_g = len(uniq_p)
    n_l = len(lambdas)

    sizes = np.bincount(inv, minlength=n_g).astype(np.float64)
    if mode == "pair_mean":
        weights = np.ones(n_g, dtype=np.float64)
    elif mode == "size_capped":
        mean_sz = max(sizes.mean(), 1.0)
        weights = np.clip(sizes / mean_sz, 0.0, max_size_weight)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    # Vectorized exact survival sums via sorted error positions per pair!
    # Sort all flows by score descending; compute reverse cumulative errors per threshold efficiently.
    losses = np.empty((n_g, n_l), dtype=np.float64)
    # Sort thresholds descending so incremental pointer sweeps all flows once in O(N log N + G*L).
    lam_desc = np.sort(np.asarray(lambdas, dtype=np.float64))[::-1]
    ord_s = np.argsort(-s, kind="mergesort")
    s_desc = s[ord_s]
    inv_desc = inv[ord_s]
    err_desc = err[ord_s]

    cum_err = np.zeros(n_g, dtype=np.float64)
    ptr = 0
    n_flows = len(s_desc)
    inv_sizes = 1.0 / np.maximum(sizes, 1.0)
    # Fill in ascending lambda order matching input `lambdas` sorted ascending.
    for j_rev, lam in enumerate(lam_desc):
        while ptr < n_flows and s_desc[ptr] >= lam:
            if err_desc[ptr] != 0.0:
                cum_err[inv_desc[ptr]] += err_desc[ptr]
            ptr += 1
        losses[:, n_l - 1 - j_rev] = cum_err * inv_sizes

    return uniq_p, losses, weights


def fit_ce_crc(
    scores_cal: np.ndarray,
    correct_cal: np.ndarray,
    pairs_cal: np.ndarray,
    alpha: float = 0.01,
    n_grid: int = 200,
    pair_weights: np.ndarray | None = None,
    B: float = 1.0,
    fallback: float = 1.01,
) -> dict[str, Any]:
    """Select smallest lambda_hat satisfying weighted/unweighted host-pair CRC bound <= alpha."""
    s = np.asarray(scores_cal, dtype=np.float64)
    # Include exact calibration quantiles + fine uniform grid in [0, 1].
    qs = np.linspace(0.0, 1.0, n_grid)
    lam_grid = np.unique(np.concatenate([np.quantile(s, qs), np.array([0.0, 1.0])]))
    lam_grid.sort()

    uniq_p, losses, _ = compute_pair_losses(s, correct_cal, pairs_cal, lam_grid, mode="pair_mean")
    G = len(uniq_p)
    if G == 0:
        return {"lambda_hat": float(fallback), "full_abstention": True, "n_cal_pairs": 0}

    if pair_weights is None:
        w = np.ones(G, dtype=np.float64)
        w_new = 1.0
    else:
        w = np.clip(np.asarray(pair_weights, dtype=np.float64), 1e-3, 1e3)
        w_new = float(np.median(w))

    # Weighted CRC upper bound: (sum_g w_g L_g(lam) + w_{G+1} * B) / (sum_g w_g + w_{G+1})
    num = (w[:, None] * losses).sum(axis=0) + w_new * B
    den = float(w.sum()) + w_new
    upper = num / den

    ok = np.where(upper <= alpha)[0]
    if len(ok) == 0:
        return {
            "lambda_hat": float(fallback),
            "full_abstention": True,
            "n_cal_pairs": int(G),
            "min_achievable_upper": float(upper.min()),
        }
    best = int(ok.min())  # smallest lambda => highest coverage!
    return {
        "lambda_hat": float(lam_grid[best]),
        "full_abstention": False,
        "n_cal_pairs": int(G),
        "cal_pair_upper": float(upper[best]),
        "cal_pair_loss_mean": float(losses[:, best].mean()),
        "alpha": float(alpha),
    }


def estimate_pair_shift_weights(
    X_cal: np.ndarray,
    pairs_cal: np.ndarray,
    X_target_unlabeled: np.ndarray,
    pairs_target: np.ndarray,
    clip_bounds: tuple[float, float] = (0.2, 5.0),
    max_pairs_fit: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Estimate label-free host-pair density-ratio weights w_g = p_tgt(g) / p_cal(g)."""
    def _pair_means(X: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up, inv = np.unique(np.asarray(p), return_inverse=True)
        cnt = np.bincount(inv, minlength=len(up)).astype(np.float64)[:, None]
        mu = np.zeros((len(up), X.shape[1]), dtype=np.float64)
        np.add.at(mu, inv, np.asarray(X, dtype=np.float64))
        mu /= np.maximum(cnt, 1.0)
        return up, mu

    up_c, mu_c = _pair_means(X_cal, pairs_cal)
    up_t, mu_t = _pair_means(X_target_unlabeled, pairs_target)

    rng = np.random.default_rng(seed)
    ic = rng.choice(len(mu_c), size=min(len(mu_c), max_pairs_fit), replace=False)
    it = rng.choice(len(mu_t), size=min(len(mu_t), max_pairs_fit), replace=False)

    X_d = np.vstack([mu_c[ic], mu_t[it]])
    y_d = np.concatenate([np.zeros(len(ic), dtype=np.int64), np.ones(len(it), dtype=np.int64)])
    clf = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced", random_state=seed)
    clf.fit(X_d, y_d)

    p_tgt = np.clip(clf.predict_proba(mu_c)[:, 1], 1e-4, 1.0 - 1e-4)
    w = p_tgt / (1.0 - p_tgt)
    w = np.clip(w / np.maximum(np.median(w), 1e-9), clip_bounds[0], clip_bounds[1])
    return w.astype(np.float64)


def evaluate_pair_risk(
    scores: np.ndarray, correct: np.ndarray, pairs: np.ndarray, tau: float
) -> dict[str, Any]:
    """Evaluate BOTH flow-level and host-pair-level selective risk & coverage at tau."""
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    err = 1.0 - c
    accept = s >= tau
    uncond_flow_risk = float((accept * err).mean()) if len(s) else 0.0
    cond_flow_risk = float(err[accept].mean()) if accept.any() else None
    cov = float(accept.mean()) if len(s) else 0.0

    up, inv = np.unique(np.asarray(pairs), return_inverse=True)
    sizes = np.bincount(inv, minlength=len(up)).astype(np.float64)
    pair_errs = np.bincount(inv, weights=accept * err, minlength=len(up))
    pair_loss = pair_errs / np.maximum(sizes, 1.0)
    return {
        "tau": float(tau),
        "n_pairs": int(len(up)),
        "flow_coverage": cov,
        "cond_flow_risk": cond_flow_risk,
        "uncond_flow_risk": uncond_flow_risk,
        "pair_uncond_risk_mean": float(pair_loss.mean()),
        "pair_uncond_risk_p95": float(np.quantile(pair_loss, 0.95)),
        "pair_uncond_risk_max": float(pair_loss.max()),
    }


def verify_exchangeability_trials(
    scores: np.ndarray,
    correct: np.ndarray,
    pairs: np.ndarray,
    alpha: float = 0.01,
    n_trials: int = 200,
    cal_pair_frac: float = 0.5,
    n_grid: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Empirical host-pair split trials comparing Flow-CRC vs. CE-CRC risk control."""
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    err = 1.0 - c
    p = np.asarray(pairs)

    qs = np.linspace(0.0, 1.0, n_grid)
    lam_grid = np.unique(np.concatenate([np.quantile(s, qs), np.array([0.0, 1.0])]))
    lam_grid.sort()
    up, losses, _ = compute_pair_losses(s, c, p, lam_grid, mode="pair_mean")

    # Also precompute per-pair flow counts & flow errors at each threshold (exact Flow-CRC).
    _, inv = np.unique(p, return_inverse=True)
    sizes = np.bincount(inv, minlength=len(up)).astype(np.float64)
    pair_err_cnts = losses * sizes[:, None]  # [G, L]
    pair_acc_cnts = np.empty_like(losses)
    for j, lam in enumerate(lam_grid):
        pair_acc_cnts[:, j] = np.bincount(inv, weights=(s >= lam).astype(np.float64), minlength=len(up))

    G = len(up)
    n_cal = max(1, int(round(cal_pair_frac * G)))
    rng = np.random.default_rng(seed)

    flow_pair_risks, flow_flow_risks, flow_covs = [], [], []
    ce_pair_risks, ce_flow_risks, ce_covs = [], [], []

    for _ in range(n_trials):
        perm = rng.permutation(G)
        ic, it = perm[:n_cal], perm[n_cal:]

        # 1. Naive Flow-CRC (treats n_cal_flows as independent!)
        n_f_cal = float(sizes[ic].sum())
        f_upper = (pair_err_cnts[ic].sum(axis=0) + 1.0) / (n_f_cal + 1.0)
        ok_f = np.where(f_upper <= alpha)[0]
        if len(ok_f) == 0:
            flow_pair_risks.append(0.0)
            flow_flow_risks.append(0.0)
            flow_covs.append(0.0)
        else:
            jf = int(ok_f.min())
            flow_pair_risks.append(float(losses[it, jf].mean()))
            flow_flow_risks.append(float(pair_err_cnts[it, jf].sum() / max(sizes[it].sum(), 1.0)))
            flow_covs.append(float(pair_acc_cnts[it, jf].sum() / max(sizes[it].sum(), 1.0)))

        # 2. CE-CRC (exact host-pair-exchangeable guarantee!)
        ce_upper = (losses[ic].sum(axis=0) + 1.0) / (n_cal + 1.0)
        ok_c = np.where(ce_upper <= alpha)[0]
        if len(ok_c) == 0:
            ce_pair_risks.append(0.0)
            ce_flow_risks.append(0.0)
            ce_covs.append(0.0)
        else:
            jc = int(ok_c.min())
            ce_pair_risks.append(float(losses[it, jc].mean()))
            ce_flow_risks.append(float(pair_err_cnts[it, jc].sum() / max(sizes[it].sum(), 1.0)))
            ce_covs.append(float(pair_acc_cnts[it, jc].sum() / max(sizes[it].sum(), 1.0)))

    fp = np.array(flow_pair_risks)
    ff = np.array(flow_flow_risks)
    fc = np.array(flow_covs)
    cp = np.array(ce_pair_risks)
    cf = np.array(ce_flow_risks)
    cc = np.array(ce_covs)
    return {
        "alpha": float(alpha),
        "n_trials": int(n_trials),
        "n_total_pairs": int(G),
        "n_cal_pairs": int(n_cal),
        "flow_crc": {
            "mean_pair_risk": float(fp.mean()),
            "pair_violation_rate": float((fp > alpha).mean()),
            "mean_flow_risk": float(ff.mean()),
            "flow_violation_rate": float((ff > alpha).mean()),
            "mean_coverage": float(fc.mean()),
        },
        "ce_crc": {
            "mean_pair_risk": float(cp.mean()),
            "pair_violation_rate": float((cp > alpha).mean()),
            "mean_flow_risk": float(cf.mean()),
            "flow_violation_rate": float((cf > alpha).mean()),
            "mean_coverage": float(cc.mean()),
        },
    }
