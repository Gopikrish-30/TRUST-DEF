"""Compact FT-Transformer, Evidential Dirichlet head, and Deep Ensemble uncertainty.

Plugs straight into frozen TRUST-DEF Stage 3 Approach A splits & preprocessor
without retraining any classical baseline. Exports identical compressed `.npz`
prediction archives (`proba`, `preds`, `y_true`, `index`) PLUS true pre-softmax
`logits` and (for evidential models) closed-form epistemic `vacuity`.

Device selection: auto (`cuda` -> `mps` -> `cpu`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config_loader import Config
from .utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.train_neural")


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Architecture: Compact FT-Transformer (Gorishniy et al., NeurIPS 2021)
# ---------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    """Per-feature affine tokenizer mapping [B, F] numerical flows -> [B, F, D]."""

    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class FTTransformerBackbone(nn.Module):
    """Lightweight pre-norm Transformer encoder returning pooled [CLS] representation."""

    def __init__(
        self,
        n_features: int,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_mult: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_token = d_token
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_token)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.tokenizer(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tok], dim=1)
        h = self.encoder(seq)
        return self.norm(h[:, 0, :])


class FTTransformerClassifier(nn.Module):
    """FT-Transformer with either standard softmax head or Evidential Dirichlet head."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        evidential: bool = False,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.evidential = evidential
        self.backbone = FTTransformerBackbone(
            n_features=n_features,
            d_token=d_token,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.head = nn.Linear(d_token, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


# ---------------------------------------------------------------------------
# Losses: class-weight dampening, focal loss, and Evidential Dirichlet loss
# ---------------------------------------------------------------------------
def compute_class_weights(y_idx: np.ndarray, n_classes: int, mode: str = "sqrt") -> torch.Tensor:
    """Compute stabilized class weights to avoid balanced-GBDT gradient collapse."""
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "none":
        w = np.ones(n_classes, dtype=np.float64)
    elif mode == "balanced":
        w = counts.sum() / (n_classes * counts)
    elif mode == "sqrt":
        w = np.sqrt(counts.sum() / (n_classes * counts))
    elif mode == "effective":
        beta = 0.9999
        eff = 1.0 - np.power(beta, counts)
        w = (1.0 - beta) / np.maximum(eff, 1e-12)
    else:
        raise ValueError(f"Unknown class_weight mode: {mode!r}")
    w = w / np.mean(w)
    return torch.tensor(w, dtype=torch.float32)


def evidential_dirichlet_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    n_classes: int,
    epoch: int,
    anneal_epochs: int = 10,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sensoy et al. (NeurIPS 2018) expected MSE + annealed KL regularizer."""
    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    y_oh = F.one_hot(targets, num_classes=n_classes).float()

    err = (y_oh - p) ** 2
    var = p * (1.0 - p) / (S + 1.0)
    mse = (err + var).sum(dim=1)
    if class_weights is not None:
        mse = mse * class_weights[targets]

    # KL(Dir(alpha_tilde) || Dir(1)) removing evidence for the true class.
    alpha_tilde = y_oh + (1.0 - y_oh) * alpha
    sum_at = alpha_tilde.sum(dim=1, keepdim=True)
    ones = torch.ones_like(alpha_tilde)
    kl = (
        torch.lgamma(sum_at)
        - torch.lgamma(ones.sum(dim=1, keepdim=True))
        - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(sum_at))).sum(dim=1, keepdim=True)
    ).squeeze(1)
    lam = min(1.0, float(epoch + 1) / float(max(anneal_epochs, 1)))
    return (mse + lam * kl).mean()


def focal_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, weight=class_weights, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


# ---------------------------------------------------------------------------
# Prediction & uncertainty decomposition
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_neural(
    model: FTTransformerClassifier,
    X: np.ndarray,
    batch_size: int = 8192,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    device = device or select_device("auto")
    model.eval()
    n = len(X)
    logits_all = np.empty((n, model.n_classes), dtype=np.float32)
    proba_all = np.empty((n, model.n_classes), dtype=np.float32)
    vacuity_all = np.empty(n, dtype=np.float32) if model.evidential else None

    for start in range(0, n, batch_size):
        xb = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(device)
        z = model(xb)
        logits_all[start : start + batch_size] = z.cpu().numpy()
        if model.evidential:
            alpha = F.softplus(z) + 1.0
            S = alpha.sum(dim=1, keepdim=True)
            proba_all[start : start + batch_size] = (alpha / S).cpu().numpy()
            vacuity_all[start : start + batch_size] = (model.n_classes / S.squeeze(1)).cpu().numpy()
        else:
            proba_all[start : start + batch_size] = F.softmax(z, dim=1).cpu().numpy()

    out = {"logits": logits_all, "proba": proba_all}
    if vacuity_all is not None:
        out["vacuity"] = vacuity_all
    return out


def deep_ensemble_uncertainty(proba_members: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Decompose ensemble predictive uncertainty into aleatoric + epistemic (MI)."""
    eps = 1e-12
    stack = np.stack([np.asarray(p, dtype=np.float64) for p in proba_members], axis=0)  # [M, N, K]
    mean_p = stack.mean(axis=0)
    total_entropy = -(np.clip(mean_p, eps, 1.0) * np.log(np.clip(mean_p, eps, 1.0))).sum(axis=1)
    member_ent = -(np.clip(stack, eps, 1.0) * np.log(np.clip(stack, eps, 1.0))).sum(axis=2)
    aleatoric = member_ent.mean(axis=0)
    epistemic_mi = np.maximum(total_entropy - aleatoric, 0.0)
    return {
        "proba_mean": mean_p.astype(np.float32),
        "total_entropy": total_entropy.astype(np.float64),
        "aleatoric_entropy": aleatoric.astype(np.float64),
        "epistemic_mi": epistemic_mi.astype(np.float64),
    }


@dataclass
class NeuralTrainConfig:
    d_token: int = 64
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.1
    evidential: bool = False
    loss: str = "ce"  # ce | focal | evidential
    class_weight_mode: str = "sqrt"  # none | sqrt | effective | balanced
    batch_size: int = 4096
    epochs: int = 12
    lr: float = 1e-3
    weight_decay: float = 1e-4
    anneal_epochs: int = 6
    device: str = "auto"


def train_ft_transformer(
    X_train: np.ndarray,
    y_train_idx: np.ndarray,
    X_val: np.ndarray,
    y_val_idx: np.ndarray,
    n_classes: int,
    cfg: NeuralTrainConfig,
    seed: int = 42,
) -> tuple[FTTransformerClassifier, dict[str, Any]]:
    set_global_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = select_device(cfg.device)
    is_evidential = cfg.evidential or (cfg.loss == "evidential")
    model = FTTransformerClassifier(
        n_features=X_train.shape[1],
        n_classes=n_classes,
        d_token=cfg.d_token,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        evidential=is_evidential,
    ).to(device)

    cw = compute_class_weights(y_train_idx, n_classes, cfg.class_weight_mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

    train_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_train, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_train_idx, dtype=np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    best_val_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    # Validate on a deterministic 200k subsample per epoch for fast checkpointing.
    val_n = len(y_val_idx)
    if val_n > 200_000:
        vrng = np.random.default_rng(seed)
        vidx = np.sort(vrng.choice(val_n, size=200_000, replace=False))
        X_val_ep, y_val_ep = X_val[vidx], y_val_idx[vidx]
    else:
        X_val_ep, y_val_ep = X_val, y_val_idx

    for epoch in range(cfg.epochs):
        model.train()
        tot_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb)
                if is_evidential:
                    loss = evidential_dirichlet_loss(logits, yb, n_classes, epoch, cfg.anneal_epochs, cw)
                elif cfg.loss == "focal":
                    loss = focal_cross_entropy_loss(logits, yb, gamma=2.0, class_weights=cw)
                else:
                    loss = F.cross_entropy(logits, yb, weight=cw)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tot_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        sched.step()

        # Validation NLL for early checkpoint selection.
        val_out = predict_neural(model, X_val_ep, batch_size=cfg.batch_size * 2, device=device)
        p_val = np.clip(val_out["proba"][np.arange(len(y_val_ep)), y_val_ep], 1e-12, 1.0)
        val_nll = float(-np.log(p_val).mean())
        val_acc = float((val_out["proba"].argmax(axis=1) == y_val_ep).mean())
        LOG.info("  epoch %d/%d  train_loss=%.4f  val_nll=%.4f  val_acc=%.4f", epoch + 1, cfg.epochs, tot_loss / max(n_seen, 1), val_nll, val_acc)
        history.append({"epoch": epoch + 1, "train_loss": tot_loss / max(n_seen, 1), "val_nll": val_nll, "val_acc": val_acc})
        if val_nll < best_val_loss:
            best_val_loss = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"device": str(device), "best_val_nll": best_val_loss, "history": history}


def run(config: Config) -> Path:
    """Train FT-Transformer + Evidential FT-Transformer on frozen splits & save .npz."""
    from .datasets import load_bundle_arrays
    from .preprocessing import fit_transform_train, load_pipeline, save_pipeline, transform

    ds_name = config["dataset"]["name"]
    ncfg_raw = config.get("neural", {}) or {}
    X_raw, yb_all, ym_all, idx_all = load_bundle_arrays(config)

    pipe_path = config.path("processed_dir") / f"preprocessor_{ds_name}.joblib"
    if pipe_path.exists():
        pipe = load_pipeline(config)
        Xt = {p: transform(config, pipe, X_raw[p]) for p in X_raw}
    else:
        pipe, x_tr = fit_transform_train(config, X_raw["train"])
        save_pipeline(config, pipe)
        Xt = {"train": x_tr}
        for p in X_raw:
            if p != "train":
                Xt[p] = transform(config, pipe, X_raw[p])
    del X_raw

    pred_dir = config.path("predictions_dir")
    mdir = config.path("processed_dir") / "models"
    pred_dir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    tasks = [t for t in ("binary", "multiclass") if config["tasks"].get(t)]
    variants = ncfg_raw.get("variants", [
        {"name": "ft_transformer", "evidential": False, "loss": "ce"},
        {"name": "evidential_ftt", "evidential": True, "loss": "evidential"},
    ])
    manifest: dict[str, Any] = {"dataset": ds_name, "runs": []}

    for task in tasks:
        y_tr_raw = yb_all["train"] if task == "binary" else ym_all["train"]
        y_va_raw = yb_all["validation"] if task == "binary" else ym_all["validation"]
        classes = sorted(np.unique(y_tr_raw).astype(str).tolist())
        cls_idx = {c: i for i, c in enumerate(classes)}
        y_tr = np.array([cls_idx[str(c)] for c in y_tr_raw], dtype=np.int64)
        y_va = np.array([cls_idx[str(c)] for c in y_va_raw], dtype=np.int64)

        for var in variants:
            mname = var["name"]
            cfg = NeuralTrainConfig(
                d_token=int(ncfg_raw.get("d_token", 64)),
                n_heads=int(ncfg_raw.get("n_heads", 4)),
                n_layers=int(ncfg_raw.get("n_layers", 3)),
                dropout=float(ncfg_raw.get("dropout", 0.1)),
                evidential=bool(var.get("evidential", False)),
                loss=str(var.get("loss", "ce")),
                class_weight_mode=str(ncfg_raw.get("class_weight_mode", "sqrt")),
                batch_size=int(ncfg_raw.get("batch_size", 4096)),
                epochs=int(ncfg_raw.get("epochs", 12)),
                lr=float(ncfg_raw.get("lr", 1e-3)),
                device=str(ncfg_raw.get("device", "auto")),
            )
            member_test_probas: list[np.ndarray] = []
            for seed in config.seeds:
                LOG.info("Training %s | task=%s | seed=%d", mname, task, seed)
                model, meta = train_ft_transformer(
                    Xt["train"], y_tr, Xt["validation"], y_va, len(classes), cfg, seed=seed
                )
                ckpt_path = mdir / f"{ds_name}_{mname}_{task}_seed{seed}.pt"
                torch.save({"state_dict": model.state_dict(), "classes": classes, "config": cfg.__dict__}, ckpt_path)

                part_map: dict[str, str] = {}
                for part in ("calibration", "validation", "test", "unknown_holdout"):
                    if part not in Xt:
                        continue
                    pred_out = predict_neural(model, Xt[part], batch_size=cfg.batch_size * 2, device=select_device(cfg.device))
                    preds_lbl = np.array([classes[i] for i in pred_out["proba"].argmax(axis=1)], dtype=str)
                    y_true_raw = (yb_all[part] if task == "binary" else ym_all[part]).astype(str)
                    save_dict = {
                        "proba": pred_out["proba"].astype(np.float32),
                        "logits": pred_out["logits"].astype(np.float32),
                        "preds": preds_lbl,
                        "y_true": y_true_raw,
                        "index": idx_all[part],
                    }
                    if "vacuity" in pred_out:
                        save_dict["vacuity"] = pred_out["vacuity"].astype(np.float32)
                    npz_path = pred_dir / f"pred_{ds_name}_{mname}_{task}_seed{seed}_{part}.npz"
                    np.savez_compressed(npz_path, **save_dict)
                    part_map[part] = str(npz_path)
                    if part == "test":
                        member_test_probas.append(pred_out["proba"])

                manifest["runs"].append({
                    "model": mname, "task": task, "seed": seed, "classes": classes,
                    "partitions": part_map, "model_path": str(ckpt_path), "meta": meta,
                })

            if len(member_test_probas) >= 2:
                ens = deep_ensemble_uncertainty(member_test_probas)
                ens_path = pred_dir / f"ensemble_{ds_name}_{mname}_{task}_test.npz"
                np.savez_compressed(ens_path, **ens)
                LOG.info("Saved %d-seed Deep Ensemble decomposition -> %s", len(member_test_probas), ens_path)

    out = config.path("metrics_dir") / f"neural_manifest_{ds_name}.json"
    write_json(manifest, out)
    LOG.info("Neural manifest -> %s", out)
    return out
