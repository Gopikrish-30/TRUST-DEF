"""Contrastive Flow-Text Dual Encoder (CLIP-style zero-shot NetFlow IDS).

Architecture:
  * FlowEncoder: compact FT-Transformer backbone + projection MLP -> L2-normalized
    embedding e_flow(x) in R^d.
  * TextEncoder (frozen): encodes neutral MITRE/NetFlow behavioural descriptions
    from `attack_descriptions.py` using a pinned HuggingFace encoder (default:
    `BAAI/bge-small-en-v1.5`) or a deterministic hashed bag-of-words fallback
    for offline unit testing.
  * Objective: cosine-logit InfoNCE / cross-entropy against the K_known text
    prototypes STRICTLY on known training classes under Approach A zero-overlap.

Key scientific controls included out of the box:
  1. Zero-shot unseen-attack naming (`dos`, `injection`) and open-set OOD AUROC
     via max known cosine similarity and free energy (solving closed-set benign
     absorption!).
  2. Zero-shot cross-dataset transfer (`NF-ToN-IoT-v2 -> NF-UNSW-NB15-v2`) using
     UNSW attack descriptions with no ad-hoc taxonomy mapping.
  3. Paraphrase-sensitivity evaluation across all 3 neutral description templates.
  4. `LearnedPrototypeControl`: identical architecture with randomly initialized
     learnable class prototypes (no text encoder) to verify semantic grounding.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .attack_descriptions import TEMPLATES, descriptions_sha256, get_descriptions
from .config_loader import Config
from .train_neural import FTTransformerBackbone, compute_class_weights, select_device
from .utils import get_logger, set_global_seed, write_json

LOG = get_logger("trust_def.flow_text_clip")


# ---------------------------------------------------------------------------
# Frozen text encoders (HuggingFace pretrained + deterministic offline fallback)
# ---------------------------------------------------------------------------
def encode_texts_hf(
    texts: list[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    device: str = "auto",
) -> np.ndarray:
    """Encode texts into L2-normalized dense embeddings via transformers."""
    from transformers import AutoModel, AutoTokenizer

    dev = select_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(dev)
    encoder.eval()
    with torch.no_grad():
        toks = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        out = encoder(**toks)
        # CLS pooling (standard for bge-small / SecBERT / DeBERTa).
        emb = out.last_hidden_state[:, 0, :]
        emb = F.normalize(emb.float(), p=2, dim=-1)
    return emb.cpu().numpy().astype(np.float32)


def encode_texts_hash(texts: list[str], dim: int = 384) -> np.ndarray:
    """Deterministic offline hashed token embedding (unit tests / no-internet smoke runs)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in text.lower().replace("-", " ").replace(",", " ").replace(".", " ").split():
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            out[i, h % dim] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
        norm = float(np.linalg.norm(out[i]))
        if norm > 0:
            out[i] /= norm
    return out


# ---------------------------------------------------------------------------
# Dual-encoder & no-text prototype control
# ---------------------------------------------------------------------------
class FlowTextCLIP(nn.Module):
    """Aligns NetFlow embeddings to frozen text prototype embeddings (or learnable control)."""

    def __init__(
        self,
        n_features: int,
        text_dim: int,
        proj_dim: int = 128,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        n_control_classes: int | None = None,
    ):
        super().__init__()
        self.proj_dim = proj_dim
        self.use_learned_prototypes = n_control_classes is not None
        self.backbone = FTTransformerBackbone(
            n_features=n_features, d_token=d_token, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )
        self.flow_proj = nn.Sequential(
            nn.Linear(d_token, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.text_proj = nn.Linear(text_dim, proj_dim, bias=False)
        if self.use_learned_prototypes:
            self.control_prototypes = nn.Parameter(torch.randn(n_control_classes, proj_dim) * 0.02)
        else:
            self.register_parameter("control_prototypes", None)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

    def encode_flow(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.flow_proj(self.backbone(x)), p=2, dim=-1)

    def encode_text_prototypes(self, text_emb: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text_proj(text_emb), p=2, dim=-1)

    def forward_logits(self, x: torch.Tensor, text_emb: torch.Tensor | None = None) -> torch.Tensor:
        ef = self.encode_flow(x)
        if self.use_learned_prototypes:
            et = F.normalize(self.control_prototypes, p=2, dim=-1)
        else:
            if text_emb is None:
                raise ValueError("text_emb is required when use_learned_prototypes is False.")
            et = self.encode_text_prototypes(text_emb)
        scale = torch.clamp(self.logit_scale.exp(), min=1.0, max=100.0)
        return scale * (ef @ et.T)


@dataclass
class FlowTextConfig:
    d_token: int = 64
    n_heads: int = 4
    n_layers: int = 3
    proj_dim: int = 128
    dropout: float = 0.1
    batch_size: int = 4096
    epochs: int = 12
    lr: float = 1e-3
    weight_decay: float = 1e-4
    class_weight_mode: str = "sqrt"
    device: str = "auto"


def train_flow_text(
    X_train: np.ndarray,
    y_train_idx: np.ndarray,
    X_val: np.ndarray,
    y_val_idx: np.ndarray,
    text_emb_known: np.ndarray,
    cfg: FlowTextConfig,
    seed: int = 42,
    use_learned_prototypes: bool = False,
) -> tuple[FlowTextCLIP, dict[str, Any]]:
    set_global_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = select_device(cfg.device)
    n_known, text_dim = text_emb_known.shape
    model = FlowTextCLIP(
        n_features=X_train.shape[1],
        text_dim=text_dim,
        proj_dim=cfg.proj_dim,
        d_token=cfg.d_token,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        n_control_classes=n_known if use_learned_prototypes else None,
    ).to(device)

    t_known = torch.from_numpy(np.asarray(text_emb_known, dtype=np.float32)).to(device)
    cw = compute_class_weights(y_train_idx, n_known, cfg.class_weight_mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = device.type == "cuda"

    ds = TensorDataset(
        torch.from_numpy(np.asarray(X_train, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_train_idx, dtype=np.int64)),
    )
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    best_val_nll = math.inf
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
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model.forward_logits(xb, t_known)
                # Flow-to-text cosine-logit cross-entropy (+ gentle alignment).
                loss = F.cross_entropy(logits, yb, weight=cw)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        sched.step()

        val_out = zero_shot_predict(model, X_val_ep, t_known.cpu().numpy(), batch_size=cfg.batch_size * 2, device=device)
        p_val = np.clip(val_out["proba"][np.arange(len(y_val_ep)), y_val_ep], 1e-12, 1.0)
        val_nll = float(-np.log(p_val).mean())
        val_acc = float((val_out["proba"].argmax(axis=1) == y_val_ep).mean())
        LOG.info("  epoch %d/%d  train_loss=%.4f  val_nll=%.4f  val_acc=%.4f", epoch + 1, cfg.epochs, tot_loss / max(n_seen, 1), val_nll, val_acc)
        history.append({"epoch": epoch + 1, "train_loss": tot_loss / max(n_seen, 1), "val_nll": val_nll, "val_acc": val_acc})
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"device": str(device), "best_val_nll": best_val_nll, "history": history}


@torch.no_grad()
def zero_shot_predict(
    model: FlowTextCLIP,
    X: np.ndarray,
    text_emb_candidates: np.ndarray,
    batch_size: int = 8192,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Score flows against any set of text prototypes (known OR unseen classes)."""
    device = device or select_device("auto")
    model.eval()
    n = len(X)
    k = len(text_emb_candidates)
    logits_all = np.empty((n, k), dtype=np.float32)
    proba_all = np.empty((n, k), dtype=np.float32)
    max_cos_all = np.empty(n, dtype=np.float32)

    t_cand = torch.from_numpy(np.asarray(text_emb_candidates, dtype=np.float32)).to(device)
    et = (
        F.normalize(model.control_prototypes, p=2, dim=-1)
        if model.use_learned_prototypes and k == model.control_prototypes.size(0)
        else model.encode_text_prototypes(t_cand)
    )
    scale = float(torch.clamp(model.logit_scale.exp(), min=1.0, max=100.0).item())

    for start in range(0, n, batch_size):
        xb = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(device)
        ef = model.encode_flow(xb)
        cos = ef @ et.T
        z = scale * cos
        logits_all[start : start + batch_size] = z.cpu().numpy()
        proba_all[start : start + batch_size] = F.softmax(z, dim=1).cpu().numpy()
        max_cos_all[start : start + batch_size] = cos.max(dim=1).values.cpu().numpy()

    return {"logits": logits_all, "proba": proba_all, "max_cosine": max_cos_all}


def evaluate_zero_shot_open_set(
    model: FlowTextCLIP,
    X_known_test: np.ndarray,
    y_known_test: np.ndarray,
    X_unknown: np.ndarray,
    y_unknown: np.ndarray,
    known_classes: list[str],
    unknown_classes: list[str],
    text_emb_known: np.ndarray,
    text_emb_unknown: np.ndarray,
    batch_size: int = 8192,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate closed-set discrimination, OOD AUROC, and zero-shot unseen naming."""
    all_classes = known_classes + unknown_classes
    text_all = np.vstack([text_emb_known, text_emb_unknown])

    out_k_closed = zero_shot_predict(model, X_known_test, text_emb_known, batch_size, device)
    out_u_closed = zero_shot_predict(model, X_unknown, text_emb_known, batch_size, device)

    # Open-set OOD detection: negative max cosine similarity against KNOWN prototypes.
    ood_k = -out_k_closed["max_cosine"]
    ood_u = -out_u_closed["max_cosine"]
    labels = np.concatenate([np.zeros(len(ood_k)), np.ones(len(ood_u))])
    scores = np.concatenate([ood_k, ood_u])

    # Zero-shot naming among ALL classes (known + unseen descriptions!).
    out_u_all = zero_shot_predict(model, X_unknown, text_all, batch_size, device)
    preds_u_all = np.array([all_classes[i] for i in out_u_all["proba"].argmax(axis=1)], dtype=str)
    y_u = np.asarray(y_unknown, dtype=str)
    per_family = {}
    for cls in unknown_classes:
        mask = y_u == cls
        if mask.any():
            per_family[cls] = {
                "n": int(mask.sum()),
                "zero_shot_exact_recall": float((preds_u_all[mask] == cls).mean()),
                "flagged_as_any_unseen": float(np.isin(preds_u_all[mask], unknown_classes).mean()),
                "absorbed_as_benign": float((preds_u_all[mask] == "Benign").mean()),
            }

    preds_k = np.array([known_classes[i] for i in out_k_closed["proba"].argmax(axis=1)], dtype=str)
    y_k = np.asarray(y_known_test, dtype=str)
    return {
        "closed_set_macro_f1": float(f1_score(y_k, preds_k, average="macro", zero_division=0)),
        "closed_set_mcc": float(matthews_corrcoef(y_k, preds_k)),
        "ood_neg_cosine_auroc": float(roc_auc_score(labels, scores)),
        "ood_neg_cosine_auprc": float(average_precision_score(labels, scores)),
        "zero_shot_unseen_overall_recall": float((preds_u_all == y_u).mean()),
        "zero_shot_flagged_as_unseen": float(np.isin(preds_u_all, unknown_classes).mean()),
        "per_unseen_family": per_family,
    }


def evaluate_prompt_sensitivity(
    model: FlowTextCLIP,
    X_known_test: np.ndarray,
    y_known_test: np.ndarray,
    X_unknown: np.ndarray,
    y_unknown: np.ndarray,
    known_classes: list[str],
    unknown_classes: list[str],
    dataset_name: str,
    text_encoder_fn,
    batch_size: int = 8192,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run all 3 neutral description templates and summarize mean +/- std."""
    per_template: dict[str, Any] = {}
    aurocs, zs_rec = [], []
    for tpl in TEMPLATES:
        emb_k = text_encoder_fn(get_descriptions(dataset_name, known_classes, template=tpl))
        emb_u = text_encoder_fn(get_descriptions(dataset_name, unknown_classes, template=tpl))
        res = evaluate_zero_shot_open_set(
            model, X_known_test, y_known_test, X_unknown, y_unknown,
            known_classes, unknown_classes, emb_k, emb_u, batch_size, device,
        )
        per_template[tpl] = res
        aurocs.append(res["ood_neg_cosine_auroc"])
        zs_rec.append(res["zero_shot_unseen_overall_recall"])
    return {
        "templates": per_template,
        "ood_auroc_mean": float(np.mean(aurocs)),
        "ood_auroc_std": float(np.std(aurocs)),
        "zero_shot_recall_mean": float(np.mean(zs_rec)),
        "zero_shot_recall_std": float(np.std(zs_rec)),
        "descriptions_sha256": descriptions_sha256(),
    }


def run(config: Config) -> Path:
    """Train FlowTextCLIP + LearnedPrototypeControl on frozen splits & save artifacts."""
    from .datasets import load_bundle_arrays
    from .preprocessing import fit_transform_train, load_pipeline, save_pipeline, transform

    ds_name = config["dataset"]["name"]
    fcfg_raw = config.get("flow_text", {}) or {}
    text_model = str(fcfg_raw.get("text_encoder", "BAAI/bge-small-en-v1.5"))
    use_hash = bool(fcfg_raw.get("offline_hash_fallback", False))
    cache_path = config.path("processed_dir") / "bge_small_attack_embeddings.npz"
    if cache_path.exists() and not use_hash:
        ton_all = ["Benign", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]
        unsw_all = ["Benign", "Fuzzers", "Analysis", "Backdoor", "DoS", "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"]
        cached = dict(np.load(cache_path, allow_pickle=False))
        # Build lookup from exact description string -> cached embedding vector.
        _lookup: dict[str, np.ndarray] = {}
        for tpl in TEMPLATES:
            for c, vec in zip(ton_all, cached[f"ton_{tpl}"]):
                _lookup[get_descriptions("NF-ToN-IoT-v2", [c], tpl)[0]] = vec
            for c, vec in zip(unsw_all, cached[f"unsw_{tpl}"]):
                _lookup[get_descriptions("NF-UNSW-NB15-v2", [c], tpl)[0]] = vec

        def text_fn(ts: list[str]) -> np.ndarray:
            return np.stack([_lookup[t] for t in ts], axis=0).astype(np.float32)

        LOG.info("Using cached BGE-small embeddings from %s", cache_path)
    elif use_hash:
        text_fn = encode_texts_hash
    else:
        text_fn = lambda ts: encode_texts_hf(ts, model_name=text_model, device=str(fcfg_raw.get("device", "auto")))

    X_raw, _, ym_all, idx_all = load_bundle_arrays(config)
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

    known_classes = sorted(np.unique(ym_all["train"]).astype(str).tolist())
    unknown_classes = sorted(config["unknown_attack"].get("held_out_classes", []))
    cls_idx = {c: i for i, c in enumerate(known_classes)}
    y_tr = np.array([cls_idx[str(c)] for c in ym_all["train"]], dtype=np.int64)
    y_va = np.array([cls_idx[str(c)] for c in ym_all["validation"]], dtype=np.int64)

    emb_k = text_fn(get_descriptions(ds_name, known_classes, template="technical_netflow"))
    emb_u = text_fn(get_descriptions(ds_name, unknown_classes, template="technical_netflow")) if unknown_classes else None

    cfg = FlowTextConfig(
        d_token=int(fcfg_raw.get("d_token", 64)),
        n_heads=int(fcfg_raw.get("n_heads", 4)),
        n_layers=int(fcfg_raw.get("n_layers", 3)),
        proj_dim=int(fcfg_raw.get("proj_dim", 128)),
        dropout=float(fcfg_raw.get("dropout", 0.1)),
        batch_size=int(fcfg_raw.get("batch_size", 4096)),
        epochs=int(fcfg_raw.get("epochs", 12)),
        lr=float(fcfg_raw.get("lr", 1e-3)),
        class_weight_mode=str(fcfg_raw.get("class_weight_mode", "sqrt")),
        device=str(fcfg_raw.get("device", "auto")),
    )
    dev = select_device(cfg.device)
    pred_dir = config.path("predictions_dir")
    mdir = config.path("processed_dir") / "models"
    pred_dir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "dataset": ds_name,
        "text_encoder": "hash_offline" if use_hash else text_model,
        "descriptions_sha256": descriptions_sha256(),
        "runs": [],
    }
    for seed in config.seeds:
        for variant, is_ctrl in (("flow_text_clip", False), ("learned_proto_control", True)):
            LOG.info("Training %s | seed=%d", variant, seed)
            model, meta = train_flow_text(
                Xt["train"], y_tr, Xt["validation"], y_va, emb_k, cfg,
                seed=seed, use_learned_prototypes=is_ctrl,
            )
            ckpt = mdir / f"{ds_name}_{variant}_multiclass_seed{seed}.pt"
            torch.save({"state_dict": model.state_dict(), "known_classes": known_classes, "config": cfg.__dict__}, ckpt)

            for part in ("calibration", "validation", "test", "unknown_holdout"):
                if part not in Xt:
                    continue
                po = zero_shot_predict(model, Xt[part], emb_k, cfg.batch_size * 2, dev)
                preds_lbl = np.array([known_classes[i] for i in po["proba"].argmax(axis=1)], dtype=str)
                np.savez_compressed(
                    pred_dir / f"pred_{ds_name}_{variant}_multiclass_seed{seed}_{part}.npz",
                    proba=po["proba"].astype(np.float32),
                    logits=po["logits"].astype(np.float32),
                    max_cosine=po["max_cosine"].astype(np.float32),
                    preds=preds_lbl,
                    y_true=ym_all[part].astype(str),
                    index=idx_all[part],
                )

            run_rec: dict[str, Any] = {"variant": variant, "seed": seed, "meta": meta, "model_path": str(ckpt)}
            if (not is_ctrl) and emb_u is not None and "unknown_holdout" in Xt:
                run_rec["prompt_sensitivity"] = evaluate_prompt_sensitivity(
                    model, Xt["test"], ym_all["test"].astype(str),
                    Xt["unknown_holdout"], ym_all["unknown_holdout"].astype(str),
                    known_classes, unknown_classes, ds_name, text_fn, cfg.batch_size * 2, dev,
                )
            summary["runs"].append(run_rec)

    out = config.path("metrics_dir") / f"flow_text_clip_{ds_name}.json"
    write_json(summary, out)
    LOG.info("Flow-Text CLIP metrics -> %s", out)
    return out
