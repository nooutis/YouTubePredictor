"""Two-stage Hyperparameter Optimization (HPO) for YouTubePredictor on Kaggle GPU.

Stage 1 (Fast, ~8 min):
    Extract frozen `vit_base_patch16_siglip_384` visual features once and run
    30 Optuna TPE trials on 2-fold CV (Fold 0 + Fold 1) to optimize head
    architecture, dropout, weight decay, learning rate, and multi-task loss.

Stage 2A (End-to-End SigLIP-384, ~3h):
    Run 6 targeted partial-unfreeze trials on Fold 0 anchored on both the
    current baseline and the Stage 1 head winner, tuning backbone LR,
    unfreeze depth, drop_path_rate, freeze_epochs, and regularization.

Stage 2B (End-to-End ConvNeXt-Tiny, ~1h):
    Run 6 targeted trials on Fold 0 tuning ConvNeXt-Tiny head + partial
    unfreeze hyperparameters.

Stage 3 (Ensemble Optimization):
    Find optimal SigLIP-384 + ConvNeXt-Tiny blend weights on Fold 0 OOF and
    write `/kaggle/working/hpo_results/best_hyperparameters.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

# ---------------------------------------------------------------------------
# 0. Kaggle environment bootstrap (clone repo + install dependencies)
# ---------------------------------------------------------------------------
WORK_DIR = Path("/kaggle/working")
REPO_DIR = WORK_DIR / "YouTubePredictor"
HPO_DIR = WORK_DIR / "hpo_results"
HPO_DIR.mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[Exec] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def bootstrap_kaggle_env() -> None:
    if not REPO_DIR.exists():
        _run(["git", "clone", "https://github.com/nooutis/YouTubePredictor.git", str(REPO_DIR)])
    else:
        _run(["git", "pull", "--ff-only"], cwd=REPO_DIR)

    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "optuna",
            "transformers>=4.49.0",
            "sentencepiece",
        ]
    )
    os.chdir(REPO_DIR)
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))


if __name__ == "__main__":
    bootstrap_kaggle_env()

import numpy as np
import optuna
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.cv.config import CVConfig, default_device, resolve_torch_device, seed_everything
from src.cv.dataset import (
    ThumbnailDataset,
    build_transforms,
    build_vocab,
    fit_tabular_stats,
    resolve_normalization,
)
from src.cv.text_encoder import load_title_embeddings, precompute_title_embeddings
from src.cv.train import MultiTaskLoss, run_training

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Paths & global budget
# ---------------------------------------------------------------------------
SPLITS_CSV = REPO_DIR / "data" / "split.csv"
FEATURES_CSV = REPO_DIR / "data" / "features.csv"
TITLES_CSV = Path(
    "/kaggle/input/datasets/charlottecarretta/youtube-datased-cleaned-with-images/youtube_dataset_local_images.csv"
)
IMAGES_DIR = Path(
    "/kaggle/input/datasets/charlottecarretta/youtube-datased-cleaned-with-images/thumbnails"
)
TITLE_EMB_PATH = WORK_DIR / "outputs" / "title_embeddings_siglip2.npz"
FROZEN_FEATS_PATH = HPO_DIR / "siglip384_frozen_features.npz"

N_FOLDS = 10
STAGE1_FOLDS = [0, 1]
STAGE1_TRIALS = 30
STAGE2_SIGLIP_TRIALS = 6
STAGE2_CONVNEXT_TRIALS = 6
MAX_WALL_SECONDS = 9.5 * 3600  # Stop cleanly well before Kaggle's 12h limit.
START_TIME = time.perf_counter()


def elapsed_seconds() -> float:
    return time.perf_counter() - START_TIME


def prepare_cv_dataframe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `split.csv` and reproduce the exact 10-fold channel-grouped CV split."""
    df = pd.read_csv(SPLITS_CSV)
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["y_top"] = pd.to_numeric(df["y_top"], errors="coerce")
    df = df.dropna(subset=["y", "y_top"]).reset_index(drop=True)
    df["y_top"] = df["y_top"].astype(int)

    has_test = "split" in df.columns and (df["split"] == "test").any()
    df_test = df[df["split"] == "test"].reset_index(drop=True) if has_test else pd.DataFrame()
    df_cv = df[df["split"] != "test"].reset_index(drop=True) if has_test else df.copy()

    if "fold" in df_cv.columns and df_cv["fold"].nunique() == N_FOLDS:
        df_cv["cv_fold"] = df_cv["fold"].astype(int)
    else:
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        groups = df_cv["channel_title"].fillna("<UNK>").astype(str)
        df_cv["cv_fold"] = -1
        for f_idx, (_, val_idx) in enumerate(sgkf.split(df_cv, df_cv["y_top"], groups=groups)):
            df_cv.loc[val_idx, "cv_fold"] = f_idx

    print(
        f"[Data] CV samples={len(df_cv)} | hold-out test={len(df_test)} | "
        f"y_top rate={df_cv['y_top'].mean():.3f}",
        flush=True,
    )
    return df_cv, df_test


def write_fold_csv(df_cv: pd.DataFrame, fold_id: int, out_path: Path) -> Path:
    fold_df = df_cv.copy()
    fold_df["split"] = np.where(fold_df["cv_fold"] == fold_id, "val", "train")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(out_path, index=False)
    return out_path


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, top_true: np.ndarray, top_prob: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "auc": float(roc_auc_score(top_true, top_prob)),
        "bias": float((y_pred - y_true).mean()),
    }


# ---------------------------------------------------------------------------
# Stage 1: Frozen SigLIP-384 feature extraction + fast 30-trial head/loss HPO
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_frozen_siglip384_features(
    df_cv: pd.DataFrame,
    device_str: str,
) -> dict[str, np.ndarray]:
    """Extract frozen `vit_base_patch16_siglip_384` visual features once (~4 min on T4)."""
    if FROZEN_FEATS_PATH.is_file():
        data = np.load(FROZEN_FEATS_PATH, allow_pickle=False)
        vids = data["video_ids"]
        feats = data["features"].astype(np.float32)
        print(f"[Stage1] Loaded cached frozen SigLIP-384 features: {feats.shape}", flush=True)
        return {str(v): feats[i] for i, v in enumerate(vids)}

    device, _ = resolve_torch_device(device_str)
    all_csv = HPO_DIR / "all_cv_for_extract.csv"
    df_tmp = df_cv.copy()
    df_tmp["split"] = "val"
    df_tmp.to_csv(all_csv, index=False)

    mean, std = resolve_normalization("vit_base_patch16_siglip_384")
    ds = ThumbnailDataset(
        splits_csv=all_csv,
        images_dir=IMAGES_DIR,
        split="val",
        transform=build_transforms(
            img_size=384,
            is_train=False,
            mean=mean,
            std=std,
            use_letterbox=False,
        ),
    )
    loader = DataLoader(
        ds,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    backbone = timm.create_model(
        "vit_base_patch16_siglip_384",
        pretrained=True,
        num_classes=0,
    ).to(device)
    backbone.eval()

    t0 = time.perf_counter()
    vids_out: list[str] = []
    feats_out: list[np.ndarray] = []
    for step, (images, _, vids, _, _, _, _) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                emb = backbone(images)
        else:
            emb = backbone(images)
        vids_out.extend([str(v) for v in vids])
        feats_out.append(emb.float().cpu().numpy())
        if step % 150 == 0 or step == len(loader):
            print(
                f"  [Extract] batch {step:>4d}/{len(loader)} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    feats_arr = np.concatenate(feats_out, axis=0).astype(np.float32)
    np.savez_compressed(
        FROZEN_FEATS_PATH,
        video_ids=np.asarray(vids_out, dtype=str),
        features=feats_arr.astype(np.float16),
    )
    print(
        f"[Stage1] Extracted & cached frozen SigLIP-384 features {feats_arr.shape} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {str(v): feats_arr[i] for i, v in enumerate(vids_out)}


class FrozenHeadNet(nn.Module):
    """Exact replica of `ThumbnailRegressor`'s fusion head operating on cached features."""

    def __init__(
        self,
        img_dim: int,
        num_categories: int,
        num_tabular: int,
        text_dim: int,
        category_emb_dim: int = 16,
        tabular_hidden_dim: int = 128,
        text_hidden_dim: int = 128,
        head_hidden_dim: int = 256,
        dropout: float = 0.2,
        use_vl_alignment: bool = True,
        vl_interact_dim: int = 64,
    ) -> None:
        super().__init__()
        self.use_vl_alignment = use_vl_alignment and (text_dim == img_dim) and text_dim > 0
        self.category_emb = nn.Embedding(max(num_categories, 1), category_emb_dim)
        in_dim = img_dim + category_emb_dim

        self.tabular_branch = nn.Sequential(
            nn.Linear(num_tabular, tabular_hidden_dim),
            nn.LayerNorm(tabular_hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        in_dim += tabular_hidden_dim

        self.text_branch: nn.Sequential | None = None
        self.vl_interact: nn.Sequential | None = None
        if text_dim > 0:
            self.text_branch = nn.Sequential(
                nn.Linear(text_dim, text_hidden_dim),
                nn.LayerNorm(text_hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
            )
            in_dim += text_hidden_dim
            if self.use_vl_alignment:
                self.vl_interact = nn.Sequential(
                    nn.Linear(text_dim, vl_interact_dim),
                    nn.LayerNorm(vl_interact_dim),
                    nn.GELU(),
                    nn.Dropout(p=dropout),
                )
                in_dim += vl_interact_dim + 1

        def _branch() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, head_hidden_dim),
                nn.LayerNorm(head_hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(head_hidden_dim, 1),
            )

        self.head_reg = _branch()
        self.head_cls = _branch()

    def forward(
        self,
        img_feat: torch.Tensor,
        cat_idx: torch.Tensor,
        tab: torch.Tensor,
        txt: torch.Tensor,
    ) -> torch.Tensor:
        parts = [img_feat, self.category_emb(cat_idx), self.tabular_branch(tab)]
        if self.text_branch is not None:
            parts.append(self.text_branch(txt))
            if self.use_vl_alignment and self.vl_interact is not None:
                img_n = F.normalize(img_feat, p=2, dim=-1, eps=1e-8)
                txt_n = F.normalize(txt, p=2, dim=-1, eps=1e-8)
                prod = img_n * txt_n
                cos = prod.sum(dim=-1, keepdim=True)
                parts.append(cos)
                parts.append(self.vl_interact(prod))
        fused = torch.cat(parts, dim=1)
        return torch.cat([self.head_reg(fused), self.head_cls(fused)], dim=1)


def build_stage1_fold_tensors(
    df_cv: pd.DataFrame,
    fold_id: int,
    img_map: dict[str, np.ndarray],
    txt_map: dict[str, np.ndarray],
    txt_dim: int,
) -> dict[str, Any]:
    """Build leak-free train/val cached tensors for fast Stage 1 head HPO."""
    feat_df = pd.read_csv(FEATURES_CSV).drop_duplicates(subset=["video_id"])
    tab_cols = [c for c in feat_df.columns if c != "video_id" and not c.startswith("cat_")]
    merged = df_cv.merge(feat_df[["video_id", *tab_cols]], on="video_id", how="left")

    tr_df = merged[merged["cv_fold"] != fold_id].reset_index(drop=True)
    va_df = merged[merged["cv_fold"] == fold_id].reset_index(drop=True)

    cat_vocab = build_vocab(tr_df["category"])
    tab_stats = fit_tabular_stats(tr_df, tab_cols)
    y_mean = float(tr_df["y"].mean())
    y_std = max(float(tr_df["y"].std()), 1e-6)

    # Train-only default text vector
    tr_vids = tr_df["video_id"].astype(str).tolist()
    matched_txt = [txt_map[v] for v in tr_vids if v in txt_map]
    if matched_txt:
        mean_v = np.mean(matched_txt, axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean_v))
        default_txt = (mean_v / max(norm, 1e-8)).astype(np.float32) if norm > 1e-8 else np.zeros(txt_dim, dtype=np.float32)
    else:
        default_txt = np.zeros(txt_dim, dtype=np.float32)

    def _pack(sub: pd.DataFrame) -> tuple[torch.Tensor, ...]:
        vids = sub["video_id"].astype(str).tolist()
        img_mat = np.stack([img_map[v] for v in vids]).astype(np.float32)
        txt_mat = np.stack([txt_map.get(v, default_txt) for v in vids]).astype(np.float32)
        cat_arr = np.array([cat_vocab.get(str(c), 0) for c in sub["category"]], dtype=np.int64)
        tab_mat = np.zeros((len(sub), len(tab_cols)), dtype=np.float32)
        for j, col in enumerate(tab_cols):
            vals = pd.to_numeric(sub[col], errors="coerce").fillna(tab_stats["median"][j]).to_numpy(np.float64)
            tab_mat[:, j] = ((vals - tab_stats["mean"][j]) / tab_stats["std"][j]).astype(np.float32)
        tgt = np.stack([sub["y"].to_numpy(np.float32), sub["y_top"].to_numpy(np.float32)], axis=1)
        return (
            torch.from_numpy(img_mat),
            torch.from_numpy(cat_arr),
            torch.from_numpy(tab_mat),
            torch.from_numpy(txt_mat),
            torch.from_numpy(tgt),
        )

    return {
        "train": _pack(tr_df),
        "val": _pack(va_df),
        "num_categories": len(cat_vocab),
        "num_tabular": len(tab_cols),
        "img_dim": next(iter(img_map.values())).shape[0],
        "txt_dim": txt_dim,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def run_stage1_head_hpo(
    df_cv: pd.DataFrame,
    img_map: dict[str, np.ndarray],
    txt_map: dict[str, np.ndarray],
    txt_dim: int,
    device_str: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run 30 fast Optuna TPE trials on 2-fold cached features."""
    device, _ = resolve_torch_device(device_str)
    folds_data = {
        f: build_stage1_fold_tensors(df_cv, f, img_map, txt_map, txt_dim)
        for f in STAGE1_FOLDS
    }

    records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "lr": trial.suggest_float("lr", 1e-4, 1.5e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.15, 0.50, step=0.05),
            "weight_decay": trial.suggest_float("weight_decay", 5e-3, 2e-1, log=True),
            "head_hidden_dim": trial.suggest_categorical("head_hidden_dim", [128, 256, 384, 512]),
            "text_hidden_dim": trial.suggest_categorical("text_hidden_dim", [64, 128, 256]),
            "tabular_hidden_dim": trial.suggest_categorical("tabular_hidden_dim", [64, 128, 256]),
            "cls_loss_weight": trial.suggest_categorical("cls_loss_weight", [0.0, 0.05, 0.15, 0.30]),
            "reg_loss_beta": trial.suggest_categorical("reg_loss_beta", [0.5, 1.0, 1.5, 2.0]),
            "use_vl_alignment": trial.suggest_categorical("use_vl_alignment", [True, False]),
        }

        fold_rmses, fold_maes, fold_rs, fold_aucs = [], [], [], []
        for f_id, fd in folds_data.items():
            seed_everything(42 + f_id)
            tr_loader = DataLoader(TensorDataset(*fd["train"]), batch_size=256, shuffle=True)
            va_tensors = [t.to(device) for t in fd["val"]]

            net = FrozenHeadNet(
                img_dim=fd["img_dim"],
                num_categories=fd["num_categories"],
                num_tabular=fd["num_tabular"],
                text_dim=fd["txt_dim"],
                tabular_hidden_dim=params["tabular_hidden_dim"],
                text_hidden_dim=params["text_hidden_dim"],
                head_hidden_dim=params["head_hidden_dim"],
                dropout=params["dropout"],
                use_vl_alignment=params["use_vl_alignment"],
            ).to(device)
            crit = MultiTaskLoss(
                cls_loss_weight=params["cls_loss_weight"],
                reg_loss_beta=params["reg_loss_beta"],
                pos_weight=None,
            )
            opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
            epochs = 14
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_m: dict[str, float] | None = None
            patience_cnt = 0
            for _ in range(epochs):
                net.train()
                for img_b, cat_b, tab_b, txt_b, tgt_b in tr_loader:
                    img_b = img_b.to(device)
                    cat_b = cat_b.to(device)
                    tab_b = tab_b.to(device)
                    txt_b = txt_b.to(device)
                    tgt_b = tgt_b.to(device)
                    opt.zero_grad(set_to_none=True)
                    out = net(img_b, cat_b, tab_b, txt_b)
                    loss, _, _ = crit(out, tgt_b, y_mean=fd["y_mean"], y_std=fd["y_std"])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()

                net.eval()
                with torch.no_grad():
                    v_out = net(va_tensors[0], va_tensors[1], va_tensors[2], va_tensors[3])
                    yp = (v_out[:, 0] * fd["y_std"] + fd["y_mean"]).cpu().numpy()
                    pt = torch.sigmoid(v_out[:, 1]).cpu().numpy()
                    yt_arr = va_tensors[4][:, 0].cpu().numpy()
                    tt_arr = va_tensors[4][:, 1].cpu().numpy().astype(int)
                    m = compute_metrics(yt_arr, yp, tt_arr, pt)
                if best_m is None or m["rmse"] < best_m["rmse"]:
                    best_m = m
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= 4:
                        break

            assert best_m is not None
            fold_rmses.append(best_m["rmse"])
            fold_maes.append(best_m["mae"])
            fold_rs.append(best_m["pearson_r"])
            fold_aucs.append(best_m["auc"])

        mean_rmse = float(np.mean(fold_rmses))
        rec = {
            "trial": trial.number,
            **params,
            "val_rmse_2f": mean_rmse,
            "val_mae_2f": float(np.mean(fold_maes)),
            "val_r_2f": float(np.mean(fold_rs)),
            "val_auc_2f": float(np.mean(fold_aucs)),
        }
        records.append(rec)
        print(
            f"[Stage1 T{trial.number:02d}] rmse={mean_rmse:.4f} | mae={rec['val_mae_2f']:.4f} | "
            f"r={rec['val_r_2f']:.4f} | auc={rec['val_auc_2f']:.4f} | "
            f"lr={params['lr']:.1e} drop={params['dropout']} wd={params['weight_decay']:.1e} "
            f"h={params['head_hidden_dim']} txt={params['text_hidden_dim']} "
            f"cls_w={params['cls_loss_weight']} beta={params['reg_loss_beta']} vl={params['use_vl_alignment']}",
            flush=True,
        )
        return mean_rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    # Seed Trial 0 with current production head config so we have an exact anchor.
    study.enqueue_trial(
        {
            "lr": 3e-4,
            "dropout": 0.2,
            "weight_decay": 0.05,
            "head_hidden_dim": 256,
            "text_hidden_dim": 128,
            "tabular_hidden_dim": 128,
            "cls_loss_weight": 0.15,
            "reg_loss_beta": 1.0,
            "use_vl_alignment": True,
        }
    )
    study.optimize(objective, n_trials=STAGE1_TRIALS)

    df_res = pd.DataFrame(records).sort_values("val_rmse_2f").reset_index(drop=True)
    df_res.to_csv(HPO_DIR / "stage1_head_trials.csv", index=False)
    print(f"\n[Stage1 BEST] val_rmse_2f={study.best_value:.4f} | params={study.best_params}\n", flush=True)
    return dict(study.best_params), df_res


# ---------------------------------------------------------------------------
# Stage 2: End-to-End Partial-Unfreeze Fine-Tuning HPO (SigLIP-384 & ConvNeXt)
# ---------------------------------------------------------------------------
def run_stage2_e2e_hpo(
    experiment_name: str,
    fold0_csv: Path,
    val_gt: pd.DataFrame,
    stage1_best: dict[str, Any],
    n_trials: int,
    device_str: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame | None]:
    """Run targeted end-to-end Optuna HPO on Fold 0 and keep best OOF + weights."""
    is_siglip = "siglip" in experiment_name
    exp_dir = HPO_DIR / f"stage2_{experiment_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_oof_path = HPO_DIR / f"best_{experiment_name}_oof.csv"
    best_ckpt_path = HPO_DIR / f"best_{experiment_name}_fold0.pt"

    records: list[dict[str, Any]] = []
    best_rmse_so_far = float("inf")
    best_oof_df: pd.DataFrame | None = None

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_rmse_so_far, best_oof_df
        if elapsed_seconds() >= MAX_WALL_SECONDS:
            print(f"[Stage2:{experiment_name}] Wall-clock guard hit; stopping study cleanly.", flush=True)
            trial.study.stop()
            raise optuna.TrialPruned()

        if is_siglip:
            lr = trial.suggest_float("lr", 1.5e-4, 8e-4, log=True)
            backbone_lr = trial.suggest_float("backbone_lr", 5e-7, 4e-6, log=True)
            unfreeze_n = trial.suggest_categorical("unfreeze_last_n_blocks", [1, 2, 3, 4, 6])
            drop_path = trial.suggest_categorical("drop_path_rate", [0.05, 0.1, 0.2])
            freeze_ep = trial.suggest_categorical("freeze_epochs", [1, 2])
            dropout = trial.suggest_float("dropout", 0.2, 0.45, step=0.05)
            wd = trial.suggest_float("weight_decay", 0.01, 0.15, log=True)
            cls_w = trial.suggest_categorical("cls_loss_weight", [0.0, 0.05, 0.15])
            reg_beta = trial.suggest_categorical("reg_loss_beta", [0.5, 1.0, 1.5, 2.0])
            use_vl = bool(stage1_best["use_vl_alignment"])
            head_dim = int(stage1_best["head_hidden_dim"])
            text_dim = int(stage1_best["text_hidden_dim"])
            tab_dim = int(stage1_best["tabular_hidden_dim"])
        else:
            lr = trial.suggest_float("lr", 1.5e-4, 8e-4, log=True)
            backbone_lr = trial.suggest_float("backbone_lr", 5e-6, 4e-5, log=True)
            unfreeze_n = trial.suggest_categorical("unfreeze_last_n_blocks", [1, 2])
            drop_path = trial.suggest_categorical("drop_path_rate", [0.05, 0.1, 0.2])
            freeze_ep = trial.suggest_categorical("freeze_epochs", [1, 2])
            dropout = trial.suggest_float("dropout", 0.2, 0.45, step=0.05)
            wd = trial.suggest_float("weight_decay", 0.01, 0.15, log=True)
            cls_w = trial.suggest_categorical("cls_loss_weight", [0.0, 0.05, 0.15])
            reg_beta = trial.suggest_categorical("reg_loss_beta", [0.5, 1.0, 1.5, 2.0])
            use_vl = False
            head_dim = int(stage1_best["head_hidden_dim"])
            text_dim = int(stage1_best["text_hidden_dim"])
            tab_dim = int(stage1_best["tabular_hidden_dim"])

        backbone_lr_mult = float(backbone_lr / lr)
        trial_dir = exp_dir / f"trial_{trial.number:02d}"
        cfg = CVConfig.from_experiment(
            experiment_name,
            splits_csv=fold0_csv,
            features_csv=FEATURES_CSV,
            image_features_csv=None,
            object_features_csv=None,
            use_image_features=False,
            use_object_features=False,
            titles_csv=TITLES_CSV,
            title_embeddings_path=TITLE_EMB_PATH,
            images_dir=IMAGES_DIR,
            output_dir=trial_dir,
            lr=lr,
            backbone_lr_mult=backbone_lr_mult,
            dropout=dropout,
            drop_path_rate=drop_path,
            weight_decay=wd,
            head_hidden_dim=head_dim,
            text_hidden_dim=text_dim,
            tabular_hidden_dim=tab_dim,
            cls_loss_weight=cls_w,
            reg_loss_beta=reg_beta,
            use_vl_alignment=use_vl,
            unfreeze_last_n_blocks=unfreeze_n,
            freeze_epochs=freeze_ep,
            epochs=8,
            early_stopping_patience=3,
            selection_metric="val_rmse",
            device=device_str,
        )

        t0 = time.perf_counter()
        print(
            f"\n=== [Stage2:{experiment_name} T{trial.number:02d}] "
            f"lr={lr:.2e} bb_lr={backbone_lr:.2e} unfreeze={unfreeze_n} "
            f"drop={dropout} dp={drop_path} wd={wd:.3f} freeze={freeze_ep} "
            f"cls_w={cls_w} beta={reg_beta} ===",
            flush=True,
        )
        w_path, p_path = run_training(cfg)
        dt = time.perf_counter() - t0

        preds = pd.read_csv(p_path)
        merged = val_gt.merge(preds, on="video_id", how="inner")
        m = compute_metrics(
            merged["y"].to_numpy(float),
            merged["pred_y"].to_numpy(float),
            merged["y_top"].to_numpy(int),
            merged["pred_y_top"].to_numpy(float),
        )
        rec = {
            "trial": trial.number,
            "lr": lr,
            "backbone_lr": backbone_lr,
            "backbone_lr_mult": backbone_lr_mult,
            "unfreeze_last_n_blocks": unfreeze_n,
            "drop_path_rate": drop_path,
            "freeze_epochs": freeze_ep,
            "dropout": dropout,
            "weight_decay": wd,
            "cls_loss_weight": cls_w,
            "reg_loss_beta": reg_beta,
            "head_hidden_dim": head_dim,
            "text_hidden_dim": text_dim,
            "tabular_hidden_dim": tab_dim,
            "use_vl_alignment": use_vl,
            "val_rmse": m["rmse"],
            "val_mae": m["mae"],
            "val_r2": m["r2"],
            "val_pearson_r": m["pearson_r"],
            "val_auc": m["auc"],
            "val_bias": m["bias"],
            "elapsed_s": round(dt, 1),
        }
        records.append(rec)
        pd.DataFrame(records).sort_values("val_rmse").to_csv(
            HPO_DIR / f"stage2_{experiment_name}_trials.csv", index=False
        )

        if m["rmse"] < best_rmse_so_far:
            best_rmse_so_far = m["rmse"]
            best_oof_df = merged.copy()
            best_oof_df.to_csv(best_oof_path, index=False)
            shutil.copy2(w_path, best_ckpt_path)
            print(
                f"[Stage2:{experiment_name} T{trial.number:02d}] NEW BEST "
                f"rmse={m['rmse']:.4f} | mae={m['mae']:.4f} | r2={m['r2']:.4f} | "
                f"r={m['pearson_r']:.4f} | auc={m['auc']:.4f} ({dt/60:.1f}m)",
                flush=True,
            )
        else:
            print(
                f"[Stage2:{experiment_name} T{trial.number:02d}] "
                f"rmse={m['rmse']:.4f} | mae={m['mae']:.4f} | r2={m['r2']:.4f} | "
                f"r={m['pearson_r']:.4f} | auc={m['auc']:.4f} ({dt/60:.1f}m)",
                flush=True,
            )

        # Clean trial checkpoint to stay comfortably under Kaggle's 20GB output limit.
        if w_path.is_file():
            w_path.unlink()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return m["rmse"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42 if is_siglip else 123),
    )

    # Trial 0: Current production YAML baseline (anchor with val_rmse selection)
    if is_siglip:
        study.enqueue_trial(
            {
                "lr": 3e-4,
                "backbone_lr": 1e-6,
                "unfreeze_last_n_blocks": 3,
                "drop_path_rate": 0.1,
                "freeze_epochs": 2,
                "dropout": 0.2,
                "weight_decay": 0.05,
                "cls_loss_weight": 0.15,
                "reg_loss_beta": 1.0,
            }
        )
        # Trial 1: Stage-1 head winner + gentle partial unfreeze
        study.enqueue_trial(
            {
                "lr": float(np.clip(stage1_best["lr"], 1.5e-4, 8e-4)),
                "backbone_lr": 1e-6,
                "unfreeze_last_n_blocks": 3,
                "drop_path_rate": 0.1,
                "freeze_epochs": 2,
                "dropout": round(float(np.clip(stage1_best["dropout"], 0.2, 0.45)) * 20) / 20,
                "weight_decay": float(np.clip(stage1_best["weight_decay"], 0.01, 0.15)),
                "cls_loss_weight": stage1_best["cls_loss_weight"] if stage1_best["cls_loss_weight"] in (0.0, 0.05, 0.15) else 0.05,
                "reg_loss_beta": stage1_best["reg_loss_beta"],
            }
        )
    else:
        study.enqueue_trial(
            {
                "lr": 3e-4,
                "backbone_lr": 1.5e-5,
                "unfreeze_last_n_blocks": 1,
                "drop_path_rate": 0.1,
                "freeze_epochs": 2,
                "dropout": 0.2,
                "weight_decay": 0.05,
                "cls_loss_weight": 0.15,
                "reg_loss_beta": 1.0,
            }
        )
        study.enqueue_trial(
            {
                "lr": float(np.clip(stage1_best["lr"], 1.5e-4, 8e-4)),
                "backbone_lr": 1.0e-5,
                "unfreeze_last_n_blocks": 1,
                "drop_path_rate": 0.15 if 0.15 in (0.05, 0.1, 0.2) else 0.1,
                "freeze_epochs": 2,
                "dropout": round(float(np.clip(stage1_best["dropout"], 0.2, 0.45)) * 20) / 20,
                "weight_decay": float(np.clip(stage1_best["weight_decay"], 0.01, 0.15)),
                "cls_loss_weight": stage1_best["cls_loss_weight"] if stage1_best["cls_loss_weight"] in (0.0, 0.05, 0.15) else 0.05,
                "reg_loss_beta": stage1_best["reg_loss_beta"],
            }
        )

    study.optimize(objective, n_trials=n_trials)
    df_res = pd.DataFrame(records).sort_values("val_rmse").reset_index(drop=True)
    df_res.to_csv(HPO_DIR / f"stage2_{experiment_name}_trials.csv", index=False)
    best_row = df_res.iloc[0].to_dict() if len(df_res) > 0 else {}
    return best_row, df_res, best_oof_df


# ---------------------------------------------------------------------------
# Main HPO Orchestration
# ---------------------------------------------------------------------------
def main() -> None:
    device_str = default_device()
    print(f"[HPO] Device={device_str} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

    df_cv, _ = prepare_cv_dataframe()
    if TITLES_CSV.exists():
        precompute_title_embeddings(
            TITLES_CSV,
            TITLE_EMB_PATH,
            video_ids=df_cv["video_id"].astype(str).tolist(),
            device=device_str,
        )
    txt_map, txt_dim, resolved_txt_model = load_title_embeddings(TITLE_EMB_PATH)
    print(f"[HPO] Title embeddings loaded: {len(txt_map)} videos, {txt_dim}d ({resolved_txt_model})", flush=True)

    # Stage 1: Fast 30-trial head/loss HPO on cached SigLIP-384 features (Fold 0 + Fold 1)
    img_map = extract_frozen_siglip384_features(df_cv, device_str)
    stage1_best, _ = run_stage1_head_hpo(df_cv, img_map, txt_map, txt_dim, device_str)

    # Prepare Fold 0 split CSV for Stage 2 end-to-end trials
    fold0_csv = write_fold_csv(df_cv, 0, HPO_DIR / "splits_fold_0.csv")
    val_gt = df_cv[df_cv["cv_fold"] == 0][["video_id", "category", "channel_title", "y", "y_top"]].reset_index(drop=True)

    # Stage 2A: End-to-End SigLIP-384 HPO
    best_sig, _, best_sig_oof = run_stage2_e2e_hpo(
        "finetuning_siglip_384",
        fold0_csv,
        val_gt,
        stage1_best,
        n_trials=STAGE2_SIGLIP_TRIALS,
        device_str=device_str,
    )

    # Stage 2B: End-to-End ConvNeXt-Tiny HPO
    best_cnx, _, best_cnx_oof = run_stage2_e2e_hpo(
        "convnext_tiny",
        fold0_csv,
        val_gt,
        stage1_best,
        n_trials=STAGE2_CONVNEXT_TRIALS,
        device_str=device_str,
    )

    # Stage 3: Optimal Ensemble Blend Weight
    ensemble_summary: dict[str, Any] = {}
    if best_sig_oof is not None and best_cnx_oof is not None:
        m = best_sig_oof.merge(
            best_cnx_oof[["video_id", "pred_y", "pred_y_top"]],
            on="video_id",
            suffixes=("_sig", "_cnx"),
        )
        y = m["y"].to_numpy(float)
        yt = m["y_top"].to_numpy(int)
        ys, yc = m["pred_y_sig"].to_numpy(float), m["pred_y_cnx"].to_numpy(float)
        ps, pc = m["pred_y_top_sig"].to_numpy(float), m["pred_y_top_cnx"].to_numpy(float)

        best_w, best_ens_m = 0.6, None
        for w in np.linspace(0.0, 1.0, 21):
            cur = compute_metrics(y, w * ys + (1 - w) * yc, yt, w * ps + (1 - w) * pc)
            if best_ens_m is None or cur["rmse"] < best_ens_m["rmse"]:
                best_w = float(round(w, 2))
                best_ens_m = cur

        ensemble_summary = {
            "best_w_siglip": best_w,
            "best_w_convnext": round(1.0 - best_w, 2),
            "pred_corr_sig_cnx": float(np.corrcoef(ys, yc)[0, 1]),
            "metrics": best_ens_m,
        }
        print(
            f"\n=== [Stage3 ENSEMBLE BEST] w_sig={best_w:.2f} / w_cnx={1-best_w:.2f} | "
            f"RMSE={best_ens_m['rmse']:.4f} | MAE={best_ens_m['mae']:.4f} | "
            f"R2={best_ens_m['r2']:.4f} | r={best_ens_m['pearson_r']:.4f} | "
            f"AUC={best_ens_m['auc']:.4f} ===",
            flush=True,
        )

    summary_payload = {
        "total_elapsed_min": round(elapsed_seconds() / 60.0, 1),
        "stage1_best_head_params": stage1_best,
        "best_finetuning_siglip_384": best_sig,
        "best_convnext_tiny": best_cnx,
        "ensemble": ensemble_summary,
    }
    out_json = HPO_DIR / "best_hyperparameters.json"
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n[HPO COMPLETE] Saved summary -> {out_json}", flush=True)
    print(json.dumps(summary_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
