"""Phase 3: Cross-Dataset Source-Free Test-Time Adaptation (UG-SFTTA) & Cataract/Blur Stress-Test.

Auto-discovers unlabeled target datasets (Messidor-2 / IDRiD) in /kaggle/input (or falls back to
APTOS Fold 0 domain-shift stress-test if no external dataset is attached), and compares 5 methods:
  1. Source-Only
  2. BN-Adapt
  3. TENT
  4. SHOT (Online IM + Centroid Pseudo-Labeling)
  5. Ours (UG-SFTTA: Uncertainty-Gated Entropy Minimization + Adaptive Batch Quantile + SWR p=0.01)
on both Clean and Cataract/Blur/Low-Light corrupted target streams.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, preprocess_fundus_image
from src.model import EvidentialEdgeRetina
from src.utils import (
    _index_images_under,
    compute_dr_metrics,
    detect_csv_columns,
    load_config,
    resolve_image_path,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Cross-Dataset Source-Free TTA & Cataract Stress-Test."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to APTOS source checkpoint (defaults to outputs/{backbone}_full/checkpoints/best_fold0.pt).",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default=None,
        help="Optional explicit target dataset directory (auto-discovers Messidor-2 & IDRiD in /kaggle/input if omitted).",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tta-lr", type=float, default=1e-4, help="Learning rate for TTA Norm affine updates.")
    parser.add_argument("--quantile", type=float, default=0.70, help="Adaptive batch quantile tau_u for UG-SFTTA.")
    parser.add_argument("--swr-prob", type=float, default=0.01, help="Stochastic Weight Restoration probability p.")
    parser.add_argument("--div-weight", type=float, default=1.0, help="Information-Maximization diversity weight for UG-SFTTA.")
    parser.add_argument("--proto-weight", type=float, default=0.35, help="Uncertainty-weighted prototype alignment weight for UG-SFTTA.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Cataract / Blur / Low-Light Optical Corruption Simulator
# ---------------------------------------------------------------------------
def apply_cataract_corruption(img_rgb: np.ndarray, severity: int = 3) -> np.ndarray:
    """
    Simulate primary-care clinic / cataract retinal degradation:
      - Optical lens haze & defocus Gaussian blur
      - Reduced contrast & yellowish-brown cataract tint
      - Uneven peripheral illumination / low-light darkening
    """
    img = img_rgb.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Defocus / cataract blur
    ksize = 2 * severity + 3  # severity=3 -> kernel 9x9
    sigma = 1.2 * severity
    img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)

    # 2. Low-light darkening + contrast compression + slight warm cataract haze
    contrast_scale = max(0.45, 1.0 - 0.14 * severity)
    brightness_scale = max(0.50, 1.0 - 0.12 * severity)
    mean_val = np.mean(img, axis=(0, 1), keepdims=True)
    img = (img - mean_val) * contrast_scale + mean_val * brightness_scale

    # Add subtle yellowish cataract scatter haze on non-black retinal region
    haze = np.array([18.0, 14.0, 6.0], dtype=np.float32) * (severity / 3.0)
    valid_mask = (np.max(img_rgb, axis=2, keepdims=True) > 10).astype(np.float32)
    img = img + haze[None, None, :] * valid_mask

    # 3. Radial vignetting (uneven clinic camera illumination)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    r_norm = np.sqrt(((yy - cy) / max(cy, 1.0)) ** 2 + ((xx - cx) / max(cx, 1.0)) ** 2)
    vignette = np.clip(1.0 - 0.35 * (r_norm ** 2), 0.45, 1.0)
    img = img * vignette[:, :, None]

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


class TargetRetinaDataset(Dataset):
    """Target-domain dataset supporting Clean and Cataract-Corrupted streams."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 256,
        preprocess_mode: str = "hybrid",
        crop_borders: bool = True,
        crop_tolerance: int = 7,
        ben_graham_sigma: float = 10.0,
        rfft_cutoff_ratio: float = 0.05,
        rfft_blend_alpha: float = 0.5,
        corrupt: bool = False,
        corrupt_severity: int = 3,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = int(img_size)
        self.preprocess_mode = preprocess_mode
        self.crop_borders = bool(crop_borders)
        self.crop_tolerance = int(crop_tolerance)
        self.ben_graham_sigma = float(ben_graham_sigma)
        self.rfft_cutoff_ratio = float(rfft_cutoff_ratio)
        self.rfft_blend_alpha = float(rfft_blend_alpha)
        self.corrupt = bool(corrupt)
        self.corrupt_severity = int(corrupt_severity)
        self.norm_tf = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])

        self.image_paths = self.df["image_path"].tolist()
        self.id_codes = self.df["id_code"].astype(str).tolist()
        self.labels = self.df["diagnosis"].astype(int).tolist()

        # Pre-load & preprocess once into RAM so all 5 TTA methods reuse the exact same preprocessed images (5x faster)
        with ThreadPoolExecutor(max_workers=4) as ex:
            self._ram_cache: List[np.ndarray] = list(
                tqdm(
                    ex.map(self._load_and_preprocess, self.image_paths),
                    total=len(self.image_paths),
                    desc=f"Pre-loading ({'Cataract' if self.corrupt else 'Clean'})",
                    leave=False,
                )
            )

    def _load_and_preprocess(self, img_path: str) -> np.ndarray:
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read target image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.corrupt:
            # Resize large images to <= 512 before blur for fast & resolution-consistent cataract simulation
            h, w = img_rgb.shape[:2]
            if max(h, w) > 512:
                scale = 512.0 / float(max(h, w))
                img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            img_rgb = apply_cataract_corruption(img_rgb, severity=self.corrupt_severity)
        return preprocess_fundus_image(
            img_rgb=img_rgb,
            img_size=self.img_size,
            preprocess_mode=self.preprocess_mode,
            crop_borders=self.crop_borders,
            crop_tolerance=self.crop_tolerance,
            ben_graham_sigma=self.ben_graham_sigma,
            rfft_cutoff_ratio=self.rfft_cutoff_ratio,
            rfft_blend_alpha=self.rfft_blend_alpha,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_proc = self._ram_cache[idx]
        tensor = self.norm_tf(image=img_proc)["image"]
        return tensor, torch.tensor(self.labels[idx], dtype=torch.long), self.id_codes[idx]


# ---------------------------------------------------------------------------
# Auto-Discovery of External Target Datasets (Messidor-2 / IDRiD)
# ---------------------------------------------------------------------------
def discover_target_datasets(
    explicit_dir: Optional[str] = None,
    num_classes: int = 5,
) -> List[Tuple[str, pd.DataFrame]]:
    """
    Auto-discover Messidor-2 and/or IDRiD datasets inside /kaggle/input (or explicit_dir).
    Excludes APTOS 2019 source folders.
    Returns list of (dataset_name, standardized_df[id_code, diagnosis, image_path]).
    """
    search_roots: List[Path] = []
    if explicit_dir:
        search_roots.append(Path(explicit_dir))
    else:
        for r in (Path("/kaggle/input"), Path("data")):
            if r.exists():
                search_roots.append(r)

    discovered: List[Tuple[str, pd.DataFrame]] = []
    seen_names: set[str] = set()

    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(".") and d not in ("outputs", "results", "checkpoints", "__pycache__")
            ]
            lower_dir = dirpath.lower()
            # Skip APTOS source directory unless explicitly passed
            if not explicit_dir and ("aptos" in lower_dir or "blindness" in lower_dir):
                continue

            for fname in sorted(filenames):
                if not fname.lower().endswith(".csv"):
                    continue
                if "submission" in fname.lower() or "fold" in fname.lower():
                    continue
                csv_path = Path(dirpath) / fname
                lower_path = str(csv_path).lower()

                # Identify dataset name
                if "messidor" in lower_path:
                    ds_name = "Messidor-2"
                elif "idrid" in lower_path:
                    # Prefer testing split if available, otherwise combine/use found CSV
                    ds_name = "IDRiD_Test" if "test" in fname.lower() else "IDRiD"
                elif explicit_dir:
                    ds_name = Path(explicit_dir).name
                else:
                    continue

                if ds_name in seen_names:
                    continue

                try:
                    df_raw = pd.read_csv(csv_path)
                except Exception:
                    continue

                id_col, label_col = detect_csv_columns(df_raw)
                if id_col is None or label_col is None:
                    continue

                # Index images in CSV directory and its parent
                img_index = _index_images_under(csv_path.parent)
                if len(img_index) < 20 and csv_path.parent.parent.exists():
                    img_index = _index_images_under(csv_path.parent.parent)

                df = df_raw[[id_col, label_col]].dropna().copy()
                df.rename(columns={id_col: "id_code", label_col: "diagnosis"}, inplace=True)
                df["id_code"] = df["id_code"].astype(str).str.strip()
                df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
                df = df.dropna(subset=["diagnosis"]).copy()
                df["diagnosis"] = df["diagnosis"].astype(int)
                df = df[df["diagnosis"].between(0, num_classes - 1)].reset_index(drop=True)
                df["image_path"] = df["id_code"].apply(lambda x: resolve_image_path(x, img_index))
                df = df.dropna(subset=["image_path"]).reset_index(drop=True)

                if len(df) >= 20:
                    seen_names.add(ds_name)
                    discovered.append((ds_name, df))
                    print(f"[adapt_tta] Discovered Target Dataset '{ds_name}': {len(df)} images from {csv_path}")

    return discovered


# ---------------------------------------------------------------------------
# Source-Free TTA Methods
# ---------------------------------------------------------------------------
def _collect_norm_affine_params(model: EvidentialEdgeRetina) -> Tuple[List[nn.Parameter], List[str]]:
    """Freeze entire model except affine weight/bias of BatchNorm/LayerNorm/GroupNorm layers."""
    model.requires_grad_(False)
    params: List[nn.Parameter] = []
    names: List[str] = []

    for mod_name, module in model.named_modules():
        cls_name = module.__class__.__name__.lower()
        is_norm = isinstance(
            module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)
        ) or "layernorm" in cls_name
        if is_norm:
            for p_name, p in module.named_parameters(recurse=False):
                if p is not None:
                    p.requires_grad_(True)
                    params.append(p)
                    names.append(f"{mod_name}.{p_name}")
    return params, names


def _set_bn_eval_or_train(model: nn.Module, bn_train: bool = True) -> None:
    model.eval()
    if bn_train:
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.train()


def _shannon_entropy(probs: torch.Tensor) -> torch.Tensor:
    return -torch.sum(probs * torch.log(probs.clamp(min=1e-8)), dim=-1)


def run_tta_method(
    method: str,
    base_state_dict: Dict[str, torch.Tensor],
    model: EvidentialEdgeRetina,
    loader: DataLoader,
    device: torch.device,
    tta_lr: float = 1e-4,
    quantile: float = 0.70,
    swr_prob: float = 0.01,
    div_weight: float = 1.0,
    proto_weight: float = 0.35,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """
    Evaluate a Source-Free TTA method in strict online test-time mode (no labels used during adaptation).
    Resets model to frozen source weights before running.
    """
    model.load_state_dict(copy.deepcopy(base_state_dict), strict=True)
    model.to(device)

    method_key = method.lower()
    all_probs, all_alpha, all_u, all_targets, all_ids = [], [], [], [], []
    gated_fractions: List[float] = []

    if method_key == "source_only":
        model.eval()
        with torch.no_grad():
            for images, targets, id_codes in loader:
                images = images.to(device, non_blocking=True)
                out = model(images)
                all_probs.append(out["probs"].cpu().numpy())
                all_alpha.append(out["alpha"].cpu().numpy())
                all_u.append(out["uncertainty"].cpu().numpy())
                all_targets.append(targets.numpy())
                all_ids.extend(list(id_codes))

    elif method_key == "bn_adapt":
        _set_bn_eval_or_train(model, bn_train=True)
        with torch.no_grad():
            for images, targets, id_codes in loader:
                images = images.to(device, non_blocking=True)
                out = model(images)
                all_probs.append(out["probs"].cpu().numpy())
                all_alpha.append(out["alpha"].cpu().numpy())
                all_u.append(out["uncertainty"].cpu().numpy())
                all_targets.append(targets.numpy())
                all_ids.extend(list(id_codes))

    elif method_key in ("tent", "shot", "ug_sftta"):
        norm_params, _ = _collect_norm_affine_params(model)
        # Snapshot source norm parameters for Stochastic Weight Restoration (UG-SFTTA)
        source_param_snapshots = [p.detach().clone() for p in norm_params]
        optimizer = torch.optim.Adam(norm_params, lr=tta_lr, betas=(0.9, 0.999))
        _set_bn_eval_or_train(model, bn_train=True)

        for images, targets, id_codes in loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            feats = model.forward_features(images)
            logits = model.head(feats)
            # Re-use model's exact evidential head logic
            out = model(images)
            probs = out["probs"]
            u = out["uncertainty"]
            ent = _shannon_entropy(probs)

            if method_key == "tent":
                loss = torch.mean(ent)

            elif method_key == "shot":
                # SHOT online: Information Maximization + nearest-centroid self-supervised pseudo-label
                mean_probs = torch.mean(probs, dim=0)
                ent_loss = torch.mean(ent)
                div_loss = -_shannon_entropy(mean_probs.unsqueeze(0)).squeeze(0)
                # Class centroids in feature space weighted by soft probabilities
                feats_norm = F.normalize(feats.float(), dim=-1)
                centroids = torch.matmul(probs.detach().t(), feats_norm)
                centroids = F.normalize(centroids, dim=-1)
                sim = torch.matmul(feats_norm, centroids.t())
                pseudo_labels = torch.argmax(sim, dim=-1).detach()
                pl_loss = F.cross_entropy(logits.float(), pseudo_labels)
                loss = ent_loss + div_loss + 0.3 * pl_loss

            elif method_key == "ug_sftta":
                # Upgraded Uncertainty-Gated Source-Free TTA (UG-SFTTA):
                # 1. Adaptive batch quantile threshold tau_u & evidential confidence gate w(x)
                tau_u = torch.quantile(u.detach(), q=float(quantile))
                gate = (u.detach() < tau_u).float()
                weights = gate * ((1.0 - u.detach().clamp(0.0, 1.0)) ** 2)
                weight_sum = weights.sum()
                gated_fractions.append(float(gate.mean().item()))

                if weight_sum.item() > 1e-6:
                    # 2. Uncertainty-gated conditional entropy minimization
                    ug_ent_loss = torch.sum(weights * ent) / (weight_sum + 1e-8)

                    # 3. Full-strength Information Maximization diversity regularizer (prevents Grade-0 collapse)
                    mean_p = torch.mean(probs, dim=0)
                    div_reg = -_shannon_entropy(mean_p.unsqueeze(0)).squeeze(0)

                    # 4. Uncertainty-weighted prototype (centroid) self-training on confident samples
                    feats_norm = F.normalize(feats.float(), dim=-1)
                    weighted_probs = weights.unsqueeze(-1) * probs.detach()
                    centroids = torch.matmul(weighted_probs.t(), feats_norm)
                    centroids = F.normalize(centroids, dim=-1)
                    sim = torch.matmul(feats_norm, centroids.t())
                    pseudo_labels = torch.argmax(sim, dim=-1).detach()
                    ce_per_sample = F.cross_entropy(logits.float(), pseudo_labels, reduction="none")
                    proto_loss = torch.sum(weights * ce_per_sample) / (weight_sum + 1e-8)

                    loss = ug_ent_loss + float(div_weight) * div_reg + float(proto_weight) * proto_loss
                else:
                    loss = None

            if loss is not None and torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(norm_params, max_norm=1.0)
                optimizer.step()

                # 4. Stochastic Weight Restoration (SWR, p=0.01) for UG-SFTTA
                if method_key == "ug_sftta" and swr_prob > 0.0:
                    with torch.no_grad():
                        for p, p0 in zip(norm_params, source_param_snapshots):
                            mask = (torch.rand_like(p) < float(swr_prob)).float()
                            p.data.mul_(1.0 - mask).add_(p0 * mask)

            # Evaluate adapted batch predictions cleanly
            with torch.no_grad():
                out_eval = model(images)
                all_probs.append(out_eval["probs"].cpu().numpy())
                all_alpha.append(out_eval["alpha"].cpu().numpy())
                all_u.append(out_eval["uncertainty"].cpu().numpy())
                all_targets.append(targets.numpy())
                all_ids.extend(list(id_codes))
    else:
        raise ValueError(f"Unknown TTA method: {method}")

    probs_np = np.concatenate(all_probs, axis=0)
    alpha_np = np.concatenate(all_alpha, axis=0)
    u_np = np.concatenate(all_u, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    metrics = compute_dr_metrics(targets_np, probs_np, uncertainty=u_np)
    if gated_fractions:
        metrics["mean_gated_ratio"] = float(np.mean(gated_fractions))

    arrays = {
        "probs": probs_np.astype(np.float32),
        "alpha": alpha_np.astype(np.float32),
        "uncertainty": u_np.astype(np.float32),
        "targets": targets_np.astype(np.int64),
        "id_codes": np.array(all_ids),
    }
    return metrics, arrays


def format_tta_markdown(records: List[Dict[str, Any]]) -> str:
    lines = [
        "# Phase 3: Cross-Dataset Source-Free TTA & Cataract Stress-Test Results\n",
        "| Target Dataset | Condition | Method | QWK | Macro AUC | BalAcc | RDR AUC | ECE | Miscls AUROC | Mean u |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        m = r["metrics"]
        lines.append(
            f"| {r['dataset']} | {r['condition']} | `{r['method']}` | "
            f"{m.get('qwk', 0):.4f} | {m.get('macro_auc', 0):.4f} | "
            f"{m.get('bal_acc', 0):.4f} | {m.get('rdr_auc', 0):.4f} | "
            f"{m.get('ece', 0):.4f} | {m.get('miscls_auroc', 0):.4f} | "
            f"{m.get('uncertainty_mean', 0):.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed_everything(args.seed)

    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    tta_dir = output_root / "tta"
    tta_dir.mkdir(parents=True, exist_ok=True)

    backbone = str(cfg["model"]["backbone"])
    num_classes = int(cfg["data"]["num_classes"])
    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else output_root / f"{backbone}_full" / "checkpoints" / "best_fold0.pt"
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Source checkpoint not found at {ckpt_path}. Run Phase 1/2 source training first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", cfg["data"]["img_size"]))
    preprocess_mode = str(ckpt.get("preprocess_mode", cfg["data"]["preprocess_mode"]))

    model = EvidentialEdgeRetina(
        backbone_name=str(ckpt.get("backbone", backbone)),
        num_classes=int(ckpt.get("num_classes", num_classes)),
        pretrained=False,
        drop_rate=float(ckpt.get("drop_rate", cfg["model"]["drop_rate"])),
        evidence_activation=str(ckpt.get("evidence_activation", cfg["model"]["evidence_activation"])),
        ablation=str(ckpt.get("ablation", "full")),
    )
    base_state_dict = ckpt["model_state_dict"]
    model.load_state_dict(base_state_dict, strict=True)

    # 1. Discover external target datasets (Messidor-2 / IDRiD)
    target_datasets = discover_target_datasets(explicit_dir=args.target_dir, num_classes=num_classes)

    # Always also include APTOS Fold 0 for Clean vs Cataract/Blur Stress-Test & OOD Uncertainty analysis
    folds_csv = Path(cfg["data"]["folds_csv"])
    if folds_csv.exists():
        df_aptos = pd.read_csv(folds_csv)
        val_fold0 = df_aptos[df_aptos["fold"] == 0].reset_index(drop=True)
        # Prefer original image path if present so cataract corruption is applied to un-preprocessed fundus
        if "orig_image_path" in val_fold0.columns:
            val_fold0["image_path"] = val_fold0["orig_image_path"].where(
                val_fold0["orig_image_path"].apply(lambda p: os.path.isfile(str(p))),
                val_fold0["image_path"],
            )
        target_datasets.append(("APTOS_Fold0_StressTest", val_fold0))

    if not target_datasets:
        raise RuntimeError("No target dataset found (neither Messidor-2/IDRiD nor APTOS folds.csv).")

    methods = [
        ("Source-Only", "source_only"),
        ("BN-Adapt", "bn_adapt"),
        ("TENT", "tent"),
        ("SHOT", "shot"),
        ("Ours (UG-SFTTA)", "ug_sftta"),
    ]

    all_records: List[Dict[str, Any]] = []

    for ds_name, df_target in target_datasets:
        # Deterministic shuffled stream for online TTA (realistic clinic arrival order)
        df_stream = df_target.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

        for cond_name, is_corrupt in [("Clean", False), ("Cataract_Blur", True)]:
            print("\n" + "=" * 76)
            print(f"[adapt_tta] Target: {ds_name} | Condition: {cond_name} | N={len(df_stream)}")
            print("=" * 76)

            ds = TargetRetinaDataset(
                df=df_stream,
                img_size=img_size,
                preprocess_mode=preprocess_mode,
                crop_borders=bool(cfg["data"]["crop_black_borders"]),
                crop_tolerance=int(cfg["data"]["crop_tolerance"]),
                ben_graham_sigma=float(cfg["data"]["ben_graham_sigma"]),
                rfft_cutoff_ratio=float(cfg["data"]["rfft_cutoff_ratio"]),
                rfft_blend_alpha=float(cfg["data"]["rfft_blend_alpha"]),
                corrupt=is_corrupt,
                corrupt_severity=3,
            )
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=(device.type == "cuda"),
            )

            for display_name, method_key in methods:
                seed_everything(args.seed)
                metrics, arrays = run_tta_method(
                    method=method_key,
                    base_state_dict=base_state_dict,
                    model=model,
                    loader=loader,
                    device=device,
                    tta_lr=args.tta_lr,
                    quantile=args.quantile,
                    swr_prob=args.swr_prob,
                    div_weight=args.div_weight,
                    proto_weight=args.proto_weight,
                )
                npz_name = f"{ds_name.lower()}_{cond_name.lower()}_{method_key}.npz"
                npz_path = tta_dir / npz_name
                np.savez_compressed(npz_path, **arrays)

                print(
                    f"  {display_name:<16} | QWK={metrics['qwk']:.4f} | AUC={metrics['macro_auc']:.4f} | "
                    f"BalAcc={metrics['bal_acc']:.4f} | RDR_AUC={metrics['rdr_auc']:.4f} | "
                    f"ECE={metrics['ece']:.4f} | u_mean={metrics.get('uncertainty_mean', 0):.4f}",
                    flush=True,
                )
                all_records.append(
                    {
                        "dataset": ds_name,
                        "condition": cond_name,
                        "method": display_name,
                        "method_key": method_key,
                        "num_samples": len(df_stream),
                        "npz_path": str(npz_path),
                        "metrics": metrics,
                    }
                )

    json_path = tta_dir / "tta_results.json"
    md_path = tta_dir / "tta_results.md"
    save_json({"checkpoint": str(ckpt_path), "records": all_records}, json_path)
    md_text = format_tta_markdown(all_records)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"[adapt_tta] Saved TTA results to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
