"""Phase 4: Generate 300 DPI Journal-Grade Figures (PDF + PNG) directly from saved .npz/.json/.pt files.

Figures generated in outputs/figures/:
  1. fig1_selective_prediction.(pdf|png)  : Selective Prediction Rejection Curve (QWK & Accuracy vs. Coverage + AURC)
  2. fig2_uncertainty_ood_blur.(pdf|png)  : Epistemic Uncertainty Distribution & ROC (Misclassification + Cataract/Blur OOD)
  3. fig3_layercam_retinal_lesions.(pdf|png): LayerCAM retinal lesion localization across DR Grades 0-4
  4. fig4_tta_and_edge_summary.(pdf|png)  : Source-Free TTA Comparison (Clean vs Cataract) & Edge CPU Latency Pareto
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score, roc_curve
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, preprocess_fundus_image
from src.model import EvidentialEdgeRetina
from src.utils import load_config, save_json


DR_CLASS_NAMES = [
    "Grade 0: No DR",
    "Grade 1: Mild",
    "Grade 2: Moderate",
    "Grade 3: Severe",
    "Grade 4: Proliferative",
]


def _setup_journal_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_figures] Saved {out_dir / (stem + '.pdf')} and .png (300 DPI)")


def _compute_selective_curve(
    targets: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    coverages: np.ndarray,
) -> Dict[str, Any]:
    """Sort samples by ascending uncertainty and compute QWK, Accuracy, and Risk at each coverage."""
    order = np.argsort(uncertainty)
    y_sorted = targets[order]
    preds_sorted = np.argmax(probs[order], axis=1)
    n = len(targets)

    qwks, accs, risks = [], [], []
    for cov in coverages:
        k = max(10, int(round(cov * n)))
        y_sub = y_sorted[:k]
        p_sub = preds_sorted[:k]
        acc = float(accuracy_score(y_sub, p_sub))
        try:
            qwk = float(cohen_kappa_score(y_sub, p_sub, weights="quadratic"))
        except Exception:
            qwk = 0.0
        qwks.append(qwk)
        accs.append(acc)
        risks.append(1.0 - acc)

    # Exact Area Under Risk-Coverage Curve (AURC) over [0, 1]
    cum_errors = np.cumsum((preds_sorted != y_sorted).astype(np.float64))
    all_risks = cum_errors / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(all_risks))

    return {
        "coverages": coverages.tolist(),
        "qwk": qwks,
        "acc": accs,
        "risk": risks,
        "aurc": aurc,
    }


def plot_fig1_selective_prediction(
    output_root: Path,
    backbone: str,
    fig_dir: Path,
) -> Dict[str, Any]:
    """Figure 1: Selective Prediction Rejection Curve (QWK & Accuracy vs Coverage)."""
    full_dir = output_root / f"{backbone}_full" / "results"
    full_npz = full_dir / "oof_pooled.npz"
    if not full_npz.exists():
        full_npz = full_dir / "oof_fold0.npz"
    if not full_npz.exists():
        print("[plot_figures] Skipping Fig 1: no OOF .npz found.")
        return {}

    coverages = np.linspace(1.0, 0.50, 26)
    arr_full = np.load(full_npz, allow_pickle=True)
    res_full = _compute_selective_curve(
        arr_full["targets"], arr_full["probs"], arr_full["uncertainty"], coverages
    )

    # Optional comparison with no_evidential (Softmax Entropy) ablation if present
    no_ev_npz = output_root / f"{backbone}_no_evidential" / "results" / "oof_fold0.npz"
    res_no_ev = None
    if no_ev_npz.exists():
        arr_no_ev = np.load(no_ev_npz, allow_pickle=True)
        res_no_ev = _compute_selective_curve(
            arr_no_ev["targets"], arr_no_ev["probs"], arr_no_ev["uncertainty"], coverages
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    cov_pct = coverages * 100.0

    # Panel A: QWK vs Coverage
    axes[0].plot(
        cov_pct,
        res_full["qwk"],
        color="#0072B2",
        linewidth=2.3,
        marker="o",
        markersize=3.5,
        label=f"Ours (Evidential u = K/S, AURC={res_full['aurc']:.4f})",
    )
    if res_no_ev is not None:
        axes[0].plot(
            cov_pct,
            res_no_ev["qwk"],
            color="#D55E00",
            linewidth=2.0,
            linestyle="--",
            marker="s",
            markersize=3.2,
            label=f"Softmax Entropy Baseline (AURC={res_no_ev['aurc']:.4f})",
        )
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Automated Screening Coverage (%)")
    axes[0].set_ylabel("Quadratic Weighted Kappa (QWK)")
    axes[0].set_title("(a) QWK vs. Specialist Referral Coverage")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: Accuracy vs Coverage
    axes[1].plot(
        cov_pct,
        [a * 100.0 for a in res_full["acc"]],
        color="#009E73",
        linewidth=2.3,
        marker="o",
        markersize=3.5,
        label="Ours (Evidential u = K/S)",
    )
    if res_no_ev is not None:
        axes[1].plot(
            cov_pct,
            [a * 100.0 for a in res_no_ev["acc"]],
            color="#D55E00",
            linewidth=2.0,
            linestyle="--",
            marker="s",
            markersize=3.2,
            label="Softmax Entropy Baseline",
        )
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Automated Screening Coverage (%)")
    axes[1].set_ylabel("Classification Accuracy (%)")
    axes[1].set_title("(b) Accuracy vs. Specialist Referral Coverage")
    axes[1].legend(loc="lower left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_selective_prediction")

    # Key summary points (100%, 90%, 80%, 70% coverage)
    summary = {
        "source_npz": str(full_npz),
        "ours_aurc": round(res_full["aurc"], 5),
        "ours_qwk_100": round(res_full["qwk"][0], 4),
        "ours_qwk_80": round(res_full["qwk"][int(np.argmin(np.abs(coverages - 0.80)))], 4),
        "ours_qwk_70": round(res_full["qwk"][int(np.argmin(np.abs(coverages - 0.70)))], 4),
        "ours_acc_100": round(res_full["acc"][0], 4),
        "ours_acc_80": round(res_full["acc"][int(np.argmin(np.abs(coverages - 0.80)))], 4),
    }
    if res_no_ev is not None:
        summary["softmax_aurc"] = round(res_no_ev["aurc"], 5)
    return summary


def plot_fig2_uncertainty_ood_blur(
    output_root: Path,
    backbone: str,
    fig_dir: Path,
) -> Dict[str, Any]:
    """Figure 2: Uncertainty Distribution & ROC Curves (Misclassification + Cataract/Blur OOD)."""
    tta_dir = output_root / "tta"
    clean_npz = None
    corrupt_npz = None

    # Prefer external dataset (Messidor-2 / IDRiD) if present, else APTOS Fold 0 Stress-Test
    for prefix in ("messidor-2", "idrid_test", "idrid", "aptos_fold0_stresstest"):
        c1 = tta_dir / f"{prefix}_clean_ug_sftta.npz"
        c2 = tta_dir / f"{prefix}_cataract_blur_ug_sftta.npz"
        if c1.exists() and c2.exists():
            clean_npz, corrupt_npz = c1, c2
            break

    full_dir = output_root / f"{backbone}_full" / "results"
    oof_npz = full_dir / "oof_pooled.npz"
    if not oof_npz.exists():
        oof_npz = full_dir / "oof_fold0.npz"

    if clean_npz is None and not oof_npz.exists():
        print("[plot_figures] Skipping Fig 2: no uncertainty .npz files found.")
        return {}

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    metrics_out: Dict[str, Any] = {}

    # Panel A: Uncertainty Distribution (Clean ID vs Cataract/Blur OOD)
    if clean_npz is not None and corrupt_npz is not None:
        arr_clean = np.load(clean_npz, allow_pickle=True)
        arr_corrupt = np.load(corrupt_npz, allow_pickle=True)
        u_clean = arr_clean["uncertainty"].reshape(-1)
        u_corrupt = arr_corrupt["uncertainty"].reshape(-1)

        bins = np.linspace(0.0, 1.0, 35)
        axes[0].hist(
            u_clean,
            bins=bins,
            density=True,
            alpha=0.55,
            color="#0072B2",
            edgecolor="white",
            label=f"Clean Retinal Images (mean u={np.mean(u_clean):.3f})",
        )
        axes[0].hist(
            u_corrupt,
            bins=bins,
            density=True,
            alpha=0.55,
            color="#D55E00",
            edgecolor="white",
            label=f"Cataract / Blur Corrupted (mean u={np.mean(u_corrupt):.3f})",
        )
        axes[0].axvline(np.mean(u_clean), color="#0072B2", linestyle="--", linewidth=1.6)
        axes[0].axvline(np.mean(u_corrupt), color="#D55E00", linestyle="--", linewidth=1.6)
        axes[0].set_xlabel("Epistemic Uncertainty  $u = K / S$")
        axes[0].set_ylabel("Probability Density")
        axes[0].set_title("(a) Uncertainty Shift under Cataract / Blur")
        axes[0].legend(loc="upper right", frameon=True, framealpha=0.9)

        y_ood = np.concatenate([np.zeros(len(u_clean)), np.ones(len(u_corrupt))])
        u_ood = np.concatenate([u_clean, u_corrupt])
        ood_auroc = float(roc_auc_score(y_ood, u_ood))
        fpr_ood, tpr_ood, _ = roc_curve(y_ood, u_ood)
        axes[1].plot(
            fpr_ood,
            tpr_ood,
            color="#D55E00",
            linewidth=2.3,
            label=f"Cataract / Blur OOD Detection (AUROC = {ood_auroc:.4f})",
        )
        metrics_out["ood_blur_auroc"] = round(ood_auroc, 4)
        metrics_out["clean_u_mean"] = round(float(np.mean(u_clean)), 4)
        metrics_out["corrupt_u_mean"] = round(float(np.mean(u_corrupt)), 4)

    # Panel B: Misclassification Detection ROC from OOF
    if oof_npz.exists():
        arr_oof = np.load(oof_npz, allow_pickle=True)
        u_oof = arr_oof["uncertainty"].reshape(-1)
        preds_oof = np.argmax(arr_oof["probs"], axis=1)
        is_err = (preds_oof != arr_oof["targets"]).astype(np.int64)
        if 0 < is_err.sum() < len(is_err):
            mis_auroc = float(roc_auc_score(is_err, u_oof))
            fpr_m, tpr_m, _ = roc_curve(is_err, u_oof)
            axes[1].plot(
                fpr_m,
                tpr_m,
                color="#0072B2",
                linewidth=2.3,
                label=f"Misclassification Detection (AUROC = {mis_auroc:.4f})",
            )
            metrics_out["miscls_auroc"] = round(mis_auroc, 4)

            if clean_npz is None:
                bins = np.linspace(0.0, 1.0, 35)
                axes[0].hist(u_oof[is_err == 0], bins=bins, density=True, alpha=0.55, color="#009E73", label="Correct")
                axes[0].hist(u_oof[is_err == 1], bins=bins, density=True, alpha=0.55, color="#CC79A7", label="Misclassified")
                axes[0].set_xlabel("Epistemic Uncertainty  $u = K / S$")
                axes[0].set_ylabel("Probability Density")
                axes[0].set_title("(a) Uncertainty Distribution (Correct vs Error)")
                axes[0].legend(loc="upper right")

    axes[1].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.2, label="Random Chance")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("(b) Uncertainty-Based Detection ROC Curves")
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_uncertainty_ood_blur")
    return metrics_out


class _LayerCAM:
    """Pure PyTorch LayerCAM (Jiang et al., IEEE TIP 2021) for lightweight CNN/Hybrid backbones."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._fwd_hook),
            target_layer.register_full_backward_hook(self._bwd_hook),
        ]

    def _fwd_hook(self, _module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _bwd_hook(self, _module: nn.Module, _grad_in: Any, grad_out: Tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_out[0].detach()

    def generate(self, x: torch.Tensor, target_class: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        probs = out["probs"]
        u = float(out["uncertainty"].item())
        pred_cls = int(torch.argmax(probs, dim=-1).item())
        cls_idx = pred_cls if target_class is None else int(target_class)

        score = out["logits"][0, cls_idx]
        score.backward()

        act = self.activations  # (1, C, H, W)
        grad = self.gradients   # (1, C, H, W)
        if act is None or grad is None or act.ndim != 4:
            cam = np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)
        else:
            # LayerCAM: element-wise ReLU(grad) * activation, summed over channels
            cam_map = F.relu(grad) * act
            cam_map = torch.sum(cam_map, dim=1, keepdim=True)
            cam_map = F.relu(cam_map)
            cam_map = F.interpolate(
                cam_map, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False
            )
            cam = cam_map[0, 0].cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, {
            "pred_class": pred_cls,
            "pred_prob": float(probs[0, pred_cls].item()),
            "uncertainty": u,
        }

    def close(self) -> None:
        for h in self._handles:
            h.remove()


def _find_last_spatial_conv(module: nn.Module) -> nn.Module:
    last_conv = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError("Could not find a Conv2d layer for LayerCAM.")
    return last_conv


def plot_fig3_layercam(
    cfg: Dict[str, Any],
    output_root: Path,
    backbone: str,
    fig_dir: Path,
) -> None:
    """Figure 3: LayerCAM Retinal Lesion Localization across DR Grades 0-4."""
    ckpt_path = output_root / f"{backbone}_full" / "checkpoints" / "best_fold0.pt"
    folds_csv = Path(cfg["data"]["folds_csv"])
    if not ckpt_path.exists() or not folds_csv.exists():
        print("[plot_figures] Skipping Fig 3: checkpoint or folds.csv not found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", cfg["data"]["img_size"]))
    preprocess_mode = str(ckpt.get("preprocess_mode", cfg["data"]["preprocess_mode"]))

    model = EvidentialEdgeRetina(
        backbone_name=str(ckpt.get("backbone", backbone)),
        num_classes=int(ckpt.get("num_classes", cfg["data"]["num_classes"])),
        pretrained=False,
        drop_rate=float(ckpt.get("drop_rate", cfg["model"]["drop_rate"])),
        evidence_activation=str(ckpt.get("evidence_activation", cfg["model"]["evidence_activation"])),
        ablation=str(ckpt.get("ablation", "full")),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    target_layer = _find_last_spatial_conv(model.backbone)
    cam_engine = _LayerCAM(model, target_layer)
    norm_tf = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])

    df = pd.read_csv(folds_csv)
    val_df = df[df["fold"] == 0].reset_index(drop=True)

    # Pick 1 clean representative sample per DR grade 0..4
    selected_rows = []
    for grade in range(5):
        sub = val_df[val_df["diagnosis"] == grade]
        if len(sub) > 0:
            selected_rows.append(sub.iloc[0])

    if not selected_rows:
        cam_engine.close()
        return

    n_rows = len(selected_rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9.2, 2.75 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = [
        "Original Fundus (Cropped)",
        "Hybrid Optical Norm (rFFT + Ben Graham)",
        "LayerCAM Attention + Epistemic u",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    for r_idx, row in enumerate(selected_rows):
        img_path = str(row["image_path"])
        if "orig_image_path" in row and os.path.isfile(str(row["orig_image_path"])):
            orig_path = str(row["orig_image_path"])
        else:
            orig_path = img_path

        img_bgr = cv2.imread(orig_path, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_raw_256 = preprocess_fundus_image(
            img_rgb, img_size=img_size, preprocess_mode="raw", crop_borders=True
        )
        img_opt_256 = preprocess_fundus_image(
            img_rgb,
            img_size=img_size,
            preprocess_mode=preprocess_mode,
            crop_borders=True,
            ben_graham_sigma=float(cfg["data"]["ben_graham_sigma"]),
            rfft_cutoff_ratio=float(cfg["data"]["rfft_cutoff_ratio"]),
            rfft_blend_alpha=float(cfg["data"]["rfft_blend_alpha"]),
        )

        x = norm_tf(image=img_opt_256)["image"].unsqueeze(0).to(device)
        cam, info = cam_engine.generate(x)

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_raw_256, 0.58, heatmap, 0.42, 0)

        axes[r_idx, 0].imshow(img_raw_256)
        axes[r_idx, 0].set_ylabel(DR_CLASS_NAMES[int(row["diagnosis"])], fontsize=9.5, fontweight="bold")
        axes[r_idx, 1].imshow(img_opt_256)
        axes[r_idx, 2].imshow(overlay)
        axes[r_idx, 2].set_xlabel(
            f"Pred: G{info['pred_class']} (p={info['pred_prob']:.2f}) | u={info['uncertainty']:.3f}",
            fontsize=8.8,
        )

        for c_idx in range(3):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    cam_engine.close()
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_layercam_retinal_lesions")


def plot_fig4_tta_and_edge(output_root: Path, fig_dir: Path) -> None:
    """Figure 4: TTA Comparison (Clean vs Cataract) & Edge 1-Thread CPU Latency Pareto."""
    tta_json = output_root / "tta" / "tta_results.json"
    edge_json = output_root / "edge_benchmark.json"
    if not tta_json.exists() and not edge_json.exists():
        print("[plot_figures] Skipping Fig 4: neither tta_results.json nor edge_benchmark.json found.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: TTA QWK Comparison
    if tta_json.exists():
        tta_data = json.loads(tta_json.read_text(encoding="utf-8"))
        recs = tta_data.get("records", [])
        # Pick primary dataset (prefer Messidor-2 > IDRiD > APTOS StressTest)
        ds_names = list(dict.fromkeys(r["dataset"] for r in recs))
        primary_ds = ds_names[0] if ds_names else ""
        methods_order = ["Source-Only", "BN-Adapt", "TENT", "SHOT", "Ours (UG-SFTTA)"]

        clean_qwk, corrupt_qwk = [], []
        for m in methods_order:
            c_rec = [r for r in recs if r["dataset"] == primary_ds and r["condition"] == "Clean" and r["method"] == m]
            b_rec = [r for r in recs if r["dataset"] == primary_ds and r["condition"] == "Cataract_Blur" and r["method"] == m]
            clean_qwk.append(c_rec[0]["metrics"]["qwk"] if c_rec else 0.0)
            corrupt_qwk.append(b_rec[0]["metrics"]["qwk"] if b_rec else 0.0)

        x = np.arange(len(methods_order))
        w = 0.36
        axes[0].bar(x - w / 2, clean_qwk, width=w, color="#0072B2", label="Clean Target")
        axes[0].bar(x + w / 2, corrupt_qwk, width=w, color="#D55E00", label="Cataract / Blur Target")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(["Source\nOnly", "BN-\nAdapt", "TENT", "SHOT", "Ours\n(UG-SFTTA)"])
        axes[0].set_ylabel("Quadratic Weighted Kappa (QWK)")
        axes[0].set_title(f"(a) Source-Free TTA on {primary_ds}")
        axes[0].legend(loc="lower right", frameon=True, framealpha=0.9)
    else:
        axes[0].text(0.5, 0.5, "Run Phase 3 (adapt_tta.py) first", ha="center", va="center")

    # Panel B: Edge 1-Thread CPU Latency vs Params
    if edge_json.exists():
        edge_data = json.loads(edge_json.read_text(encoding="utf-8"))
        benches = edge_data.get("benchmarks", [])
        labels = [f"{b['backbone']}\n({b['precision']})" for b in benches]
        latencies = [b["latency_mean_ms"] for b in benches]
        params = [b["params_m"] for b in benches]
        colors = ["#009E73" if "Ours" in b["name"] else ("#56B4E9" if "Edge Conv" in b["name"] else "#999999") for b in benches]

        y_pos = np.arange(len(labels))
        bars = axes[1].barh(y_pos, latencies, color=colors, edgecolor="black", linewidth=0.5)
        axes[1].axvline(20.0, color="#D55E00", linestyle="--", linewidth=1.4, label="20 ms Edge Target")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels, fontsize=8.2)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("1-Thread CPU Latency (ms / image)")
        axes[1].set_title("(b) Edge CPU Inference Latency & Model Size")
        for bar, lat, pm in zip(bars, latencies, params):
            axes[1].text(
                lat + max(latencies) * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{lat:.1f} ms ({pm:.2f}M)",
                va="center",
                fontsize=8.0,
            )
        axes[1].set_xlim(0, max(latencies) * 1.32)
        axes[1].legend(loc="lower right", frameon=True, framealpha=0.9)
    else:
        axes[1].text(0.5, 0.5, "Run Phase 2 (benchmark_edge.py) first", ha="center", va="center")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_tta_and_edge_summary")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase 4 300 DPI journal figures.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    _setup_journal_style()

    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    backbone = str(cfg["model"]["backbone"])
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig_metrics: Dict[str, Any] = {}
    fig_metrics["selective_prediction"] = plot_fig1_selective_prediction(output_root, backbone, fig_dir)
    fig_metrics["uncertainty_ood_blur"] = plot_fig2_uncertainty_ood_blur(output_root, backbone, fig_dir)
    plot_fig3_layercam(cfg, output_root, backbone, fig_dir)
    plot_fig4_tta_and_edge(output_root, fig_dir)

    save_json(fig_metrics, fig_dir / "figure_metrics.json")
    print(f"\n[plot_figures] All 300 DPI figures and figure_metrics.json saved to: {fig_dir}")


if __name__ == "__main__":
    main()
