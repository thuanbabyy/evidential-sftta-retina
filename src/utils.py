"""Shared utilities for seeding, configuration, Kaggle dataset discovery, and Medical AI metrics."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

CANDIDATE_ID_COLS = (
    "id_code",
    "image_id",
    "image",
    "img_id",
    "filename",
    "file_name",
    "file",
    "name",
    "image name",
    "image_name",
)

CANDIDATE_LABEL_COLS = (
    "diagnosis",
    "adjudicated_dr_grade",
    "dr_grade",
    "retinopathy grade",
    "retinopathy_grade",
    "level",
    "label",
    "grade",
    "target",
)


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Fix all random seeds for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Save dictionary as formatted JSON with automatic NumPy type conversion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_serializable(data), f, indent=2)


def detect_csv_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Automatically detect image ID column and DR grade label column in a DataFrame."""
    col_map = {c.strip().lower(): c for c in df.columns}

    id_col = None
    for cand in CANDIDATE_ID_COLS:
        if cand in col_map:
            id_col = col_map[cand]
            break
    if id_col is None:
        for c in df.columns:
            if df[c].dtype == object:
                id_col = c
                break

    label_col = None
    for cand in CANDIDATE_LABEL_COLS:
        if cand in col_map:
            label_col = col_map[cand]
            break
    if label_col is None:
        for c in df.columns:
            if c == id_col:
                continue
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(vals) > 0 and vals.isin([0, 1, 2, 3, 4]).mean() > 0.9:
                label_col = c
                break

    return id_col, label_col


def _index_images_under(root: Path) -> Dict[str, str]:
    """Build a mapping from filename (with and without extension) to full image path."""
    index: Dict[str, str] = {}
    if not root.exists():
        return index
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                full_path = os.path.join(dirpath, fname)
                stem = os.path.splitext(fname)[0]
                # Prefer train_images if duplicates exist
                if fname not in index or "train" in dirpath.lower():
                    index[fname] = full_path
                if stem not in index or "train" in dirpath.lower():
                    index[stem] = full_path
    return index


def resolve_image_path(image_id: str, image_index: Dict[str, str]) -> Optional[str]:
    """Resolve an image identifier (with or without extension/subpath) using an image index."""
    raw = str(image_id).strip()
    if not raw:
        return None
    if os.path.isfile(raw):
        return raw
    base = os.path.basename(raw)
    if base in image_index:
        return image_index[base]
    stem = os.path.splitext(base)[0]
    if stem in image_index:
        return image_index[stem]
    return None


def discover_source_dataset(
    source_dir: Optional[str | Path] = None,
    keywords: Sequence[str] = ("aptos", "blindness", "train"),
) -> Tuple[Path, Path, str, str, Dict[str, str]]:
    """
    Auto-discover the APTOS 2019 (or compatible DR) dataset CSV and image directory.
    Searches `source_dir` if provided, otherwise `/kaggle/input` and `./data`.

    Returns:
        dataset_root, csv_path, id_col, label_col, image_index
    """
    search_roots: List[Path] = []
    if source_dir:
        search_roots.append(Path(source_dir))
    else:
        for default_root in (Path("/kaggle/input"), Path("data"), Path(".")):
            if default_root.exists():
                search_roots.append(default_root)

    candidate_csvs: List[Tuple[int, Path, Path, str, str]] = []

    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            # Skip hidden or output directories
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(".") and d not in ("outputs", "results", "checkpoints", "__pycache__")
            ]
            for fname in filenames:
                if not fname.lower().endswith(".csv"):
                    continue
                if "submission" in fname.lower() or "fold" in fname.lower() or "test" in fname.lower():
                    continue
                csv_path = Path(dirpath) / fname
                try:
                    df_head = pd.read_csv(csv_path, nrows=50)
                except Exception:
                    continue
                id_col, label_col = detect_csv_columns(df_head)
                if id_col is None or label_col is None:
                    continue

                path_str = str(csv_path).lower()
                score = 0
                for kw in keywords:
                    if kw in path_str:
                        score += 10
                if fname.lower() == "train.csv":
                    score += 15
                if id_col.lower() == "id_code":
                    score += 10
                if label_col.lower() == "diagnosis":
                    score += 10

                # Determine dataset root (parent dir of CSV or its parent if inside a subfolder)
                dataset_root = csv_path.parent
                candidate_csvs.append((score, dataset_root, csv_path, id_col, label_col))

    if not candidate_csvs:
        searched = ", ".join(str(r) for r in search_roots)
        raise FileNotFoundError(
            f"Could not auto-discover DR training CSV in [{searched}]. "
            "Please pass --source-dir pointing to the APTOS 2019 dataset folder."
        )

    candidate_csvs.sort(key=lambda x: x[0], reverse=True)
    _, dataset_root, csv_path, id_col, label_col = candidate_csvs[0]

    image_index = _index_images_under(dataset_root)
    if not image_index and dataset_root.parent.exists():
        image_index = _index_images_under(dataset_root.parent)

    return dataset_root, csv_path, id_col, label_col, image_index


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int = 5,
    mode: str = "sqrt_inv",
    beta: float = 0.999,
) -> torch.Tensor:
    """
    Compute per-class weights for imbalanced DR grading (0-4).
    Modes:
      - "none": uniform weights [1, 1, ..., 1]
      - "inv": inverse class frequency N / (K * n_c)
      - "sqrt_inv": square-root damped inverse frequency (recommended for calibrated EDL)
      - "effective": Effective Number of Samples (Cui et al., CVPR 2019)
    """
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = counts.sum()

    mode = mode.lower()
    if mode == "none":
        weights = np.ones(num_classes, dtype=np.float64)
    elif mode == "inv":
        weights = total / (num_classes * counts)
    elif mode == "sqrt_inv":
        weights = np.sqrt(total / (num_classes * counts))
    elif mode == "effective":
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    else:
        raise ValueError(f"Unknown class_weight_mode: {mode}")

    # Normalize so mean weight == 1.0 for stable LR scaling
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over predicted confidences."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin
    return float(ece)


def compute_dr_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive Medical AI metrics for 5-class DR screening:
      - QWK (argmax and expected-grade rounded)
      - Macro AUC-ROC (OvR)
      - Balanced Accuracy, Accuracy, Macro F1
      - Referable DR (grades >= 2): AUC, Sensitivity, Specificity
      - Calibration: ECE, Multi-class Brier Score
      - Uncertainty quality: Mean u, Correct/Error mean u, Misclassification Detection AUROC
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    num_classes = probs.shape[1]

    preds_argmax = np.argmax(probs, axis=1)
    class_indices = np.arange(num_classes, dtype=np.float64)
    expected_grade = np.sum(probs * class_indices[None, :], axis=1)
    preds_expected = np.clip(np.rint(expected_grade), 0, num_classes - 1).astype(np.int64)

    qwk = float(cohen_kappa_score(y_true, preds_argmax, weights="quadratic"))
    qwk_expected = float(cohen_kappa_score(y_true, preds_expected, weights="quadratic"))
    acc = float(accuracy_score(y_true, preds_argmax))
    bal_acc = float(balanced_accuracy_score(y_true, preds_argmax))
    macro_f1 = float(f1_score(y_true, preds_argmax, average="macro", zero_division=0))

    # Macro AUC-ROC (safe fallback if a class is missing in tiny debug batches)
    try:
        macro_auc = float(
            roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        )
    except ValueError:
        aucs = []
        for c in range(num_classes):
            y_bin = (y_true == c).astype(np.int64)
            if 0 < y_bin.sum() < len(y_bin):
                aucs.append(roc_auc_score(y_bin, probs[:, c]))
        macro_auc = float(np.mean(aucs)) if aucs else 0.0

    # Referable DR (RDR: grade >= 2)
    y_rdr = (y_true >= 2).astype(np.int64)
    p_rdr = np.sum(probs[:, 2:], axis=1) if num_classes > 2 else probs[:, -1]
    pred_rdr = (p_rdr >= 0.5).astype(np.int64)
    try:
        rdr_auc = float(roc_auc_score(y_rdr, p_rdr))
    except ValueError:
        rdr_auc = 0.0

    tn, fp, fn, tp = confusion_matrix(y_rdr, pred_rdr, labels=[0, 1]).ravel()
    rdr_sens = float(tp / max(tp + fn, 1))
    rdr_spec = float(tn / max(tn + fp, 1))

    # Calibration: ECE and Multi-class Brier score
    ece = compute_ece(y_true, probs, n_bins=15)
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    metrics: Dict[str, float] = {
        "qwk": qwk,
        "qwk_expected": qwk_expected,
        "macro_auc": macro_auc,
        "bal_acc": bal_acc,
        "acc": acc,
        "macro_f1": macro_f1,
        "rdr_auc": rdr_auc,
        "rdr_sensitivity": rdr_sens,
        "rdr_specificity": rdr_spec,
        "ece": ece,
        "brier": brier,
    }

    if uncertainty is not None:
        u = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
        is_error = (preds_argmax != y_true).astype(np.int64)
        metrics["uncertainty_mean"] = float(np.mean(u))
        metrics["uncertainty_correct_mean"] = (
            float(np.mean(u[is_error == 0])) if np.any(is_error == 0) else 0.0
        )
        metrics["uncertainty_error_mean"] = (
            float(np.mean(u[is_error == 1])) if np.any(is_error == 1) else 0.0
        )
        if 0 < is_error.sum() < len(is_error):
            metrics["miscls_auroc"] = float(roc_auc_score(is_error, u))
        else:
            metrics["miscls_auroc"] = 0.0

    return metrics
