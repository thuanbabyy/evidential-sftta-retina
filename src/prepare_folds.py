"""Prepare deterministic 5-fold StratifiedKFold split CSV for APTOS 2019 (Source Domain)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from src.dataset import crop_black_borders
from src.utils import (
    discover_source_dataset,
    load_config,
    resolve_image_path,
    seed_everything,
)


def _cache_single_image(args: tuple[str, str, int, int]) -> str:
    src_path, dst_path, img_size, crop_tol = args
    dst = Path(dst_path)
    if dst.exists():
        return str(dst)
    img_bgr = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return src_path
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = crop_black_borders(img_rgb, tol=crop_tol)
    img_resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
    return str(dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-discover APTOS 2019 and generate deterministic 5-fold folds.csv"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help="Optional explicit path to APTOS 2019 dataset directory (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Output path for folds.csv (defaults to config data.folds_csv).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=None,
        help="Number of StratifiedKFold splits (defaults to config data.n_splits).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (defaults to config experiment.seed).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory to save cropped+resized PNG cache for 10x faster GPU training (pass 'none' to disable).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Target cached image size (defaults to config data.img_size).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel threads for image caching.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = args.seed if args.seed is not None else int(cfg["experiment"]["seed"])
    n_splits = args.n_splits if args.n_splits is not None else int(cfg["data"]["n_splits"])
    source_dir = args.source_dir if args.source_dir is not None else cfg["data"].get("source_dir")
    output_csv = Path(args.output_csv if args.output_csv is not None else cfg["data"]["folds_csv"])

    seed_everything(seed)

    dataset_root, csv_path, id_col, label_col, image_index = discover_source_dataset(
        source_dir=source_dir
    )
    print(f"[prepare_folds] Discovered dataset root : {dataset_root}")
    print(f"[prepare_folds] Discovered CSV          : {csv_path}")
    print(f"[prepare_folds] Detected columns        : id_col='{id_col}', label_col='{label_col}'")
    print(f"[prepare_folds] Indexed image files     : {len(image_index)}")

    df = pd.read_csv(csv_path)
    df = df[[id_col, label_col]].dropna().copy()
    df.rename(columns={id_col: "id_code", label_col: "diagnosis"}, inplace=True)
    df["id_code"] = df["id_code"].astype(str).str.strip()
    df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
    df = df.dropna(subset=["diagnosis"]).copy()
    df["diagnosis"] = df["diagnosis"].astype(int)

    # Keep only valid DR grades 0..4
    num_classes = int(cfg["data"]["num_classes"])
    df = df[df["diagnosis"].between(0, num_classes - 1)].reset_index(drop=True)

    # Resolve absolute image paths
    df["image_path"] = df["id_code"].apply(lambda x: resolve_image_path(x, image_index))
    missing = int(df["image_path"].isna().sum())
    if missing > 0:
        print(f"[prepare_folds] WARNING: {missing} rows had missing image files and will be dropped.")
        df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    if len(df) == 0:
        raise RuntimeError(
            "No valid image paths were resolved. Check that train images exist inside the dataset directory."
        )

    # Deterministic sorting before fold assignment so CSV row order never affects splits
    df = df.sort_values(by="id_code").reset_index(drop=True)

    # Optional one-time pre-caching (crop black borders + resize to img_size) for fast GPU training
    cache_dir_cfg = args.cache_dir if args.cache_dir is not None else cfg["data"].get("cache_dir")
    img_size = args.img_size if args.img_size is not None else int(cfg["data"]["img_size"])
    crop_tol = int(cfg["data"].get("crop_tolerance", 7))

    if cache_dir_cfg and str(cache_dir_cfg).lower() != "none":
        cache_dir = Path(cache_dir_cfg)
        cache_dir.mkdir(parents=True, exist_ok=True)
        df["orig_image_path"] = df["image_path"]
        tasks = [
            (row["image_path"], str(cache_dir / f"{row['id_code']}.png"), img_size, crop_tol)
            for _, row in df.iterrows()
        ]
        print(f"[prepare_folds] Pre-caching {len(tasks)} cropped {img_size}x{img_size} PNGs to {cache_dir} ...")
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            cached_paths = list(tqdm(ex.map(_cache_single_image, tasks), total=len(tasks), desc="Caching"))
        df["image_path"] = cached_paths

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["diagnosis"])):
        df.loc[val_idx, "fold"] = fold_idx

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"[prepare_folds] Saved {len(df)} samples across {n_splits} folds to: {output_csv}")
    print("\n[prepare_folds] Class distribution per fold:")
    ct = pd.crosstab(df["fold"], df["diagnosis"], margins=True)
    print(ct)


if __name__ == "__main__":
    main()
