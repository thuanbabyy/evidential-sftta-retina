"""Orchestrate 5-fold Cross-Validation and Ablation Study runs with clean GPU isolation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from src.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run remaining 5-fold CV folds and/or Ablation Study for Evidential-SFTTA-Retina."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["cv", "ablation", "all"],
        help="Run 5-fold CV ('cv'), Ablation Study ('ablation'), or both ('all').",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Fold indices for CV mode (existing folds are skipped automatically unless --overwrite).",
    )
    parser.add_argument(
        "--ablation-fold",
        type=int,
        default=0,
        help="Fold index to run the Ablation Study on (default: 0 for fair comparison with Fold 0).",
    )
    parser.add_argument(
        "--include-mobilenetv4",
        action="store_true",
        help="Also run mobilenetv4_conv_small backbone comparison in ablation mode.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run experiments even if metrics_fold{k}.json already exists.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override root output directory.",
    )
    return parser.parse_args()


def _expected_run_tag(backbone: str, ablation: str, preprocess: str, default_preprocess: str) -> str:
    if ablation == "no_optical_norm":
        return f"{backbone}_{ablation}"
    if preprocess == default_preprocess:
        return f"{backbone}_{ablation}"
    return f"{backbone}_{ablation}_{preprocess}"


def _run_job(
    config_path: str,
    fold: int,
    backbone: str,
    ablation: str,
    preprocess: str,
    default_preprocess: str,
    output_root: Path,
    overwrite: bool,
    epochs: int | None,
) -> None:
    run_tag = _expected_run_tag(backbone, ablation, preprocess, default_preprocess)
    metrics_file = output_root / run_tag / "results" / f"metrics_fold{fold}.json"

    if metrics_file.exists() and not overwrite:
        print(f"[SKIP] Already completed: {metrics_file}")
        return

    cmd: List[str] = [
        sys.executable,
        "-m",
        "src.train_source",
        "--config",
        config_path,
        "--fold",
        str(fold),
        "--backbone",
        backbone,
        "--ablation",
        ablation,
        "--preprocess",
        preprocess,
        "--output-dir",
        str(output_root),
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])

    print("\n" + "#" * 76)
    print(f"[RUN] {run_tag} | fold={fold}")
    print(f"[CMD] {' '.join(cmd)}")
    print("#" * 76)

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Training failed for {run_tag} fold {fold} (exit code {result.returncode}).")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    default_backbone = str(cfg["model"]["backbone"])
    default_preprocess = str(cfg["data"]["preprocess_mode"])

    jobs: List[Dict[str, object]] = []

    if args.mode in ("cv", "all"):
        for fold in args.folds:
            jobs.append(
                {
                    "fold": fold,
                    "backbone": default_backbone,
                    "ablation": "full",
                    "preprocess": default_preprocess,
                }
            )

    if args.mode in ("ablation", "all"):
        af = args.ablation_fold
        ablation_specs = [
            # Full proposed model (will be skipped if Fold 0 already exists)
            {"backbone": default_backbone, "ablation": "full", "preprocess": default_preprocess},
            # Remove Evidential Dirichlet Head (Standard Softmax CE)
            {"backbone": default_backbone, "ablation": "no_evidential", "preprocess": default_preprocess},
            # Remove Ordinal Expected-Grade Regularizer (Pure EDL MSE + KL)
            {"backbone": default_backbone, "ablation": "no_ordinal", "preprocess": default_preprocess},
            # Remove Optical Fundus Normalization (Raw images)
            {"backbone": default_backbone, "ablation": "no_optical_norm", "preprocess": "raw"},
            # Ben Graham only vs 2D rFFT only
            {"backbone": default_backbone, "ablation": "full", "preprocess": "ben_graham"},
            {"backbone": default_backbone, "ablation": "full", "preprocess": "rfft"},
        ]
        if args.include_mobilenetv4:
            ablation_specs.append(
                {"backbone": "mobilenetv4_conv_small", "ablation": "full", "preprocess": default_preprocess}
            )
        for spec in ablation_specs:
            jobs.append({"fold": af, **spec})

    print(f"[run_cv_and_ablation] Planned {len(jobs)} job(s) in mode='{args.mode}'.")
    for idx, job in enumerate(jobs, start=1):
        print(f"\n>>> Progress: Job {idx}/{len(jobs)}")
        _run_job(
            config_path=args.config,
            fold=int(job["fold"]),
            backbone=str(job["backbone"]),
            ablation=str(job["ablation"]),
            preprocess=str(job["preprocess"]),
            default_preprocess=default_preprocess,
            output_root=output_root,
            overwrite=args.overwrite,
            epochs=args.epochs,
        )

    print("\n[run_cv_and_ablation] All requested jobs completed successfully.")


if __name__ == "__main__":
    main()
