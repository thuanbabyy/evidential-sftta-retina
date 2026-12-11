"""Master End-to-End Pipeline Runner (Phases 1 -> 2 -> 3 -> 4) for 1-Click Kaggle Commit Execution.

Executes sequentially with automatic skipping of already-completed folds/ablations:
  Step 1: Prepare deterministic 5-fold splits + 256x256 cropped PNG cache (prepare_folds.py)
  Step 2: 5-Fold Cross-Validation + Ablation Study (run_cv_and_ablation.py)
  Step 3: Aggregate 5-Fold Mean +/- Std, Pooled OOF, and Ablation Tables (summarize_results.py)
  Step 4: Export ONNX (FP32 & INT8) & 1-Thread CPU Edge Benchmark (benchmark_edge.py)
  Step 5: Cross-Dataset Source-Free TTA (Messidor-2/IDRiD + Cataract Stress-Test) (adapt_tta.py)
  Step 6: Generate 300 DPI Journal Figures (PDF + PNG) (plot_figures.py)
  Step 7: Consolidate all Markdown tables into outputs/ALL_RESULTS_SUMMARY.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from src.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete Evidential-SFTTA-Retina experimental pipeline (Phases 1-4)."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for training epochs.")
    parser.add_argument(
        "--include-mobilenetv4",
        action="store_true",
        help="Also train mobilenetv4_conv_small in the Ablation Study.",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip prepare_folds.py if folds.csv and cache_256 already exist.",
    )
    return parser.parse_args()


def _run_step(title: str, cmd: List[str]) -> None:
    print("\n" + "=" * 80, flush=True)
    print(f"[PIPELINE] {title}", flush=True)
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    print("=" * 80, flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, check=False)
    dt = (time.time() - t0) / 60.0
    if res.returncode != 0:
        raise RuntimeError(f"Step '{title}' failed with exit code {res.returncode}.")
    print(f"[PIPELINE] Completed '{title}' in {dt:.2f} min.", flush=True)


def _consolidate_summary(output_root: Path) -> Path:
    parts: List[str] = [
        "# Evidential-SFTTA-Retina — Complete Experimental Results Summary\n",
        "> Auto-generated from real Kaggle runs for Phase 5 (Springer Nature LaTeX manuscript).\n",
    ]
    md_files = [
        output_root / "summary_tables.md",
        output_root / "edge_benchmark.md",
        output_root / "tta" / "tta_results.md",
    ]
    for p in md_files:
        if p.exists():
            parts.append("\n---\n")
            parts.append(p.read_text(encoding="utf-8"))

    fig_metrics_path = output_root / "figures" / "figure_metrics.json"
    if fig_metrics_path.exists():
        parts.append("\n---\n## Phase 4: Selective Prediction & Uncertainty OOD Metrics\n")
        parts.append("```json\n" + json.dumps(json.loads(fig_metrics_path.read_text(encoding="utf-8")), indent=2) + "\n```\n")

    final_md = output_root / "ALL_RESULTS_SUMMARY.md"
    final_md.write_text("\n".join(parts), encoding="utf-8")
    return final_md


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    folds_csv = Path(cfg["data"]["folds_csv"])

    t_start = time.time()

    # Step 1: Prepare folds + 256x256 PNG cache
    if not (args.skip_prepare and folds_csv.exists()):
        _run_step(
            "Step 1/6 — Prepare 5-Fold Splits & 256x256 Cropped PNG Cache",
            [sys.executable, "-m", "src.prepare_folds", "--config", args.config],
        )

    # Step 2: 5-Fold CV + Ablation Study
    cv_cmd = [
        sys.executable,
        "-m",
        "src.run_cv_and_ablation",
        "--config",
        args.config,
        "--mode",
        "all",
        "--output-dir",
        str(output_root),
    ]
    if args.epochs is not None:
        cv_cmd.extend(["--epochs", str(args.epochs)])
    if args.include_mobilenetv4:
        cv_cmd.append("--include-mobilenetv4")
    _run_step("Step 2/6 — 5-Fold Cross-Validation & Ablation Study", cv_cmd)

    # Step 3: Summarize 5-Fold Mean +/- Std & Ablation Tables
    _run_step(
        "Step 3/6 — Aggregate 5-Fold Mean +/- Std, Pooled OOF & Ablation Tables",
        [
            sys.executable,
            "-m",
            "src.summarize_results",
            "--config",
            args.config,
            "--output-dir",
            str(output_root),
        ],
    )

    # Step 4: Export ONNX (FP32 & INT8) & 1-Thread CPU Edge Benchmark
    _run_step(
        "Step 4/6 — Export ONNX (FP32 & INT8) & 1-Thread CPU Edge Benchmark",
        [
            sys.executable,
            "-m",
            "src.benchmark_edge",
            "--config",
            args.config,
            "--output-dir",
            str(output_root),
        ],
    )

    # Step 5: Cross-Dataset Source-Free TTA & Cataract Stress-Test
    _run_step(
        "Step 5/6 — Cross-Dataset Source-Free TTA (UG-SFTTA) & Cataract Stress-Test",
        [
            sys.executable,
            "-m",
            "src.adapt_tta",
            "--config",
            args.config,
            "--output-dir",
            str(output_root),
        ],
    )

    # Step 6: Generate 300 DPI Journal Figures
    _run_step(
        "Step 6/6 — Generate 300 DPI Journal Figures (PDF & PNG)",
        [
            sys.executable,
            "-m",
            "src.plot_figures",
            "--config",
            args.config,
            "--output-dir",
            str(output_root),
        ],
    )

    final_md = _consolidate_summary(output_root)
    total_min = (time.time() - t_start) / 60.0

    print("\n" + "#" * 80, flush=True)
    print(f"[PIPELINE] ENTIRE PROJECT (PHASES 1-4) FINISHED IN {total_min:.2f} MIN!", flush=True)
    print(f"[PIPELINE] Consolidated report : {final_md}", flush=True)
    print(f"[PIPELINE] 300 DPI figures dir : {output_root / 'figures'}", flush=True)
    print("#" * 80, flush=True)
    print("\n" + final_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
