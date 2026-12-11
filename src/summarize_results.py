"""Aggregate 5-Fold Cross-Validation (Mean +/- Std + Pooled OOF) and Ablation Study results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.utils import compute_dr_metrics, load_config, save_json


REPORT_METRICS = [
    ("qwk", "QWK"),
    ("qwk_expected", "QWK (Exp)"),
    ("macro_auc", "Macro AUC"),
    ("bal_acc", "BalAcc"),
    ("acc", "Acc"),
    ("macro_f1", "Macro F1"),
    ("rdr_auc", "RDR AUC"),
    ("rdr_sensitivity", "RDR Sens"),
    ("rdr_specificity", "RDR Spec"),
    ("ece", "ECE"),
    ("brier", "Brier"),
    ("miscls_auroc", "Miscls AUROC"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize 5-fold CV and Ablation Study metrics from real Kaggle logs."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Root output directory containing run folders.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Primary 5-fold CV run directory name (defaults to {backbone}_full).",
    )
    parser.add_argument(
        "--ablation-fold",
        type=int,
        default=0,
        help="Fold index used for Ablation Study comparison (default: 0).",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_five_fold(run_dir: Path) -> Dict[str, Any]:
    res_dir = run_dir / "results"
    if not res_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {res_dir}")

    fold_files = sorted(res_dir.glob("metrics_fold*.json"))
    if not fold_files:
        raise FileNotFoundError(f"No metrics_fold*.json files found in {res_dir}")

    per_fold: List[Dict[str, Any]] = []
    metric_lists: Dict[str, List[float]] = {k: [] for k, _ in REPORT_METRICS}

    for fpath in fold_files:
        data = _load_json(fpath)
        best = data.get("best_metrics", {})
        row = {
            "fold": data.get("fold"),
            "best_epoch": data.get("best_epoch"),
            "elapsed_seconds": data.get("elapsed_seconds"),
            **best,
        }
        per_fold.append(row)
        for key, _ in REPORT_METRICS:
            if key in best:
                metric_lists[key].append(float(best[key]))

    mean_std: Dict[str, Dict[str, float]] = {}
    for key, _ in REPORT_METRICS:
        vals = metric_lists[key]
        if vals:
            mean_std[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "n": len(vals),
            }

    # Pool OOF predictions across all completed folds for exact global metrics & Phase 4 figures
    oof_files = sorted(res_dir.glob("oof_fold*.npz"))
    pooled_metrics: Dict[str, float] = {}
    pooled_oof_path = None
    if oof_files:
        all_probs, all_alpha, all_u, all_logits, all_targets, all_ids = [], [], [], [], [], []
        for npz_path in oof_files:
            arr = np.load(npz_path, allow_pickle=True)
            all_probs.append(arr["probs"])
            all_alpha.append(arr["alpha"])
            all_u.append(arr["uncertainty"])
            all_logits.append(arr["logits"])
            all_targets.append(arr["targets"])
            all_ids.append(arr["id_codes"])

        probs = np.concatenate(all_probs, axis=0)
        alpha = np.concatenate(all_alpha, axis=0)
        u = np.concatenate(all_u, axis=0)
        logits = np.concatenate(all_logits, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        id_codes = np.concatenate(all_ids, axis=0)

        pooled_metrics = compute_dr_metrics(targets, probs, uncertainty=u)
        pooled_oof_path = res_dir / "oof_pooled.npz"
        np.savez_compressed(
            pooled_oof_path,
            probs=probs,
            alpha=alpha,
            uncertainty=u,
            logits=logits,
            targets=targets,
            id_codes=id_codes,
        )

    return {
        "run_tag": run_dir.name,
        "num_folds": len(per_fold),
        "per_fold": per_fold,
        "mean_std": mean_std,
        "pooled_oof_metrics": pooled_metrics,
        "pooled_oof_path": str(pooled_oof_path) if pooled_oof_path else None,
    }


def summarize_ablations(output_root: Path, ablation_fold: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(output_root.iterdir()):
        if not run_dir.is_dir():
            continue
        metrics_file = run_dir / "results" / f"metrics_fold{ablation_fold}.json"
        if not metrics_file.exists():
            continue
        data = _load_json(metrics_file)
        best = data.get("best_metrics", {})
        params = data.get("param_counts", {}).get("total", 0)
        rows.append(
            {
                "run_tag": run_dir.name,
                "backbone": data.get("backbone"),
                "ablation": data.get("ablation"),
                "preprocess_mode": data.get("preprocess_mode"),
                "params_m": round(float(params) / 1e6, 3),
                "best_epoch": data.get("best_epoch"),
                **{k: best.get(k, None) for k, _ in REPORT_METRICS},
            }
        )
    # Sort descending by QWK
    rows.sort(key=lambda r: float(r.get("qwk") or -1.0), reverse=True)
    return rows


def format_markdown_report(
    cv_summary: Dict[str, Any] | None,
    ablation_rows: List[Dict[str, Any]],
    ablation_fold: int,
) -> str:
    lines: List[str] = ["# Evidential-SFTTA-Retina — Phase 2 Evaluation Summary\n"]

    if cv_summary is not None:
        lines.append(f"## 1. {cv_summary['num_folds']}-Fold Cross-Validation ({cv_summary['run_tag']})\n")
        lines.append("| Fold | Best Ep | QWK | Macro AUC | BalAcc | RDR AUC | ECE | Brier | Miscls AUROC |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in cv_summary["per_fold"]:
            lines.append(
                f"| Fold {row['fold']} | {row['best_epoch']} | "
                f"{row.get('qwk', 0):.4f} | {row.get('macro_auc', 0):.4f} | "
                f"{row.get('bal_acc', 0):.4f} | {row.get('rdr_auc', 0):.4f} | "
                f"{row.get('ece', 0):.4f} | {row.get('brier', 0):.4f} | "
                f"{row.get('miscls_auroc', 0):.4f} |"
            )

        ms = cv_summary["mean_std"]
        def _fmt(k: str) -> str:
            if k not in ms:
                return "-"
            return f"{ms[k]['mean']:.4f} ± {ms[k]['std']:.4f}"

        lines.append(
            f"| **Mean ± Std** | — | **{_fmt('qwk')}** | **{_fmt('macro_auc')}** | "
            f"**{_fmt('bal_acc')}** | **{_fmt('rdr_auc')}** | **{_fmt('ece')}** | "
            f"**{_fmt('brier')}** | **{_fmt('miscls_auroc')}** |"
        )

        pooled = cv_summary.get("pooled_oof_metrics", {})
        if pooled:
            lines.append(
                f"| **Pooled OOF** | — | {pooled.get('qwk', 0):.4f} | {pooled.get('macro_auc', 0):.4f} | "
                f"{pooled.get('bal_acc', 0):.4f} | {pooled.get('rdr_auc', 0):.4f} | "
                f"{pooled.get('ece', 0):.4f} | {pooled.get('brier', 0):.4f} | "
                f"{pooled.get('miscls_auroc', 0):.4f} |"
            )
        lines.append("")

    if ablation_rows:
        lines.append(f"## 2. Ablation Study (APTOS 2019 — Fold {ablation_fold})\n")
        lines.append("| Variant | Backbone | Preprocess | Params (M) | QWK | Macro AUC | BalAcc | RDR AUC | ECE | Miscls AUROC |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in ablation_rows:
            lines.append(
                f"| `{r['run_tag']}` | {r['backbone']} | {r['preprocess_mode']} | {r['params_m']:.3f} | "
                f"{(r['qwk'] or 0):.4f} | {(r['macro_auc'] or 0):.4f} | "
                f"{(r['bal_acc'] or 0):.4f} | {(r['rdr_auc'] or 0):.4f} | "
                f"{(r['ece'] or 0):.4f} | {(r['miscls_auroc'] or 0):.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    run_tag = args.run_tag if args.run_tag is not None else f"{cfg['model']['backbone']}_full"
    run_dir = output_root / run_tag

    cv_summary = None
    if run_dir.exists():
        cv_summary = summarize_five_fold(run_dir)
        save_json(cv_summary, output_root / "summary_5fold.json")
    else:
        print(f"[summarize_results] Warning: primary CV dir '{run_dir}' not found.")

    ablation_rows = summarize_ablations(output_root, args.ablation_fold)
    save_json({"ablation_fold": args.ablation_fold, "runs": ablation_rows}, output_root / "summary_ablation.json")

    md_report = format_markdown_report(cv_summary, ablation_rows, args.ablation_fold)
    md_path = output_root / "summary_tables.md"
    md_path.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    print(f"[summarize_results] Saved summaries to {output_root / 'summary_5fold.json'}, "
          f"{output_root / 'summary_ablation.json'}, and {md_path}")


if __name__ == "__main__":
    main()
