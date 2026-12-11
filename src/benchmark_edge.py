"""Export EvidentialEdgeRetina to ONNX (FP32 & INT8) and benchmark Edge CPU latency, Params, GFLOPs, and RAM."""

from __future__ import annotations

import argparse
import copy
import gc
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from thop import profile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import RetinaDataset, build_transforms
from src.model import EvidentialEdgeRetina
from src.utils import compute_dr_metrics, load_config, save_json, seed_everything

try:
    import psutil
except ImportError:
    psutil = None


class _ONNXExportWrapper(nn.Module):
    """Wrap EvidentialEdgeRetina so ONNX outputs (probs, uncertainty) directly in 1 forward pass."""

    def __init__(self, model: EvidentialEdgeRetina) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_probs_uncertainty(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ONNX (FP32 & INT8) and benchmark Params, GFLOPs, RAM, and 1-thread CPU latency."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained Fold 0 checkpoint (defaults to outputs/{backbone}_full/checkpoints/best_fold0.pt).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Root output directory (defaults to config experiment.output_dir).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Input resolution (defaults to config data.img_size).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=20,
        help="Number of warmup iterations for CPU latency benchmarking.",
    )
    parser.add_argument(
        "--bench-runs",
        type=int,
        default=100,
        help="Number of timed iterations for 1-thread CPU latency benchmarking.",
    )
    parser.add_argument(
        "--skip-fold0-eval",
        action="store_true",
        help="Skip evaluating exported ONNX FP32/INT8 models on Fold 0 validation set.",
    )
    return parser.parse_args()


def _get_rss_mb() -> float:
    if psutil is not None:
        proc = psutil.Process(os.getpid())
        return float(proc.memory_info().rss) / (1024.0 * 1024.0)
    try:
        import resource

        # ru_maxrss is in KB on Linux
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def _compute_params_and_gflops(model: nn.Module, img_size: int) -> Tuple[float, float]:
    # Profile on a deepcopy so thop's temporary hooks/buffers never pollute ONNX export
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    total_params = sum(p.numel() for p in model_cpu.parameters())
    try:
        macs, _ = profile(model_cpu, inputs=(dummy,), verbose=False)
        # 1 MAC = 2 FLOPs (standard convention in CV/Edge papers; report GFLOPs)
        gflops = (2.0 * float(macs)) / 1e9
    except Exception as exc:
        print(f"[WARN] thop.profile failed ({exc}); setting GFLOPs=0.0")
        gflops = 0.0
    del model_cpu
    return float(total_params) / 1e6, gflops


def export_to_onnx(
    wrapper: nn.Module,
    img_size: int,
    fp32_path: Path,
    opset: int = 17,
) -> Dict[str, float]:
    """Export model to ONNX FP32 and verify numerical parity against PyTorch."""
    wrapper = wrapper.cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    with torch.no_grad():
        pt_probs, pt_u = wrapper(dummy)
        pt_probs_np = pt_probs.numpy()
        pt_u_np = pt_u.numpy()

    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["probs", "uncertainty"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "probs": {0: "batch_size"},
            "uncertainty": {0: "batch_size"},
        },
    }
    # Explicitly disable PyTorch 2.x dynamo exporter if supported for stable timm export
    import inspect

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy,), str(fp32_path), **export_kwargs)

    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    sess = _create_1thread_session(fp32_path)
    ort_probs, ort_u = sess.run(None, {"input": dummy.numpy()})
    max_diff_probs = float(np.max(np.abs(pt_probs_np - ort_probs)))
    max_diff_u = float(np.max(np.abs(pt_u_np - ort_u)))
    return {
        "max_abs_diff_probs": max_diff_probs,
        "max_abs_diff_uncertainty": max_diff_u,
    }


def quantize_onnx_int8(fp32_path: Path, int8_path: Path) -> bool:
    """Apply ONNX Runtime dynamic INT8 weight quantization."""
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        return True
    except Exception as exc:
        print(f"[WARN] INT8 quantization failed for {fp32_path.name}: {exc}")
        return False


def _create_1thread_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def benchmark_onnx_1thread(
    onnx_path: Path,
    img_size: int,
    warmup_runs: int = 20,
    bench_runs: int = 100,
) -> Dict[str, float]:
    """Measure 1-thread CPU latency (ms), FPS, model file size (MB), and RSS RAM (MB)."""
    gc.collect()
    rss_before = _get_rss_mb()
    sess = _create_1thread_session(onnx_path)
    dummy_np = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup_runs):
        sess.run(None, {"input": dummy_np})

    rss_peak = _get_rss_mb()
    latencies_ms: List[float] = []
    for _ in range(bench_runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": dummy_np})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        cur_rss = _get_rss_mb()
        if cur_rss > rss_peak:
            rss_peak = cur_rss

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    std_ms = float(np.std(lat_arr))
    p95_ms = float(np.percentile(lat_arr, 95))
    size_mb = float(onnx_path.stat().st_size) / (1024.0 * 1024.0)

    del sess
    gc.collect()

    return {
        "onnx_size_mb": round(size_mb, 3),
        "latency_mean_ms": round(mean_ms, 3),
        "latency_std_ms": round(std_ms, 3),
        "latency_p95_ms": round(p95_ms, 3),
        "fps_1thread": round(1000.0 / max(mean_ms, 1e-6), 2),
        "rss_peak_mb": round(rss_peak, 2),
        "rss_delta_mb": round(max(0.0, rss_peak - rss_before), 2),
    }


def evaluate_onnx_on_fold0(
    onnx_path: Path,
    cfg: Dict[str, Any],
    img_size: int,
    preprocess_mode: str,
) -> Dict[str, float]:
    """Evaluate an exported ONNX model on APTOS 2019 Fold 0 validation split."""
    folds_csv = Path(cfg["data"]["folds_csv"])
    if not folds_csv.exists():
        print(f"[WARN] folds.csv not found at {folds_csv}; skipping ONNX Fold 0 evaluation.")
        return {}

    df = pd.read_csv(folds_csv)
    val_df = df[df["fold"] == 0].reset_index(drop=True)
    val_ds = RetinaDataset(
        df=val_df,
        img_size=img_size,
        preprocess_mode=preprocess_mode,
        crop_borders=bool(cfg["data"]["crop_black_borders"]),
        crop_tolerance=int(cfg["data"]["crop_tolerance"]),
        ben_graham_sigma=float(cfg["data"]["ben_graham_sigma"]),
        rfft_cutoff_ratio=float(cfg["data"]["rfft_cutoff_ratio"]),
        rfft_blend_alpha=float(cfg["data"]["rfft_blend_alpha"]),
        transform=build_transforms(is_train=False),
        has_labels=True,
    )
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

    sess = _create_1thread_session(onnx_path)
    all_probs, all_u, all_targets = [], [], []
    for images, targets, _ in tqdm(loader, desc=f"Eval {onnx_path.name}", leave=False):
        probs, u = sess.run(None, {"input": images.numpy().astype(np.float32)})
        all_probs.append(probs)
        all_u.append(u)
        all_targets.append(targets.numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    u_np = np.concatenate(all_u, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return compute_dr_metrics(targets_np, probs_np, uncertainty=u_np)


def format_benchmark_markdown(
    rows: List[Dict[str, Any]],
    quant_eval: Dict[str, Dict[str, float]],
) -> str:
    lines = [
        "# Edge Deployment & Efficiency Benchmark (ONNX Runtime, 1-Thread CPU)\n",
        "| Model | Precision | Params (M) | GFLOPs | ONNX Size (MB) | CPU Latency 1-Thread (ms) | FPS | Peak RSS (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {r['precision']} | {r['params_m']:.3f} | {r['gflops']:.3f} | "
            f"{r['onnx_size_mb']:.2f} | {r['latency_mean_ms']:.2f} ± {r['latency_std_ms']:.2f} | "
            f"{r['fps_1thread']:.1f} | {r['rss_peak_mb']:.1f} |"
        )

    if quant_eval:
        lines.append("\n## Quantization Fidelity Check (APTOS 2019 Fold 0)\n")
        lines.append("| Exported Model | QWK | Macro AUC | BalAcc | RDR AUC | ECE | Miscls AUROC |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tag, m in quant_eval.items():
            lines.append(
                f"| `{tag}` | {m.get('qwk', 0):.4f} | {m.get('macro_auc', 0):.4f} | "
                f"{m.get('bal_acc', 0):.4f} | {m.get('rdr_auc', 0):.4f} | "
                f"{m.get('ece', 0):.4f} | {m.get('miscls_auroc', 0):.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"]["seed"]))

    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    onnx_dir = output_root / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    backbone_main = str(cfg["model"]["backbone"])
    num_classes = int(cfg["data"]["num_classes"])
    img_size = args.img_size if args.img_size is not None else int(cfg["data"]["img_size"])
    preprocess_mode = str(cfg["data"]["preprocess_mode"])

    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else output_root / f"{backbone_main}_full" / "checkpoints" / "best_fold0.pt"
    )

    benchmark_specs = [
        {"name": f"{backbone_main} (Ours)", "backbone": backbone_main, "quantize_int8": True, "load_ckpt": True},
        {"name": "mobilenetv4_conv_small (Edge Conv)", "backbone": "mobilenetv4_conv_small", "quantize_int8": True, "load_ckpt": False},
        {"name": "efficientnet_b0 (Baseline)", "backbone": "efficientnet_b0", "quantize_int8": False, "load_ckpt": False},
        {"name": "densenet121 (Baseline)", "backbone": "densenet121", "quantize_int8": False, "load_ckpt": False},
        {"name": "resnet50 (Baseline)", "backbone": "resnet50", "quantize_int8": False, "load_ckpt": False},
    ]

    results_rows: List[Dict[str, Any]] = []
    parity_checks: Dict[str, Dict[str, float]] = {}
    quant_eval: Dict[str, Dict[str, float]] = {}

    for spec in benchmark_specs:
        bname = spec["backbone"]
        print(f"\n[benchmark_edge] Benchmarking {spec['name']} ({bname}) ...")

        model = EvidentialEdgeRetina(
            backbone_name=bname,
            num_classes=num_classes,
            pretrained=False,
            drop_rate=float(cfg["model"]["drop_rate"]),
            evidence_activation=str(cfg["model"]["evidence_activation"]),
            ablation="full",
        )

        loaded_trained_weights = False
        if spec["load_ckpt"] and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            preprocess_mode = str(ckpt.get("preprocess_mode", preprocess_mode))
            loaded_trained_weights = True
            print(f"[benchmark_edge] Loaded trained weights from {ckpt_path}")

        params_m, gflops = _compute_params_and_gflops(model, img_size)
        wrapper = _ONNXExportWrapper(model)

        fp32_path = onnx_dir / f"{bname}_fp32.onnx"
        parity = export_to_onnx(wrapper, img_size=img_size, fp32_path=fp32_path)
        parity_checks[bname] = parity
        print(
            f"[benchmark_edge] Exported FP32 ONNX -> {fp32_path.name} | "
            f"max_diff_probs={parity['max_abs_diff_probs']:.2e}, max_diff_u={parity['max_abs_diff_uncertainty']:.2e}"
        )

        fp32_bench = benchmark_onnx_1thread(
            fp32_path,
            img_size=img_size,
            warmup_runs=args.warmup_runs,
            bench_runs=args.bench_runs,
        )
        results_rows.append(
            {
                "name": spec["name"],
                "backbone": bname,
                "precision": "FP32",
                "params_m": round(params_m, 3),
                "gflops": round(gflops, 3),
                **fp32_bench,
            }
        )

        if loaded_trained_weights and not args.skip_fold0_eval:
            quant_eval[f"{bname}_fp32"] = evaluate_onnx_on_fold0(
                fp32_path, cfg, img_size=img_size, preprocess_mode=preprocess_mode
            )

        if spec["quantize_int8"]:
            int8_path = onnx_dir / f"{bname}_int8.onnx"
            if quantize_onnx_int8(fp32_path, int8_path):
                int8_bench = benchmark_onnx_1thread(
                    int8_path,
                    img_size=img_size,
                    warmup_runs=args.warmup_runs,
                    bench_runs=args.bench_runs,
                )
                results_rows.append(
                    {
                        "name": spec["name"],
                        "backbone": bname,
                        "precision": "INT8",
                        "params_m": round(params_m, 3),
                        "gflops": round(gflops, 3),
                        **int8_bench,
                    }
                )
                if loaded_trained_weights and not args.skip_fold0_eval:
                    quant_eval[f"{bname}_int8"] = evaluate_onnx_on_fold0(
                        int8_path, cfg, img_size=img_size, preprocess_mode=preprocess_mode
                    )

        del model, wrapper
        gc.collect()

    payload = {
        "img_size": img_size,
        "threads": 1,
        "warmup_runs": args.warmup_runs,
        "bench_runs": args.bench_runs,
        "parity_checks": parity_checks,
        "benchmarks": results_rows,
        "fold0_quantization_eval": quant_eval,
    }
    json_path = output_root / "edge_benchmark.json"
    md_path = output_root / "edge_benchmark.md"
    save_json(payload, json_path)

    md_table = format_benchmark_markdown(results_rows, quant_eval)
    md_path.write_text(md_table, encoding="utf-8")

    print("\n" + md_table)
    print(f"[benchmark_edge] Saved benchmark results to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
