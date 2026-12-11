"""Train the Source-Domain EvidentialEdgeRetina model on APTOS 2019 (Phase 1)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import RetinaDataset, build_transforms
from src.model import EvidentialDRLoss, EvidentialEdgeRetina
from src.utils import (
    compute_class_weights,
    compute_dr_metrics,
    load_config,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EvidentialEdgeRetina source model on APTOS 2019."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Validation fold index (0 to n_splits-1).",
    )
    parser.add_argument(
        "--folds-csv",
        type=str,
        default=None,
        help="Path to folds.csv (defaults to config data.folds_csv).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Override timm backbone name (e.g., edgenext_xx_small, mobilenetv4_conv_small).",
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default=None,
        choices=["full", "no_evidential", "no_ordinal", "no_optical_norm"],
        help="Ablation configuration flag.",
    )
    parser.add_argument(
        "--preprocess",
        type=str,
        default=None,
        choices=["hybrid", "ben_graham", "rfft", "raw"],
        help="Override optical preprocessing mode.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--img-size", type=int, default=None, help="Override image resolution.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override root output directory.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision (AMP).")
    return parser.parse_args()


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    warmup_epochs = max(0, min(warmup_epochs, total_epochs - 1))

    def lr_lambda(current_epoch: int) -> float:
        if warmup_epochs > 0 and current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(warmup_epochs)
        progress = float(current_epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_one_epoch(
    model: EvidentialEdgeRetina,
    criterion: EvidentialDRLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    use_amp: bool,
    grad_clip_norm: float,
) -> Dict[str, float]:
    model.train()
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"

    total_loss = 0.0
    total_mse = 0.0
    total_kl = 0.0
    total_ord = 0.0
    n_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1:02d} [Train]", leave=False)
    for images, targets, _ in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bsz = images.size(0)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device_type, enabled=use_amp):
            outputs = model(images)
            loss_dict = criterion(outputs, targets, epoch=epoch)
            loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item()) * bsz
        total_mse += float(loss_dict["mse_loss"].item()) * bsz
        total_kl += float(loss_dict["kl_loss"].item()) * bsz
        total_ord += float(loss_dict["ord_loss"].item()) * bsz
        n_samples += bsz

        pbar.set_postfix(
            loss=f"{total_loss / n_samples:.4f}",
            mse=f"{total_mse / n_samples:.4f}",
            kl=f"{total_kl / n_samples:.4f}",
        )

    return {
        "train_loss": total_loss / max(n_samples, 1),
        "train_mse": total_mse / max(n_samples, 1),
        "train_kl": total_kl / max(n_samples, 1),
        "train_ord": total_ord / max(n_samples, 1),
    }


@torch.no_grad()
def evaluate(
    model: EvidentialEdgeRetina,
    criterion: EvidentialDRLoss,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    use_amp: bool,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    model.eval()
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"

    total_loss = 0.0
    n_samples = 0
    all_probs = []
    all_alpha = []
    all_uncertainty = []
    all_logits = []
    all_targets = []
    all_ids = []

    for images, targets, id_codes in tqdm(loader, desc=f"Epoch {epoch + 1:02d} [Val]  ", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bsz = images.size(0)

        with torch.amp.autocast(device_type=device_type, enabled=use_amp):
            outputs = model(images)
            loss_dict = criterion(outputs, targets, epoch=epoch)

        total_loss += float(loss_dict["loss"].item()) * bsz
        n_samples += bsz

        all_probs.append(outputs["probs"].float().cpu().numpy())
        all_alpha.append(outputs["alpha"].float().cpu().numpy())
        all_uncertainty.append(outputs["uncertainty"].float().cpu().numpy())
        all_logits.append(outputs["logits"].float().cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_ids.extend(list(id_codes))

    probs = np.concatenate(all_probs, axis=0)
    alpha = np.concatenate(all_alpha, axis=0)
    uncertainty = np.concatenate(all_uncertainty, axis=0)
    logits = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    metrics = compute_dr_metrics(targets_np, probs, uncertainty=uncertainty)
    metrics["val_loss"] = total_loss / max(n_samples, 1)

    oof_arrays = {
        "probs": probs.astype(np.float32),
        "alpha": alpha.astype(np.float32),
        "uncertainty": uncertainty.astype(np.float32),
        "logits": logits.astype(np.float32),
        "targets": targets_np.astype(np.int64),
        "id_codes": np.array(all_ids),
    }
    return metrics, oof_arrays


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # Apply CLI overrides cleanly
    seed = args.seed if args.seed is not None else int(cfg["experiment"]["seed"])
    output_root = Path(args.output_dir if args.output_dir is not None else cfg["experiment"]["output_dir"])
    folds_csv = Path(args.folds_csv if args.folds_csv is not None else cfg["data"]["folds_csv"])
    backbone = args.backbone if args.backbone is not None else str(cfg["model"]["backbone"])
    ablation = args.ablation if args.ablation is not None else str(cfg["model"]["ablation"])
    preprocess_mode = (
        args.preprocess if args.preprocess is not None else str(cfg["data"]["preprocess_mode"])
    )
    if ablation == "no_optical_norm":
        preprocess_mode = "raw"

    img_size = args.img_size if args.img_size is not None else int(cfg["data"]["img_size"])
    epochs = args.epochs if args.epochs is not None else int(cfg["train"]["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(cfg["train"]["batch_size"])
    eval_batch_size = int(cfg["train"].get("eval_batch_size", batch_size * 2))
    lr = args.lr if args.lr is not None else float(cfg["train"]["lr"])
    weight_decay = float(cfg["train"]["weight_decay"])
    warmup_epochs = int(cfg["train"]["warmup_epochs"])
    min_lr = float(cfg["train"]["min_lr"])
    grad_clip_norm = float(cfg["train"]["grad_clip_norm"])
    num_workers = args.num_workers if args.num_workers is not None else int(cfg["data"]["num_workers"])
    pin_memory = bool(cfg["data"].get("pin_memory", True))
    patience = int(cfg["train"].get("early_stopping_patience", 10))
    monitor_metric = str(cfg["train"].get("monitor_metric", "qwk"))
    num_classes = int(cfg["data"]["num_classes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and bool(cfg["train"].get("use_amp", True)) and device.type == "cuda"

    seed_everything(seed + args.fold)

    if not folds_csv.exists():
        raise FileNotFoundError(
            f"folds.csv not found at '{folds_csv}'. Run `python -m src.prepare_folds` first."
        )

    df = pd.read_csv(folds_csv)
    train_df = df[df["fold"] != args.fold].reset_index(drop=True)
    val_df = df[df["fold"] == args.fold].reset_index(drop=True)

    if len(val_df) == 0:
        raise ValueError(f"Fold {args.fold} is empty in {folds_csv}.")

    # Organize outputs by backbone + ablation (+ preprocess if non-default) so runs never overwrite each other
    default_preprocess = str(cfg["data"]["preprocess_mode"])
    if ablation == "no_optical_norm" or preprocess_mode == default_preprocess:
        run_tag = f"{backbone}_{ablation}"
    else:
        run_tag = f"{backbone}_{ablation}_{preprocess_mode}"
    run_dir = output_root / run_tag
    ckpt_dir = run_dir / "checkpoints"
    res_dir = run_dir / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Evidential-SFTTA-Retina | Source Training (Fold {args.fold})")
    print(f"Device       : {device} | AMP: {use_amp}")
    print(f"Backbone     : {backbone} | Ablation: {ablation} | Preprocess: {preprocess_mode}")
    print(f"Train / Val  : {len(train_df)} / {len(val_df)} samples | ImgSize: {img_size}")
    print(f"Output Dir   : {run_dir}")
    print("=" * 72)

    cache_in_ram = bool(cfg["data"].get("cache_in_ram", False))
    if cache_in_ram:
        print("[Data] Pre-loading & optically normalizing dataset into RAM (~700 MB) for max GPU speed...", flush=True)

    train_dataset = RetinaDataset(
        df=train_df,
        img_size=img_size,
        preprocess_mode=preprocess_mode,
        crop_borders=bool(cfg["data"]["crop_black_borders"]),
        crop_tolerance=int(cfg["data"]["crop_tolerance"]),
        ben_graham_sigma=float(cfg["data"]["ben_graham_sigma"]),
        rfft_cutoff_ratio=float(cfg["data"]["rfft_cutoff_ratio"]),
        rfft_blend_alpha=float(cfg["data"]["rfft_blend_alpha"]),
        transform=build_transforms(is_train=True),
        has_labels=True,
        cache_in_ram=cache_in_ram,
    )
    val_dataset = RetinaDataset(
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
        cache_in_ram=cache_in_ram,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and device.type == "cuda",
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and device.type == "cuda",
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    model = EvidentialEdgeRetina(
        backbone_name=backbone,
        num_classes=num_classes,
        pretrained=bool(cfg["model"]["pretrained"]),
        drop_rate=float(cfg["model"]["drop_rate"]),
        evidence_activation=str(cfg["model"]["evidence_activation"]),
        ablation=ablation,
    ).to(device)

    param_counts = model.count_parameters()
    print(
        f"[Model] Total Params: {param_counts['total']:,} "
        f"({param_counts['total'] / 1e6:.3f}M) | "
        f"Trainable: {param_counts['trainable']:,}"
    )

    class_weights = compute_class_weights(
        labels=train_df["diagnosis"].values,
        num_classes=num_classes,
        mode=str(cfg["loss"]["class_weight_mode"]),
        beta=float(cfg["loss"]["effective_beta"]),
    ).to(device)
    print(f"[Loss] Class weights ({cfg['loss']['class_weight_mode']}): {class_weights.cpu().numpy().round(3)}")

    criterion = EvidentialDRLoss(
        num_classes=num_classes,
        class_weights=class_weights,
        kl_annealing_epochs=int(cfg["loss"]["kl_annealing_epochs"]),
        kl_max_weight=float(cfg["loss"]["kl_max_weight"]),
        ordinal_weight=float(cfg["loss"]["ordinal_weight"]),
        use_evidential=(ablation != "no_evidential"),
        use_ordinal=(ablation != "no_ordinal"),
        label_smoothing=float(cfg["loss"]["label_smoothing"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_epochs=epochs,
        warmup_epochs=warmup_epochs,
        min_lr_ratio=min_lr / max(lr, 1e-12),
    )
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)

    best_score = -1e9
    best_epoch = -1
    best_metrics: Dict[str, float] = {}
    epochs_no_improve = 0
    history = []

    ckpt_path = ckpt_dir / f"best_fold{args.fold}.pt"
    metrics_path = res_dir / f"metrics_fold{args.fold}.json"
    oof_path = res_dir / f"oof_fold{args.fold}.npz"

    start_time = time.time()

    for epoch in range(epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            use_amp=use_amp,
            grad_clip_norm=grad_clip_norm,
        )
        val_metrics, oof_arrays = evaluate(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            epoch=epoch,
            use_amp=use_amp,
        )
        scheduler.step()

        epoch_record: Dict[str, Any] = {
            "epoch": epoch + 1,
            "lr": current_lr,
            **train_stats,
            **val_metrics,
        }
        history.append(epoch_record)

        score = float(val_metrics[monitor_metric])
        improved = score > best_score
        marker = "*" if improved else " "

        print(
            f"[{epoch + 1:02d}/{epochs:02d}] lr={current_lr:.2e} | "
            f"loss={train_stats['train_loss']:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"QWK={val_metrics['qwk']:.4f} (exp={val_metrics['qwk_expected']:.4f}) | "
            f"AUC={val_metrics['macro_auc']:.4f} | "
            f"BalAcc={val_metrics['bal_acc']:.4f} | "
            f"ECE={val_metrics['ece']:.4f} | "
            f"u_auroc={val_metrics.get('miscls_auroc', 0.0):.4f} {marker}",
            flush=True,
        )

        if improved:
            best_score = score
            best_epoch = epoch + 1
            best_metrics = dict(val_metrics)
            epochs_no_improve = 0

            torch.save(
                {
                    "fold": args.fold,
                    "epoch": best_epoch,
                    "backbone": backbone,
                    "ablation": ablation,
                    "preprocess_mode": preprocess_mode,
                    "img_size": img_size,
                    "num_classes": num_classes,
                    "evidence_activation": str(cfg["model"]["evidence_activation"]),
                    "drop_rate": float(cfg["model"]["drop_rate"]),
                    "model_state_dict": model.state_dict(),
                    "best_metrics": best_metrics,
                    "param_counts": param_counts,
                    "seed": seed,
                    "config": cfg,
                },
                ckpt_path,
            )
            np.savez_compressed(oof_path, **oof_arrays)
        else:
            epochs_no_improve += 1

        if patience > 0 and epochs_no_improve >= patience:
            print(f"[EarlyStopping] No improvement in {monitor_metric} for {patience} epochs. Stopping.")
            break

    elapsed_sec = time.time() - start_time

    summary = {
        "fold": args.fold,
        "backbone": backbone,
        "ablation": ablation,
        "preprocess_mode": preprocess_mode,
        "img_size": img_size,
        "seed": seed,
        "param_counts": param_counts,
        "monitor_metric": monitor_metric,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "elapsed_seconds": round(elapsed_sec, 2),
        "checkpoint_path": str(ckpt_path),
        "oof_path": str(oof_path),
        "history": history,
    }
    save_json(summary, metrics_path)

    print("=" * 72)
    print(f"Finished Fold {args.fold} in {elapsed_sec / 60.0:.2f} min | Best Epoch: {best_epoch}")
    print(
        f"Best QWK: {best_metrics.get('qwk', 0.0):.4f} | "
        f"Best Macro AUC: {best_metrics.get('macro_auc', 0.0):.4f} | "
        f"Best BalAcc: {best_metrics.get('bal_acc', 0.0):.4f} | "
        f"RDR AUC: {best_metrics.get('rdr_auc', 0.0):.4f} | "
        f"ECE: {best_metrics.get('ece', 0.0):.4f} | "
        f"Miscls AUROC: {best_metrics.get('miscls_auroc', 0.0):.4f}"
    )
    print(f"Saved checkpoint : {ckpt_path}")
    print(f"Saved metrics    : {metrics_path}")
    print(f"Saved OOF arrays : {oof_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
