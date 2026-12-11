# Evidential-SFTTA-Retina

**Uncertainty-Gated Source-Free Test-Time Adaptation for Lightweight Diabetic Retinopathy Screening**

## Repository Structure (Phase 1)

```text
evidential-sftta-retina/
├── configs/
│   └── default.yaml          # Unified reproducible experiment configuration
├── src/
│   ├── __init__.py
│   ├── utils.py              # Seeding, Kaggle auto-discovery, Medical AI metrics (QWK, AUC, RDR, ECE, Brier, Miscls-AUROC)
│   ├── prepare_folds.py      # Deterministic 5-fold StratifiedKFold split generator (folds.csv)
│   ├── dataset.py            # Auto-crop + Ben Graham / 2D rFFT / Hybrid optical normalization + Dataset
│   ├── model.py              # EvidentialEdgeRetina + Class-Weighted Evidential MSE/KL Annealing + Ordinal Loss
│   └── train_source.py       # CLI source-domain trainer with AMP, Warmup+Cosine LR, .pt/.json/.npz logging
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start on Kaggle (Phase 1: Fold 0)

Add the **APTOS 2019 Blindness Detection** dataset to your Kaggle Notebook (GPU T4/P100), then run:

```bash
# 1. Clone repository & install lightweight dependencies
git clone https://github.com/thuanbabyy/evidential-sftta-retina.git && cd evidential-sftta-retina && pip install -q -r requirements.txt

# 2. Auto-discover APTOS 2019 in /kaggle/input and create deterministic 5-fold splits
python -m src.prepare_folds --config configs/default.yaml

# 3. Train Fold 0 Source Model (saves best_fold0.pt, metrics_fold0.json, oof_fold0.npz)
python -m src.train_source --config configs/default.yaml --fold 0
```
