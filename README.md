# Evidential-SFTTA-Retina

**Uncertainty-Gated Source-Free Test-Time Adaptation for Lightweight Diabetic Retinopathy Screening**

## Complete Repository Structure (Phases 1–4)

```text
evidential-sftta-retina/
├── configs/
│   └── default.yaml              # Unified reproducible experiment configuration
├── src/
│   ├── __init__.py
│   ├── utils.py                  # Seeding, Kaggle auto-discovery, Medical AI metrics (QWK, AUC, RDR, ECE, Brier, Miscls-AUROC)
│   ├── prepare_folds.py          # Deterministic 5-fold StratifiedKFold split + 256x256 cropped PNG cache
│   ├── dataset.py                # Auto-crop + Ben Graham / 2D rFFT / Hybrid optical norm + RAM-cached Dataset
│   ├── model.py                  # EvidentialEdgeRetina + Class-Weighted Evidential MSE/KL Annealing + Ordinal Loss
│   ├── train_source.py           # Phase 1: Source-domain CLI trainer with AMP, Warmup+Cosine LR, .pt/.json/.npz logging
│   ├── run_cv_and_ablation.py    # Phase 2: 5-fold CV & Ablation Study orchestrator
│   ├── summarize_results.py      # Phase 2: 5-fold Mean ± Std, Pooled OOF & Ablation summary tables
│   ├── benchmark_edge.py         # Phase 2: ONNX (FP32 & INT8) export + 1-thread CPU latency, Params, GFLOPs, RAM
│   ├── adapt_tta.py              # Phase 3: Cross-Dataset Source-Free TTA (Source-Only, BN-Adapt, TENT, SHOT, UG-SFTTA)
│   ├── plot_figures.py           # Phase 4: 300 DPI journal figures (Selective Prediction, OOD/Blur ROC, LayerCAM, TTA & Edge)
│   └── run_full_pipeline.py      # Master 1-click runner for Phases 1–4 (ideal for Kaggle Save & Run All)
├── requirements.txt
├── .gitignore
└── README.md
```

## 1-Click Full Project Execution on Kaggle (Recommended)

1. Create a Kaggle Notebook with **GPU T4 / P100** and **Internet ON**.
2. Add Input Datasets:
   - **APTOS 2019 Blindness Detection** (Source Domain — required)
   - **Messidor-2** and/or **IDRiD** (Unlabeled Target Domain — optional, auto-discovered if attached!)
3. Paste the single cell below and click **Save Version → Save & Run All (Commit)** so Kaggle runs unattended in the background and permanently saves all `.pt`, `.json`, `.npz`, `.onnx`, `.pdf`, `.png`, and `ALL_RESULTS_SUMMARY.md` in Version Output:

```bash
!git clone https://github.com/thuanbabyy/evidential-sftta-retina.git
%cd evidential-sftta-retina
!pip install -q -r requirements.txt
!python -m src.run_full_pipeline --config configs/default.yaml
```
