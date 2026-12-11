"""EvidentialEdgeRetina architecture and Class-Weighted Evidential MSE + KL Annealing + Ordinal Loss."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_evidence(logits: torch.Tensor, activation: str = "softplus") -> torch.Tensor:
    """Convert raw logits into non-negative Dirichlet evidence."""
    act = activation.lower()
    if act == "softplus":
        return F.softplus(logits).clamp(max=50.0)
    if act == "exp":
        return torch.exp(logits.clamp(min=-10.0, max=10.0))
    if act == "relu":
        return F.relu(logits).clamp(max=50.0)
    raise ValueError(f"Unsupported evidence activation: {activation}")


class EvidentialEdgeRetina(nn.Module):
    """
    Lightweight Diabetic Retinopathy Screening Network with an Evidential Dirichlet Head.
    Computes predictive class probabilities p = alpha / S and epistemic uncertainty u = K / S
    in a single forward pass (< 2.5M params with edgenext_xx_small / mobilenetv3_small_100).
    """

    def __init__(
        self,
        backbone_name: str = "edgenext_xx_small",
        num_classes: int = 5,
        pretrained: bool = True,
        drop_rate: float = 0.2,
        evidence_activation: str = "softplus",
        ablation: str = "full",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.evidence_activation = evidence_activation
        self.ablation = ablation.lower()
        self.use_evidential = self.ablation != "no_evidential"

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=drop_rate,
        )
        # Reliably determine pooled feature dimension (handles timm models with conv_head like MobileNetV4)
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            in_features = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1])
            self.backbone.train(was_training)
        self.dropout = nn.Dropout(p=drop_rate)
        self.head = nn.Linear(in_features, self.num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.forward_features(x)
        logits = self.head(self.dropout(feats))

        if self.use_evidential:
            # Compute Dirichlet statistics in FP32 for numerical stability under AMP
            logits_fp32 = logits.float()
            evidence = compute_evidence(logits_fp32, self.evidence_activation)
            alpha = evidence + 1.0
            strength = torch.sum(alpha, dim=-1, keepdim=True)
            probs = alpha / strength
            uncertainty = (float(self.num_classes) / strength).squeeze(-1)
        else:
            logits_fp32 = logits.float()
            probs = F.softmax(logits_fp32, dim=-1)
            evidence = torch.zeros_like(probs)
            alpha = probs * float(self.num_classes) + 1.0
            # Normalized Shannon entropy in [0, 1] as uncertainty proxy for Softmax ablation
            entropy = -torch.sum(probs * torch.log(probs.clamp(min=1e-8)), dim=-1)
            uncertainty = entropy / math.log(self.num_classes)

        return {
            "logits": logits,
            "evidence": evidence,
            "alpha": alpha,
            "probs": probs,
            "uncertainty": uncertainty,
        }

    def forward_probs_uncertainty(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tuple-returning forward wrapper suitable for ONNX export and latency benchmarking."""
        out = self.forward(x)
        return out["probs"], out["uncertainty"]

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def get_norm_modules(self) -> List[nn.Module]:
        """Return all BatchNorm / LayerNorm / GroupNorm modules (used in Phase 3 UG-SFTTA)."""
        norm_modules: List[nn.Module] = []
        for module in self.modules():
            cls_name = module.__class__.__name__.lower()
            if isinstance(
                module,
                (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm),
            ) or "layernorm" in cls_name:
                norm_modules.append(module)
        return norm_modules


class EvidentialDRLoss(nn.Module):
    """
    Class-Weighted Evidential MSE + KL Annealing Loss with optional Ordinal Expectation Regularizer.
    Falls back to Class-Weighted Cross-Entropy when `use_evidential=False` (--ablation no_evidential).
    """

    def __init__(
        self,
        num_classes: int = 5,
        class_weights: Optional[torch.Tensor] = None,
        kl_annealing_epochs: int = 10,
        kl_max_weight: float = 0.2,
        ordinal_weight: float = 0.15,
        use_evidential: bool = True,
        use_ordinal: bool = True,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.kl_annealing_epochs = max(int(kl_annealing_epochs), 1)
        self.kl_max_weight = float(kl_max_weight)
        self.ordinal_weight = float(ordinal_weight) if use_ordinal else 0.0
        self.use_evidential = bool(use_evidential)
        self.label_smoothing = float(label_smoothing)

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.register_buffer("class_weights", torch.ones(self.num_classes, dtype=torch.float32))

        self.register_buffer(
            "class_indices",
            torch.arange(self.num_classes, dtype=torch.float32),
        )

    @staticmethod
    def _kl_divergence_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
        """
        Compute KL(Dir(alpha) || Dir(1)) per sample in FP32.
        """
        num_classes = alpha.shape[-1]
        ones = torch.ones((1, num_classes), dtype=alpha.dtype, device=alpha.device)
        sum_alpha = torch.sum(alpha, dim=-1, keepdim=True)

        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
            - torch.lgamma(ones.sum(dim=-1, keepdim=True))
            + torch.lgamma(ones).sum(dim=-1, keepdim=True)
        )
        second_term = (
            (alpha - ones)
            * (torch.digamma(alpha) - torch.digamma(sum_alpha))
        ).sum(dim=-1, keepdim=True)

        return (first_term + second_term).squeeze(-1)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> Dict[str, torch.Tensor]:
        device_type = targets.device.type if targets.device.type in ("cuda", "cpu") else "cpu"

        # Always compute Dirichlet/digamma loss in FP32 to avoid AMP overflow/NaN
        with torch.amp.autocast(device_type=device_type, enabled=False):
            targets = targets.long()
            sample_weights = self.class_weights[targets]

            if not self.use_evidential:
                logits_fp32 = outputs["logits"].float()
                ce_loss = F.cross_entropy(
                    logits_fp32,
                    targets,
                    weight=self.class_weights,
                    label_smoothing=self.label_smoothing,
                )
                return {
                    "loss": ce_loss,
                    "mse_loss": torch.tensor(0.0, device=targets.device),
                    "kl_loss": torch.tensor(0.0, device=targets.device),
                    "ord_loss": torch.tensor(0.0, device=targets.device),
                    "kl_coeff": torch.tensor(0.0, device=targets.device),
                }

            alpha = outputs["alpha"].float()
            probs = outputs["probs"].float()
            strength = torch.sum(alpha, dim=-1, keepdim=True)

            y_onehot = F.one_hot(targets, num_classes=self.num_classes).float()

            # 1. Expected Squared Error + Dirichlet Variance (Sensoy et al., NeurIPS 2018)
            err_term = torch.sum((y_onehot - probs) ** 2, dim=-1)
            var_term = torch.sum(
                alpha * (strength - alpha) / (strength * strength * (strength + 1.0)),
                dim=-1,
            )
            mse_per_sample = err_term + var_term
            mse_loss = torch.mean(sample_weights * mse_per_sample)

            # 2. KL Divergence on misleading evidence (removes true-class evidence)
            alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
            kl_per_sample = self._kl_divergence_dirichlet(alpha_tilde)
            annealing_factor = min(1.0, float(epoch + 1) / float(self.kl_annealing_epochs))
            kl_coeff = self.kl_max_weight * annealing_factor
            kl_loss = torch.mean(sample_weights * kl_per_sample)

            # 3. Ordinal Expected-Grade SmoothL1 Regularizer (aligns 0-4 DR grading with QWK)
            if self.ordinal_weight > 0.0:
                expected_grade = torch.sum(probs * self.class_indices.unsqueeze(0), dim=-1)
                ord_per_sample = F.smooth_l1_loss(
                    expected_grade, targets.float(), reduction="none", beta=0.5
                )
                ord_loss = torch.mean(sample_weights * ord_per_sample)
            else:
                ord_loss = torch.tensor(0.0, device=targets.device)

            total_loss = mse_loss + kl_coeff * kl_loss + self.ordinal_weight * ord_loss

            return {
                "loss": total_loss,
                "mse_loss": mse_loss.detach(),
                "kl_loss": kl_loss.detach(),
                "ord_loss": ord_loss.detach(),
                "kl_coeff": torch.tensor(kl_coeff, device=targets.device),
            }
