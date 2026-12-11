"""Optical fundus preprocessing (Auto-Crop, Ben Graham, 2D rFFT Illumination Norm) and PyTorch Dataset."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Prevent OpenCV thread contention inside PyTorch DataLoader workers on Linux/Kaggle
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_black_borders(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """
    Automatically crop uninformative black borders around circular retinal fundus photographs.
    Safely falls back to the original image if the mask is empty.
    """
    if img.ndim == 2:
        mask = img > tol
        if not np.any(mask):
            return img
        return img[np.ix_(mask.any(1), mask.any(0))]

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return img

    rows = mask.any(axis=1)
    cols = mask.any(axis=0)
    if not np.any(rows) or not np.any(cols):
        return img

    cropped = img[np.ix_(rows, cols)]
    # Guard against degenerate tiny crops
    if cropped.shape[0] < 16 or cropped.shape[1] < 16:
        return img
    return cropped


def _apply_circular_mask(img: np.ndarray, radius_ratio: float = 0.96) -> np.ndarray:
    """Mask out corners outside the circular fundus field-of-view to prevent border artifacts."""
    h, w = img.shape[:2]
    cy, cx = h // 2, w // 2
    radius = int(min(h, w) * 0.5 * radius_ratio)
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
    circle_mask = dist_sq <= (radius ** 2)
    out = np.zeros_like(img)
    out[circle_mask] = img[circle_mask]
    return out


def ben_graham_normalization(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """
    Ben Graham local color & contrast normalization for fundus photography:
        I_bg = 4 * I - 4 * GaussianBlur(I, sigma) + 128
    Enhances microaneurysms, hemorrhages, and exudates while suppressing global lighting bias.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    enhanced = cv2.addWeighted(img, 4.0, blurred, -4.0, 128.0)
    return _apply_circular_mask(enhanced)


def rfft_illumination_normalization(
    img: np.ndarray,
    cutoff_ratio: float = 0.05,
) -> np.ndarray:
    """
    2D rFFT Low-Frequency Illumination Normalization (homomorphic-style frequency filtering).
    Attenuates spatially slow illumination gradients across heterogeneous fundus cameras
    while preserving mid/high-frequency retinal vasculature and DR lesions.
    """
    h, w = img.shape[:2]
    # Operate in LAB luminance channel so retinal chromaticity (red hemorrhages vs yellow exudates) is preserved
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]

    # Log-domain transform converts multiplicative illumination I(x,y) = L(x,y)*R(x,y) to additive
    log_l = np.log1p(np.maximum(l_chan, 0.0))

    # 2D real FFT
    freq = np.fft.rfft2(log_l)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius_sq = fy ** 2 + fx ** 2

    # Smooth Gaussian high-pass filter: H(u,v) = 1 - alpha_lp * exp(-D^2 / (2 * D0^2))
    d0 = max(float(cutoff_ratio), 1e-3)
    low_pass = np.exp(-radius_sq / (2.0 * (d0 ** 2)))
    # Retain DC component (0, 0) partially to preserve baseline brightness; attenuate low-freq drift
    high_pass = 1.0 - 0.75 * low_pass
    high_pass[0, 0] = 1.0

    filtered_log_l = np.fft.irfft2(freq * high_pass, s=(h, w))
    filtered_l = np.expm1(np.clip(filtered_log_l, 0.0, 6.0))

    # Robust min-max normalization within valid retinal pixels
    valid = l_chan > 5.0
    if np.any(valid):
        p_low, p_high = np.percentile(filtered_l[valid], [1.0, 99.0])
        if p_high > p_low + 1e-5:
            filtered_l = (filtered_l - p_low) / (p_high - p_low) * 255.0
        filtered_l = np.clip(filtered_l, 0.0, 255.0)
        filtered_l[~valid] = 0.0
    else:
        filtered_l = np.clip(filtered_l, 0.0, 255.0)

    lab[:, :, 0] = filtered_l
    out_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return _apply_circular_mask(out_rgb)


def preprocess_fundus_image(
    img_rgb: np.ndarray,
    img_size: int = 256,
    preprocess_mode: str = "hybrid",
    crop_borders: bool = True,
    crop_tolerance: int = 7,
    ben_graham_sigma: float = 10.0,
    rfft_cutoff_ratio: float = 0.05,
    rfft_blend_alpha: float = 0.5,
) -> np.ndarray:
    """
    Full deterministic optical preprocessing pipeline for retinal fundus images.
    Modes:
      - "raw": Auto-crop (optional) + resize
      - "ben_graham": Auto-crop + resize + Ben Graham local contrast normalization
      - "rfft": Auto-crop + resize + 2D rFFT illumination normalization
      - "hybrid": Auto-crop + resize + blend of 2D rFFT and Ben Graham normalization
    """
    already_sized = (img_rgb.shape[0] == img_size and img_rgb.shape[1] == img_size)
    if crop_borders and not already_sized:
        img_rgb = crop_black_borders(img_rgb, tol=crop_tolerance)

    if img_rgb.shape[0] != img_size or img_rgb.shape[1] != img_size:
        img_resized = cv2.resize(
            img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA
        )
    else:
        img_resized = img_rgb

    mode = preprocess_mode.lower()
    if mode == "raw":
        return img_resized
    if mode == "ben_graham":
        return ben_graham_normalization(img_resized, sigma=ben_graham_sigma)
    if mode == "rfft":
        return rfft_illumination_normalization(
            img_resized, cutoff_ratio=rfft_cutoff_ratio
        )
    if mode == "hybrid":
        img_rfft = rfft_illumination_normalization(
            img_resized, cutoff_ratio=rfft_cutoff_ratio
        )
        img_bg = ben_graham_normalization(img_resized, sigma=ben_graham_sigma)
        alpha = float(np.clip(rfft_blend_alpha, 0.0, 1.0))
        blended = cv2.addWeighted(img_rfft, alpha, img_bg, 1.0 - alpha, 0.0)
        return _apply_circular_mask(blended)

    raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")


def build_transforms(is_train: bool = True) -> A.Compose:
    """Build Albumentations augmentation and normalization pipeline."""
    if is_train:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.90, 1.10),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-25, 25),
                    p=0.7,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.15,
                    contrast_limit=0.15,
                    p=0.5,
                ),
                A.HueSaturationValue(
                    hue_shift_limit=8,
                    sat_shift_limit=15,
                    val_shift_limit=10,
                    p=0.3,
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.15),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )

    return A.Compose(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class RetinaDataset(Dataset):
    """PyTorch Dataset for Diabetic Retinopathy screening with optical fundus preprocessing."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 256,
        preprocess_mode: str = "hybrid",
        crop_borders: bool = True,
        crop_tolerance: int = 7,
        ben_graham_sigma: float = 10.0,
        rfft_cutoff_ratio: float = 0.05,
        rfft_blend_alpha: float = 0.5,
        transform: Optional[A.Compose] = None,
        has_labels: bool = True,
        cache_in_ram: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = int(img_size)
        self.preprocess_mode = preprocess_mode
        self.crop_borders = bool(crop_borders)
        self.crop_tolerance = int(crop_tolerance)
        self.ben_graham_sigma = float(ben_graham_sigma)
        self.rfft_cutoff_ratio = float(rfft_cutoff_ratio)
        self.rfft_blend_alpha = float(rfft_blend_alpha)
        self.transform = transform if transform is not None else build_transforms(is_train=False)
        self.has_labels = has_labels

        self.image_paths = self.df["image_path"].tolist()
        self.id_codes = (
            self.df["id_code"].astype(str).tolist()
            if "id_code" in self.df.columns
            else [str(i) for i in range(len(self.df))]
        )
        self.labels = (
            self.df["diagnosis"].astype(int).tolist()
            if (has_labels and "diagnosis" in self.df.columns)
            else [-1] * len(self.df)
        )

        self._ram_cache: Optional[List[np.ndarray]] = None
        if cache_in_ram and len(self.image_paths) > 0:
            with ThreadPoolExecutor(max_workers=4) as ex:
                self._ram_cache = list(ex.map(self._load_and_preprocess, self.image_paths))

    def _load_and_preprocess(self, img_path: str) -> np.ndarray:
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image at: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return preprocess_fundus_image(
            img_rgb=img_rgb,
            img_size=self.img_size,
            preprocess_mode=self.preprocess_mode,
            crop_borders=self.crop_borders,
            crop_tolerance=self.crop_tolerance,
            ben_graham_sigma=self.ben_graham_sigma,
            rfft_cutoff_ratio=self.rfft_cutoff_ratio,
            rfft_blend_alpha=self.rfft_blend_alpha,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        if self._ram_cache is not None:
            img_proc = self._ram_cache[idx]
        else:
            img_proc = self._load_and_preprocess(self.image_paths[idx])

        augmented = self.transform(image=img_proc)
        image_tensor = augmented["image"]
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return image_tensor, label_tensor, self.id_codes[idx]
