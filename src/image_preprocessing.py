# -*- coding: utf-8 -*-
"""
Shared image preprocessing utilities for ISIC 2019 Original (ML13).
Used consistently across Notebook 02, Notebook 03+, and Streamlit inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Optional

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

INTERP_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Load JPEG/PNG image from disk as uint8 RGB [0, 255]."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def validate_rgb_image(img: np.ndarray) -> Tuple[bool, str]:
    """Validate RGB uint8 image integrity (3 channels, finite, range [0, 255])."""
    if img is None:
        return False, "Image is None"
    if img.ndim != 3 or img.shape[2] != 3:
        return False, f"Invalid shape {img.shape}"
    if img.dtype != np.uint8:
        return False, f"Expected uint8, got {img.dtype}"
    if not np.isfinite(img).all():
        return False, "Contains NaN or Inf"
    return True, "OK"


def direct_resize(img: np.ndarray, size: int, interp: str = "area") -> np.ndarray:
    """R0: Direct resize to (size, size)."""
    h, w = img.shape[:2]
    flag = INTERP_MAP[interp]
    if interp == "area" and (size > h or size > w):
        flag = cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=flag)


def aspect_preserving_pad(
    img: np.ndarray,
    size: int,
    pad_mode: str = "reflect",
    interp: str = "area",
    pad_value: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """R1: Resize preserving aspect ratio + symmetric padding to (size, size)."""
    h, w = img.shape[:2]
    r = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * r)))
    nh = max(1, int(round(h * r)))
    flag = INTERP_MAP[interp]
    if interp == "area" and r > 1.0:
        flag = cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=flag)

    pad_w = size - nw
    pad_h = size - nh
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    if pad_mode == "constant":
        out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
    elif pad_mode == "reflect":
        out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    elif pad_mode == "replicate":
        out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REPLICATE)
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    pad_area_ratio = 1.0 - (nw * nh) / float(size * size)
    return out, {"scale": r, "new_w": nw, "new_h": nh, "pad_area_ratio": pad_area_ratio}


def aspect_preserving_center_crop(
    img: np.ndarray,
    size: int,
    interp: str = "area",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """R2: Resize short side to size + center crop to (size, size)."""
    h, w = img.shape[:2]
    r = max(size / float(w), size / float(h))
    nw = max(size, int(round(w * r)))
    nh = max(size, int(round(h * r)))
    flag = INTERP_MAP[interp]
    if interp == "area" and r > 1.0:
        flag = cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=flag)

    x0 = (nw - size) // 2
    y0 = (nh - size) // 2
    cropped = resized[y0 : y0 + size, x0 : x0 + size]
    crop_loss_ratio = 1.0 - (size * size) / float(nw * nh)
    return cropped, {"scale": r, "resized_w": nw, "resized_h": nh, "crop_loss_ratio": crop_loss_ratio}


def resize_image(
    img: np.ndarray,
    size: int,
    mode: str = "R0",
    interp: str = "area",
    pad_mode: str = "reflect",
) -> np.ndarray:
    """Unified resize entry point: R0 (direct), R1 (pad), R2 (center crop)."""
    if mode == "R0":
        return direct_resize(img, size=size, interp=interp)
    if mode == "R1":
        out, _ = aspect_preserving_pad(img, size=size, pad_mode=pad_mode, interp=interp)
        return out
    if mode == "R2":
        out, _ = aspect_preserving_center_crop(img, size=size, interp=interp)
        return out
    raise ValueError(f"Unknown resize mode: {mode}")


def detect_fov_mask(img: np.ndarray, dark_thresh: int = 20) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Detect valid dermoscopy Field-of-View (FOV) mask by isolating dark regions
    connected to the image boundary (distinct from lesion mask).
    Returns boolean fov_mask (True = valid FOV) and metrics dict.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    dark_u8 = (gray < dark_thresh).astype(np.uint8)
    _, cc_labels = cv2.connectedComponents(dark_u8, connectivity=4)
    border_labels = (
        set(cc_labels[0, :]) | set(cc_labels[-1, :]) |
        set(cc_labels[:, 0]) | set(cc_labels[:, -1])
    )
    border_labels.discard(0)
    if border_labels:
        border_dark_mask = np.isin(cc_labels, list(border_labels))
    else:
        border_dark_mask = np.zeros_like(gray, dtype=bool)
    fov_mask = ~border_dark_mask
    r_dark = float(border_dark_mask.mean())
    return fov_mask, {"r_dark": r_dark, "r_fov": 1.0 - r_dark}


def conservative_fov_crop(
    img: np.ndarray,
    dark_thresh: int = 20,
    min_border_dark: float = 0.05,
    max_zoom: float = 1.6,
    safety_margin: float = 0.03,
) -> Tuple[np.ndarray, Dict[str, float | bool]]:
    """
    F1: Conservative FOV Crop.
    Only crops when border dark area >= min_border_dark and resulting box is safe;
    otherwise falls back cleanly to original image.
    """
    h, w = img.shape[:2]
    fov_mask, info = detect_fov_mask(img, dark_thresh=dark_thresh)
    if info["r_dark"] < min_border_dark or fov_mask.sum() < 0.25 * h * w:
        return img.copy(), {"cropped": False, "r_dark": info["r_dark"], "area_kept": 1.0}

    ys, xs = np.where(fov_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Add safety margin
    my = int(round(h * safety_margin))
    mx = int(round(w * safety_margin))
    y0 = max(0, y0 - my)
    y1 = min(h, y1 + my)
    x0 = max(0, x0 - mx)
    x1 = min(w, x1 + mx)

    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return img.copy(), {"cropped": False, "r_dark": info["r_dark"], "area_kept": 1.0}

    zoom_x = w / float(bw)
    zoom_y = h / float(bh)
    if max(zoom_x, zoom_y) > max_zoom:
        return img.copy(), {"cropped": False, "r_dark": info["r_dark"], "area_kept": 1.0}

    cropped = img[y0:y1, x0:x1]
    area_kept = (bw * bh) / float(w * h)
    return cropped, {"cropped": True, "r_dark": info["r_dark"], "area_kept": area_kept}


def detect_and_remove_hair(
    img: np.ndarray,
    kernel_size: int = 17,
    bh_thresh: int = 18,
    inpaint_radius: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Detect hair via Black-hat morphology within valid FOV and inpaint with Telea.
    Returns (inpainted_rgb, blackhat_u8, hair_mask_u8, stats_dict).
    """
    fov_mask, _ = detect_fov_mask(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    hair_bool = (blackhat > bh_thresh) & fov_mask
    hair_u8 = (hair_bool.astype(np.uint8)) * 255
    # Mild morphological closing to connect thin hair segments
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hair_u8 = cv2.morphologyEx(hair_u8, cv2.MORPH_CLOSE, k3)

    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, hair_u8, inpaint_radius, cv2.INPAINT_TELEA)
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    changed_ratio = float((hair_u8 > 0).mean())
    return inpainted_rgb, blackhat, hair_u8, {"hair_pixel_ratio": changed_ratio}


def detect_glare_mask(img: np.ndarray, bright_thresh: int = 240, sat_thresh: int = 35) -> Tuple[np.ndarray, float]:
    """Detect specular reflection / glare pixels (high V, low S in HSV)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    glare = (hsv[:, :, 2] >= bright_thresh) & (hsv[:, :, 1] <= sat_thresh)
    return glare, float(glare.mean())


def gray_world(img: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, float]:
    """C1: Gray World color constancy estimated inside valid FOV."""
    fov_mask, _ = detect_fov_mask(img)
    img_f = img.astype(np.float32)
    pix = img_f[fov_mask] if fov_mask.sum() > 50 else img_f.reshape(-1, 3)
    mu_c = pix.mean(axis=0)
    mu = float(mu_c.mean())
    scaled = img_f * (mu / (mu_c + eps))[None, None, :]
    clip_ratio = float(((scaled > 255.0) | (scaled < 0.0)).any(axis=2).mean())
    return np.clip(scaled, 0, 255).astype(np.uint8), clip_ratio


def shades_of_gray(img: np.ndarray, power: int = 6, eps: float = 1e-6) -> Tuple[np.ndarray, float]:
    """C2: Shades-of-Gray (Minkowski p=6) color constancy inside valid FOV."""
    fov_mask, _ = detect_fov_mask(img)
    img_f = img.astype(np.float32)
    pix = img_f[fov_mask] if fov_mask.sum() > 50 else img_f.reshape(-1, 3)
    norm_c = np.power(np.mean(np.power(pix, power), axis=0), 1.0 / power) + eps
    scale = float(norm_c.mean()) / norm_c
    scaled = img_f * scale[None, None, :]
    clip_ratio = float(((scaled > 255.0) | (scaled < 0.0)).any(axis=2).mean())
    return np.clip(scaled, 0, 255).astype(np.uint8), clip_ratio


def clahe_lab_l(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """C3: CLAHE applied exclusively on CIE LAB L-channel to preserve chromaticity."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def normalize_image(
    img: np.ndarray,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert uint8 RGB [0, 255] to float32 CHW normalized tensor array."""
    x = img.astype(np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32)[None, None, :]
    s = np.asarray(std, dtype=np.float32)[None, None, :]
    x = (x - m) / s
    return np.transpose(x, (2, 0, 1))


def denormalize_tensor(
    tensor_chw,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Inverse normalize CHW tensor/ndarray back to uint8 RGB [0, 255] for visualization."""
    arr = tensor_chw.detach().cpu().numpy() if hasattr(tensor_chw, "detach") else np.asarray(tensor_chw)
    arr = np.transpose(arr, (1, 2, 0))
    m = np.asarray(mean, dtype=np.float32)[None, None, :]
    s = np.asarray(std, dtype=np.float32)[None, None, :]
    img = (arr * s + m) * 255.0
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
