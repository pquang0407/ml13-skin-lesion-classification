# -*- coding: utf-8 -*-
"""
Shared image augmentation pipelines for ISIC 2019 Original (ML13).
Includes RandomVignette (F2), RandomRotate90, and structured levels AUG0..AUG4.
"""
from __future__ import annotations

import random
from typing import Tuple, Optional

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from .image_preprocessing import IMAGENET_MEAN, IMAGENET_STD, resize_image


class RandomRotate90:
    """Rotate RGB uint8 image by a multiple of 90 degrees (0, 90, 180, 270) without creating black corners."""

    def __call__(self, img: np.ndarray) -> np.ndarray:
        k = random.randint(0, 3)
        if k == 0:
            return img
        return np.ascontiguousarray(np.rot90(img, k))


class RandomVignette:
    """
    F2: Random Vignette Augmentation.
    I'(x, y) = I(x, y) * (1 - alpha * r(x, y)^p), where r in [0, 1] is normalized distance from center.
    Applied only during training across all sources to reduce black-border shortcut reliance.
    """

    def __init__(
        self,
        p: float = 0.25,
        alpha_range: Tuple[float, float] = (0.10, 0.40),
        power_range: Tuple[float, float] = (2.0, 4.0),
    ):
        self.p = p
        self.alpha_range = alpha_range
        self.power_range = power_range

    def apply_with_params(self, img: np.ndarray, alpha: float, power: float) -> np.ndarray:
        h, w = img.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        max_r = np.sqrt(cx * cx + cy * cy) + 1e-6
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max_r
        mask = np.clip(1.0 - alpha * (r ** power), 0.0, 1.0).astype(np.float32)
        out = img.astype(np.float32) * mask[:, :, None]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if random.random() >= self.p:
            return img
        alpha = random.uniform(*self.alpha_range)
        power = random.uniform(*self.power_range)
        return self.apply_with_params(img, alpha=alpha, power=power)


class ImagePipeline:
    """
    Configurable deterministic or stochastic image pipeline returning normalized float32 CHW tensor.
    Levels:
      - AUG0: Resize + Normalize (also used for Validation / Test)
      - AUG1: AUG0 + HFlip(0.5) + VFlip(0.5) + RandomRotate90
      - AUG2: AUG1 + RandomResizedCrop(scale=(0.85, 1.0), ratio=(0.95, 1.05))
      - AUG3: AUG2 + ColorJitter(0.15, 0.15, 0.10, 0.02, p=0.5)
      - AUG4: AUG3 + RandomVignette(p=0.25, alpha=0.1-0.4, power=2-4)
    """

    def __init__(
        self,
        image_size: int = 224,
        level: str = "AUG0",
        resize_mode: str = "R0",
        interp: str = "area",
        pad_mode: str = "reflect",
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
        is_train: bool = False,
        vignette_p: float = 0.25,
    ):
        self.image_size = image_size
        self.level = level if is_train else "AUG0"
        self.resize_mode = resize_mode
        self.interp = interp
        self.pad_mode = pad_mode
        self.mean = mean
        self.std = std
        self.is_train = is_train

        self.rot90 = RandomRotate90()
        self.rrc = transforms.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(0.85, 1.0),
            ratio=(0.95, 1.05),
            interpolation=transforms.InterpolationMode.BICUBIC,
        )
        self.color_jitter = transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02
        )
        self.vignette = RandomVignette(p=vignette_p, alpha_range=(0.10, 0.40), power_range=(2.0, 4.0))
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ])

    def apply_numpy(self, img_rgb: np.ndarray) -> np.ndarray:
        """
        Apply geometric/color/device transforms and return uint8 RGB (size, size, 3).
        IMPORTANT: Always resize to square (size, size) via R0/R1/R2 FIRST so that
        RandomResizedCrop(scale=(0.85, 1.0), ratio=(0.95, 1.05)) has identical valid
        crop geometry across both square (BCN 1024x1024) and non-square (HAM 600x450,
        MSK4 1024x680) images — eliminating asymmetric center-crop fallback.
        """
        img = resize_image(
            img_rgb,
            size=self.image_size,
            mode=self.resize_mode,
            interp=self.interp,
            pad_mode=self.pad_mode,
        )

        if self.level in ("AUG2", "AUG3", "AUG4"):
            img = np.asarray(self.rrc(Image.fromarray(img)))

        if self.level in ("AUG1", "AUG2", "AUG3", "AUG4"):
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :, :])
            img = self.rot90(img)

        if self.level in ("AUG3", "AUG4") and random.random() < 0.5:
            img = np.asarray(self.color_jitter(Image.fromarray(img)))

        if self.level == "AUG4":
            img = self.vignette(img)

        return img

    def __call__(self, img_rgb: np.ndarray) -> torch.Tensor:
        out_u8 = self.apply_numpy(img_rgb)
        return self.to_tensor_norm(Image.fromarray(out_u8))


def build_train_transform(
    image_size: int = 224,
    level: str = "AUG1",
    resize_mode: str = "R0",
    interp: str = "area",
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> ImagePipeline:
    return ImagePipeline(
        image_size=image_size, level=level, resize_mode=resize_mode,
        interp=interp, mean=mean, std=std, is_train=True,
    )


def build_val_transform(
    image_size: int = 224,
    resize_mode: str = "R0",
    interp: str = "area",
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> ImagePipeline:
    return ImagePipeline(
        image_size=image_size, level="AUG0", resize_mode=resize_mode,
        interp=interp, mean=mean, std=std, is_train=False,
    )
