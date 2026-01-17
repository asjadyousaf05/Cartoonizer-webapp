from __future__ import annotations

import cv2
import numpy as np


def posterize(img_bgr: np.ndarray, levels: int) -> np.ndarray:
    levels = int(max(2, min(levels, 64)))
    step = 256.0 / levels
    quantized = np.floor(img_bgr.astype(np.float32) / step) * step + step / 2
    return np.clip(quantized, 0, 255).astype(np.uint8)


def adjust_saturation(img_bgr: np.ndarray, saturation: float) -> np.ndarray:
    if saturation == 1.0:
        return img_bgr
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * saturation, 0, 255).astype(np.uint8)
    merged = cv2.merge([h, s, v])
    return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)


def apply_clahe(img_bgr: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
    l = clahe.apply(l)
    merged = cv2.merge([l, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def sepia(img_bgr: np.ndarray) -> np.ndarray:
    kernel = np.array(
        [[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]],
        dtype=np.float32,
    )
    sepia_img = cv2.transform(img_bgr.astype(np.float32), kernel)
    return np.clip(sepia_img, 0, 255).astype(np.uint8)


def duotone(img_bgr: np.ndarray, color_low, color_high) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    color_low = np.array(color_low, dtype=np.float32)
    color_high = np.array(color_high, dtype=np.float32)
    out = color_low + (color_high - color_low) * gray[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def vignette(img_bgr: np.ndarray, strength: float = 0.4) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    rows, cols = img_bgr.shape[:2]
    kernel_x = cv2.getGaussianKernel(cols, cols * 0.5)
    kernel_y = cv2.getGaussianKernel(rows, rows * 0.5)
    kernel = kernel_y * kernel_x.T
    mask = kernel / kernel.max()
    mask = 1.0 - strength + strength * mask
    vignette_img = img_bgr.astype(np.float32) * mask[..., None]
    return np.clip(vignette_img, 0, 255).astype(np.uint8)


def add_grain(img_bgr: np.ndarray, amount: int = 20) -> np.ndarray:
    amount = int(np.clip(amount, 0, 100))
    if amount == 0:
        return img_bgr
    sigma = amount * 0.6
    noise = np.random.normal(0, sigma, img_bgr.shape).astype(np.float32)
    noisy = img_bgr.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def warm_cool_tone(img_bgr: np.ndarray, tone: int) -> np.ndarray:
    tone = int(np.clip(tone, -50, 50))
    if tone == 0:
        return img_bgr
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 1] = np.clip(lab[:, :, 1] + tone * 0.6, 0, 255)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + tone * 0.8, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def sharpen(img_bgr: np.ndarray, amount: float = 0.4) -> np.ndarray:
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount == 0:
        return img_bgr
    blur = cv2.GaussianBlur(img_bgr, (0, 0), 1.5)
    return cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)


def glow(img_bgr: np.ndarray, strength: float = 0.6) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength == 0:
        return img_bgr
    blur = cv2.GaussianBlur(img_bgr, (0, 0), 6)
    return cv2.addWeighted(img_bgr, 1.0, blur, strength, 0)


def pixelate(img_bgr: np.ndarray, pixel_size: int = 8) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    pixel_size = int(np.clip(pixel_size, 4, 48))
    small_w = max(1, w // pixel_size)
    small_h = max(1, h // pixel_size)
    small = cv2.resize(img_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def halftone(img_bgr: np.ndarray, scale: int = 6) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = int(np.clip(scale, 4, 12))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    _, dots = cv2.threshold(small, 140, 255, cv2.THRESH_BINARY)
    dots = 255 - dots
    dots = cv2.resize(dots, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(dots, cv2.COLOR_GRAY2BGR)


def apply_colormap(gray: np.ndarray, name: str = "TURBO") -> np.ndarray:
    colormap = {
        "TURBO": cv2.COLORMAP_TURBO,
        "COOL": cv2.COLORMAP_COOL,
        "OCEAN": cv2.COLORMAP_OCEAN,
        "MAGMA": cv2.COLORMAP_MAGMA,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "PLASMA": cv2.COLORMAP_PLASMA,
    }.get(name.upper(), cv2.COLORMAP_TURBO)
    return cv2.applyColorMap(gray, colormap)
