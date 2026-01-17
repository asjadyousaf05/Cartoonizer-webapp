from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .effects import (
    add_grain,
    adjust_saturation,
    apply_clahe,
    apply_colormap,
    duotone,
    glow,
    halftone,
    posterize,
    sepia,
    sharpen,
    vignette,
    warm_cool_tone,
    pixelate,
)
from .utils import clamp, ensure_odd


@dataclass
class PipelineSettings:
    smooth_factor: float
    edge_factor: float
    flatness: float
    quantize_levels: int
    edge_thickness: int
    saturation: float
    film_grain: int
    tone: int


def _smooth_color(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    method = preset.get("smoothing_method", "bilateral")
    if fast_preview and method in {"bilateral", "stylization", "mean_shift"}:
        method = "median"

    if method == "bilateral":
        sigma_color = preset.get("sigma_color", 70) * settings.smooth_factor
        sigma_space = preset.get("sigma_space", 70) * settings.smooth_factor
        sigma_color = int(clamp(sigma_color, 20, 180))
        sigma_space = int(clamp(sigma_space, 20, 180))
        return cv2.bilateralFilter(img_bgr, 7, sigma_color, sigma_space)

    if method == "median":
        ksize = ensure_odd(int(round(preset.get("median_ksize", 5) * settings.smooth_factor)), 3, 11)
        return cv2.medianBlur(img_bgr, ksize)

    if method == "gaussian":
        sigma = float(clamp(preset.get("gaussian_sigma", 1.2) * settings.smooth_factor, 0.5, 3.5))
        return cv2.GaussianBlur(img_bgr, (0, 0), sigma)

    if method == "mean_shift":
        sp = int(clamp(preset.get("mean_shift_sp", 8) * settings.smooth_factor, 4, 20))
        sr = int(clamp(preset.get("mean_shift_sr", 20) * settings.smooth_factor, 8, 40))
        return cv2.pyrMeanShiftFiltering(img_bgr, sp, sr)

    if method == "stylization":
        sigma_s = int(clamp(preset.get("stylize_sigma_s", 60) * settings.smooth_factor, 20, 120))
        sigma_r = float(clamp(preset.get("stylize_sigma_r", 0.45) * settings.smooth_factor, 0.2, 0.8))
        try:
            return cv2.stylization(img_bgr, sigma_s=sigma_s, sigma_r=sigma_r)
        except Exception:
            return cv2.bilateralFilter(img_bgr, 7, sigma_s, sigma_s)

    return img_bgr


def _xdog_edges(gray: np.ndarray, preset: dict, settings: PipelineSettings) -> np.ndarray:
    sigma = float(clamp(preset.get("xdog_sigma", 0.8) * settings.smooth_factor, 0.3, 2.0))
    k = float(clamp(preset.get("xdog_k", 1.6), 1.2, 2.2))
    epsilon = float(clamp(preset.get("xdog_epsilon", 8) / settings.edge_factor, 2, 20))
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigma * k)
    dog = cv2.subtract(g1, g2)
    dog = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX)
    _, edges = cv2.threshold(dog, epsilon, 255, cv2.THRESH_BINARY)
    return edges.astype(np.uint8)


def _edge_masks(gray: np.ndarray, preset: dict, settings: PipelineSettings) -> tuple[np.ndarray, np.ndarray]:
    method = preset.get("edge_method", "adaptive")

    if method == "none":
        edges_white = np.zeros_like(gray)
        return np.full_like(gray, 255), edges_white

    if method == "canny":
        sigma = float(preset.get("canny_sigma", 0.33))
        median_val = float(np.median(gray))
        lower = (1.0 - sigma) * median_val
        upper = (1.0 + sigma) * median_val
        factor = clamp(1.0 - (settings.edge_factor - 1.0) * 0.5, 0.5, 1.3)
        lower = int(clamp(lower * factor, 0, 255))
        upper = int(clamp(upper * factor, lower + 1, 255))
        edges_white = cv2.Canny(gray, lower, upper)
    elif method == "laplacian":
        lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        abs_lap = cv2.convertScaleAbs(lap)
        thresh = int(clamp(preset.get("laplacian_thresh", 18) / settings.edge_factor, 5, 80))
        _, edges_white = cv2.threshold(abs_lap, thresh, 255, cv2.THRESH_BINARY)
    elif method == "xdog":
        edges_white = _xdog_edges(gray, preset, settings)
    else:
        block_size = ensure_odd(int(preset.get("adaptive_block_size", 9)), 3, 21)
        base_c = float(preset.get("adaptive_C", 2))
        c = float(clamp(base_c + (settings.edge_factor - 1.0) * 4.0, 1, 9))
        edges_mask = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c,
        )
        edges_white = cv2.bitwise_not(edges_mask)

    if settings.edge_thickness > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (settings.edge_thickness, settings.edge_thickness)
        )
        edges_white = cv2.dilate(edges_white, kernel, iterations=1)

    mask_white = cv2.bitwise_not(edges_white)
    return mask_white, edges_white


def _apply_color_process(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings) -> np.ndarray:
    out = img_bgr
    for step in preset.get("color_process", []):
        if step == "posterize":
            out = posterize(out, settings.quantize_levels)
        elif step == "clahe":
            out = apply_clahe(out, clip_limit=2.2)
        elif step == "saturate":
            out = adjust_saturation(out, settings.saturation)
        elif step == "sepia":
            out = sepia(out)
        elif step == "duotone":
            colors = preset.get("duotone_colors", [(0, 0, 0), (255, 255, 255)])
            out = duotone(out, colors[0], colors[1])
        elif step == "desaturate":
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return out


def _apply_post_effects(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings) -> np.ndarray:
    out = img_bgr
    if settings.tone != 0:
        out = warm_cool_tone(out, settings.tone)

    if settings.film_grain > 0:
        out = add_grain(out, settings.film_grain)

    if "vignette" in preset.get("extras", []):
        out = vignette(out, strength=0.45)

    if "sharpen" in preset.get("extras", []):
        out = sharpen(out, amount=0.45)

    return out


def _overlay_edges(base: np.ndarray, mask_white: np.ndarray) -> np.ndarray:
    return cv2.bitwise_and(base, base, mask=mask_white)


def pipeline_cartoon(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)
    base = _apply_color_process(base, preset, settings)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_soft(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)
    base = _apply_color_process(base, preset, settings)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, edges_white = _edge_masks(gray, preset, settings)
    edges_soft = cv2.GaussianBlur(edges_white, (0, 0), 1.2)
    edges_soft = cv2.cvtColor(edges_soft, cv2.COLOR_GRAY2BGR)
    out = _overlay_edges(base, mask_white)
    out = cv2.addWeighted(out, 1.0, edges_soft, 0.15, 0)
    return _apply_post_effects(out, preset, settings)


def pipeline_comic(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = apply_clahe(base, clip_limit=2.6)
    base = adjust_saturation(base, settings.saturation)
    base = _apply_color_process(base, preset, settings)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    out = _apply_post_effects(out, preset, settings)
    return out


def pipeline_sketch(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    mask_white, _ = _edge_masks(blur, preset, settings)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_charcoal(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    mask_white, _ = _edge_masks(blur, preset, settings)
    base = cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR)
    base = cv2.convertScaleAbs(base, alpha=0.9, beta=-5)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_ink_wash(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 2.2)
    block_size = ensure_odd(int(preset.get("adaptive_block_size", 11)), 3, 21)
    c = int(clamp(preset.get("adaptive_C", 4) + (settings.edge_factor - 1.0) * 3, 1, 9))
    ink = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
    out = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
    return _apply_post_effects(out, preset, settings)


def pipeline_watercolor(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, edges_white = _edge_masks(gray, preset, settings)
    edges_light = cv2.cvtColor(edges_white, cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(base, 0.95, edges_light, 0.05, 0)
    return _apply_post_effects(out, preset, settings)


def pipeline_oil(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)
    base = _apply_color_process(base, preset, settings)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    out = _apply_post_effects(out, preset, settings)
    return out


def pipeline_neon(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)
    base = cv2.convertScaleAbs(base, alpha=0.8, beta=0)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, edges_white = _edge_masks(gray, preset, settings)
    edges_color = apply_colormap(edges_white, preset.get("colormap", "TURBO"))
    edges_glow = glow(edges_color, strength=0.9)
    out = cv2.addWeighted(base, 0.6, edges_glow, 1.0, 0)
    return _apply_post_effects(out, preset, settings)


def pipeline_poster(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)
    base = _apply_color_process(base, preset, settings)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_duotone(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = _apply_color_process(base, preset, settings)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_sepia(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = _apply_color_process(base, preset, settings)
    return _apply_post_effects(base, preset, settings)


def pipeline_cyberpunk(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, edges_white = _edge_masks(gray, preset, settings)
    edges_color = apply_colormap(edges_white, preset.get("colormap", "COOL"))
    edges_glow = glow(edges_color, strength=0.9)
    out = cv2.addWeighted(base, 0.7, edges_glow, 1.0, 0)
    return _apply_post_effects(out, preset, settings)


def pipeline_pixel(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    pixel_size = int(clamp(preset.get("pixel_size", 10) * settings.smooth_factor, 4, 24))
    base = pixelate(img_bgr, pixel_size=pixel_size)
    base = adjust_saturation(base, settings.saturation)
    base = _apply_color_process(base, preset, settings)
    return _apply_post_effects(base, preset, settings)


def pipeline_outline(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    return cv2.cvtColor(mask_white, cv2.COLOR_GRAY2BGR)


def pipeline_hdr(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = apply_clahe(base, clip_limit=2.4)
    base = adjust_saturation(base, settings.saturation)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_manga(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = halftone(img_bgr, scale=6)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_white, _ = _edge_masks(gray, preset, settings)
    out = _overlay_edges(base, mask_white)
    return _apply_post_effects(out, preset, settings)


def pipeline_edge_glow(img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool) -> np.ndarray:
    base = _smooth_color(img_bgr, preset, settings, fast_preview)
    base = adjust_saturation(base, settings.saturation)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, edges_white = _edge_masks(gray, preset, settings)
    glow_layer = cv2.GaussianBlur(edges_white, (0, 0), 3)
    glow_layer = cv2.cvtColor(glow_layer, cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(base, 1.0, glow_layer, 0.7, 0)
    return _apply_post_effects(out, preset, settings)


def apply_pipeline(
    img_bgr: np.ndarray, preset: dict, settings: PipelineSettings, fast_preview: bool = False
) -> np.ndarray:
    pipeline = preset.get("pipeline", "cartoon")

    if pipeline == "comic":
        return pipeline_comic(img_bgr, preset, settings, fast_preview)
    if pipeline == "soft":
        return pipeline_soft(img_bgr, preset, settings, fast_preview)
    if pipeline == "sketch":
        return pipeline_sketch(img_bgr, preset, settings, fast_preview)
    if pipeline == "charcoal":
        return pipeline_charcoal(img_bgr, preset, settings, fast_preview)
    if pipeline == "ink_wash":
        return pipeline_ink_wash(img_bgr, preset, settings, fast_preview)
    if pipeline == "watercolor":
        return pipeline_watercolor(img_bgr, preset, settings, fast_preview)
    if pipeline == "oil":
        return pipeline_oil(img_bgr, preset, settings, fast_preview)
    if pipeline == "neon":
        return pipeline_neon(img_bgr, preset, settings, fast_preview)
    if pipeline == "poster":
        return pipeline_poster(img_bgr, preset, settings, fast_preview)
    if pipeline == "duotone":
        return pipeline_duotone(img_bgr, preset, settings, fast_preview)
    if pipeline == "sepia":
        return pipeline_sepia(img_bgr, preset, settings, fast_preview)
    if pipeline == "cyberpunk":
        return pipeline_cyberpunk(img_bgr, preset, settings, fast_preview)
    if pipeline == "pixel":
        return pipeline_pixel(img_bgr, preset, settings, fast_preview)
    if pipeline == "outline":
        return pipeline_outline(img_bgr, preset, settings, fast_preview)
    if pipeline == "hdr":
        return pipeline_hdr(img_bgr, preset, settings, fast_preview)
    if pipeline == "manga":
        return pipeline_manga(img_bgr, preset, settings, fast_preview)
    if pipeline == "edge_glow":
        return pipeline_edge_glow(img_bgr, preset, settings, fast_preview)

    return pipeline_cartoon(img_bgr, preset, settings, fast_preview)
