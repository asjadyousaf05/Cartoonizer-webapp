from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pipelines import PipelineSettings, apply_pipeline
from .presets import get_preset
from .utils import clamp


@dataclass
class SliderSettings:
    smoothing: int
    edge_strength: int
    color_flatness: int
    edge_thickness: int
    saturation: int
    film_grain: int
    tone: int


def _resolve_preset(preset_or_name) -> dict:
    if isinstance(preset_or_name, str):
        return get_preset(preset_or_name)
    return dict(preset_or_name)


def _derive_settings(preset: dict, sliders: SliderSettings) -> PipelineSettings:
    smooth_factor = clamp(0.5 + sliders.smoothing / 100.0, 0.3, 1.8)
    edge_factor = clamp(0.5 + sliders.edge_strength / 100.0, 0.3, 1.8)

    flatness = clamp(
        preset.get("base_flatness", 0) + (sliders.color_flatness - 50) * 1.2,
        0,
        100,
    )
    quantize_levels = int(round(np.interp(flatness, [0, 100], [32, 6])))

    saturation = clamp(
        preset.get("saturation", 1.0) * (sliders.saturation / 100.0), 0.0, 2.0
    )

    edge_thickness = int(clamp(sliders.edge_thickness, 1, 5))
    film_grain = int(clamp(sliders.film_grain, 0, 100))
    tone = int(clamp(sliders.tone, -50, 50))

    return PipelineSettings(
        smooth_factor=smooth_factor,
        edge_factor=edge_factor,
        flatness=flatness,
        quantize_levels=quantize_levels,
        edge_thickness=edge_thickness,
        saturation=float(saturation),
        film_grain=film_grain,
        tone=tone,
    )


def cartoonize_frame(
    frame_bgr: np.ndarray,
    preset_or_name,
    sliders: SliderSettings,
    resolution_scale: float = 1.0,
    fast_preview: bool = False,
) -> np.ndarray:
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Empty frame")

    preset = _resolve_preset(preset_or_name)
    settings = _derive_settings(preset, sliders)

    scale = float(clamp(resolution_scale, 0.5, 1.0))
    if scale != 1.0:
        h, w = frame_bgr.shape[:2]
        resized = cv2.resize(
            frame_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        output = apply_pipeline(resized, preset, settings, fast_preview=fast_preview)
        return cv2.resize(output, (w, h), interpolation=cv2.INTER_LINEAR)

    return apply_pipeline(frame_bgr, preset, settings, fast_preview=fast_preview)
