from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .cartoonize import CartoonizeParams
from .utils import ensure_odd


@dataclass
class AutoTuneState:
    ema_alpha: float = 0.4
    values: dict[str, float] = field(default_factory=dict)

    def smooth(self, key: str, value: float) -> float:
        if key not in self.values:
            self.values[key] = float(value)
        else:
            prev = self.values[key]
            self.values[key] = self.ema_alpha * float(value) + (1.0 - self.ema_alpha) * prev
        return self.values[key]

    def reset(self) -> None:
        self.values.clear()


def _estimate_stats(gray: np.ndarray) -> dict:
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    median = float(np.median(gray))
    return {
        "lap_var": lap_var,
        "mean": mean,
        "std": std,
        "median": median,
    }


def auto_tune_params(
    img_bgr: np.ndarray,
    base_params: CartoonizeParams,
    state: AutoTuneState,
) -> tuple[CartoonizeParams, dict]:
    if img_bgr is None or img_bgr.size == 0:
        return base_params, {}

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    stats = _estimate_stats(gray)

    lap_var = stats["lap_var"]
    mean = stats["mean"]
    std = stats["std"]
    median = stats["median"]

    noise_score = min(2.0, lap_var / 300.0)
    contrast_score = std / 64.0
    brightness_score = mean / 255.0

    if base_params.bilateral_d > 0:
        if noise_score < 0.6:
            bilateral_d = 5
        elif noise_score < 1.2:
            bilateral_d = 7
        else:
            bilateral_d = 9
        bilateral_d = int(round(state.smooth("bilateral_d", bilateral_d)))
    else:
        bilateral_d = 0

    if bilateral_d > 0:
        sigma_target = max(base_params.sigma_color, base_params.sigma_space, 10)
        sigma_target += noise_score * 20.0
        if contrast_score < 0.6:
            sigma_target += 10.0
        if brightness_score < 0.35:
            sigma_target += 10.0
        sigma_target = float(np.clip(sigma_target, 10, 150))
        sigma_color = int(round(state.smooth("sigma_color", sigma_target)))
        sigma_space = int(round(state.smooth("sigma_space", sigma_target)))
    else:
        sigma_color = 0
        sigma_space = 0

    if noise_score < 0.5:
        median_target = 3
    elif noise_score < 1.0:
        median_target = 5
    else:
        median_target = 7
    median_target = ensure_odd(int(round(state.smooth("median_ksize", median_target))))

    if base_params.edge_mode == "Canny":
        sigma = 0.33
        if contrast_score < 0.6:
            sigma = 0.4
        lower = max(0, int((1.0 - sigma) * median))
        upper = min(255, int((1.0 + sigma) * median))
        if brightness_score < 0.3:
            lower = int(lower * 0.9)
            upper = int(upper * 0.9)
        lower = int(round(state.smooth("canny_thresh1", lower)))
        upper = int(round(state.smooth("canny_thresh2", max(upper, lower + 1))))
    else:
        lower = base_params.canny_thresh1
        upper = base_params.canny_thresh2

    tuned = replace(
        base_params,
        bilateral_d=max(0, int(bilateral_d)),
        sigma_color=max(0, int(sigma_color)),
        sigma_space=max(0, int(sigma_space)),
        median_ksize=median_target,
        canny_thresh1=max(0, min(int(lower), 255)),
        canny_thresh2=max(0, min(int(upper), 255)),
    )

    details = {
        "bilateral_d": tuned.bilateral_d,
        "sigma_color": tuned.sigma_color,
        "sigma_space": tuned.sigma_space,
        "median_ksize": tuned.median_ksize,
        "canny_thresh1": tuned.canny_thresh1,
        "canny_thresh2": tuned.canny_thresh2,
        "lap_var": round(lap_var, 2),
        "mean": round(mean, 2),
        "std": round(std, 2),
    }

    return tuned, details
