from __future__ import annotations

import os
import tempfile
import time
from collections import deque

import cv2
import numpy as np

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4"}


def ensure_odd(value: int, min_value: int = 3, max_value: int | None = None) -> int:
    v = max(int(value), min_value)
    if max_value is not None:
        v = min(v, max_value)
    if v % 2 == 0:
        v += 1
    if max_value is not None and v > max_value:
        v = max_value if max_value % 2 == 1 else max_value - 1
    return max(v, min_value)


def save_uploaded_file(uploaded_file, suffix: str) -> str:
    if uploaded_file is None:
        raise ValueError("No file provided")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.flush()
    tmp.close()
    return tmp.name


def allowed_extension(filename: str, allowed: set[str]) -> bool:
    if not filename:
        return False
    _, ext = os.path.splitext(filename)
    return ext.lower() in allowed


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(float(value), max_value))


def scale_image(img_bgr, scale: float):
    if scale <= 0:
        scale = 1.0
    h, w = img_bgr.shape[:2]
    if scale == 1.0:
        return img_bgr, (w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, (w, h)


def adjust_saturation(img_bgr, saturation: float):
    if saturation == 1.0:
        return img_bgr
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype("float32") * saturation, 0, 255).astype("uint8")
    merged = cv2.merge([h, s, v])
    return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)


class RollingFPS:
    def __init__(self, window: int = 30) -> None:
        self.window = max(1, int(window))
        self.times: deque[float] = deque(maxlen=self.window)
        self.last_time: float | None = None

    def update(self) -> float:
        now = time.perf_counter()
        if self.last_time is None:
            self.last_time = now
            return 0.0
        dt = max(1e-6, now - self.last_time)
        self.last_time = now
        self.times.append(dt)
        return self.fps

    @property
    def fps(self) -> float:
        if not self.times:
            return 0.0
        return len(self.times) / sum(self.times)
