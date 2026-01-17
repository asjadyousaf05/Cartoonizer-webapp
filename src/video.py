from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from .metrics import mse, psnr

FrameProcessor = Callable[[np.ndarray, int], np.ndarray]


def process_video(
    input_path: str,
    output_path: str,
    frame_processor: FrameProcessor,
    output_fps: float | None = None,
    scale: float = 1.0,
    progress_callback=None,
    sample_every: int | None = None,
) -> dict:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Failed to open video")

    fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fps_out = float(output_fps or fps_in)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if scale <= 0:
        scale = 1.0
    out_w = max(1, int(width * scale))
    out_h = max(1, int(height * scale))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_out, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise ValueError("Failed to open video writer")

    if sample_every is None:
        sample_every = max(1, total // 10) if total > 0 else 30

    frame_index = 0
    psnrs: list[float] = []
    mses: list[float] = []
    frame_times: list[float] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        start = time.perf_counter()
        cartoon = frame_processor(frame, frame_index)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        frame_times.append(elapsed_ms)

        if cartoon is None or cartoon.size == 0:
            cartoon = frame

        writer.write(cartoon)

        if sample_every and frame_index % sample_every == 0:
            psnrs.append(psnr(frame, cartoon))
            mses.append(mse(frame, cartoon))

        frame_index += 1
        if progress_callback and total > 0:
            progress_callback(min(frame_index / total, 1.0))

    cap.release()
    writer.release()

    avg_psnr = sum(psnrs) / len(psnrs) if psnrs else None
    avg_mse = sum(mses) / len(mses) if mses else None
    avg_frame_ms = sum(frame_times) / len(frame_times) if frame_times else None

    return {
        "frames": frame_index,
        "fps_in": fps_in,
        "fps_out": fps_out,
        "size": (out_w, out_h),
        "avg_psnr": avg_psnr,
        "avg_mse": avg_mse,
        "avg_frame_ms": avg_frame_ms,
        "samples": len(psnrs),
    }
