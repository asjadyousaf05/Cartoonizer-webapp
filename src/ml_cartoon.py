from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None


@dataclass
class ONNXCartoonizer:
    session: object
    input_name: str
    input_layout: str
    input_size: tuple[int, int] | None

    @classmethod
    def load(cls, model_path: str) -> "ONNXCartoonizer | None":
        if ort is None:
            return None
        if not os.path.exists(model_path):
            return None
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_info = session.get_inputs()[0]
        input_layout = _infer_layout(input_info.shape)
        input_size = _infer_size(input_info.shape, input_layout)
        return cls(session=session, input_name=input_info.name, input_layout=input_layout, input_size=input_size)

    def run(self, img_bgr: np.ndarray) -> np.ndarray:
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Empty image")
        tensor, orig_size, resized = _preprocess(img_bgr, self.input_layout, self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        output = outputs[0]
        img_rgb = _postprocess(output, self.input_layout)
        if resized != orig_size:
            img_rgb = cv2.resize(img_rgb, orig_size, interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def _infer_layout(shape) -> str:
    if len(shape) == 4 and shape[1] == 3:
        return "NCHW"
    if len(shape) == 4 and shape[3] == 3:
        return "NHWC"
    return "NCHW"


def _infer_size(shape, layout: str) -> tuple[int, int] | None:
    if len(shape) != 4:
        return None
    if layout == "NCHW":
        h, w = shape[2], shape[3]
    else:
        h, w = shape[1], shape[2]
    if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
        return (w, h)
    return None


def _preprocess(
    img_bgr: np.ndarray, layout: str, input_size: tuple[int, int] | None
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    orig_h, orig_w = img_bgr.shape[:2]
    target_w, target_h = input_size if input_size else (orig_w, orig_h)
    resized = img_bgr
    if (target_w, target_h) != (orig_w, orig_h):
        resized = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

    img_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = img_rgb.astype(np.float32) / 255.0
    if layout == "NCHW":
        tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return tensor, (orig_w, orig_h), (target_w, target_h)


def _postprocess(output: np.ndarray, layout: str) -> np.ndarray:
    output = np.squeeze(output)
    if output.ndim == 3:
        if output.shape[0] == 3:
            img = np.transpose(output, (1, 2, 0))
        else:
            img = output
    elif output.ndim == 4:
        img = output[0]
        if layout == "NCHW":
            img = np.transpose(img, (1, 2, 0))
    else:
        raise ValueError("Unexpected ONNX output shape")

    img = img.astype(np.float32)
    if img.min() < 0:
        img = (img + 1.0) / 2.0
    if img.max() <= 1.0:
        img = img * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img
