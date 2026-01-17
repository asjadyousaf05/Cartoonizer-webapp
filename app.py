from __future__ import annotations

import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st

from src.cartoonize import SliderSettings, cartoonize_frame
from src.metrics import mse, psnr
from src.presets import DEFAULT_PRESET, get_preset, preset_names
from src.utils import ALLOWED_IMAGE_EXTS, ALLOWED_VIDEO_EXTS, RollingFPS, save_uploaded_file
from src.video import process_video

WEBRTC_AVAILABLE = False
try:
    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    import av

    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False


st.set_page_config(page_title="Real-Time Cartoonizer WebApp", layout="wide")
st.title("Real-Time Cartoonizer WebApp")


def apply_preset_defaults(name: str) -> None:
    preset = get_preset(name)
    st.session_state["smoothing"] = 50
    st.session_state["edge_strength"] = 50
    st.session_state["color_flatness"] = 50
    st.session_state["edge_thickness"] = int(preset["edge_thickness"])
    st.session_state["saturation"] = 100
    st.session_state["film_grain"] = int(preset.get("grain", 0))
    st.session_state["warm_cool"] = int(preset.get("tone", 0))
    st.session_state["resolution_scale"] = float(preset.get("scale", 0.75))


def init_state() -> None:
    if "initialized" not in st.session_state:
        st.session_state["filter_style"] = DEFAULT_PRESET
        apply_preset_defaults(DEFAULT_PRESET)
        st.session_state["fast_preview"] = True
        st.session_state["initialized"] = True


def on_filter_change() -> None:
    apply_preset_defaults(st.session_state["filter_style"])


def current_sliders() -> SliderSettings:
    return SliderSettings(
        smoothing=int(st.session_state["smoothing"]),
        edge_strength=int(st.session_state["edge_strength"]),
        color_flatness=int(st.session_state["color_flatness"]),
        edge_thickness=int(st.session_state["edge_thickness"]),
        saturation=int(st.session_state["saturation"]),
        film_grain=int(st.session_state["film_grain"]),
        tone=int(st.session_state["warm_cool"]),
    )


def overlay_stats(frame_bgr: np.ndarray, fps: float, frame_ms: float) -> np.ndarray:
    text = f"FPS: {fps:.1f} | {frame_ms:.1f} ms"
    cv2.putText(
        frame_bgr,
        text,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        text,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


init_state()

with st.sidebar:
    st.header("Filter Controls")
    st.selectbox(
        "Filter Style",
        preset_names(),
        index=preset_names().index(st.session_state["filter_style"]),
        key="filter_style",
        on_change=on_filter_change,
    )
    if st.button("Reset to preset defaults"):
        apply_preset_defaults(st.session_state["filter_style"])

    st.slider("Smoothing", 0, 100, key="smoothing")
    st.slider("Edge Strength", 0, 100, key="edge_strength")
    st.slider("Color Flatness", 0, 100, key="color_flatness")
    st.slider("Edge Thickness", 1, 5, key="edge_thickness")
    st.slider("Saturation (%)", 0, 200, key="saturation")
    st.slider("Film Grain", 0, 100, key="film_grain")
    st.slider("Warm/Cool Tone", -50, 50, key="warm_cool")
    st.select_slider(
        "Resolution Scale",
        options=[0.5, 0.75, 1.0],
        key="resolution_scale",
    )
    st.checkbox("Fast Preview (webcam)", key="fast_preview")
    st.caption("Resolution scale applies to image, video, and webcam processing.")

preset = get_preset(st.session_state["filter_style"])
sliders = current_sliders()
scale = float(st.session_state["resolution_scale"])
fast_preview = bool(st.session_state.get("fast_preview", True))

image_tab, video_tab, webcam_tab = st.tabs(["Image", "Video", "Webcam"])

with image_tab:
    st.subheader("Image Cartoonizer")
    uploaded = st.file_uploader("Upload JPG or PNG", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload an image to get started.")
    elif uploaded.size == 0:
        st.error("Uploaded image is empty.")
    elif not any(uploaded.name.lower().endswith(ext) for ext in ALLOWED_IMAGE_EXTS):
        st.error("Unsupported image type.")
    else:
        data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None:
            st.error("Failed to decode image.")
        else:
            start = time.perf_counter()
            try:
                cartoon = cartoonize_frame(
                    img_bgr,
                    preset,
                    sliders,
                    resolution_scale=scale,
                    fast_preview=False,
                )
            except Exception as exc:
                st.error(f"Cartoonization failed: {exc}")
                cartoon = None

            if cartoon is not None:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                col1, col2 = st.columns(2)
                col1.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Original")
                col2.image(cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB), caption="Cartoon")

                st.caption(f"Frame time: {elapsed_ms:.1f} ms")

                ok, encoded = cv2.imencode(".png", cartoon)
                if ok:
                    filename = f"{os.path.splitext(uploaded.name)[0]}_cartoon.png"
                    st.download_button(
                        "Download cartoon image",
                        data=encoded.tobytes(),
                        file_name=filename,
                        mime="image/png",
                    )

                with st.expander("Metrics (optional)"):
                    st.write(f"PSNR: {psnr(img_bgr, cartoon):.2f}")
                    st.write(f"MSE: {mse(img_bgr, cartoon):.2f}")

with video_tab:
    st.subheader("Video Cartoonizer")
    uploaded = st.file_uploader("Upload MP4", type=["mp4"], key="video_uploader")
    if uploaded is None:
        st.info("Upload a video to get started.")
    elif uploaded.size == 0:
        st.error("Uploaded video is empty.")
    elif not any(uploaded.name.lower().endswith(ext) for ext in ALLOWED_VIDEO_EXTS):
        st.error("Unsupported video type.")
    else:
        use_original_fps = st.checkbox("Use original FPS", value=True)
        output_fps = None
        if not use_original_fps:
            output_fps = st.number_input(
                "Output FPS", min_value=1, max_value=60, value=24
            )

        if st.button("Process video"):
            input_path = save_uploaded_file(uploaded, ".mp4")
            output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            progress = st.progress(0)

            def update_progress(value: float) -> None:
                progress.progress(int(value * 100))

            def frame_processor(frame: np.ndarray, _index: int) -> np.ndarray:
                return cartoonize_frame(
                    frame,
                    preset,
                    sliders,
                    resolution_scale=scale,
                    fast_preview=False,
                )

            with st.spinner("Processing video. This may take a while..."):
                try:
                    stats = process_video(
                        input_path,
                        output_path,
                        frame_processor,
                        output_fps=output_fps,
                        scale=1.0,
                        progress_callback=update_progress,
                    )
                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")
                else:
                    progress.progress(100)
                    with open(output_path, "rb") as handle:
                        video_bytes = handle.read()

                    st.video(video_bytes)
                    filename = f"{os.path.splitext(uploaded.name)[0]}_cartoon.mp4"
                    st.download_button(
                        "Download cartoon video",
                        data=video_bytes,
                        file_name=filename,
                        mime="video/mp4",
                    )

                    st.caption(
                        f"Frames: {stats['frames']} | Avg frame time: {stats['avg_frame_ms']:.1f} ms"
                        if stats["avg_frame_ms"] is not None
                        else f"Frames: {stats['frames']}"
                    )

                    with st.expander("Metrics (optional)"):
                        if stats["avg_psnr"] is not None:
                            st.write(f"Avg PSNR: {stats['avg_psnr']:.2f}")
                        if stats["avg_mse"] is not None:
                            st.write(f"Avg MSE: {stats['avg_mse']:.2f}")

with webcam_tab:
    st.subheader("Webcam Cartoonizer")
    st.caption("Recommended: 640x480 capture with 0.75 scale for smooth performance.")

    if WEBRTC_AVAILABLE:
        st.caption("Using streamlit-webrtc for live video.")

        class CartoonVideoProcessor(VideoProcessorBase):
            def __init__(self, preset, sliders, scale, fast_preview) -> None:
                self.preset = preset
                self.sliders = sliders
                self.scale = scale
                self.fast_preview = fast_preview
                self.fps_meter = RollingFPS(window=30)
                self.current_fps = 0.0
                self.last_latency_ms = 0.0

            def update_settings(self, preset, sliders, scale, fast_preview) -> None:
                self.preset = preset
                self.sliders = sliders
                self.scale = scale
                self.fast_preview = fast_preview

            def recv(self, frame):
                start = time.perf_counter()
                img = frame.to_ndarray(format="bgr24")
                if img is None or img.size == 0:
                    return frame

                try:
                    cartoon = cartoonize_frame(
                        img,
                        self.preset,
                        self.sliders,
                        resolution_scale=self.scale,
                        fast_preview=self.fast_preview,
                    )
                except Exception:
                    cartoon = img

                elapsed_ms = (time.perf_counter() - start) * 1000.0
                self.current_fps = self.fps_meter.update()
                self.last_latency_ms = elapsed_ms

                cartoon = overlay_stats(cartoon, self.current_fps, self.last_latency_ms)
                return av.VideoFrame.from_ndarray(cartoon, format="bgr24")

        webrtc_ctx = webrtc_streamer(
            key="cartoonizer",
            video_processor_factory=lambda: CartoonVideoProcessor(
                preset,
                sliders,
                scale,
                fast_preview,
            ),
            media_stream_constraints={
                "video": {"width": 640, "height": 480},
                "audio": False,
            },
        )

        if webrtc_ctx.video_processor:
            webrtc_ctx.video_processor.update_settings(
                preset,
                sliders,
                scale,
                fast_preview,
            )
            stats_cols = st.columns(2)
            stats_cols[0].metric(
                "FPS", f"{webrtc_ctx.video_processor.current_fps:.1f}"
            )
            stats_cols[1].metric(
                "Frame time (ms)", f"{webrtc_ctx.video_processor.last_latency_ms:.1f}"
            )
    else:
        st.warning("streamlit-webrtc is not available. Falling back to OpenCV capture.")
        max_frames = st.slider("Frames per run", 30, 300, 120, 10)
        if st.button("Start capture"):
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                st.error("Failed to open webcam.")
            else:
                fps_meter = RollingFPS(window=30)
                placeholder = st.empty()
                metrics_box = st.empty()

                for _ in range(max_frames):
                    ret, frame = cap.read()
                    if not ret:
                        break

                    start = time.perf_counter()
                    try:
                        cartoon = cartoonize_frame(
                            frame,
                            preset,
                            sliders,
                            resolution_scale=scale,
                            fast_preview=bool(st.session_state.get("fast_preview", True)),
                        )
                    except Exception:
                        cartoon = frame

                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    fps_val = fps_meter.update()
                    cartoon = overlay_stats(cartoon, fps_val, elapsed_ms)

                    placeholder.image(cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB))
                    metrics_box.markdown(
                        f"FPS: {fps_val:.1f} | Frame time (ms): {elapsed_ms:.1f}"
                    )

                cap.release()
