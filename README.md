# Real-Time Cartoonizer WebApp

A Streamlit photo-editor style app for cartoonizing images, videos, and webcam streams with classic OpenCV filters and intuitive sliders.

## Filter Styles

- Classic Toon: balanced cartoon look with mild posterization.
- Bold Ink Comic: strong edges, thick outlines, punchy contrast.
- Soft Toon: heavy smoothing with soft, gentle edges.
- Pencil Sketch: grayscale sketch with Canny edges.
- Charcoal Sketch: darker strokes with grain and vignette.
- Ink Wash: thresholded ink look with soft blur.
- Watercolor: smooth color blending with minimal edges.
- Oil Paint: stylized painting effect with subtle outlines.
- Neon Edges: glowing edges on darker colors.
- Pop Art Poster: bold posterized colors with outlines.
- Duotone Comic: two-color mapping with comic edges.
- Sepia Vintage: sepia tone with grain and vignette.
- Cyberpunk: cool tone, high saturation, neon edges.
- Pixel Art: chunky pixels with reduced palette.
- Cartoon Outline Only: black outlines on white.
- HDR Pop: boosted contrast + sharpening + outlines.
- Manga ScreenTone: halftone dots with black edges.
- Edge Glow: inverted edges with soft glow.

## How Presets Work

Pick a **Filter Style** preset to set the base look. The sliders then apply offsets on top of that preset so you can fine-tune the result without losing the style.

## Slider Guide

- **Smoothing**: controls smoothing strength (bilateral/gaussian/mean-shift).
- **Edge Strength**: adjusts adaptive C or Canny thresholds.
- **Color Flatness**: controls posterization levels (higher = flatter colors).
- **Edge Thickness**: thickens outlines with morphology.
- **Saturation (%)**: scales color intensity in HSV.
- **Film Grain**: adds controlled noise texture.
- **Warm/Cool Tone**: shifts color temperature (negative = cool, positive = warm).
- **Resolution Scale**: downsamples before processing for speed (0.5, 0.75, 1.0).

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Recommended Real-Time Settings

- Webcam capture at 640x480
- Resolution scale: 0.75
- Enable **Fast Preview** for highest FPS
- Try **Classic Toon**, **Soft Toon**, or **Pixel Art** for smooth performance

## Performance Notes

- Lower resolution scale improves speed, especially for stylization and mean-shift filters.
- Fast Preview swaps heavy smoothing for median blur in webcam mode.
