"""Navin AI Local Image & Video Studio — Zero External Commercial APIs.

Image Studio:
- Optional bridge to local GPU Diffusers server (NAVIN_GPU_MEDIA_URL) for SDXL/SD photorealism.
- Built-in local procedural Pillow renderer producing crisp 1024x640 PNG art, posters,
  geometric compositions, sunset/mountain landscapes, neural diagrams, and brand cards.

Video Studio:
- Built-in real H.264 `.mp4` video generator using PyAV (`av`) + NumPy + Pillow.
  Produces smooth animated MP4 clips directly playable in HTML5 `<video>` tags!
"""

import base64
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import BASE_DIR, LOCAL_GPU_MEDIA_URL, OUTPUT_IMAGES_DIR, OUTPUT_VIDEOS_DIR

GPU_CONFIG_FILE = BASE_DIR / "server" / "gpu_config.json"


def get_gpu_media_url() -> str:
    if GPU_CONFIG_FILE.exists():
        try:
            data = json.loads(GPU_CONFIG_FILE.read_text(encoding="utf-8"))
            url = (data.get("gpu_media_url") or "").strip().rstrip("/")
            if url:
                return url
        except (json.JSONDecodeError, OSError):
            pass
    return (LOCAL_GPU_MEDIA_URL or "").strip().rstrip("/")


def set_gpu_media_url(url: str) -> str:
    clean = (url or "").strip().rstrip("/")
    GPU_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    GPU_CONFIG_FILE.write_text(json.dumps({"gpu_media_url": clean}, indent=2), encoding="utf-8")
    return clean


def check_gpu_media_health(url: str | None = None) -> dict:
    target = (url if url is not None else get_gpu_media_url()).strip().rstrip("/")
    if not target:
        return {"connected": False, "url": "", "gpu": None, "model": None}
    try:
        req = urllib.request.Request(f"{target}/health", method="GET")
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "connected": bool(data.get("status") == "ok"),
                "url": target,
                "cuda": data.get("cuda", False),
                "gpu": data.get("gpu"),
                "model": data.get("model"),
                "model_loaded": data.get("model_loaded", False),
            }
    except Exception as exc:
        return {"connected": False, "url": target, "error": str(exc)}


PALETTES = {
    "amber": [(18, 22, 20), (42, 34, 24), (232, 168, 56), (246, 232, 198)],
    "emerald": [(12, 24, 21), (20, 62, 49), (47, 179, 128), (225, 246, 236)],
    "sunset": [(22, 16, 30), (146, 56, 48), (232, 134, 58), (255, 228, 176)],
    "ocean": [(10, 18, 28), (18, 58, 82), (59, 163, 196), (220, 242, 250)],
    "minimal": [(244, 242, 236), (218, 214, 204), (36, 42, 38), (204, 118, 52)],
}


def _seed_from_prompt(prompt: str) -> int:
    return int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_regular_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_gradient(width: int, height: int, c1: Tuple[int, int, int], c2: Tuple[int, int, int], angle: float = 0.25) -> np.ndarray:
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    t = np.clip(y * (1 - angle) + x * angle, 0.0, 1.0)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for ch in range(3):
        arr[:, :, ch] = (c1[ch] * (1.0 - t) + c2[ch] * t).astype(np.uint8)
    return arr


def _try_gpu_image(prompt: str, width: int, height: int) -> bytes | None:
    gpu_url = get_gpu_media_url()
    if not gpu_url:
        return None
    try:
        payload = json.dumps({"prompt": prompt, "width": width, "height": height}).encode("utf-8")
        req = urllib.request.Request(
            f"{gpu_url}/generate-image",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            b64 = data.get("image_base64")
            if b64:
                return base64.b64decode(b64)
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    return None


def generate_local_image(prompt: str, style: str = "landscape", palette: str = "amber") -> dict:
    width, height = 1024, 640
    fname = f"navin_img_{int(time.time())}_{abs(_seed_from_prompt(prompt)) % 9999}.png"
    out_path = OUTPUT_IMAGES_DIR / fname

    # Optional real GPU diffusion backend if user connected Google Colab / local GPU
    gpu_bytes = _try_gpu_image(prompt, 768, 512)
    if gpu_bytes:
        out_path.write_bytes(gpu_bytes)
        with Image.open(out_path) as im:
            w, h = im.size
        return {
            "url": f"/outputs/images/{fname}",
            "filename": fname,
            "engine": "colab-gpu-diffusers (SDXL-Turbo)",
            "width": w,
            "height": h,
            "prompt": prompt,
            "external_api_used": False,
        }

    rng = np.random.default_rng(_seed_from_prompt(prompt + style + palette))
    cols = PALETTES.get(palette, PALETTES["amber"])
    bg_arr = _make_gradient(width, height, cols[0], cols[1], angle=0.22)
    img = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if style == "landscape":
        # Subtle stars behind the moon/sun
        for _ in range(70):
            sx = int(rng.integers(0, width))
            sy = int(rng.integers(0, int(height * 0.55)))
            sr = int(rng.integers(1, 3))
            draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(*cols[3], int(rng.integers(90, 210))))

        # Glowing sun / moon orb
        cx = int(width * rng.uniform(0.32, 0.72))
        cy = int(height * rng.uniform(0.24, 0.42))
        r = int(rng.uniform(75, 115))
        glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse((cx - r * 2, cy - r * 2, cx + r * 2, cy + r * 2), fill=(*cols[2], 95))
        glow = glow.filter(ImageFilter.GaussianBlur(48))
        img = Image.alpha_composite(img, glow)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*cols[3], 240))

        # Layered mountain silhouettes
        for layer_idx in range(4):
            base_y = int(height * (0.48 + layer_idx * 0.11))
            pts = [(0, height)]
            amp = 85 - layer_idx * 16
            phase = rng.uniform(0, 6.28)
            freq = 0.005 + layer_idx * 0.0018
            for x in range(0, width + 32, 24):
                y = base_y + int(
                    math.sin(x * freq + phase) * amp
                    + math.cos(x * freq * 2.3 + phase * 1.7) * (amp * 0.35)
                )
                pts.append((x, y))
            pts.append((width, height))
            blend = layer_idx / 4.0
            shade = tuple(int(cols[1][i] * (1 - blend) + cols[0][i] * blend) for i in range(3))
            draw.polygon(pts, fill=(*shade, 255))

    elif style == "neural":
        # Stylized neural network visualization
        layers = [4, 6, 7, 5, 3]
        xs = np.linspace(140, width - 140, len(layers)).astype(int)
        node_coords = []
        for lx, count in zip(xs, layers):
            ys = np.linspace(110, height - 150, count).astype(int)
            node_coords.append([(int(lx), int(y)) for y in ys])

        for i in range(len(node_coords) - 1):
            for (x1, y1) in node_coords[i]:
                for (x2, y2) in node_coords[i + 1]:
                    alpha = int(rng.integers(45, 130))
                    draw.line((x1, y1, x2, y2), fill=(*cols[2], alpha), width=2)

        for layer in node_coords:
            for (nx, ny) in layer:
                draw.ellipse((nx - 22, ny - 22, nx + 22, ny + 22), fill=(*cols[2], 65))
                draw.ellipse((nx - 12, ny - 12, nx + 12, ny + 12), fill=(*cols[3], 245))
                draw.ellipse((nx - 6, ny - 6, nx + 6, ny + 6), fill=(*cols[2], 255))

    else:
        # Editorial abstract poster / geometric artwork
        for i in range(10):
            x1 = int(rng.integers(-80, width - 100))
            y1 = int(rng.integers(-80, height - 120))
            size = int(rng.integers(140, 380))
            color = cols[2] if i % 2 == 0 else cols[3]
            alpha = int(rng.integers(32, 95))
            if i % 3 == 0:
                draw.ellipse((x1, y1, x1 + size, y1 + size), fill=(*color, alpha))
            else:
                draw.rounded_rectangle(
                    (x1, y1, x1 + size, y1 + int(size * 0.72)),
                    radius=28,
                    outline=(*color, alpha + 50),
                    width=4,
                    fill=(*color, alpha // 2),
                )

    img = Image.alpha_composite(img, overlay)

    # Subtle typographic footer bar
    bar = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bar)
    bd.rectangle((0, height - 108, width, height), fill=(*cols[0], 195))
    title_font = _load_font(28)
    sub_font = _load_regular_font(16)
    display_prompt = prompt.strip()[:56] + ("..." if len(prompt.strip()) > 56 else "")
    bd.text((40, height - 86), display_prompt or "Navin AI Artwork", font=title_font, fill=(*cols[3], 255))
    bd.text(
        (40, height - 46),
        f"NAVIN AI IMAGE STUDIO  •  {style.upper()}  •  1024×640 PNG  •  ZERO EXTERNAL API",
        font=sub_font,
        fill=(*cols[2], 240),
    )
    img = Image.alpha_composite(img, bar).convert("RGB")
    img.save(out_path, format="PNG", optimize=True)

    return {
        "url": f"/outputs/images/{fname}",
        "filename": fname,
        "engine": "navin-local-pillow-renderer (CPU procedural art)",
        "note": "Real high-res diffusion (SDXL/SD) requires a GPU worker; run gpu_setup/gpu_media_pipeline.py on Colab/local GPU and set NAVIN_GPU_MEDIA_URL.",
        "width": width,
        "height": height,
        "prompt": prompt,
        "external_api_used": False,
    }


def generate_local_video(
    prompt: str,
    palette: str = "amber",
    duration_sec: int = 4,
    fps: int = 24,
) -> dict:
    """Renders a genuine playable H.264 MP4 animation using PyAV (`av`) — zero external API."""
    import av

    width, height = 640, 360
    duration_sec = max(2, min(int(duration_sec), 8))
    fps = max(12, min(int(fps), 30))
    total_frames = duration_sec * fps
    cols = PALETTES.get(palette, PALETTES["amber"])
    rng = np.random.default_rng(_seed_from_prompt(prompt + palette))

    fname = f"navin_vid_{int(time.time())}_{abs(_seed_from_prompt(prompt)) % 9999}.mp4"
    out_path = OUTPUT_VIDEOS_DIR / fname

    # Pre-generate orbiting particle specs
    num_particles = 28
    px_base = rng.uniform(0.08, 0.92, num_particles)
    py_base = rng.uniform(0.15, 0.82, num_particles)
    p_radius = rng.integers(3, 14, num_particles)
    p_speed = rng.uniform(0.5, 2.0, num_particles)
    p_phase = rng.uniform(0, 2 * math.pi, num_particles)

    title_font = _load_font(28)
    sub_font = _load_regular_font(15)
    headline = prompt.strip()[:34] + ("..." if len(prompt.strip()) > 34 else "")
    if not headline:
        headline = "Navin AI Motion Studio"

    base_bg = _make_gradient(width, height, cols[0], cols[1], angle=0.3)

    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "ultrafast"}

    try:
        for i in range(total_frames):
            t = i / total_frames
            angle = t * 2 * math.pi

            frame_img = Image.fromarray(base_bg, mode="RGB").convert("RGBA")
            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)

            # Animated audio-like harmonic waves across the center
            for wave_idx in range(3):
                pts = []
                amp = 26 + wave_idx * 14
                freq = 0.012 + wave_idx * 0.004
                for x in range(0, width + 16, 12):
                    y = int(
                        height * 0.52
                        + math.sin(x * freq + angle * (wave_idx + 1)) * amp
                        * (0.65 + 0.35 * math.sin(angle * 2 + wave_idx))
                    )
                    pts.append((x, y))
                color = cols[2] if wave_idx == 0 else cols[3]
                d.line(pts, fill=(*color, 180 - wave_idx * 45), width=4 - wave_idx)

            # Drifting bokeh particles
            for k in range(num_particles):
                cx = int((px_base[k] + 0.04 * math.sin(angle * p_speed[k] + p_phase[k])) * width)
                cy = int((py_base[k] + 0.06 * math.cos(angle * p_speed[k] + p_phase[k])) * height)
                r = int(p_radius[k])
                c = cols[2] if k % 2 == 0 else cols[3]
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*c, 85))

            # Animated title card fade-in
            alpha = int(min(1.0, i / 14.0) * 255)
            d.rounded_rectangle((46, 42, width - 46, 118), radius=14, fill=(*cols[0], 185), outline=(*cols[2], 140), width=2)
            d.text((68, 56), headline, font=title_font, fill=(*cols[3], alpha))
            d.text((68, 90), "NAVIN AI VIDEO STUDIO  •  LOCAL H.264 MP4", font=sub_font, fill=(*cols[2], alpha))

            # Bottom progress bar
            prog_w = int((width - 92) * (i + 1) / total_frames)
            d.rounded_rectangle((46, height - 30, width - 46, height - 22), radius=4, fill=(*cols[3], 50))
            d.rounded_rectangle((46, height - 30, 46 + prog_w, height - 22), radius=4, fill=(*cols[2], 240))

            rgb = np.array(Image.alpha_composite(frame_img, ov).convert("RGB"))
            av_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    size_kb = round(out_path.stat().st_size / 1024, 1)
    return {
        "url": f"/outputs/videos/{fname}",
        "filename": fname,
        "engine": "navin-local-pyav-h264 (CPU motion renderer)",
        "note": "Real photorealistic text-to-video (CogVideoX / AnimateDiff) requires a GPU worker.",
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
        "fps": fps,
        "size_kb": size_kb,
        "prompt": prompt,
        "external_api_used": False,
    }
