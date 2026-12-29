"""Self-Hosted GPU Media Worker for Navin AI (Zero Paid APIs).

Run on Google Colab (Free T4 GPU), Kaggle GPU, or a local NVIDIA GPU PC:
- Real photorealistic AI Image Generation using open-source SDXL-Turbo (diffusers).
- Pipeline is cached globally in VRAM so the 2nd+ image generates in ~1-3 seconds on T4!
- Set NAVIN_GPU_MEDIA_URL (or POST /v1/gpu/connect on Navin AI server) to the public URL.
"""

import base64
import io
import os
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Navin AI — Free GPU Media Worker (SDXL-Turbo)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipe_lock = threading.Lock()
_sdxl_pipe = None
_model_id = os.environ.get("NAVIN_SDXL_MODEL", "stabilityai/sdxl-turbo")


class ImagePromptRequest(BaseModel):
    prompt: str
    width: int = 768
    height: int = 512
    num_inference_steps: int = 4
    seed: Optional[int] = None


def _get_sdxl_pipe():
    global _sdxl_pipe
    if _sdxl_pipe is not None:
        return _sdxl_pipe
    with _pipe_lock:
        if _sdxl_pipe is not None:
            return _sdxl_pipe
        import torch
        from diffusers import AutoPipelineForText2Image

        try:
            os.getcwd()
        except FileNotFoundError:
            os.chdir("/content" if os.path.isdir("/content") else "/tmp")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for SDXL-Turbo image generation.")
        cache_dir = "/content/hf_cache" if os.path.isdir("/content") else "/tmp/hf_cache"
        os.makedirs(cache_dir, exist_ok=True)
        pipe = AutoPipelineForText2Image.from_pretrained(
            _model_id,
            torch_dtype=torch.float16,
            variant="fp16",
            cache_dir=cache_dir,
        ).to("cuda")
        _sdxl_pipe = pipe
        return _sdxl_pipe


@app.get("/health")
def health():
    import torch

    cuda = torch.cuda.is_available()
    return {
        "status": "ok",
        "cuda": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "model": _model_id,
        "model_loaded": _sdxl_pipe is not None,
    }


@app.post("/generate-image")
def generate_image(req: ImagePromptRequest):
    import torch

    try:
        pipe = _get_sdxl_pipe()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    width = max(512, min(int(req.width), 1024))
    height = max(512, min(int(req.height), 1024))
    # Ensure multiples of 8 for diffusion latents
    width = (width // 8) * 8
    height = (height // 8) * 8
    steps = max(1, min(int(req.num_inference_steps), 8))

    generator = None
    if req.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(int(req.seed))

    image = pipe(
        prompt=req.prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=0.0,
        generator=generator,
    ).images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return {
        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "width": width,
        "height": height,
        "model": _model_id,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8001")))
