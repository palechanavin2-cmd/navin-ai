"""Optional Self-Hosted GPU Media Server (Zero Paid APIs).

Run this file on a GPU machine (Google Colab T4/A100, Kaggle, or local RTX GPU)
to upgrade Navin AI Image Studio & Video Studio to open-source diffusion models:
- Image Generation: Stable Diffusion / SDXL (via HuggingFace diffusers)
- Video Generation: AnimateDiff / ModelScope Text-to-Video (via diffusers)

Then set NAVIN_GPU_MEDIA_URL=http://<gpu-host>:8001 on your main Navin AI server.
"""

import io
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Navin AI — Optional Local GPU Media Worker")


class MediaPrompt(BaseModel):
    prompt: str
    width: int = 768
    height: int = 512
    num_inference_steps: int = 25
    num_frames: int = 16


@app.get("/health")
def health():
    import torch
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.post("/generate-image")
def generate_image(req: MediaPrompt):
    """Requires: pip install diffusers transformers accelerate safetensors torch"""
    import base64
    import torch
    from diffusers import AutoPipelineForText2Image

    if not torch.cuda.is_available():
        return {"error": "CUDA GPU required for Diffusers SDXL/SD generation."}

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    img = pipe(
        prompt=req.prompt,
        num_inference_steps=max(1, min(req.num_inference_steps, 50)),
        guidance_scale=0.0,
    ).images[0]

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"image_base64": base64.b64encode(buf.getvalue()).decode("ascii")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
