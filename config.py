"""Step 1: Navin AI objective, model hyperparameters, and paths configuration."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_CLEAN_DIR = BASE_DIR / "data" / "clean"
TOKENIZER_DIR = BASE_DIR / "tokenizer"
CHECKPOINT_DIR = BASE_DIR / "model" / "checkpoints"
EVAL_DIR = BASE_DIR / "eval"
OUTPUT_IMAGES_DIR = BASE_DIR / "outputs" / "images"
OUTPUT_VIDEOS_DIR = BASE_DIR / "outputs" / "videos"
API_DB_PATH = BASE_DIR / "server" / "navin_api_keys.json"

for d in [
    DATA_RAW_DIR,
    DATA_CLEAN_DIR,
    TOKENIZER_DIR,
    CHECKPOINT_DIR,
    EVAL_DIR,
    OUTPUT_IMAGES_DIR,
    OUTPUT_VIDEOS_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

NAVIN_AI_META = {
    "name": "Navin AI",
    "version": "1.0.0",
    "languages": ["English", "Hindi (हिंदी)", "Hinglish"],
    "external_api_used": False,
    "token_limit": None,  # Unlimited self-hosted usage
    "capabilities": [
        "General Chat Assistant (Hindi / English / Hinglish)",
        "Coding Helper & Debugger",
        "Study Tutor, Notes & Quiz Generator",
        "Website Builder (Live HTML/CSS/JS Preview)",
        "Image Studio (Local PNG Renderer + Optional GPU SD/SDXL Bridge)",
        "Video Studio (Local MP4 H.264 Renderer + Optional GPU Video Bridge)",
        "Translator, Summarizer, Email/Resume & Extra Productivity Tools",
        "Self-Hosted Unlimited API & Key Portal",
    ],
}

# Small CPU-friendly Transformer preset trained directly on this VM
CPU_MINI_CONFIG = {
    "preset_name": "navin-mini-cpu",
    "vocab_size": 1024,
    "block_size": 128,
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "dropout": 0.1,
    "bias": False,
    "batch_size": 16,
    "learning_rate": 3e-3,
    "max_iters": 450,
    "eval_interval": 50,
    "eval_iters": 20,
    "sft_iters": 200,
    "sft_lr": 1e-3,
}

# Larger GPU preset (for Google Colab T4 / Kaggle / Local RTX GPU)
GPU_STANDARD_CONFIG = {
    "preset_name": "navin-base-gpu",
    "vocab_size": 8192,
    "block_size": 512,
    "n_layer": 8,
    "n_head": 8,
    "n_embd": 512,
    "dropout": 0.1,
    "bias": False,
    "batch_size": 32,
    "learning_rate": 6e-4,
    "max_iters": 10000,
    "eval_interval": 250,
    "eval_iters": 40,
    "sft_iters": 3000,
    "sft_lr": 1e-4,
}

# Optional local open-source LLM backend (Ollama / vLLM / llama.cpp)
# Strictly self-hosted — zero external commercial APIs.
LOCAL_OLLAMA_URL = os.environ.get("NAVIN_OLLAMA_URL", "http://127.0.0.1:11434")
LOCAL_OLLAMA_MODEL = os.environ.get("NAVIN_OLLAMA_MODEL", "")

# Optional local GPU media server URL (for Diffusers / Stable Diffusion / Video)
LOCAL_GPU_MEDIA_URL = os.environ.get("NAVIN_GPU_MEDIA_URL", "")
