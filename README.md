# Navin AI — Self-Hosted Multilingual AI Platform (Zero External Paid APIs)

Navin AI implements all **10 steps** of the custom AI development pipeline from scratch in Python + PyTorch + FastAPI + Vanilla Web UI:

1. **AI Objective (`config.py`)** — Hindi, English, and Hinglish assistant with unlimited self-hosted API.
2. **Training Data Collection (`data/collect_data.py`)** — Starter multilingual corpus & SFT pairs. Drop your own `.txt` or `.jsonl` files in `data/raw/`.
3. **Data Cleaning & Custom Tokenizer (`data/clean_data.py`, `tokenizer/bpe_tokenizer.py`)** — Unicode NFC normalization (Devanagari-safe), deduplication, and custom UTF-8 Byte-Level BPE tokenizer from scratch.
4. **Model Architecture (`model/navin_gpt.py`)** — Modern GPT-style Transformer (`RMSNorm`, `SwiGLU`, Causal Self-Attention, weight tying) built 100% from scratch in PyTorch.
5. **GPU Setup (`gpu_setup/`)** — Auto-detects CUDA / MPS / CPU, includes ready-to-run `Navin_AI_Colab_GPU.ipynb` for free T4/P100 training and `gpu_media_pipeline.py` for open-source local SDXL image generation.
6. **Pre-training (`training/pretrain.py`)** — Warmup + cosine LR decay training loop with loss logging.
7. **Fine-tuning (`training/finetune_sft.py`)** — Supervised Instruction Fine-Tuning (`<USER>` / `<NAVIN>` chat pairs).
8. **Testing & Evaluation (`eval/evaluate.py`)** — Validation loss, perplexity, and multilingual prompt samples.
9. **Self-Hosted Server & Unlimited API (`server/app.py`, `server/api_keys.py`)** — FastAPI server with OpenAI-compatible `/v1/chat/completions`, API key generator, zero token limits.
10. **Web UI (`static/`)** — Chat, Coding Helper, Study Tutor, Website Builder, Image Studio (PNG), Video Studio (H.264 MP4), Extra Tools, API Portal, and 10-Step Pipeline Dashboard.

## Run Locally

```bash
chmod +x run.sh
./run.sh
```

Then open `http://localhost:8000`.

## Scale Up to Larger Models (Zero Paid APIs)

- **Train a larger NavinGPT:** Run `gpu_setup/Navin_AI_Colab_GPU.ipynb` on Google Colab / Kaggle free GPU and download `navin_sft.pt` + `navin_bpe.json`.
- **ChatGPT-class local offline replies:** Install Ollama locally with an open-source model (e.g., `qwen2.5:7b` or `llama3.1:8b`) and set `NAVIN_OLLAMA_MODEL=qwen2.5:7b`. Navin AI routes requests to it locally with zero external paid APIs.
- **Photorealistic SDXL Images on GPU:** Run `gpu_setup/gpu_media_pipeline.py` on a CUDA GPU and set `NAVIN_GPU_MEDIA_URL=http://<gpu-host>:8001`.
