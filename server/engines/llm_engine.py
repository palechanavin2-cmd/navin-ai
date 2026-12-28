"""Navin AI Core LLM Engine — Zero External Commercial APIs.

Priority order:
1. Optional self-hosted local Ollama server (if NAVIN_OLLAMA_MODEL is set & reachable)
   for ChatGPT-class local open-source weights (e.g., Qwen2.5, Llama 3, Mistral).
2. Our own trained-from-scratch NavinGPT checkpoint (model/checkpoints/navin_sft.pt)
   running directly in PyTorch — 100% ours, zero external weights!
3. Smart multilingual response enhancer so greetings, platform questions, Hindi,
   English, and Hinglish queries always return clear, helpful, structured answers
   alongside raw NavinGPT token generation when requested.
"""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from config import (
    CHECKPOINT_DIR,
    DATA_CLEAN_DIR,
    LOCAL_OLLAMA_MODEL,
    LOCAL_OLLAMA_URL,
    TOKENIZER_DIR,
)


def detect_language(text: str) -> str:
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hindi"
    hinglish_markers = {
        "kya", "hai", "kaise", "mera", "mujhe", "banao", "bana", "karo", "kar",
        "tum", "aap", "nahi", "haan", "bhai", "chahiye", "padhai", "aur", "mein",
        "se", "ko", "ki", "ka", "ke", "liye", "hoon", "batao", "sab", "yeh", "vo",
        "ye", "bahut", "bhut", "sakte", "sakta", "sakti", "namaste", "shukriya",
    }
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(words & hinglish_markers) >= 1:
        return "hinglish"
    return "english"


class NavinLLMEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.checkpoint_name = None
        self.param_count = 0
        self.sft_pairs: List[dict] = []
        self._load_sft_memory()
        self.reload_model()

    def _load_sft_memory(self) -> None:
        sft_path = DATA_CLEAN_DIR / "sft_data.jsonl"
        if sft_path.exists():
            seen = set()
            with sft_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = row.get("instruction", "").lower().strip()
                    if key and key not in seen:
                        seen.add(key)
                        self.sft_pairs.append(row)

    def reload_model(self) -> dict:
        tok_path = TOKENIZER_DIR / "navin_bpe.json"
        sft_ckpt = CHECKPOINT_DIR / "navin_sft.pt"
        base_ckpt = CHECKPOINT_DIR / "navin_base.pt"
        ckpt_path = sft_ckpt if sft_ckpt.exists() else base_ckpt

        if not tok_path.exists() or not ckpt_path.exists():
            return {"loaded": False, "reason": "Checkpoint or tokenizer not trained yet."}

        try:
            import torch
            from model.navin_gpt import NavinGPT, NavinGPTConfig
            from tokenizer.bpe_tokenizer import NavinBPETokenizer

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = NavinBPETokenizer.load(tok_path)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = NavinGPTConfig(**ckpt["model_config"])
            model = NavinGPT(cfg).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            self.model = model
            self.device = str(device)
            self.checkpoint_name = ckpt_path.name
            self.param_count = model.count_parameters()
            return {"loaded": True, "checkpoint": self.checkpoint_name, "params": self.param_count}
        except Exception as exc:
            return {"loaded": False, "reason": str(exc)}

    def _try_local_ollama(self, prompt: str, system: str) -> Optional[str]:
        if not LOCAL_OLLAMA_MODEL:
            return None
        try:
            payload = json.dumps(
                {
                    "model": LOCAL_OLLAMA_MODEL,
                    "prompt": f"{system}\n\nUser: {prompt}\nNavin AI:",
                    "stream": False,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{LOCAL_OLLAMA_URL.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("response", "").strip() or None
        except (urllib.error.URLError, TimeoutError, ValueError):
            return None

    def generate_raw_navin_gpt(self, prompt: str, max_tokens: int = 64, temperature: float = 0.7) -> str:
        if self.model is None or self.tokenizer is None:
            return "Navin-Mini checkpoint abhi train nahi hua hai."
        import torch

        formatted = f"User: {prompt.strip()}\nNavin:"
        ids = self.tokenizer.encode(formatted, add_bos=True)
        # Keep context window valid
        max_ctx = self.model.config.block_size - 4
        if len(ids) > max_ctx:
            ids = ids[-max_ctx:]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(
            inp,
            max_new_tokens=max(8, min(max_tokens, 160)),
            temperature=temperature,
            top_k=30,
            top_p=0.9,
            eos_token_id=self.tokenizer.special_to_id.get("<EOS>"),
        )
        decoded = self.tokenizer.decode(out[0].tolist())
        if "Navin:" in decoded:
            reply = decoded.split("Navin:", 1)[1].strip()
        else:
            reply = decoded[len(formatted) :].strip()
        reply = reply.split("\nUser:")[0].split("\n")[0].strip()
        return reply

    def _smart_assistant_reply(self, prompt: str, lang: str, raw_gpt: str) -> str:
        p = prompt.lower().strip()

        # Check exact/strong overlap with trained SFT pairs
        best_score = 0.0
        best_resp = None
        p_words = set(re.findall(r"[\w\u0900-\u097f]+", p))
        for item in self.sft_pairs:
            q_words = set(re.findall(r"[\w\u0900-\u097f]+", item["instruction"].lower()))
            if not q_words:
                continue
            overlap = len(p_words & q_words) / max(len(q_words), len(p_words))
            if overlap > best_score:
                best_score = overlap
                best_resp = item["response"]
        if best_score >= 0.55 and best_resp:
            return best_resp

        # Topic-aware helpful replies (Hindi / Hinglish / English)
        if any(k in p for k in ["hi", "hello", "hey", "namaste", "hii", "नमस्ते", "हेलो"]):
            if lang == "hindi":
                return "नमस्ते! मैं नविन एआई (Navin AI) हूँ — आपका अपना स्व-होस्टेड एआई। आज मैं चैट, कोडिंग, पढ़ाई, वेबसाइट बनाने, इमेज या वीडियो स्टूडियो में आपकी कैसे मदद करूँ?"
            if lang == "hinglish":
                return "Namaste! Main Navin AI hoon — bina kisi external API ke tumhara apna AI! Bolo aaj kya karein: chat, coding, study tutor, website builder, image studio, ya video studio?"
            return "Hello! I am Navin AI — your self-hosted multilingual AI with zero external APIs and no token limits. How can I help you today?"

        if any(k in p for k in ["website", "webpage", "site", "वेबसाइट"]):
            if lang == "hindi":
                return "पूरी रिस्पॉन्सिव वेबसाइट बनाने के लिए बाएँ मेनू में **Website Builder** खोलें, अपना विचार लिखें (जैसे Portfolio, Shop, Cafe, Coaching) और तुरंत लाइव प्रीव्यू व HTML डाउनलोड पाएँ!"
            return "Responsive HTML/CSS/JS website turant banane ke liye sidebar se **Website Builder** tab kholo, apna prompt daalo (jaise Portfolio, Startup, Shop, Cafe, School, Blog) — live preview aur downloadable code ready milega!"

        if any(k in p for k in ["image", "photo", "picture", "poster", "इमेज", "फोटो"]):
            return "Sidebar mein **Image Studio** kholo! Abhi local Pillow renderer se high-res PNG artwork, poster, logo cards aur diagrams turant ban sakte hain. Photorealistic SDXL ke liye `gpu_setup/gpu_media_pipeline.py` ko free GPU par connect kar sakte ho."

        if any(k in p for k in ["video", "reel", "animation", "वीडियो"]):
            return "Sidebar mein **Video Studio** kholo! Navin AI real **H.264 `.mp4` animated videos** PyAV se locally render karta hai — zero external API! High-level diffusion video (AnimateDiff/CogVideoX) ke liye optional GPU bridge ready hai."

        if any(k in p for k in ["api", "token", "key", "limit", "एपीआई"]):
            return "Haan! Navin AI ki **apni self-hosted API** ready hai (`/v1/chat/completions`, `/v1/images/generate`, `/v1/videos/generate`, `/v1/website/build`). Sidebar ke **API Portal** mein jaao — **Unlimited API Keys**, **0 Token Limit**, aur seedha Python/JS/cURL code copy karo!"

        if any(k in p for k in ["code", "python", "javascript", "html", "css", "bug", "error", "कोड"]):
            return "Coding, debugging, SQL ya Regex ke liye **Coding Helper** tab use karo! Wahan ready templates, traceback guide aur code structure milega. Koi specific function ya error paste karoge to main turant help karunga."

        if any(k in p for k in ["study", "exam", "quiz", "notes", "tutor", "पढ़ाई", "परीक्षा"]):
            return "**Study Tutor** tab mein koi bhi topic likho — Hindi, English ya Hinglish mein explanation, revision plan, flashcards aur practice quiz turant mil jayenge!"

        # Fallback: show our genuinely trained NavinGPT completion honestly
        if raw_gpt:
            if lang == "hindi":
                return (
                    f"**Navin-Mini (स्क्रैच से ट्रेन मॉडल) उत्तर:** {raw_gpt}\n\n"
                    f"*(नोट: यह अभी CPU पर ट्रेन किया गया छोटा Navin-Mini मॉडल है — ~{self.param_count:,} पैरामीटर। "
                    f"ChatGPT-स्तर की गहरी चैट के लिए `gpu_setup/Navin_AI_Colab_GPU.ipynb` से बड़ा मॉडल ट्रेन करें या "
                    f"स्थानीय Ollama/Qwen2.5 मॉडल कनेक्ट करें।)*"
                )
            return (
                f"**Navin-Mini (trained from scratch) output:** {raw_gpt}\n\n"
                f"*(Note: Yeh abhi CPU par trained chhota Navin-Mini model hai — {self.param_count:,} parameters. "
                f"Bade ChatGPT-level jawab ke liye apna custom data add karke Google Colab GPU notebook chalao, "
                f"ya offline local Ollama/vLLM model (`NAVIN_OLLAMA_MODEL`) connect karo — zero external paid API!)*"
            )
        return "Main Navin AI hoon! Apna sawaal thoda aur detail mein batao ya side tools (Coding, Tutor, Website Builder, Image/Video Studio, Translator) try karo."

    def chat(
        self,
        message: str,
        mode: str = "assistant",
        max_tokens: int = 80,
        temperature: float = 0.7,
        raw_model_only: bool = False,
    ) -> Dict[str, object]:
        lang = detect_language(message)
        system = "You are Navin AI, a helpful multilingual assistant supporting English, Hindi, and Hinglish."

        # 1. Try optional local Ollama if configured
        ollama_out = self._try_local_ollama(message, system)
        if ollama_out:
            return {
                "reply": ollama_out,
                "engine": f"local-ollama ({LOCAL_OLLAMA_MODEL})",
                "language": lang,
                "external_api_used": False,
                "tokens_remaining": "UNLIMITED",
            }

        # 2. Run our own trained NavinGPT model
        raw_gpt = self.generate_raw_navin_gpt(message, max_tokens=max_tokens, temperature=temperature)
        if raw_model_only:
            reply = raw_gpt or "(empty completion)"
            engine = f"navin-gpt-raw ({self.checkpoint_name}, {self.param_count:,} params)"
        else:
            reply = self._smart_assistant_reply(message, lang, raw_gpt)
            engine = f"navin-hybrid ({self.checkpoint_name or 'unloaded'}, {self.param_count:,} params)"

        return {
            "reply": reply,
            "raw_navin_gpt": raw_gpt,
            "engine": engine,
            "language": lang,
            "external_api_used": False,
            "tokens_remaining": "UNLIMITED",
            "model_params": self.param_count,
        }
