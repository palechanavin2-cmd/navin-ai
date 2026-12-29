"""Step 9: Navin AI Self-Hosted FastAPI Server & Unlimited API (Zero External APIs)."""

import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from fastapi import Cookie, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import (
    DATA_CLEAN_DIR,
    EVAL_DIR,
    LOCAL_GPU_MEDIA_URL,
    LOCAL_OLLAMA_MODEL,
    NAVIN_AI_META,
    OUTPUT_IMAGES_DIR,
    OUTPUT_VIDEOS_DIR,
    TOKENIZER_DIR,
)
from gpu_setup.check_hardware import check_hardware
from server.api_keys import APIKeyManager
from server.auth import NavinAuthManager, is_smtp_configured
from server.engines.coding_engine import assist_code
from server.engines.extra_tools import run_extra_tool
from server.engines.llm_engine import NavinLLMEngine
from server.engines.media_studio import (
    check_gpu_media_health,
    generate_local_image,
    generate_local_video,
    get_gpu_media_url,
    set_gpu_media_url,
)
from server.engines.tutor_engine import teach_topic
from server.engines.website_builder import build_website

app = FastAPI(
    title="Navin AI — Self-Hosted Unlimited API",
    description="Multilingual AI platform with zero external paid APIs and unlimited local token usage.",
    version=NAVIN_AI_META["version"],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

key_manager = APIKeyManager()
auth_manager = NavinAuthManager()
llm_engine = NavinLLMEngine()


# Static mounts
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs/images", StaticFiles(directory=str(OUTPUT_IMAGES_DIR)), name="images")
app.mount("/outputs/videos", StaticFiles(directory=str(OUTPUT_VIDEOS_DIR)), name="videos")


# ---- Request Schemas ----
class ChatRequest(BaseModel):
    message: str
    mode: str = "assistant"
    max_tokens: int = 80
    temperature: float = 0.7
    raw_model_only: bool = False


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "navin-mini"
    messages: List[OpenAIMessage]
    temperature: float = 0.7
    max_tokens: int = 120


class CodeRequest(BaseModel):
    prompt: str
    language: str = "python"
    task: str = "generate"


class TutorRequest(BaseModel):
    topic: str
    language: str = "hinglish"
    level: str = "beginner"


class WebsiteRequest(BaseModel):
    prompt: str
    brand_name: str = ""
    theme: str = "amber_dark"


class ImageRequest(BaseModel):
    prompt: str
    style: str = "landscape"
    palette: str = "amber"


class VideoRequest(BaseModel):
    prompt: str
    palette: str = "amber"
    duration_sec: int = 4
    fps: int = 24


class ToolRequest(BaseModel):
    tool: str
    text: str
    target_lang: str = "hindi"


class CreateKeyRequest(BaseModel):
    name: str = "My Navin App"
    owner: str = "Developer"


class SignupRequest(BaseModel):
    name: str
    username: str
    email: str
    password: str
    confirm_password: str


class VerifyOTPRequest(BaseModel):
    email: str
    otp: str
    purpose: str = "signup"


class ResendOTPRequest(BaseModel):
    email: str
    purpose: str = "signup"


class LoginRequest(BaseModel):
    identifier: str
    password: str


class ResetPasswordRequest(BaseModel):
    email: str
    otp: str
    new_password: str
    confirm_password: str


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return authorization.strip()


def _read_json_if_exists(path: Path) -> Optional[dict]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


# ---- UI Root ----
@app.get("/")
def serve_home():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico")
def favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#e8a838"/>'
        '<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
        'font-family="sans-serif" font-weight="700" font-size="38" fill="#17120a">N</text></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


# ---- Auth & Gmail OTP Endpoints ----
@app.get("/v1/auth/status")
def auth_status():
    return {
        "smtp_configured": is_smtp_configured(),
        "provider": "Gmail SMTP (smtp.gmail.com:465)" if is_smtp_configured() else "Not configured",
    }


@app.post("/v1/auth/signup")
def auth_signup(req: SignupRequest):
    ok, data = auth_manager.signup(
        name=req.name,
        username=req.username,
        email=req.email,
        password=req.password,
        confirm_password=req.confirm_password,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=data.get("detail", "Signup failed."))
    return data


@app.post("/v1/auth/resend-otp")
def auth_resend_otp(req: ResendOTPRequest):
    ok, data = auth_manager.resend_otp(email=req.email, purpose=req.purpose)
    if not ok:
        raise HTTPException(status_code=400, detail=data.get("detail", "Could not resend OTP."))
    return data


@app.post("/v1/auth/verify-otp")
def auth_verify_otp(req: VerifyOTPRequest, response: Response):
    ok, data = auth_manager.verify_otp(email=req.email, otp_code=req.otp, purpose=req.purpose)
    if not ok:
        raise HTTPException(status_code=400, detail=data.get("detail", "OTP verification failed."))
    if data.get("token"):
        response.set_cookie(
            key="navin_session",
            value=data["token"],
            httponly=True,
            samesite="lax",
            max_age=7 * 24 * 3600,
        )
    return data


@app.post("/v1/auth/login")
def auth_login(req: LoginRequest, response: Response):
    ok, data = auth_manager.login(identifier=req.identifier, password=req.password)
    if not ok:
        if data.get("otp_required"):
            return JSONResponse(status_code=403, content=data)
        raise HTTPException(status_code=401, detail=data.get("detail", "Login failed."))
    response.set_cookie(
        key="navin_session",
        value=data["token"],
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
    )
    return data


@app.post("/v1/auth/forgot-password")
def auth_forgot_password(req: ResendOTPRequest):
    ok, data = auth_manager.resend_otp(email=req.email, purpose="reset")
    if not ok:
        raise HTTPException(status_code=404, detail=data.get("detail", "Account not found."))
    return data


@app.post("/v1/auth/reset-password")
def auth_reset_password(req: ResetPasswordRequest):
    ok, data = auth_manager.reset_password(
        email=req.email,
        otp_code=req.otp,
        new_password=req.new_password,
        confirm_password=req.confirm_password,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=data.get("detail", "Reset failed."))
    return data


@app.get("/v1/auth/me")
def auth_me(
    authorization: Optional[str] = Header(default=None),
    navin_session: Optional[str] = Cookie(default=None),
):
    token = _extract_bearer(authorization) or navin_session
    user = auth_manager.get_session_user(token)
    if not user:
        return {"authenticated": False, "user": None, "smtp_configured": is_smtp_configured()}
    return {"authenticated": True, "user": user, "smtp_configured": is_smtp_configured()}


@app.post("/v1/auth/logout")
def auth_logout(
    response: Response,
    authorization: Optional[str] = Header(default=None),
    navin_session: Optional[str] = Cookie(default=None),
):
    token = _extract_bearer(authorization) or navin_session
    auth_manager.logout(token)
    response.delete_cookie("navin_session")
    return {"logged_out": True}


# ---- Health & Meta ----
@app.get("/v1/health")
def health():
    return {
        "status": "ok",
        "name": NAVIN_AI_META["name"],
        "version": NAVIN_AI_META["version"],
        "external_api_used": False,
        "token_limit": "UNLIMITED",
        "gmail_smtp_configured": is_smtp_configured(),
        "model_loaded": llm_engine.model is not None,
        "checkpoint": llm_engine.checkpoint_name,
        "model_params": llm_engine.param_count,
        "ollama_connected_model": LOCAL_OLLAMA_MODEL or None,
        "gpu_media_url": LOCAL_GPU_MEDIA_URL or None,
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "navin-mini",
                "object": "model",
                "owned_by": "navin-ai-self-hosted",
                "parameters": llm_engine.param_count,
                "token_limit": "UNLIMITED",
                "languages": NAVIN_AI_META["languages"],
            },
            {
                "id": "navin-image-local",
                "object": "model",
                "owned_by": "navin-ai-self-hosted",
                "capability": "PNG image studio (SDXL GPU bridge ready)",
            },
            {
                "id": "navin-video-local",
                "object": "model",
                "owned_by": "navin-ai-self-hosted",
                "capability": "H.264 MP4 motion studio",
            },
        ],
    }


# ---- Chat Endpoints ----
@app.post("/v1/chat")
def navin_chat(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
    # Optional API key tracking — still works seamlessly in UI & unlimited for valid keys
    token = _extract_bearer(authorization)
    if token:
        key_manager.verify_and_record(token)
    return llm_engine.chat(
        message=req.message,
        mode=req.mode,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        raw_model_only=req.raw_model_only,
    )


@app.post("/v1/chat/completions")
def openai_compatible_chat(
    req: OpenAIChatRequest,
    authorization: Optional[str] = Header(default=None),
):
    """OpenAI-style endpoint powered by YOUR own Navin AI — NO token limits, NO paid API."""
    token = _extract_bearer(authorization)
    if token:
        key_entry = key_manager.verify_and_record(token)
        if key_entry is None:
            raise HTTPException(status_code=401, detail="Invalid or revoked Navin AI API key.")

    user_msg = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            user_msg = msg.content
            break
    if not user_msg and req.messages:
        user_msg = req.messages[-1].content

    res = llm_engine.chat(
        message=user_msg,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
    )
    return {
        "id": f"navin-chat-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "engine": res["engine"],
        "token_limit": "UNLIMITED",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": res["reply"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "billing_note": "Self-hosted Navin AI — Unlimited Free Tokens",
        },
    }


# ---- Feature Studios ----
@app.post("/v1/code/assist")
def code_assist_endpoint(req: CodeRequest):
    return assist_code(req.prompt, req.language, req.task)


@app.post("/v1/tutor/explain")
def tutor_endpoint(req: TutorRequest):
    return teach_topic(req.topic, req.language, req.level)


@app.post("/v1/website/build")
def website_endpoint(req: WebsiteRequest):
    return build_website(req.prompt, req.brand_name, req.theme)


class GPUConnectRequest(BaseModel):
    url: str = ""


@app.get("/v1/gpu/status")
def gpu_status():
    return check_gpu_media_health()


@app.post("/v1/gpu/connect")
def gpu_connect(req: GPUConnectRequest):
    clean = (req.url or "").strip().rstrip("/")
    if not clean:
        set_gpu_media_url("")
        return {"connected": False, "url": "", "message": "Colab GPU disconnected. Using local CPU renderer."}
    status = check_gpu_media_health(clean)
    if not status.get("connected"):
        raise HTTPException(
            status_code=400,
            detail=f"Could not reach Colab GPU worker at {clean}/health ({status.get('error', 'unreachable')}).",
        )
    set_gpu_media_url(clean)
    return {**status, "message": "Google Colab GPU connected! SDXL-Turbo real AI images enabled."}


@app.post("/v1/images/generate")
def image_endpoint(req: ImageRequest):
    return generate_local_image(req.prompt, req.style, req.palette)


@app.post("/v1/videos/generate")
def video_endpoint(req: VideoRequest):
    return generate_local_video(req.prompt, req.palette, req.duration_sec, req.fps)


@app.post("/v1/tools/run")
def tool_endpoint(req: ToolRequest):
    return run_extra_tool(req.tool, req.text, req.target_lang)


# ---- Unlimited API Key Portal Endpoints ----
@app.get("/v1/keys")
def get_keys():
    return {"keys": key_manager.list_keys(), "policy": "Unlimited Requests & Unlimited Tokens (Self-Hosted)"}


@app.post("/v1/keys")
def create_key(req: CreateKeyRequest):
    return key_manager.create_key(name=req.name, owner=req.owner)


@app.delete("/v1/keys/{key_id}")
def revoke_key(key_id: str):
    ok = key_manager.revoke_key(key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"revoked": True, "id": key_id}


# ---- 10-Step Pipeline Status & Metrics ----
@app.get("/v1/pipeline/status")
def pipeline_status():
    return {
        "meta": NAVIN_AI_META,
        "hardware": check_hardware(),
        "data_stats": _read_json_if_exists(DATA_CLEAN_DIR / "stats.json"),
        "tokenizer_stats": _read_json_if_exists(TOKENIZER_DIR / "tokenizer_stats.json"),
        "pretrain_log": _read_json_if_exists(EVAL_DIR / "pretrain_log.json"),
        "sft_log": _read_json_if_exists(EVAL_DIR / "sft_log.json"),
        "eval_report": _read_json_if_exists(EVAL_DIR / "eval_report.json"),
    }


@app.get("/v1/gallery")
def list_gallery():
    images = [
        {"filename": p.name, "url": f"/outputs/images/{p.name}"}
        for p in sorted(OUTPUT_IMAGES_DIR.glob("*.png"), reverse=True)[:12]
    ]
    videos = [
        {"filename": p.name, "url": f"/outputs/videos/{p.name}"}
        for p in sorted(OUTPUT_VIDEOS_DIR.glob("*.mp4"), reverse=True)[:8]
    ]
    return {"images": images, "videos": videos}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=False)
