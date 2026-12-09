
import base64
import io
import hmac
import secrets
import time

from pathlib import Path
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile
)

from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field
from groq import Groq

from app.config import settings
from app.agent import graph


ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Medical Agent Educational API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Conversation-ID"
    ]
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static"
)


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=4000
    )

    history: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=10
    )

    image_data: str | None = None


SESSION_COOKIE = "__Host-medguide_session"
SESSION_DURATION = 30 * 24 * 60 * 60
SESSION_HEADER = "X-MedGuide-Session"


def is_api_token(authorization: str | None) -> bool:
    return bool(settings.api_token) and secrets.compare_digest(
        (authorization or "").encode(), f"Bearer {settings.api_token}".encode()
    )


def session_signature(payload: str) -> str:
    return hmac.digest(
        settings.api_token.encode(),
        f"medguide-browser-session-v1:{payload}".encode(),
        "sha256",
    ).hex()


def valid_browser_session(request: Request) -> bool:
    # This header cannot be set by a cross-origin web form. CORS does not allow it.
    if request.headers.get(SESSION_HEADER) != "1":
        return False
    cookie = request.cookies.get(SESSION_COOKIE, "")
    if len(cookie) > 160 or not cookie.isascii():
        return False
    try:
        payload, signature = cookie.rsplit(".", 1)
        expiry, nonce = payload.split(".", 1)
        return bool(nonce) and int(expiry) > time.time() and secrets.compare_digest(
            signature, session_signature(payload)
        )
    except ValueError:
        return False


def auth(request: Request, authorization: str | None):
    if settings.api_token and not (
        is_api_token(authorization) or valid_browser_session(request)
    ):
        raise HTTPException(401, "Invalid API token")


@app.post("/api/session", status_code=204)
def remember_browser(
    request: Request,
    authorization: str | None = Header(default=None),
):
    if request.headers.get(SESSION_HEADER) != "1" or not is_api_token(authorization):
        raise HTTPException(401, "Invalid API token")
    payload = f"{int(time.time()) + SESSION_DURATION}.{secrets.token_urlsafe(24)}"
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.set_cookie(
        SESSION_COOKIE, f"{payload}.{session_signature(payload)}",
        max_age=SESSION_DURATION, path="/", secure=True, httponly=True,
        samesite="strict",
    )
    return response


@app.delete("/api/session", status_code=204)
def forget_browser(request: Request):
    if request.headers.get(SESSION_HEADER) != "1":
        raise HTTPException(403, "Browser request header required")
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(
        SESSION_COOKIE, path="/", secure=True, httponly=True, samesite="strict"
    )
    return response


def inspect_image(data):
    if not data:
        return ""

    if not settings.groq_vision_model:
        raise HTTPException(
            status_code=503,
            detail="Image analysis is not configured."
        )

    try:
        header, payload = data.split(",", 1)

        mime = header.split(";")[0].split(":")[1]

        raw = base64.b64decode(
            payload,
            validate=True
        )

        if mime not in (
            "image/jpeg",
            "image/png",
            "image/webp"
        ) or len(raw) > 5_000_000:
            raise ValueError("Invalid image format or size")

    except (ValueError, IndexError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    client = Groq(
        api_key=settings.groq_api_key,
        timeout=45
    )

    result = client.chat.completions.create(
        model=settings.groq_vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe only objectively visible "
                            "features. Do not diagnose or "
                            "estimate medical severity."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data}
                    }
                ]
            }
        ],
        max_completion_tokens=300
    )

    return result.choices[0].message.content or ""


@app.get("/chat", response_class=HTMLResponse)
@app.get("/", response_class=HTMLResponse)
def home():
    return (
        ROOT / "templates" / "index.html"
    ).read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "configured": bool(
            settings.groq_api_key
            and settings.pinecone_api_key
        ),
        "tavily": bool(settings.tavily_api_key),
        "vision": bool(settings.groq_vision_model)
    }


@app.post("/api/chat")
def chat(
    request: Request,
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )
):
    auth(request, authorization)

    if not settings.groq_api_key or not settings.pinecone_api_key:
        raise HTTPException(
            503,
            "Set GROQ_API_KEY and PINECONE_API_KEY"
        )

    history = [
        x for x in payload.history
        if x.get("role") in ("user", "assistant")
        and isinstance(x.get("content"), str)
    ][:10]

    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        observation = inspect_image(
            payload.image_data
        )

        state = graph.invoke(
            {
                "question": payload.message,
                "history": history,
                "image_description": observation,
                "kb": [],
                "web": [],
                "answer": "",
                "route": ""
            },
            config=config
        )

        return {
            "answer": state["answer"],
            "sources": [
                {
                    "type": "pdf",
                    "page": x["page"],
                    "score": x["score"]
                }
                for x in state["kb"]
            ] + [
                {
                    "type": "web",
                    "url": x["url"],
                    "title": x["title"]
                }
                for x in state["web"]
            ],
            "tools": ["pinecone"] + (
                ["tavily"] if state["web"] else []
            ) + (
                ["vision"] if observation else []
            ),
            "conversation_id": thread_id
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            "Chat error:",
            type(exc).__name__,
            flush=True
        )

        raise HTTPException(
            502,
            "AI service failed. Check server configuration."
        )


@app.post("/api/transcribe")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None)
):
    auth(request, authorization)

    data = await file.read(10_000_001)

    if len(data) > 10_000_000:
        raise HTTPException(
            413,
            "Audio exceeds 10 MB"
        )

    try:
        client = Groq(
            api_key=settings.groq_api_key
        )

        result = client.audio.transcriptions.create(
            model=settings.groq_audio_model,
            file=(
                file.filename or "voice.webm",
                data
            )
        )

        return {"text": result.text}

    except Exception:
        raise HTTPException(
            502,
            "Speech transcription unavailable"
        )


@app.post("/api/speak")
def speak(
    request: Request,
    payload: dict,
    authorization: str | None = Header(default=None)
):
    auth(request, authorization)

    raise HTTPException(
        503,
        "Server speech synthesis is disabled."
    )
