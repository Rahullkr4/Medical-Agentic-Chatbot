
import base64
import io
import secrets

from pathlib import Path
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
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


def auth(authorization):
    if settings.api_token:
        if not secrets.compare_digest(
            authorization or "",
            f"Bearer {settings.api_token}"
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid API token"
            )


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
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )
):
    auth(authorization)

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
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None)
):
    auth(authorization)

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
    payload: dict,
    authorization: str | None = Header(default=None)
):
    auth(authorization)

    raise HTTPException(
        503,
        "Server speech synthesis is disabled."
    )
