from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def connection_status() -> dict:
    api_key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", "")
    return {
        "configured": bool(api_key),
        "model": model,
        "mode": "Online" if api_key else "Offline",
    }


def validate_model() -> dict:
    status = connection_status()
    if not status["configured"]:
        return {"status": "offline", "model": status["model"], "detail": "No API key configured"}
    try:
        from google import genai
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model=status["model"],
            contents="Reply with exactly: OK",
        )
        text = getattr(response, "text", "") or ""
        return {"status": "online", "model": status["model"], "detail": text[:200]}
    except Exception as exc:
        return {"status": "error", "model": status["model"], "detail": str(exc)}
