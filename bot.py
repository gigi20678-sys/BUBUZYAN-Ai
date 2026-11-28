import asyncio
import base64
import os
import httpx
from fastapi import FastAPI, Request
from google import genai
from google.genai import types

BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()

GEMINI_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-2.5-flash",
    ).split(",")
    if m.strip()
]

GROQ_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GROQ_MODELS",
        "llama-3.1-8b-instant,llama-3.3-70b-versatile",
    ).split(",")
    if m.strip()
]

GROQ_VISION_MODEL = os.environ.get(
    "GROQ_VISION_MODEL",
    "meta-llama/llama-4-scout-17b-16e-instruct",
).strip()

OPENROUTER_MODELS = [
    m.strip()
    for m in os.environ.get(
        "OPENROUTER_MODELS",
        "openrouter/free,google/gemma-3-27b-it:free",
    ).split(",")
    if m.strip()
]

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Ты быстрый, живой и лаконичный ИИ-помощник в Telegram. Отвечай по делу и коротко, если не просят подробно.",
)

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
app = FastAPI()


async def send_chat_action(chat_id: int, action: str = "typing") -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendChatAction"
    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            await http.post(url, json={"chat_id": chat_id, "action": action})
    except Exception:
        pass


async def send_telegram_message(chat_id: int, text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        chunk = text[i : i + 4000]
        try:
            async with httpx.AsyncClient(timeout=15.0) as http:
                resp = await http.post(url, json={"chat_id": chat_id, "text": chunk})
                print(f"[TG] sendMessage status={resp.status_code} chat_id={chat_id}")
        except Exception as e:
            print(f"[TG] sendMessage error: {e}")


async def download_telegram_photo(file_id: str) -> tuple[bytes, str] | None:
    get_file_url = f"https://api.telegram.org/bot{BOT_TOKEN}/getFile"
    try:
        async with httpx.AsyncClient(timeout=15.0) as http:
            info_resp = await http.get(get_file_url, params={"file_id": file_id})
            info = info_resp.json()
            if not info.get("ok"):
                return None
            file_path = info["result"]["file_path"]
            mime_type = "image/png" if file_path.lower().endswith(".png") else "image/jpeg"
            download_url = f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}"
            file_resp = await http.get(download_url)
            if file_resp.status_code == 200:
                return file_resp.content, mime_type
    except Exception as e:
        print(f"[TG] download photo error: {e}")
    return None


async def ask_gemini(
    prompt: str, image_bytes: bytes | None = None, mime_type: str = "image/jpeg"
) -> str | None:
    if not gemini_client:
        return None

    contents: list | str = prompt
    if image_bytes:
        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ]

    for idx, model in enumerate(GEMINI_MODELS):
        attempts = 2 if idx == 0 else 1
        for attempt in range(attempts):
            try:
                response = gemini_client.models.generate_content(
                    model=model,
                    contents=contents,
                    config={
                        "system_instruction": SYSTEM_PROMPT,
                        "max_output_tokens": 900,
                    },
                )
                if response.text and response.text.strip():
                    print(f"[AI] Answered by Gemini model={model}")
                    return response.text.strip()
            except Exception as e:
                print(f"[AI] Gemini {model} attempt {attempt + 1} error: {e}")
                err = str(e)
                if ("503" in err or "UNAVAILABLE" in err or "429" in err) and attempt + 1 < attempts:
                    await asyncio.sleep(0.4)
                    continue
                break
    return None


async def ask_groq_vision(prompt: str, image_bytes: bytes, mime_type: str) -> str | None:
    if not GROQ_API_KEY or not GROQ_VISION_MODEL:
        return None
    b64 = base64.b64encode(image_bytes).decode
