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

GEMINI_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-2.5-flash,gemini-2.5-flash-lite",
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

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Ты быстрый, живой и лаконичный ИИ-помощник в Telegram. Отвечай по делу и коротко, если не просят подробно. Если нужна актуальная информация — опирайся на поиск и не выдумывай факты.",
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


async def answer_inline_query(
    inline_query_id: str, title: str, message_text: str, description: str = ""
) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/answerInlineQuery"
    payload = {
        "inline_query_id": inline_query_id,
        "cache_time": 1,
        "results": [
            {
                "type": "article",
                "id": "1",
                "title": title[:120],
                "description": description[:200],
                "input_message_content": {
                    "message_text": message_text[:4000],
                },
            }
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=12.0) as http:
            resp = await http.post(url, json=payload)
            print(f"[INLINE] answerInlineQuery status={resp.status_code}")
    except Exception as e:
        print(f"[INLINE] answerInlineQuery error: {e}")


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
            download_url =
