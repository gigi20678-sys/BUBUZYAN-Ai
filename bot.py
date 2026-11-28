import asyncio
import os
import httpx
from fastapi import FastAPI, Request
from google import genai

BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-3.8-flash")
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "gemini-3.5-flash-lite")
SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Ты полезный, живой и лаконичный ИИ-помощник в Telegram. Отвечай по делу и дружелюбно.",
)

client = genai.Client(api_key=GEMINI_API_KEY)
app = FastAPI()


async def send_telegram_message(chat_id: int, text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        chunk = text[i : i + 4000]
        async with httpx.AsyncClient(timeout=30.0) as http:
            await http.post(url, json={"chat_id": chat_id, "text": chunk})


async def ask_gemini(prompt: str) -> str:
    models_to_try = [MODEL_NAME]
    if FALLBACK_MODEL and FALLBACK_MODEL not in models_to_try:
        models_to_try.append(FALLBACK_MODEL)

    last_error = None
    for model in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={"system_instruction": SYSTEM_PROMPT},
                )
                if response.text:
                    return response.text
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                break

    return f"Серверы модели сейчас перегружены, попробуй ещё раз через пару секунд. ({last_error})"


@app.get("/")
async def healthcheck():
    return {"status": "ok"}


@app.post("/webhook")
async def telegram_webhook(request: Request):
    data = await request.json()
    message = data.get("message") or data.get("edited_message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    text = message.get("text")

    if not text:
        await send_telegram_message(chat_id, "Пока понимаю только текстовые сообщения.")
        return {"ok": True}

    if text == "/start":
        await send_telegram_message(
            chat_id,
            "Привет! Я твой личный ИИ-помощник. Напиши любой вопрос или задачу и я попытаюсь найти ответ.",
        )
        return {"ok": True}

    reply = await ask_gemini(text)
    await send_telegram_message(chat_id, reply)
    return {"ok": True}
                
