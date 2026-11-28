import os
import httpx
from fastapi import FastAPI, Request
from google import genai

BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Ты полезный, живой и лаконичный ИИ-помощник в Telegram. Отвечай по делу и дружелюбно.",
)

client = genai.Client(api_key=GEMINI_API_KEY)
app = FastAPI()


async def send_telegram_message(chat_id: int, text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    # Telegram не любит сообщения длиннее ~4096 символов
    for i in range(0, len(text), 4000):
        chunk = text[i : i + 4000]
        async with httpx.AsyncClient(timeout=30.0) as http:
            await http.post(url, json={"chat_id": chat_id, "text": chunk})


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
            "Привет! Я твой личный ИИ-помощник. Напиши любой вопрос или задачу.",
        )
        return {"ok": True}

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=text,
            config={"system_instruction": SYSTEM_PROMPT},
        )
        reply = response.text or "Не удалось сформировать ответ."
    except Exception as e:
        reply = f"Ошибка при обращении к модели: {e}"

    await send_telegram_message(chat_id, reply)
    return {"ok": True}
  
