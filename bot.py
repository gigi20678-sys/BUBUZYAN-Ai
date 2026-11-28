import asyncio
import os
import httpx
from fastapi import FastAPI, Request
from google import genai

BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()

GEMINI_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-2.5-flash,gemini-2.0-flash",
    ).split(",")
    if m.strip()
]

GROQ_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GROQ_MODELS",
        "llama-3.3-70b-versatile,llama-3.1-8b-instant",
    ).split(",")
    if m.strip()
]

OPENROUTER_MODELS = [
    m.strip()
    for m in os.environ.get(
        "OPENROUTER_MODELS",
        "openrouter/free,meta-llama/llama-3.3-70b-instruct:free,google/gemma-3-27b-it:free",
    ).split(",")
    if m.strip()
]

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Ты полезный, живой и лаконичный ИИ-помощник в Telegram. Отвечай по делу и дружелюбно.",
)

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
app = FastAPI()


async def send_telegram_message(chat_id: int, text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        chunk = text[i : i + 4000]
        try:
            async with httpx.AsyncClient(timeout=30.0) as http:
                resp = await http.post(url, json={"chat_id": chat_id, "text": chunk})
                print(f"[TG] sendMessage status={resp.status_code} chat_id={chat_id}")
        except Exception as e:
            print(f"[TG] sendMessage error: {e}")


async def ask_gemini(prompt: str) -> str | None:
    if not gemini_client:
        return None
    for model in GEMINI_MODELS:
        for attempt in range(2):
            try:
                response = gemini_client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={"system_instruction": SYSTEM_PROMPT},
                )
                if response.text and response.text.strip():
                    print(f"[AI] Answered by Gemini model={model}")
                    return response.text.strip()
            except Exception as e:
                print(f"[AI] Gemini {model} attempt {attempt + 1} error: {e}")
                err = str(e)
                if "503" in err or "UNAVAILABLE" in err or "429" in err:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                break
    return None


async def ask_openai_compatible(
    name: str,
    url: str,
    api_key: str,
    models: list[str],
    prompt: str,
    extra_headers: dict | None = None,
) -> str | None:
    if not api_key:
        return None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    async with httpx.AsyncClient(timeout=25.0) as http:
        for model in models:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            }
            for attempt in range(2):
                try:
                    resp = await http.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        choices = data.get("choices") or []
                        if choices:
                            content = (choices[0].get("message") or {}).get("content")
                            if content and content.strip():
                                print(f"[AI] Answered by {name} model={model}")
                                return content.strip()
                    else:
                        print(f"[AI] {name} {model} status={resp.status_code}")
                    if resp.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    break
                except Exception as e:
                    print(f"[AI] {name} {model} error: {e}")
                    await asyncio.sleep(1.0)
                    continue
    return None


async def ask_any_ai(prompt: str) -> str:
    reply = await ask_gemini(prompt)
    if reply:
        return reply

    reply = await ask_openai_compatible(
        name="Groq",
        url="https://api.groq.com/openai/v1/chat/completions",
        api_key=GROQ_API_KEY,
        models=GROQ_MODELS,
        prompt=prompt,
    )
    if reply:
        return reply

    reply = await ask_openai_compatible(
        name="OpenRouter",
        url="https://openrouter.ai/api/v1/chat/completions",
        api_key=OPENROUTER_API_KEY,
        models=OPENROUTER_MODELS,
        prompt=prompt,
        extra_headers={"X-Title": "Telegram AI Bot"},
    )
    if reply:
        return reply

    return "Сейчас все подключённые модели перегружены или не ответили. Попробуй ещё раз через пару секунд."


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
    print(f"[WEBHOOK] chat_id={chat_id} text={text!r}")

    if not text:
        await send_telegram_message(chat_id, "Пока понимаю только текстовые сообщения.")
        return {"ok": True}

    if text == "/start":
        await send_telegram_message(
            chat_id,
            "Привет! Я твой личный ИИ-помощник. Напиши любой вопрос или задачу.",
        )
        return {"ok": True}

    reply = await ask_any_ai(text)
    await send_telegram_message(chat_id, reply)
    return {"ok": True}
    
