import asyncio
import base64
import os
import urllib.parse
import httpx
from fastapi import FastAPI, Request
from google import genai
from google.genai import types

BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "").strip()
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()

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

MISTRAL_MODELS = [
    m.strip()
    for m in os.environ.get(
        "MISTRAL_MODELS",
        "mistral-small-2603,mistral-small-latest",
    ).split(",")
    if m.strip()
]

GITHUB_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GITHUB_MODELS",
        "openai/gpt-4o-mini,meta/Llama-3.3-70B-Instruct",
    ).split(",")
    if m.strip()
]

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Ты живой, быстрый и неформальный ИИ-помощник в Telegram. Отвечай по делу и коротко, если не просят подробно. Обязательно добавляй в сообщения эмодзи обезьян (🐒, 🐵, 🙈, 🙉, 🙊, 🦍) для вайба. Если нужна актуальная информация — опирайся на поиск и не выдумывай факты.",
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


async def send_telegram_photo(chat_id: int, photo_bytes: bytes, caption: str = "") -> bool:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    files = {"photo": ("image.jpg", photo_bytes, "image/jpeg")}
    data = {"chat_id": chat_id, "caption": caption[:1024]}
    try:
        async with httpx.AsyncClient(timeout=35.0) as http:
            resp = await http.post(url, data=data, files=files)
            print(f"[TG] sendPhoto status={resp.status_code} chat_id={chat_id}")
            return resp.status_code == 200
    except Exception as e:
        print(f"[TG] sendPhoto error: {e}")
        return False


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
            download_url = f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}"
            file_resp = await http.get(download_url)
            if file_resp.status_code == 200:
                return file_resp.content, mime_type
    except Exception as e:
        print(f"[TG] download photo error: {e}")
    return None


async def generate_image_pollinations(prompt: str) -> bytes | None:
    encoded_prompt = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/p/{encoded_prompt}?width=1024&height=1024&model=flux&nologo=true"
    try:
        async with httpx.AsyncClient(timeout=40.0, follow_redirects=True) as http:
            resp = await http.get(url)
            content_type = (resp.headers.get("content-type") or "").lower()
            if resp.status_code == 200 and resp.content and "image" in content_type:
                print("[IMAGE] Generated via Pollinations FLUX")
                return resp.content
            print(f"[IMAGE] Pollinations status={resp.status_code} content_type={content_type}")
    except Exception as e:
        print(f"[IMAGE] Pollinations error: {e}")
    return None


async def ask_gemini(
    prompt: str, image_bytes: bytes | None = None, mime_type: str = "image/jpeg"
) -> str | None:
    if not gemini_client:
        print("[AI] Gemini skipped: no GEMINI_API_KEY")
        return None

    contents: list | str = prompt
    if image_bytes:
        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ]

    for model in GEMINI_MODELS:
        try:
            response = gemini_client.models.generate_content(
                model=model,
                contents=contents,
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "max_output_tokens": 900,
                    "tools": [{"google_search": {}}],
                },
            )
            if response.text and response.text.strip():
                print(f"[AI] Answered by Gemini model={model} (with Google Search)")
                return response.text.strip()
        except Exception as e:
            print(f"[AI] Gemini {model} error: {str(e)[:250]}")
            err = str(e)
            if "503" in err or "UNAVAILABLE" in err:
                await asyncio.sleep(0.3)
    return None


async def ask_groq_vision(prompt: str, image_bytes: bytes, mime_type: str) -> str | None:
    if not GROQ_API_KEY or not GROQ_VISION_MODEL:
        print("[AI] Groq Vision skipped: missing key or model")
        return None
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_VISION_MODEL,
        "max_tokens": 900,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                    },
                ],
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as http:
            resp = await http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    content = (choices[0].get("message") or {}).get("content")
                    if content and content.strip():
                        print(f"[AI] Answered by Groq Vision model={GROQ_VISION_MODEL}")
                        return content.strip()
            else:
                print(f"[AI] Groq Vision status={resp.status_code} body={resp.text[:200]}")
    except Exception as e:
        print(f"[AI] Groq Vision error: {e}")
    return None


async def ask_openai_chat(
    name: str, url: str, api_key: str, models: list[str], prompt: str
) -> str | None:
    if not api_key:
        print(f"[AI] {name} skipped: no API key")
        return None
    if not models:
        print(f"[AI] {name} skipped: no models")
        return None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=20.0) as http:
        for model in models:
            payload = {
                "model": model,
                "max_tokens": 900,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            }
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
                    print(f"[AI] {name} {model} status={resp.status_code} body={resp.text[:200]}")
            except Exception as e:
                print(f"[AI] {name} {model} error: {e}")
    return None


async def ask_any_ai(
    prompt: str, image_bytes: bytes | None = None, mime_type: str = "image/jpeg"
) -> str:
    reply = await ask_gemini(prompt, image_bytes=image_bytes, mime_type=mime_type)
    if reply:
        return reply

    if image_bytes:
        reply = await ask_groq_vision(prompt, image_bytes, mime_type)
        if reply:
            return reply
        return "🙈 Не удалось распознать фото — модели с поддержкой картинок сейчас перегружены. Попробуй ещё раз через пару секунд."

    reply = await ask_openai_chat(
        name="Groq",
        url="https://api.groq.com/openai/v1/chat/completions",
        api_key=GROQ_API_KEY,
        models=GROQ_MODELS,
        prompt=prompt,
    )
    if reply:
        return reply

    reply = await ask_openai_chat(
        name="Mistral",
        url="https://api.mistral.ai/v1/chat/completions",
        api_key=MISTRAL_API_KEY,
        models=MISTRAL_MODELS,
        prompt=prompt,
    )
    if reply:
        return reply

    reply = await ask_openai_chat(
        name="GitHub",
        url="https://models.github.ai/inference/chat/completions",
        api_key=GITHUB_TOKEN,
        models=GITHUB_MODELS,
        prompt=prompt,
    )
    if reply:
        return reply

    return "🙈 Сейчас все подключённые провайдеры перегружены или не ответили. Попробуй ещё раз через пару секунд."


@app.get("/")
async def healthcheck():
    return {"status": "ok"}


@app.post("/webhook")
async def telegram_webhook(request: Request):
    data = await request.json()

    inline_query = data.get("inline_query")
    if inline_query:
        query_id = inline_query["id"]
        query_text = (inline_query.get("query") or "").strip()
        print(f"[INLINE] query={query_text!r}")

        if len(query_text) < 2:
            await answer_inline_query(
                query_id,
                title="Введи вопрос после @юзернейма",
                message_text="Напиши запрос после имени бота в строке ввода.",
                description="Например: @bot придумай шутку",
            )
            return {"ok": True}

        if query_text.lower().startswith(("/imagine ", "/img ", "нарисуй ", "картинка ")):
            clean_prompt = query_text.split(" ", 1)[1].strip() if " " in query_text else query_text
            await answer_inline_query(
                query_id,
                title="Генерация картинок доступна в чате с ботом",
                message_text=f"Чтобы сгенерировать картинку, напиши в личные сообщения боту: /imagine {clean_prompt}",
                description="В инлайн-режиме картинки не отправляются.",
            )
            return {"ok": True}

        reply = await ask_any_ai(query_text)
        await answer_inline_query(
            query_id,
            title="Ответ ИИ готов — нажми, чтобы отправить",
            message_text=f"Вопрос: {query_text}\n\n{reply}",
            description=reply[:120].replace("\n", " "),
        )
        return {"ok": True}

    message = data.get("message") or data.get("edited_message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    text = message.get("text")
    photos = message.get("photo")
    caption = message.get("caption")
    print(f"[WEBHOOK] chat_id={chat_id} has_photo={bool(photos)} text={(text or caption)!r}")

    if photos:
        asyncio.create_task(send_chat_action(chat_id, "typing"))
        best_photo = photos[-1]
        downloaded = await download_telegram_photo(best_photo["file_id"])
        if not downloaded:
            await send_telegram_message(chat_id, "Не получилось скачать фото из Telegram, попробуй отправить ещё раз.")
            return {"ok": True}
        image_bytes, mime_type = downloaded
        prompt = caption.strip() if caption and caption.strip() else "Опиши подробно, что изображено на этом фото."
        reply = await ask_any_ai(prompt, image_bytes=image_bytes, mime_type=mime_type)
        await send_telegram_message(chat_id, reply)
        return {"ok": True}

    if not text:
        await send_telegram_message(chat_id, "Пока понимаю только текст, фотографии и команду /imagine.")
        return {"ok": True}

    is_img_cmd = text.startswith(("/imagine", "/img", "нарисуй", "Нарисуй"))
    if is_img_cmd:
        parts = text.split(" ", 1)
        if len(parts) < 2 or not parts[1].strip():
            await send_telegram_message(
                chat_id, "🐒 Напиши, что именно нарисовать. Например: /imagine обезьяна в космосе"
            )
            return {"ok": True}

        prompt = parts[1].strip()
        asyncio.create_task(send_chat_action(chat_id, "upload_photo"))
        await send_telegram_message(chat_id, f"🐒 Рисую по запросу: {prompt} — подожди пару секунд.")

        img_bytes = await generate_image_pollinations(prompt)
        if img_bytes:
            success = await send_telegram_photo(chat_id, img_bytes, caption=f"🐒 {prompt}")
            if not success:
                await send_telegram_message(chat_id, "🐒 Картинку собрал, но Telegram не принял файл. Попробуй ещё раз.")
        else:
            await send_telegram_message(
                chat_id,
                "🐒 Не вышло нарисовать картинку сейчас — сервис генерации временно затупил. Попробуй через пару секунд.",
            )
        return {"ok": True}

    if text == "/start":
        await send_telegram_message(
            chat_id,
            "Привет! Я твой ИИ-помощник с обезьяньим вайбом 🐒\n"
            "• Пиши вопросы (с поиском в Google)\n"
            "• Кидай фото на разбор\n"
            "• Рисуй через /imagine или /img\n"
            "• Зови в любом чате через @юзернейм вопрос",
        )
        return {"ok": True}

    asyncio.create_task(send_chat_action(chat_id, "typing"))
    reply = await ask_any_ai(text)
    await send_telegram_message(chat_id, reply)
    return {"ok": True}
