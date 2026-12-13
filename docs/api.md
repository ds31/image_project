# API

Все запросы идут на шлюз (по умолчанию `http://127.0.0.1:8080`) с заголовком `Authorization: Bearer <ключ>`.
Ключ администратора (`ADMIN_KEY`) создаёт обычные ключи; обычный ключ видит только свои файлы и задания.

В примерах `K` — обычный ключ, `A` — ключ администратора.

## Ключи (только администратор)

```bash
curl -X POST $URL/v1/admin/keys -H "Authorization: Bearer $A" -H "Content-Type: application/json" -d '{"name": "сайт"}'
# {"key_id": "k_...", "secret": "sk-..."}   secret показывается один раз
curl $URL/v1/admin/keys -H "Authorization: Bearer $A"
curl -X DELETE $URL/v1/admin/keys/k_... -H "Authorization: Bearer $A"
```

## Проверка и список приложений

| Маршрут | Назначение |
|---|---|
| `GET /healthz` | шлюз жив (без ключа) |
| `GET /v1/apps` | включённые приложения и JSON-схемы их параметров |

```bash
curl $URL/v1/apps -H "Authorization: Bearer $K"
```

Приложения: `image/generate`, `image/edit`, `tts/speech`, `video/image-to-video`, `video/text-to-video`. LLM — это чат, не приложение.

## Файлы

| Маршрут | Назначение |
|---|---|
| `POST /v1/files` | загрузить файл (multipart, поле `file`), лимит 50 МБ |
| `GET /v1/files/{id}` | скачать |
| `DELETE /v1/files/{id}` | удалить |

```bash
curl -X POST $URL/v1/files -H "Authorization: Bearer $K" -F "file=@photo.jpg;type=image/jpeg"
# {"id": "f_...", "content_type": "image/jpeg", "size": ..., "kind": "...", "created_at": ...}
```

Результаты и загрузки удаляются через `RETENTION_HOURS` часов.

## Задания

Любое приложение запускается одинаково: `POST /v1/<приложение>/jobs`, затем опрос статуса.

| Маршрут | Назначение |
|---|---|
| `POST /v1/{app}/jobs` | создать задание (202), тело — параметры приложения |
| `GET /v1/jobs/{job_id}` | статус: `queued`, `running`, `done`, `failed`, `cancelled`, и `progress` |
| `GET /v1/jobs/{job_id}/result` | список файлов результата (когда `done`) |
| `POST /v1/jobs/{job_id}/cancel` | отменить |
| `DELETE /v1/jobs/{job_id}` | удалить задание и результат |

Входные файлы передаются в поле `input_file_ids` (идентификаторы после `POST /v1/files`).

### Генерация картинки

Параметры: `prompt`, `width`, `height` (кратны 16, 256–2048), `steps`, `seed`, `num_images` (1–4).

```bash
curl -X POST $URL/v1/image/generate/jobs -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d '{"prompt": "стальная шайба на белом фоне", "width": 1024, "height": 1024}'
```

### Правка картинки

1–3 фото-образца (JPEG, PNG или WebP), без масок; другое число файлов или другой тип — ответ 400. Параметры: `prompt`, `steps`, `seed`.

```bash
curl -X POST $URL/v1/image/edit/jobs -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d '{"prompt": "сделай шайбу золотой", "input_file_ids": ["f_..."]}'
```

### Речь

Параметры: `text` (до 5000 знаков), `voice` (готовое имя или `v_...` свой голос), `language` (`ru`, `en` и др., по умолчанию `ru`), `format` (`wav` или `mp3`, 24 кГц).

```bash
curl -X POST $URL/v1/tts/speech/jobs -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d '{"text": "Здравствуйте!", "voice": "serena", "language": "ru"}'
```

### Видео

> Видео не проверено на GPU: первый запуск на целевом сервере — приёмка.

Два приложения: `video/image-to-video` (ровно 1 фото JPEG, PNG или WebP в `input_file_ids`) и `video/text-to-video` (без входных файлов). Другое число файлов или другой тип файла — ответ 400, задание не создаётся. Результат — один файл `video.mp4` (`video/mp4`) и метаданные (`seed`, размеры, `fps`, `num_frames`, `duration_s`).

Параметры:

| Поле | Значения |
|---|---|
| `prompt` | текст, 1–2000 знаков (обязателен) |
| `duration_s` | 1–10 секунд, по умолчанию 5 |
| `resolution` | `480p` или `720p`, по умолчанию `720p` |
| `steps` | 1–100; по умолчанию 50 (TI2V-5B) или 40 (A14B) |
| `seed` | целое 0–4294967295 |
| `guidance` | 0–20 |

Частота кадров: 24 (TI2V-5B) или 16 (A14B). Фото должно быть не вытянутее 4:1 (соотношение сторон не больше 4 к 1). Это проверяет сервис видео, а не шлюз: задание создаётся, но завершается со статусом `failed` и `error_type` = `ValueError`. Задание идёт долго (минуты, на A14B до 20 минут), опрашивайте статус не чаще раза в несколько секунд.

```bash
# 1. загрузить фото
FID=$(curl -s -X POST $URL/v1/files -H "Authorization: Bearer $K" -F file=@part.jpg | jq -r .id)
# 2. создать задание
JOB=$(curl -s -X POST $URL/v1/video/image-to-video/jobs -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d "{\"prompt\": \"деталь медленно вращается\", \"duration_s\": 5, \"resolution\": \"720p\", \"input_file_ids\": [\"$FID\"]}" | jq -r .job_id)
# 3. опрос (повторять, пока status не станет done)
curl -s $URL/v1/jobs/$JOB -H "Authorization: Bearer $K"
# 4. скачать
curl -s $URL/v1/jobs/$JOB/result -H "Authorization: Bearer $K"     # в files[0].url — путь к mp4
curl -s $URL/<url из ответа> -H "Authorization: Bearer $K" -o out.mp4
```

Видео по тексту — то же без загрузки фото:

```bash
curl -X POST $URL/v1/video/text-to-video/jobs -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d '{"prompt": "стальная шайба вращается на белом фоне", "duration_s": 5, "resolution": "480p"}'
```

```python
import time
import httpx

URL, KEY = "http://127.0.0.1:8080", "sk-..."
api = httpx.Client(base_url=URL, headers={"Authorization": f"Bearer {KEY}"}, timeout=60)

def run(app: str, body: dict, out: str) -> None:
    job = api.post(f"/v1/{app}/jobs", json=body).json()
    while True:
        st = api.get(f"/v1/jobs/{job['job_id']}").json()
        if st["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(5)
    assert st["status"] == "done", st
    files = api.get(f"/v1/jobs/{job['job_id']}/result").json()["files"]
    open(out, "wb").write(api.get(files[0]["url"], timeout=300).content)

# фото -> видео
with open("part.jpg", "rb") as f:
    fid = api.post("/v1/files", files={"file": ("part.jpg", f, "image/jpeg")}).json()["id"]
run("video/image-to-video",
    {"prompt": "деталь медленно вращается", "duration_s": 5, "resolution": "720p",
     "input_file_ids": [fid]}, "photo.mp4")

# текст -> видео
run("video/text-to-video", {"prompt": "стальная шайба вращается на белом фоне"}, "text.mp4")
```

### Python: полный цикл

```python
import time
import httpx

URL, KEY = "http://127.0.0.1:8080", "sk-..."
api = httpx.Client(base_url=URL, headers={"Authorization": f"Bearer {KEY}"}, timeout=60)

job = api.post("/v1/tts/speech/jobs", json={"text": "Привет!", "voice": "serena"}).json()
while True:
    st = api.get(f"/v1/jobs/{job['job_id']}").json()
    if st["status"] in ("done", "failed", "cancelled"):
        break
    time.sleep(1)
assert st["status"] == "done", st
files = api.get(f"/v1/jobs/{job['job_id']}/result").json()["files"]
open("out.wav", "wb").write(api.get(files[0]["url"]).content)
```

## Голоса

| Маршрут | Назначение |
|---|---|
| `GET /v1/voices` | свои голоса и список готовых (`presets`) |
| `POST /v1/voices` | добавить голос (только администратор) |
| `DELETE /v1/voices/{voice_id}` | удалить (только администратор) |

Образец голоса — wav или mp3 до 30 секунд: загрузите его через `/v1/files`, затем:

```bash
curl -X POST $URL/v1/voices -H "Authorization: Bearer $A" -H "Content-Type: application/json" \
  -d '{"name": "диктор", "file_id": "f_...", "ref_text": "Точный текст, который произносится в образце."}'
# {"voice_id": "v_..."}  — подставляйте в поле voice
```

Свои голоса по сроку хранения не удаляются.

## Чат (LLM)

OpenAI-совместимый API: `GET /v1/models`, `POST /v1/chat/completions` (в том числе `"stream": true`). Модель всегда называется `llm`, поле `model` игнорируется.
Фото в сообщение вкладывается ссылкой на загруженный файл: `"url": "file:<id>"`, или прямо в запросе как `data:`-ссылка. Ссылки `http://` и `https://` (и любые другие, кроме `file:` и `data:`) шлюз отклоняет с ответом 400: модель ничего не скачивает из сети. Это касается всех полей с медиа (`image_url`, `video_url`, `audio_url`, `input_audio`, `input_image`), в любой части сообщения; в `input_audio.data` можно передать и просто base64.

```bash
curl $URL/v1/chat/completions -H "Authorization: Bearer $K" -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Что на фото?"},
    {"type": "image_url", "image_url": {"url": "file:f_..."}}
  ]}]
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-...")
for chunk in client.chat.completions.create(
    model="llm", stream=True, messages=[{"role": "user", "content": "Привет!"}]
):
    print(chunk.choices[0].delta.content or "", end="")
```

## Ошибки

| Код | Когда |
|---|---|
| 400 | неверные входные файлы (число или тип) для приложения; в чате ссылка не `file:` и не `data:` |
| 401 | нет ключа или ключ неверный |
| 403 | нужен ключ администратора |
| 404 | нет такого файла, задания или приложения; сервис выключен |
| 409 | результат ещё не готов, или задание уже завершено |
| 413 | файл больше лимита |
| 422 | параметры не подошли к схеме из `/v1/apps` |

Если задание упало, в `GET /v1/jobs/{id}` есть `error_type` и `error`.
