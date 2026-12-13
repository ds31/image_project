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

Приложения: `image/generate`, `image/edit`, `tts/speech`. LLM — это чат, не приложение.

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

1–3 фото-образца, без масок. Параметры: `prompt`, `steps`, `seed`.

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
Фото в сообщение вкладывается ссылкой на загруженный файл: `"url": "file:<id>"`.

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
| 401 | нет ключа или ключ неверный |
| 403 | нужен ключ администратора |
| 404 | нет такого файла, задания или приложения; сервис выключен |
| 409 | результат ещё не готов, или задание уже завершено |
| 413 | файл больше лимита |
| 422 | параметры не подошли к схеме из `/v1/apps` |

Если задание упало, в `GET /v1/jobs/{id}` есть `error_type` и `error`.
