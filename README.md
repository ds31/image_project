# image_project — свой сервер генерации: LLM, картинки, речь, видео

Набор Docker-образов, который ставится на свой сервер или арендованный GPU и работает без интернета.
API в духе fal.ai: шлюз с ключами и очередью, сервисы включаются по отдельности.
Данные и промпты остаются на вашем сервере.

**Статус:** этап 1 готов: шлюз, LLM, картинки (генерация и правка), речь. Видео (по фото и по тексту) добавлено, но на видеокарте ещё не проверено.

**Проверено на железе:** только профиль `dev`. Профили `small`, `standard`, `big1` и `full` (особенно общая карта в `big1`) ещё ждут замеров на целевой GPU; они запланированы на этап 2. Подробнее в [docs/install.md](docs/install.md).

## Образы

| Образ | Что делает | Как собрать (из корня репозитория) |
|---|---|---|
| `gateway` | Единственная точка входа: ключи, очередь заданий, файлы, прокси к LLM | `docker build -f gateway/Dockerfile -t genstack/gateway:dev .` |
| `llm` | Чат-модель на vLLM (OpenAI-совместимый API, спит, когда нужна GPU другим) | `docker build -f services/llm/Dockerfile -t genstack/llm:dev .` |
| `image` | Генерация и правка картинок (`image/generate`, `image/edit`) | `docker build -f services/image/Dockerfile -t genstack/image:dev .` |
| `video` | Видео по фото и по тексту (`video/image-to-video`, `video/text-to-video`), Wan 2.2. **Добавлено, на железе не проверено** | `docker build -f services/video/Dockerfile -t genstack/video:dev .` |
| `tts` | Синтез речи (`tts/speech`), готовые и свои голоса | `docker build -f services/tts/Dockerfile -t genstack/tts:dev .` |

Обычно руками собирать не нужно: `docker compose up -d --build` соберёт всё сам.

## Быстрый старт

```bash
cp .env.example .env          # заполните ADMIN_KEY и MODELS_DIR
python tools/fetch_models.py --profile dev --dest "$MODELS_DIR"   # один раз, нужен интернет
docker compose up -d --build
```

Подробно, с установкой драйвера и NVIDIA Container Toolkit: [docs/install.md](docs/install.md).

## Включить сервисы по одному

Шлюз работает всегда, остальные включаются переменной `COMPOSE_PROFILES` (в `.env` или в командной строке):

```bash
COMPOSE_PROFILES=tts docker compose up -d            # только речь
COMPOSE_PROFILES=image,tts docker compose up -d      # картинки и речь
COMPOSE_PROFILES=image,video docker compose up -d    # картинки и видео
COMPOSE_PROFILES=llm,image,tts,video docker compose up -d  # всё
```

Выключенные сервисы не запускаются и не занимают GPU; их приложения не видны в `/v1/apps`.

## Проверка без интернета

`./tests/e2e/run_offline.sh` поднимает стек в сетях без выхода наружу и гоняет сквозные тесты.
На машине с GPU это приёмка. Без GPU можно проверить обвязку на заглушках: `E2E_FAKE=1 ./tests/e2e/run_offline.sh`.

## Документы

- [Установка](docs/install.md)
- [API: маршруты и примеры](docs/api.md)
- [Где арендовать GPU в РФ](docs/hosting-ru.md)
- [Лицензии моделей](docs/licenses.md)
- [Дизайн](docs/superpowers/specs/2026-12-12-selfhost-genai-stack-design.md) — зачем, архитектура, модели, железо
- [План 1](docs/superpowers/plans/2026-12-12-stage1-core.md) — шлюз, LLM, картинки, речь
