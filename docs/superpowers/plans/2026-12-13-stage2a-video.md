# Этап 2а — видео (Wan 2.2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Добавить сервис видео (оживление фото и видео из текста) в уже работающий стек и закрыть два пункта, обязательных до видео.

**Architecture:** Новый воркер `services/video` на genworker по образцу `services/image`: диффузионные пайплайны Wan 2.2 из diffusers, приложения `video/image-to-video` и `video/text-to-video`. Шлюз уже знает сервис `video` (приоритет 3); добавляется профиль compose `video`. До видео шлюз получает повтор опроса воркера при сбоях связи (задания по 15–20 минут) и запрет внешних ссылок в чате.

**Tech Stack:** Python 3.12, diffusers 0.43 (WanPipeline, WanImageToVideoPipeline), torch cu130, FastAPI/genworker, Docker, compose.

**Spec:** `docs/superpowers/specs/2026-12-12-selfhost-genai-stack-design.md` (§5 API, §7 модели видео, §8 профили, §9а параметры по умолчанию: видео 5 с, 720p). Отложенное после этапа 1: `docs/superpowers/plans/2026-12-13-stage1-followups.md` (пункты 1 и 2 закрываются здесь).

## Global Constraints

- Модели — только Apache-2.0/MIT; видео — `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `Wan-AI/Wan2.2-I2V-A14B-Diffusers`, `Wan-AI/Wan2.2-T2V-A14B-Diffusers` (ревизии уже в `models/manifest.yaml`).
- Без сети во время работы: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`; веса только из `/models/<ключ>`.
- В логах нет промптов, путей к файлам и текстов исключений.
- Образы: непривилегированный `USER`, сборка из корня репозитория (`docker build -f services/video/Dockerfile .`), `uv sync --frozen`, `UV_NO_CACHE=1`, uv закреплён `0.8.18`, база `nvidia/cuda:13.0.*-runtime-ubuntu24.04` как у `services/image`.
- Репозиторий публичный: ни имени заказчика, ни личных данных.
- Проверка на GPU в этом этапе не делается (решение пользователя 13.12.2026): только CPU-тесты, сборка образа и сквозная проверка на заглушках. Документация честно помечает видео как непроверенное на железе.

## Review Focus

1. Задание видео идёт 15–20 минут: разовый сбой опроса воркера не должен ронять задание и освобождать карту.
2. Портретное фото на входе `image-to-video` должно дать портретное видео, а не растянутое.
3. Длительность и fps дают число кадров вида 4k+1 (требование Wan); 5 с по умолчанию.
4. `text-to-video` с приложенными файлами и `image-to-video` без фото или с двумя фото — понятная ошибка 400/ValueError, а не падение воркера.
5. Чат не должен уметь заставить vLLM скачать что-то по `http(s)://`.

---

### Task 1: Шлюз — устойчивый опрос и запрет внешних ссылок

**Files:**
- Modify: `gateway/gateway/dispatcher.py` (цикл опроса в `_execute`), `gateway/gateway/llm_proxy.py` (разбор частей сообщения), `gateway/gateway/main.py` (`NO_INPUT_APPS`), `gateway/gateway/settings.py` (новая настройка)
- Test: `gateway/tests/test_dispatcher_poll.py`, `gateway/tests/test_llm_proxy.py`

**Interfaces:**
- Produces: `Settings.poll_grace_s: float = 300.0` (env `POLL_GRACE_S`); `NO_INPUT_APPS` содержит `video/text-to-video`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_poll_survives_transient_errors()   # воркер на GET /run/{id}: 503, ConnectError, затем done → задание done
async def test_poll_gives_up_after_grace()        # poll_grace_s=0.3, GET всегда ConnectError → failed, error_type="WorkerUnreachable"
async def test_poll_404_still_fails_fast()        # 404 → failed WorkerLostJob сразу, без ожидания grace
async def test_chat_rejects_remote_urls()         # image_url "http://x/a.png" → 400; то же для "https://", video_url, audio_url
async def test_chat_allows_data_and_file_urls()   # "data:image/png;base64,..." и "file:<id>" проходят
async def test_text_to_video_rejects_inputs()     # POST /v1/video/text-to-video/jobs с input_file_ids → 400
```

- [ ] **Step 2: Run `uv run pytest gateway -q` — новые тесты FAIL**
- [ ] **Step 3: Implement.** Опрос: `httpx.TransportError` и ответы 5xx не роняют задание, пока с последнего успешного ответа прошло меньше `poll_grace_s`; потом — исключение `WorkerUnreachable`. 404 и конечный статус — как сейчас. Прокси: у частей `image_url`, `video_url`, `audio_url`, `input_audio` разрешены только `file:` (как сейчас — подставляется data:) и `data:`; иначе `HTTPException(400, "only file: and data: urls are allowed")`.
- [ ] **Step 4: Run `uv run pytest gateway -q` — PASS**
- [ ] **Step 5: Commit** `git commit -m "fix(gateway): опрос воркера переживает сбои связи, в чате только file: и data:"`

---

### Task 2: Воркер видео

**Files:**
- Create: `services/video/pyproject.toml`, `services/video/video_worker/__init__.py`, `services/video/video_worker/backends.py`, `services/video/video_worker/main.py`, `services/video/Dockerfile`
- Modify: корневой `pyproject.toml` (участник workspace `services/video`), `uv.lock`, `models/manifest.yaml` (составная запись), `config/profiles.yaml`, `tests/test_manifest.py`
- Test: `services/video/tests/test_backends_cpu.py`, `services/video/tests/test_gpu_smoke.py` (маркер `gpu`, пропуск без весов; в этом этапе не запускается)

**Interfaces:**
- Consumes: `Backend`, `OutputFile`, `make_worker_app`, `load_profile`, `apply_gpu` (genworker); структура и решение о выгрузке в ОЗУ — как в `services/image/image_worker/backends.py` и `main.py`.
- Produces:
  - `I2VParams(prompt: str, duration_s: float = 5.0 (1..10), resolution: Literal["480p","720p"] = "720p", steps: int|None (1..100), seed: int|None (0..2**32-1), guidance: float|None (0..20))`; вход — ровно 1 картинка.
  - `T2VParams` — те же поля; входов нет.
  - Приложения: `video/image-to-video` → `I2VParams`, `video/text-to-video` → `T2VParams`. Выход — `video.mp4` (H.264, yuv420p), `meta={"seed","width","height","fps","num_frames","duration_s"}`.
  - `num_frames(duration_s: float, fps: int) -> int` — ближайшее к `duration_s*fps` число вида 4k+1, не меньше 5.
  - `frame_size(resolution: str, family: Literal["ti2v","a14b"], portrait: bool) -> tuple[int, int]` (ширина, высота): `ti2v` 720p → 1280×704, 480p → 832×480; `a14b` 720p → 1280×720, 480p → 832×480; при `portrait=True` стороны меняются местами.
  - fps: `ti2v` — 24, `a14b` — 16.
  - `WanTI2VBackend(model_dir: Path)` — Wan2.2-TI2V-5B: `WanPipeline` для текста, `WanImageToVideoPipeline` для фото на тех же компонентах (`from_pipe`), загружены оба.
  - `WanA14BBackend(i2v_dir: Path, t2v_dir: Path)` — держит загруженным один пайплайн, второй подгружает по требованию (как `QwenImageBackend`).
  - `build_backend(model: str, models_root: Path) -> Backend`: `wan2.2-ti2v-5b` → `WanTI2VBackend(models_root/"wan2.2-ti2v-5b")`; `wan2.2-a14b` → `WanA14BBackend(models_root/"wan2.2-i2v-a14b", models_root/"wan2.2-t2v-a14b")`; иное → `ValueError`.
  - Манифест: составная запись `wan2.2-a14b: {service: video, components: [wan2.2-i2v-a14b, wan2.2-t2v-a14b]}`. Профили: `big1` и `full` → `video: wan2.2-a14b`; `dev` получает `video: {model: wan2.2-ti2v-5b, gpu: 0, resident: false}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_num_frames_is_4k_plus_1()          # (5, 24) → 121; (5, 16) → 81; (1, 16) → 17; результат % 4 == 1
def test_frame_size_portrait_swaps()         # ("720p","ti2v",False) → (1280,704); ("720p","ti2v",True) → (704,1280); ("480p","a14b",False) → (832,480)
def test_params_validation()                 # duration_s 0.5 и 11 → ValidationError; resolution "1080p" → ValidationError
def test_i2v_requires_exactly_one_image()    # inputs=[] и inputs=[a,b] → ValueError (до загрузки модели, на заглушке пайплайна)
def test_t2v_rejects_inputs()                # inputs=[a] → ValueError
def test_build_backend_unknown_model_raises()
def test_build_backend_maps_composite()      # "wan2.2-a14b" → WanA14BBackend с двумя путями
@pytest.mark.gpu
def test_ti2v_smoke(tmp_path)                # 480p, 1 с, steps=4 → mp4; пропуск, если весов нет
```

Плюс в `tests/test_manifest.py`: каждая модель профилей есть в манифесте (уже есть) — должен пройти с новой составной записью и `dev.video`.

- [ ] **Step 2: Run `uv run pytest services/video tests -q -m "not gpu"` — FAIL**
- [ ] **Step 3: Implement.** Отмена и прогресс — через `callback_on_step_end`, как в картинках. Ориентация для `image-to-video` берётся из входного фото (высота > ширины → портрет); фото приводится к размеру кадра с сохранением пропорций и обрезкой по центру. Запись mp4 — `diffusers.utils.export_to_video` или imageio-ffmpeg; кодек H.264, `yuv420p`. В логах — только длительность, размер и время.
- [ ] **Step 4: Run CPU-тесты — PASS**
- [ ] **Step 5: Сборка образа один раз.** Перед сборкой `df -h /` — не меньше 25 ГБ свободно, иначе остановиться. `docker build -f services/video/Dockerfile -t genstack/video:dev .`; `docker run --rm --network none genstack/video:dev python -c "import video_worker.backends"`; записать размер; затем `docker image rm genstack/video:dev` и `docker builder prune -af`.
- [ ] **Step 6: Commit** `git commit -m "feat(video): воркер видео Wan 2.2"`

---

### Task 3: Подключение видео в compose, сквозная проверка на заглушках, документы

**Files:**
- Modify: `compose.yaml`, `compose.fake.yaml`, `.env.example`, `services/fake/fake_worker.py`, `tests/e2e/test_e2e.py`, `README.md`, `docs/install.md`, `docs/api.md`, `docs/licenses.md`, `docs/superpowers/plans/2026-12-13-stage1-followups.md`

**Interfaces:**
- Consumes: Task 1 (`NO_INPUT_APPS`), Task 2 (приложения и параметры видео).

- [ ] **Step 1: Write the failing e2e test** `test_video_image_to_video` в `tests/e2e/test_e2e.py`: загрузить `part.jpg`, задание `video/image-to-video` (`duration_s=2`, `resolution="480p"`) → `done` (в режиме заглушек ≤ 1 мин; в реальном ≤ 30 мин), результат — mp4 (`ftyp` в байтах 4–8); `skipif` при выключенном `video`.
- [ ] **Step 2: Run `E2E_FAKE=1 ./tests/e2e/run_offline.sh` — FAIL** (нет сервиса video)
- [ ] **Step 3: Implement.** `compose.yaml`: сервис `video` с `profiles: [video]`, как `image` (те же тома, сети, GPU, healthcheck), сборка `services/video/Dockerfile`; шлюзу — адрес воркера видео и `depends_on` с `required: false`. Заглушка воркера отдаёт приложения видео с теми же схемами и маленький mp4. `.env.example`: `COMPOSE_PROFILES=llm,image,tts,video`.
- [ ] **Step 4: Run `E2E_FAKE=1 ./tests/e2e/run_offline.sh` — PASS**; `COMPOSE_PROFILES=video E2E_FAKE=1 ./tests/e2e/run_offline.sh` — видео PASS, остальное пропущено; `docker compose -f compose.yaml -f compose.offline.yaml config` разбирается с `COMPOSE_PROFILES=llm,image,tts,video`. После — `down -v`, удалить тестовые образы, `docker builder prune -f`.
- [ ] **Step 5: Документы.** `docs/api.md` — раздел «Видео» с curl и Python (загрузка фото → задание → опрос → скачивание mp4). `docs/install.md` — включение видео, ожидания по времени из спеки (720p 5 с на A14B — порядка 15–20 мин на H100-классе; 5B быстрее), пометка «видео не проверено на GPU». `README.md` — строка `video` в таблице образов, статус «видео добавлено, на железе не проверено». `docs/licenses.md` — Wan 2.2. В `2026-12-13-stage1-followups.md` убрать закрытые пункты 1 и 2, добавить «прогнать видео на GPU, подобрать шаги и выгрузку».
- [ ] **Step 6: Commit** `git commit -m "feat: видео в compose, проверка на заглушках, документы"`
