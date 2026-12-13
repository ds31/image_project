# Установка

Для администратора, который ставит стек на свой сервер или на арендованную GPU-машину.
Где арендовать GPU в России: [hosting-ru.md](hosting-ru.md).

## Что нужно

- Ubuntu 22.04 или 24.04, root-доступ.
- Видеокарта NVIDIA и драйвер с поддержкой **CUDA 13** (проверка: `nvidia-smi`, в правом верхнем углу `CUDA Version: 13.x`).
- Диск под веса: до ~300 ГБ для самого большого профиля, для `dev` около 40 ГБ.
- Интернет нужен только при установке (пакеты, образы, веса). Работает стек без интернета.

## Какой профиль железа выбрать

Профиль задаёт `HW_PROFILE` в `.env`; он определяет, какие модели и на какой карте работают. Список и размеры — в `config/profiles.yaml`:
`dev` (одна карта 16 ГБ), `small`, `standard`, `big1` (одна карта 80–96 ГБ), `full` (две карты).

> **Что проверено.** На реальном железе (RTX 5060 Ti 16 ГБ) проверялся только профиль `dev`, и то модели запускались на хосте; GPU внутри контейнеров ещё не прогонялся. Профили `small`, `standard`, `big1` и `full` ещё не измерялись на целевой карте. Особенно это касается `big1`: LLM и картинки делят одну карту, и хватит ли памяти, неизвестно. Замеры на целевых GPU запланированы на этап 2. До них выбирайте профиль с запасом и ждите возможной нехватки памяти.

## 1. Драйвер NVIDIA

```bash
sudo apt update
sudo ubuntu-drivers install        # или поставьте драйвер версии с CUDA 13 вручную
sudo reboot
nvidia-smi                         # должна показаться карта
```

На арендованной машине драйвер обычно уже стоит.

## 2. Docker

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"    # перелогиньтесь после этого
docker compose version             # нужен Compose v2.24 или новее
```

## 3. NVIDIA Container Toolkit

Без него контейнеры не увидят видеокарту. Установка по инструкции NVIDIA:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Проверка: `docker run --rm --gpus all nvidia/cuda:13.0.2-base-ubuntu24.04 nvidia-smi` должна показать вашу карту.

## 4. Код и веса

```bash
git clone <адрес репозитория> genstack && cd genstack
python3 -m venv .venv && . .venv/bin/activate
pip install pyyaml "huggingface-hub>=2.7"
python tools/fetch_models.py --profile dev --dest /srv/models      # свой профиль и путь
```

Загрузчик скачивает только модели профиля, фиксирует ревизии и проверяет контрольные суммы. Можно ограничить сервисами: `--services llm,image`.
Если сервер без интернета, скачайте веса на другой машине и скопируйте папку целиком.

## 5. Настройка `.env`

```bash
cp .env.example .env
openssl rand -hex 32               # вставьте результат в ADMIN_KEY
```

| Переменная | Значение |
|---|---|
| `HW_PROFILE` | профиль железа (см. выше) |
| `COMPOSE_PROFILES` | какие сервисы включить: `llm,image,tts` |
| `ADMIN_KEY` | ключ администратора, не короче 32 символов; храните в тайне |
| `MODELS_DIR` | папка с весами, например `/srv/models` |
| `RETENTION_HOURS` | сколько часов хранить результаты (по умолчанию 24); свои голоса не удаляются |
| `BIND_ADDR`, `PORT` | где шлюз слушает на хосте; по умолчанию `127.0.0.1:8080` |

По умолчанию шлюз доступен только с самой машины. Чтобы открыть его в сети, поставьте перед ним HTTPS-прокси (nginx, Caddy) и не выставляйте порт в интернет без TLS.

## 6. Запуск

```bash
docker compose up -d --build
docker compose ps                  # все сервисы должны стать healthy
curl http://127.0.0.1:8080/healthz
```

Первый запуск собирает образы (долго, нужен интернет) и грузит модель в память (до нескольких минут).

### Включать сервисы по одному

Шлюз стартует всегда, остальное зависит от `COMPOSE_PROFILES`:

```bash
COMPOSE_PROFILES=tts docker compose up -d
```

Чтобы выключить сервис, уберите его из `COMPOSE_PROFILES` и выполните `docker compose up -d --remove-orphans`.

## 7. Первый ключ и проверка

```bash
curl -X POST http://127.0.0.1:8080/v1/admin/keys \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"name": "мой-сервис"}'
```

В ответе `secret`, он показывается один раз. Дальше см. [api.md](api.md).

## Приёмка: проверка без интернета

На машине с GPU **настоящая приёмка** — это запуск без `E2E_FAKE`:

```bash
./tests/e2e/run_offline.sh
```

Скрипт собирает образы, поднимает стек в сетях без выхода наружу и гоняет 5 сквозных тестов: список приложений, чат с фото, генерация и правка картинки, речь, отсутствие выхода в интернет. Тесты идут с настоящими моделями, поэтому прогон занимает минуты. Успех — код возврата 0.
Профиль и сервисы берутся из `HW_PROFILE` и `COMPOSE_PROFILES` (по умолчанию `dev` и `llm,image,tts`). После прогона уберите контейнеры:

```bash
docker compose -f compose.yaml -f compose.offline.yaml down -v
```

`E2E_FAKE=1 ./tests/e2e/run_offline.sh` запускает те же тесты на лёгких заглушках без GPU и весов. Это проверка обвязки (сети, healthcheck-и, шлюз), а **не** приёмка: качество моделей так не проверить.

## Приватность

- Все контейнеры, кроме шлюза, сидят в сети без выхода наружу. В образах отключены телеметрия и обращения к Hugging Face.
- В логах нет промптов, текстов и имён файлов: только идентификатор задания, приложение, статус и время.
- **На арендованной машине** владелец площадки физически имеет доступ к диску и памяти. Для конфиденциальных данных выбирайте российского провайдера с договором о защите данных, не храните ключи в образах, ставьте `RETENTION_HOURS` поменьше и удаляйте машину вместе с диском после работы.

## Если что-то не так

- `docker compose ps` — какой сервис не healthy; `docker compose logs <сервис>` — почему.
- `could not select device driver "nvidia"` — не установлен или не настроен NVIDIA Container Toolkit (шаг 3).
- Шлюз не стартует и пишет, что воркер не отвечает, — модель ещё грузится; подождите пару минут.
- Нехватка памяти GPU — возьмите меньший профиль или включайте меньше сервисов.
