#!/usr/bin/env bash
# Проверка без интернета: поднимает стек в сетях без выхода наружу и гоняет tests/e2e.
#   ./tests/e2e/run_offline.sh              настоящие модели (приёмка на машине с GPU)
#   E2E_FAKE=1 ./tests/e2e/run_offline.sh   лёгкие заглушки, без GPU (проверка обвязки)
# Контейнеры после прогона остаются (чтобы можно было посмотреть логи); убрать:
#   docker compose -f compose.yaml -f compose.offline.yaml [-f compose.fake.yaml] down -v
set -euo pipefail
cd "$(dirname "$0")/../.."

export HW_PROFILE="${HW_PROFILE:-dev}"
export COMPOSE_PROFILES="${COMPOSE_PROFILES-llm,image,tts,video}"
export ADMIN_KEY="${ADMIN_KEY:-$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')}"

files=(-f compose.yaml -f compose.offline.yaml)
if [ "${E2E_FAKE:-}" = "1" ]; then
  files+=(-f compose.fake.yaml)
  export MODELS_DIR="${MODELS_DIR:-$(mktemp -d)}"  # заглушкам веса не нужны
fi

docker compose "${files[@]}" up --build --abort-on-container-exit --exit-code-from e2e
