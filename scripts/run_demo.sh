#!/usr/bin/env bash
# D15 · 一条命令起整套 Demo：llama-server(18080) + FastAPI(18081)
set -euo pipefail
cd "$(dirname "$0")/.."

PORT=${PORT:-18080}
APP_PORT=${APP_PORT:-18081}
LOG=${LOG:-results/llama_server.log}
mkdir -p results

if curl -s "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "[skip] llama-server 已在 $PORT 运行"
else
  echo "[1/2] 起 llama-server -> $LOG"
  setsid bash scripts/start_llama.sh >"$LOG" 2>&1 &
  for i in $(seq 1 60); do
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then echo "  ready after ${i}s"; break; fi
    sleep 1
    if [ "$i" = 60 ]; then echo "  ! 60s 未就绪，看 $LOG"; exit 1; fi
  done
fi

echo "[2/2] 起 FastAPI -> http://127.0.0.1:$APP_PORT"
exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port "$APP_PORT"
