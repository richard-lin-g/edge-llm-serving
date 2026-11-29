#!/usr/bin/env bash
# D15 · 起 llama-server（CPU 默认档；GPU 机把 -ngl 99 打开）
# 用法：bash scripts/start_llama.sh            # 前台跑，Ctrl-C 停
#      PORT=18080 CTX=2048 THREADS=2 NGL=0 bash scripts/start_llama.sh
set -euo pipefail

LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin/llama-server}
MODEL=${MODEL:-$HOME/models/qwen2.5-3b-instruct-q4_k_m.gguf}
PORT=${PORT:-18080}
CTX=${CTX:-2048}
THREADS=${THREADS:-$(nproc)}
NGL=${NGL:-0}

echo "[start] $LLAMA"
echo "[model] $MODEL  ctx=$CTX threads=$THREADS ngl=$NGL port=$PORT"
exec "$LLAMA" \
  -m "$MODEL" \
  -c "$CTX" -t "$THREADS" -b 512 -ub 64 -lm mmap \
  -ngl "$NGL" \
  --host 0.0.0.0 --port "$PORT" \
  --no-webui
