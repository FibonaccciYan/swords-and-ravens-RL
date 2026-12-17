#!/usr/bin/env bash
set -euo pipefail

# Start (or restart) AGoT Replay Studio in the background on Linux server (e.g. 32).
# Usage:
#   bash ai-training/start_replay_linux.sh [PORT] [HOST]
# Defaults: PORT=5080, HOST=0.0.0.0

if [ -f "/data1/ysy/agot/env.sh" ]; then
  # shellcheck disable=SC1091
  source /data1/ysy/agot/env.sh
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PORT="${1:-${REPLAY_PORT:-5080}}"
HOST="${2:-${REPLAY_HOST:-0.0.0.0}}"
LOG_DIR="${TMPDIR:-/tmp}"
mkdir -p "$LOG_DIR" "${SCRIPT_DIR}/replays"
LOG_FILE="${LOG_DIR}/agot_replay_studio_${PORT}.log"
PID_FILE="${LOG_DIR}/agot_replay_studio_${PORT}.pid"

# Stop existing instance if running
if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[ReplayStudio] Stopping previous instance (PID=${OLD_PID})..."
    kill "$OLD_PID" 2>/dev/null || true
    sleep 1
  fi
fi

cd "$SERVER_DIR"
REPLAY_HOST="$HOST" REPLAY_PORT="$PORT" nohup npx ts-node -T ai-training/replayServer.ts >"$LOG_FILE" 2>&1 < /dev/null &
NEW_PID=$!
echo "$NEW_PID" >"$PID_FILE"

for _ in $(seq 1 20); do
  if curl -sSf "http://127.0.0.1:${PORT}/api/matches" >/dev/null 2>&1; then
    echo "[ReplayStudio] Running on http://${HOST}:${PORT} (PID=${NEW_PID}, log=${LOG_FILE})"
    exit 0
  fi
  sleep 0.5
done

echo "[ReplayStudio] Warning: server did not answer /api/matches within 10s. Tail of log:"
tail -n 30 "$LOG_FILE" || true
exit 1
