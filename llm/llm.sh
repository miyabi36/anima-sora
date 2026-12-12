#!/usr/bin/env bash
# Usage: llm.sh start | stop | status
# Runs gateway.py, which starts and stops the model by itself depending on visitors.
cd "$HOME/llm" || exit 1
PORT=8090
up() { curl -sf -m 3 http://127.0.0.1:$PORT/status >/dev/null; }
start() {
  up && { echo "already up"; return; }
  setsid nohup python3 gateway.py >/dev/null 2>&1 < /dev/null &
  echo $! > gateway.pid
  for _ in $(seq 20); do up && break; sleep 0.5; done
  up && echo "gateway: up" || echo "gateway: failed to start"
}
stop() {
  [ -f gateway.pid ] && kill "$(cat gateway.pid)" 2>/dev/null
  rm -f gateway.pid
  echo stopped
}
case "${1:-status}" in
  start) start ;; stop) stop ;; status) up && curl -s http://127.0.0.1:$PORT/status && echo || echo "gateway: down" ;;
  *) echo "usage: llm.sh start|stop|status"; exit 2 ;;
esac
