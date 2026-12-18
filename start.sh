#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Запуск MailGuard AI на http://127.0.0.1:8000 ..."
echo "Swagger API: http://127.0.0.1:8000/docs"
# Открываем вкладку, когда сервер начал отвечать. Первый старт бывает долгим.
if [[ "$(uname)" == Darwin ]]; then
  (
    for attempt in {1..30}; do
      if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
        open http://127.0.0.1:8000
        break
      fi
      sleep 1
    done
  ) &
fi
.venv/bin/python -m mailguard serve --host 127.0.0.1 --port 8000
