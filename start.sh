#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Запуск MailGuard AI на http://127.0.0.1:8000 ..."
echo "Swagger API: http://127.0.0.1:8000/docs"
(sleep 1.5 && open "http://127.0.0.1:8000") &
.venv/bin/python -m mailguard serve --host 127.0.0.1 --port 8000
