#!/usr/bin/env bash
# Mo demo chan doan loi vong bi (MacBook chip Apple / Intel, Linux). Chay trong moi truong conda aip491_demo (xem README.md).
cd "$(dirname "$0")" || exit 1
exec python3 app.py "$@"
