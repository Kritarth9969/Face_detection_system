#!/usr/bin/env bash
# .env ke variables load karke CCTV chalata hai.
cd "$(dirname "$0")/.."
set -a
# shellcheck disable=SC1091
source .env
set +a
exec .venv/bin/python -m pi.cctv_main "$@"
