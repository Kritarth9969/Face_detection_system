#!/usr/bin/env bash
# Loads variables from .env and starts CCTV.
cd "$(dirname "$0")/.."
set -a
# shellcheck disable=SC1091
source .env
set +a
exec .venv/bin/python -m pi.cctv_main "$@"
