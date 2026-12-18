#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash lane7.sh "$1" "$2" anchor recover vlm outputs contrast
COST_LABELS=background bash lane7.sh "$1" "$2" vlm
COST_FINAL=1 bash lane7.sh "$1" "$2" outputs
