#!/bin/bash
# Reference solution: replaces /app/flow.py with the fast, bit-exact version.
set -euo pipefail
APP_DIR="${APP_DIR:-/app}"
cp "$(dirname "$0")/flow.py" "$APP_DIR/flow.py"
