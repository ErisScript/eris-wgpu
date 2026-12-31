#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ERIS_BIN="${ERIS_BIN:-eris}"
OUT="${1:-$REPO_DIR/web/demo.wasm}"

cd "$REPO_DIR"
"$ERIS_BIN" build "$REPO_DIR/examples/web_demo.ers" \
  --target wasm32 --release \
  -I "$REPO_DIR/native" -I "$REPO_DIR/native/vendor" \
  -o "$OUT"
echo "Built $OUT ($(wc -c < "$OUT") bytes)"
