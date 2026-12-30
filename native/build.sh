#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WGPU_DIR="${WGPU_NATIVE_DIR:-/tmp/wgpu-native}"
OUT="${1:-$ROOT/native/build/liberis_wgpu.a}"
mkdir -p "$(dirname "$OUT")"
OBJ="$(mktemp /tmp/eris_wgpu_XXXXXX.o)"
trap 'rm -f "$OBJ"' EXIT
"${CC:-cc}" -O2 -Wall -Wextra -Werror -I "$WGPU_DIR/include" -c "$ROOT/native/eris_wgpu.c" -o "$OBJ"
"${AR:-ar}" rcs "$OUT" "$OBJ"
echo "Built $OUT"
