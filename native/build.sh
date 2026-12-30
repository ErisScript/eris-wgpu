#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${WGPU_NATIVE_DIR:-}" ] && [ -f "$WGPU_NATIVE_DIR/include/webgpu/webgpu.h" ]; then
    INC_DIR="$WGPU_NATIVE_DIR/include"
else
    INC_DIR="$ROOT/native/vendor"
fi
OUT="${1:-$ROOT/native/build/liberis_wgpu.a}"
mkdir -p "$(dirname "$OUT")"
OBJ="$(mktemp /tmp/eris_wgpu_XXXXXX.o)"
trap 'rm -f "$OBJ"' EXIT
"${CC:-cc}" -O2 -fPIC -Wall -Wextra -Werror -I "$INC_DIR" -c "$ROOT/native/eris_wgpu.c" -o "$OBJ"
if command -v strip >/dev/null 2>&1; then
    strip --strip-debug "$OBJ" 2>/dev/null || true
fi
"${AR:-ar}" rcs "$OUT" "$OBJ"
echo "Built $OUT (headers: $INC_DIR)"
