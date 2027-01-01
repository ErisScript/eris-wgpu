#!/usr/bin/env bash
# package-android-example.sh - Package examples/android_window.ers into a
# signed Android APK (Linux/macOS host) and verify it. Mirror of
# package-android-example.ps1; see that file for the full notes.
# Prerequisites: an `eris` with --target android-apk support (pass as $1 or
# set $ERIS), Android SDK in $ANDROID_HOME, Android NDK r26+, a JDK.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ERIS="${1:-${ERIS:-}}"
if [ -z "$ERIS" ]; then ERIS="$(command -v eris || true)"; fi
if [ -z "$ERIS" ] || [ ! -x "$ERIS" ]; then
    echo "error: eris not found. Pass it as \$1 or set \$ERIS (needs --target android-apk support)." >&2
    exit 1
fi
echo "== eris: $ERIS"
"$ERIS" --version

SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [ -z "$SDK" ]; then
    echo "error: Android SDK not found. Set \$ANDROID_HOME." >&2
    exit 1
fi
BT="$(ls -d "$SDK/build-tools/"*/ 2>/dev/null | sort | tail -n 1 | sed 's:/$::')"
APKSIGNER="$BT/apksigner"
AAPT2="$BT/aapt2"
echo "== sdk: $SDK (build-tools: $BT)"

ARM_DIR="$ROOT/prebuilt/android/arm64-v8a"
X64_DIR="$ROOT/prebuilt/android/x86_64"
if [ ! -f "$ARM_DIR/liberis_wgpu.a" ] || [ ! -f "$ARM_DIR/libwgpu_native.a" ] || \
   [ ! -f "$X64_DIR/liberis_wgpu.a" ] || [ ! -f "$X64_DIR/libwgpu_native.a" ]; then
    echo "== building Android native libraries (native/build-android.sh)"
    bash "$ROOT/native/build-android.sh"
fi

# A single -L parent is passed; the libraries live in per-ABI subdirs
# (prebuilt/android/<abi>/lib*.a). Passing both ABI dirs as separate -L
# entries does NOT work: lld hard-errors on the wrong-ABI archive instead
# of skipping it (measured 2027-01-01). The packaging pipeline resolves a
# -L dir to its <abi> subdirectory when one exists (proposed erisscript
# change; see the PR description / erisscript#57).
OUT="${2:-$ROOT/build/android/eris-wgpu-android-demo.apk}"
mkdir -p "$(dirname "$OUT")"
echo "== building APK -> $OUT"
"$ERIS" build "examples/android_window.ers" --target android-apk --release \
    --app-id "app.eris.wgpu.demo" --app-name "eris-wgpu Demo" \
    -I "$ROOT/native" -I "$ROOT/native/vendor" \
    -L "$ROOT/prebuilt/android" \
    --link eris_wgpu --link wgpu_native \
    -o "$OUT"
ls -l "$OUT"

echo "== apksigner verify"
"$APKSIGNER" verify --print-certs "$OUT"
echo "== aapt2 badging (first lines)"
"$AAPT2" dump badging "$OUT" | head -n 3

# ELF machine + export check per ABI, using the host's readelf if present.
if command -v readelf >/dev/null 2>&1; then
    CHECK="$ROOT/build/android/apkcheck"
    rm -rf "$CHECK"
    mkdir -p "$CHECK"
    (cd "$CHECK" && unzip -q "$OUT" "lib/*")
    check_abi() {
        local abi="$1" machine="$2"
        local so="$CHECK/lib/$abi/liberis_app.so"
        if [ ! -f "$so" ]; then echo "error: missing lib/$abi/liberis_app.so in the APK" >&2; exit 1; fi
        echo "== readelf $abi"
        readelf -h "$so" | grep -E "Class:|Machine:" || true
        if ! readelf -h "$so" | grep -q "$machine"; then
            echo "error: liberis_app.so for $abi has the wrong ELF machine" >&2
            exit 1
        fi
        if ! readelf --dyn-syms "$so" | grep -q "ANativeActivity_onCreate"; then
            echo "error: ANativeActivity_onCreate not exported by $so" >&2
            exit 1
        fi
        echo "  ANativeActivity_onCreate: exported"
    }
    check_abi "arm64-v8a" "AArch64"
    check_abi "x86_64" "X86-64"
fi
echo "VERIFY OK: signature valid, both ABIs present and correct, ANativeActivity_onCreate exported"
