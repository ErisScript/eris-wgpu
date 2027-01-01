#!/usr/bin/env bash
# Build the eris-wgpu native bridge for Android (both ABIs) and stage the
# pinned static wgpu-native next to it:
#   prebuilt/android/arm64-v8a/liberis_wgpu.a  + libwgpu_native.a
#   prebuilt/android/x86_64/liberis_wgpu.a     + libwgpu_native.a
# libwgpu_native.a is ~54 MB and intentionally NOT committed (see
# .gitignore); liberis_wgpu.a is committed like the desktop prebuilts.
# wgpu-native must be linked STATICALLY into Android apps: the APK only
# carries lib/<abi>/liberis_app.so (see scripts/package-android-example.sh).
#
# Requires an Android NDK (r26+): $ANDROID_NDK_HOME, $ERIS_NDK, or an
# ndk/ directory under $ANDROID_HOME / $ANDROID_SDK_ROOT.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

NDK="${ANDROID_NDK_HOME:-${ERIS_NDK:-}}"
if [ -z "$NDK" ]; then
    SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
    if [ -n "$SDK" ] && [ -d "$SDK/ndk" ]; then
        NDK="$(ls -d "$SDK/ndk/"*/ 2>/dev/null | sort | tail -n 1 | sed 's:/$::')"
    fi
fi
if [ -z "$NDK" ] || [ ! -d "$NDK/toolchains/llvm/prebuilt" ]; then
    echo "error: Android NDK not found. Set ANDROID_NDK_HOME (or ERIS_NDK)." >&2
    exit 1
fi
HOST_TAG="$(ls "$NDK/toolchains/llvm/prebuilt" | head -n 1)"
CLANG="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/clang"
AR="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/llvm-ar"
if [ ! -x "$CLANG" ]; then
    echo "error: NDK clang not found: $CLANG" >&2
    exit 1
fi

WGPU_TAG="$(tr -d ' \r\n' < "$ROOT/native/vendor/webgpu/VERSION")"
DL="$ROOT/native/build/android"
mkdir -p "$DL"

build_abi() {
    local abi_dir="$1" triple="$2" zip_arch="$3"
    local dest="$ROOT/prebuilt/$abi_dir"
    mkdir -p "$dest"

    local native_a="$dest/libwgpu_native.a"
    if [ ! -f "$native_a" ]; then
        local zip_name="wgpu-android-${zip_arch}-release.zip"
        local zip_path="$DL/$zip_name"
        if [ ! -f "$zip_path" ]; then
            echo "Downloading https://github.com/gfx-rs/wgpu-native/releases/download/$WGPU_TAG/$zip_name"
            curl -fSL "https://github.com/gfx-rs/wgpu-native/releases/download/$WGPU_TAG/$zip_name" -o "$zip_path"
        fi
        local extract="$DL/$zip_arch"
        rm -rf "$extract"
        mkdir -p "$extract"
        (cd "$extract" && unzip -q "$zip_path")
        cp "$extract/lib/libwgpu_native.a" "$native_a"
    fi

    local tag="${abi_dir//\//-}"
    local obj="$DL/eris_wgpu-${tag}.o"
    echo "Compiling eris_wgpu.c for $abi_dir ($triple)"
    "$CLANG" --target="$triple" -O2 -fPIC -Wall -Wextra -Werror \
        -I "$ROOT/native" -I "$ROOT/native/vendor" \
        -c "$ROOT/native/eris_wgpu.c" -o "$obj"
    rm -f "$dest/liberis_wgpu.a"
    "$AR" rcs "$dest/liberis_wgpu.a" "$obj"
    echo "Built $dest/liberis_wgpu.a (+ staged libwgpu_native.a)"
}

build_abi "android/arm64-v8a" "aarch64-linux-android24" "aarch64"
build_abi "android/x86_64"    "x86_64-linux-android24"  "x86_64"
echo "Android prebuilts ready (wgpu-native $WGPU_TAG, static)."
