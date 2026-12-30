#!/usr/bin/env bash
# Fetch the pinned prebuilt eris-wgpu + wgpu-native runtime bundle from ErisScript/eris-wgpu Releases.
# Zero C compilation and zero direct dependency on upstream gfx-rs/wgpu-native required.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(grep -oE 'version *= *"[^"]+"' "$ROOT/eris.toml" | head -n 1 | cut -d'"' -f2)"
TAG="${1:-${ERIS_WGPU_PREBUILT_TAG:-v${VERSION}}}"

OS="$(uname -s)"
ARCH="$(uname -m)"
case "${OS}-${ARCH}" in
    Linux-x86_64|Linux-amd64)
        PLATFORM="linux-x86_64"
        RUNTIME_LIB="libwgpu_native.so"
        ARCHIVE="eris-wgpu-prebuilt-linux-x86_64.tar.gz"
        ;;
    Darwin-arm64|Darwin-aarch64)
        PLATFORM="macos-arm64"
        RUNTIME_LIB="libwgpu_native.dylib"
        ARCHIVE="eris-wgpu-prebuilt-macos-arm64.tar.gz"
        ;;
    *)
        echo "Unsupported platform for fetch-prebuilt.sh: ${OS}-${ARCH}" >&2
        exit 1
        ;;
esac

DEST="$ROOT/prebuilt/$PLATFORM"
mkdir -p "$DEST"

if [ -f "$DEST/$RUNTIME_LIB" ] && [ -f "$DEST/liberis_wgpu.a" ]; then
    echo "Prebuilt $PLATFORM bundle already present in $DEST"
    echo "Link flags: -L $DEST --link eris_wgpu --link wgpu_native"
    exit 0
fi

URL="https://github.com/ErisScript/eris-wgpu/releases/download/${TAG}/${ARCHIVE}"
TMP="$(mktemp "/tmp/${ARCHIVE}.XXXXXX")"
trap 'rm -f "$TMP"' EXIT

echo "Downloading $URL ..."
curl -fSL "$URL" -o "$TMP"
tar -xzf "$TMP" -C "$DEST"
echo "Installed prebuilt $PLATFORM bundle to $DEST"
echo "Link flags: -L $DEST --link eris_wgpu --link wgpu_native"
