# eris-wgpu

Reusable **`wgpu-native` (WebGPU)** 2D GPU rendering library for [ErisScript](https://github.com/ErisScript/erisscript).

`eris-wgpu` は [ErisScript](https://github.com/ErisScript/erisscript) 向けの汎用 **`wgpu-native` (WebGPU)** 2D 描画ライブラリです。[Eriten](https://github.com/ErisScript/eriten) などのゲームエンジンや GUI アプリの描画バックエンドとして独立管理・再利用できます。

## Features / 主な機能

- **Headless WebGPU (`wgpu-native` v29) Device & Queue** — Adapter discovery, resource lifecycle, built-in 1×1 white texture, and clean shutdown.
- **GPU Texture Pool (`WGPUTexture`)** — Up to 256 RGBA8 textures with CPU staging, dirty tracking, `clear()` CPU/GPU sync, `wgpuQueueWriteTexture` uploads, and `wgpuBufferMapAsync` readback.
- **All 13 Ebiten Blend Modes** — `SourceOver`, `Copy`, `Lighter`, `Clear`, `DestinationOver`, `SourceIn`, `DestinationIn`, `SourceOut`, `DestinationOut`, `SourceAtop`, `DestinationAtop`, `Xor`, `Multiply`.
- **5×4 Color Matrix (`ColorM`)** — Full affine RGBA transformation on textured quads and triangles.
- **2D Triangle Mesh Pipeline (`DrawTriangles`)** — Indexed vertex-colored & textured triangles with `ClampToZero`, `Repeat`, and `ClampToEdge` addressing.
- **Custom WGSL Fragment Shaders** — `newWgpuShader`, `setVec4` (8 uniform slots), `drawRectShader`, and `drawTrianglesShader`.
- **Batched WGSL Vector SDF & Bitmap Text** — Rounded rectangles, borders, circles, stroked rings, capsule anti-aliased lines, and bitmap text with strict painter Z-order flushing.
- **Safe ErisScript API** — Consumers never need `unsafe` blocks or direct C header bindings.

## Install / インストール

```bash
eris search eris-wgpu
eris install eris-wgpu
```

Download [`wgpu-native`](https://github.com/gfx-rs/wgpu-native/releases) (`v29.0.1.1`) and build the thin C bridge:

```bash
export WGPU_NATIVE_DIR=/path/to/wgpu-native
bash native/build.sh native/build/liberis_wgpu.a
```

On Windows PowerShell:

```powershell
.\native\build.ps1 -WgpuDir C:\path\to\wgpu-native
```

## Test / テスト

```bash
eris build tests/test_wgpu.ers --release \
  -I "$WGPU_NATIVE_DIR/include" -I native \
  -L "$WGPU_NATIVE_DIR/lib" -L native/build \
  --link eris_wgpu --link wgpu_native \
  -o /tmp/test_wgpu
LD_LIBRARY_PATH="$WGPU_NATIVE_DIR/lib" /tmp/test_wgpu
```

## Used By / 利用プロジェクト

- [ErisScript/eriten](https://github.com/ErisScript/eriten) — Ebiten-compatible 2D game engine (pure ErisScript)

## License / ライセンス

MIT — Copyright (c) 2026 ErisScript Organization
