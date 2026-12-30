# eris-wgpu

Reusable **`wgpu-native` (WebGPU)** 2D GPU rendering library for [ErisScript](https://github.com/ErisScript/erisscript).

`eris-wgpu` は [ErisScript](https://github.com/ErisScript/erisscript) 向けの汎用 **`wgpu-native` (WebGPU)** 2D 描画ライブラリです。[Eriten](https://github.com/ErisScript/eriten) などのゲームエンジンや GUI アプリの描画バックエンドとして独立管理・再利用できます。

## Features / 主な機能

- **WebGPU (`wgpu-native` v29) Device, Queue & Swapchain** — Headless or windowed (`WGPUSurface` via dynamically loaded X11 on Linux, Win32 HWND on Windows, `CAMetalLayer` hook on macOS) with event polling and clean shutdown.
- **Dynamic GPU Texture & Shader Pools** — Growable `WGPUTexture` / shader pools (initial 256 images / 64 shaders, auto-doubling) with CPU staging, dirty tracking, `clear()` CPU/GPU sync, `wgpuQueueWriteTexture` uploads, and `wgpuBufferMapAsync` readback.
- **Batched Sprite/Quad Rendering** — Consecutive quads sharing destination, source, blend, filter, and color matrix batch into a single indexed GPU draw call with cached per-texture `WGPUBindGroup`s and draw-call instrumentation (`wgpuDrawCallCount`).
- **All 13 Ebiten Blend Modes** — `SourceOver`, `Copy`, `Lighter`, `Clear`, `DestinationOver`, `SourceIn`, `DestinationIn`, `SourceOut`, `DestinationOut`, `SourceAtop`, `DestinationAtop`, `Xor`, `Multiply`.
- **5×4 Color Matrix (`ColorM`)** — Full affine RGBA transformation on textured quads and triangles.
- **2D Triangle Mesh Pipeline (`DrawTriangles`)** — Indexed vertex-colored & textured triangles with `ClampToZero`, `Repeat`, and `ClampToEdge` addressing.
- **Custom WGSL Fragment Shaders** — `newWgpuShader` with validation error scope diagnostics (`wgpuLastError`), `setVec4` (8 uniform slots), up to **4 texture slots** (`tex0..tex3`), `drawRectShader`/`4`, and `drawTrianglesShader`/`4`.
- **Batched WGSL Vector SDF & Bitmap Text** — Rounded rectangles, borders, circles, stroked rings, capsule anti-aliased lines, and bitmap text with strict painter Z-order flushing.
- **Safe ErisScript API** — Consumers never need `unsafe` blocks or direct C header bindings.

## Install (Zero C Compiler Required / C コンパイル不要)

`eris-wgpu` ships precompiled bridge archives (`prebuilt/linux-x86_64/liberis_wgpu.a`, `prebuilt/windows-x86_64/eris_wgpu.lib`) and vendored headers for the pinned **`wgpu-native v29.0.1.1`** ABI in `native/vendor/webgpu/`. Full runtime bundles (including the pinned `wgpu-native` shared library) are mirrored on **this repository's GitHub Releases**, insulating users from breaking upstream `gfx-rs/wgpu-native` updates.

```bash
eris search eris-wgpu
eris install eris-wgpu

WGPU_PKG_DIR="${ERIS_HOME:-$HOME/.eris}/store/registry/eris-wgpu-0.3.0"
bash "$WGPU_PKG_DIR/scripts/fetch-prebuilt.sh"
```

On Windows PowerShell:

```powershell
& "$env:USERPROFILE\.eris\store\registry\eris-wgpu-0.3.0\scripts\fetch-prebuilt.ps1"
```

## Test / テスト

```bash
bash scripts/fetch-prebuilt.sh
eris build tests/test_wgpu.ers --release \
  -I native -I native/vendor \
  -L prebuilt/linux-x86_64 \
  --link eris_wgpu --link wgpu_native \
  -o /tmp/test_wgpu
LD_LIBRARY_PATH="prebuilt/linux-x86_64" /tmp/test_wgpu
```

<details>
<summary>Optional: Rebuilding the C bridge from source</summary>

```bash
bash native/build.sh native/build/liberis_wgpu.a
```

On Windows PowerShell:

```powershell
.\native\build.ps1
```

</details>

## Used By / 利用プロジェクト

- [ErisScript/eriten](https://github.com/ErisScript/eriten) — Ebiten-compatible 2D game engine (pure ErisScript)

## License / ライセンス

MIT — Copyright (c) 2026 ErisScript Organization
