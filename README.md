# eris-wgpu

Reusable **`wgpu-native` (WebGPU)** 2D GPU rendering library for [ErisScript](https://github.com/ErisScript/erisscript).

`eris-wgpu` は [ErisScript](https://github.com/ErisScript/erisscript) 向けの汎用 **`wgpu-native` (WebGPU)** 2D 描画ライブラリです。[wgpui-kit](https://github.com/ErisScript/wgpui-kit) や [Eriten](https://github.com/ErisScript/eriten) などの UI ツールキット・ゲームエンジンの描画バックエンドとして独立管理・再利用できます。

## Features / 主な機能

- **WebGPU (`wgpu-native` v29) Device, Queue & Swapchain** — Headless or windowed (`WGPUSurface` via dynamically loaded X11 on Linux, Win32 HWND on Windows, `CAMetalLayer` hook on macOS) with event polling and clean shutdown.
- **Dynamic GPU Texture & Shader Pools** — Growable `WGPUTexture` / shader pools (initial 256 images / 64 shaders, auto-doubling) with CPU staging, dirty tracking, `clear()` CPU/GPU sync, `wgpuQueueWriteTexture` uploads, and `wgpuBufferMapAsync` readback.
- **Batched Sprite/Quad Rendering** — Consecutive quads sharing destination, source, blend, filter, and color matrix batch into a single indexed GPU draw call with cached per-texture `WGPUBindGroup`s and draw-call instrumentation (`wgpuDrawCallCount`).
- **All 13 Ebiten Blend Modes** — `SourceOver`, `Copy`, `Lighter`, `Clear`, `DestinationOver`, `SourceIn`, `DestinationIn`, `SourceOut`, `DestinationOut`, `SourceAtop`, `DestinationAtop`, `Xor`, `Multiply`.
- **5×4 Color Matrix (`ColorM`)** — Full affine RGBA transformation on textured quads and triangles.
- **2D Triangle Mesh Pipeline (`DrawTriangles`)** — Indexed vertex-colored & textured triangles with `ClampToZero`, `Repeat`, and `ClampToEdge` addressing.
- **Custom WGSL Fragment Shaders** — `newWgpuShader` with validation error scope diagnostics (`wgpuLastError`), `setVec4` (8 uniform slots), up to **4 texture slots** (`tex0..tex3`), `drawRectShader`/`4`, and `drawTrianglesShader`/`4`.
- **Compute Shaders (v0.5.0)** — Typed GPU storage buffers (`f32`/`u32`) with CPU staging (`set*`/`upload`/`download`/`get*`), WGSL compute kernels via `newComputeShaderF32`/`U32` (`fn eris_compute(id)` over `eris_data0`/`eris_data1`), and synchronous readback — verified numerically on real GPUs up to 100,000-element dispatches.
- **3D Meshes (v0.6.0, Roadmap #33 slice 1)** — Indexed triangle meshes with per-vertex colors and a per-draw MVP uniform, rendered into any surface with a Depth32Float depth buffer (Less compare — nearer fragments win regardless of draw order), row-major `mat4*` helpers (perspective / rotate / translate / scale), and a per-face-colored cube builder — verified pixel-exactly on a real GPU, including a depth-order proof.
- **Textured + Lit 3D Meshes (v0.7.0, Roadmap #33 slice 2)** — An extended vertex format (position + color + uv + normal) with a second pipeline: any `Surface` can be bound as a mesh texture (Nearest/Linear), and a staged directional light shades fragments by `texel * vcolor * (ambient + diffuse * max(dot(N, L), 0))` — verified pixel-exactly on a real GPU (four-quadrant texture mapping, perpendicular/back-facing clamps, a 45° dot-product check, lit depth composition).
- **Android Surface Support (v0.8.0)** — The standard window API (`wgpuWindowOpen` / `wgpuWindowPoll` / `wgpuWindowPresent`) presents on Android: the native layer creates the swapchain from the Activity's `ANativeWindow` (acquired through the ErisScript runtime bridge), follows window create/resize/destroy across the Activity lifecycle, and reports resizes as ordinary resize events. Apps need **no Android-specific code** — build per-ABI bridge archives with `native/build-android.ps1` / `.sh` (wgpu-native is linked statically) and package with `eris build --target android-apk` (see `examples/android_window.ers` and `scripts/package-android-example.ps1` / `.sh`). On-device rendering verification is still pending (no emulator/device available); build, static link, APK packaging and signing are verified.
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

## Minimal Examples / 最小サンプル

### 1. Headless `Surface` Drawing & RGBA Readback

```ts
import { newSurface, wgpuAdapterInfo, wgpuFlush, wgpuDrawCallCount, wgpuShutdown } from "eris-wgpu";

const surf = newSurface(320, 240);
surf.clear(0.06, 0.09, 0.16, 1.0);
surf.drawRect(24.0, 24.0, 272.0, 192.0, 0.11, 0.15, 0.22, 1.0, 12.0, 1.0, 0.25, 0.30, 0.38, 1.0);
surf.drawCircle(160.0, 120.0, 44.0, 0.88, 0.11, 0.28, 1.0, 0.0);
surf.drawLine(40.0, 200.0, 280.0, 40.0, 2.5, 0.29, 0.87, 0.50, 1.0);
surf.drawText(42.0, 42.0, "Hello eris-wgpu!", 1.4, 0.98, 0.98, 0.99, 1.0);
wgpuFlush();

const pixels: uint8[] = surf.readRgba();
console.log(`adapter=${wgpuAdapterInfo()} draws=${wgpuDrawCallCount()} bytes=${pixels.length}`);
surf.dispose();
wgpuShutdown();
```

### 2. Custom WGSL Fragment Shader

```ts
import { newSurface, newWgpuShader, WGPU_BLEND_SOURCE_OVER, WGPU_FILTER_LINEAR, wgpuShutdown } from "eris-wgpu";

const surf = newSurface(256, 256);
const shader = newWgpuShader("return vec4<f32>(uv.x, uv.y, u.p0.x, 1.0);");
shader.setVec4(0, 0.75, 0.0, 0.0, 1.0);
surf.drawRectShader(shader, 256.0, 256.0, 0, 0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, WGPU_BLEND_SOURCE_OVER, WGPU_FILTER_LINEAR);
shader.dispose();
surf.dispose();
wgpuShutdown();
```

### 3. Windowed Event Loop

```ts
import {
  newSurface, wgpuWindowOpen, wgpuWindowIsOpen, wgpuWindowPoll,
  wgpuWindowEventCount, wgpuWindowEventType, wgpuWindowEventA, wgpuWindowEventB,
  wgpuWindowPresent, wgpuWindowClose, wgpuShutdown, WGPU_EVENT_MOUSE_DOWN,
} from "eris-wgpu";

if (wgpuWindowOpen("eris-wgpu Demo", 800, 600, true)) {
  const surf = newSurface(800, 600);
  while (wgpuWindowIsOpen() && wgpuWindowPoll()) {
    const n = wgpuWindowEventCount();
    for (let i = 0; i < n; i++) {
      if (wgpuWindowEventType(i) === WGPU_EVENT_MOUSE_DOWN) {
        console.log(`click ${wgpuWindowEventA(i)}, ${wgpuWindowEventB(i)}`);
      }
    }
    surf.clear(0.05, 0.05, 0.06, 1.0);
    surf.drawCircle(400.0, 300.0, 80.0, 0.94, 0.25, 0.37, 1.0, 0.0);
    wgpuWindowPresent(surf.id);
  }
  surf.dispose();
  wgpuWindowClose();
}
wgpuShutdown();
```

## Complete API Reference / 全エクスポート API 一覧

### Constants / 定数

| Symbol | Value | Description |
| --- | --- | --- |
| `ERIS_WGPU_VERSION` | `"0.8.0"` | ライブラリバージョン文字列 |
| `WGPU_BLEND_SOURCE_OVER` | `0` | 通常のアルファ合成 |
| `WGPU_BLEND_COPY` | `1` | コピー（上書き） |
| `WGPU_BLEND_LIGHTER` | `2` | 加算合成 |
| `WGPU_BLEND_CLEAR` | `3` | クリア |
| `WGPU_BLEND_DESTINATION_OVER` | `4` | 背面合成 |
| `WGPU_BLEND_SOURCE_IN` | `5` | Source In |
| `WGPU_BLEND_DESTINATION_IN` | `6` | Destination In |
| `WGPU_BLEND_SOURCE_OUT` | `7` | Source Out |
| `WGPU_BLEND_DESTINATION_OUT` | `8` | Destination Out |
| `WGPU_BLEND_SOURCE_ATOP` | `9` | Source Atop |
| `WGPU_BLEND_DESTINATION_ATOP` | `10` | Destination Atop |
| `WGPU_BLEND_XOR` | `11` | XOR |
| `WGPU_BLEND_MULTIPLY` | `12` | 乗算合成 |
| `WGPU_FILTER_NEAREST` | `0` | 最近傍補間（ドット絵向け） |
| `WGPU_FILTER_LINEAR` | `1` | バイリニア補間 |
| `WGPU_ADDRESS_CLAMP_TO_ZERO` | `0` | 範囲外を透明にクランプ |
| `WGPU_ADDRESS_REPEAT` | `1` | 繰り返し |
| `WGPU_ADDRESS_CLAMP_TO_EDGE` | `2` | 端ピクセルでクランプ |
| `WGPU_EVENT_KEY_DOWN` | `1` | キー押下イベント (`a` = keyCode) |
| `WGPU_EVENT_KEY_UP` | `2` | キー解放イベント (`a` = keyCode) |
| `WGPU_EVENT_MOUSE_MOVE` | `3` | マウス移動 (`a` = x, `b` = y) |
| `WGPU_EVENT_MOUSE_DOWN` | `4` | マウス押下 (`a` = x, `b` = y) |
| `WGPU_EVENT_MOUSE_UP` | `5` | マウス解放 (`a` = x, `b` = y) |
| `WGPU_EVENT_WHEEL` | `6` | ホイール (`a` = dx, `b` = dy) |
| `WGPU_EVENT_RESIZE` | `7` | リサイズ (`a` = width, `b` = height) |
| `WGPU_EVENT_CHAR` | `8` | 文字入力 (`a` = Unicode code point) |
| `WGPU_BUFFER_F32` | `0` | コンピュートバッファの要素型 `f32` |
| `WGPU_BUFFER_U32` | `1` | コンピュートバッファの要素型 `u32` |
| `WGPU_COMPUTE_WORKGROUP_SIZE` | `64` | コンピュートディスパッチのワークグループ幅 |

### Lifecycle & Diagnostics / ライフサイクル・診断

| Function | Description |
| --- | --- |
| `wgpuInit(): void` | WebGPU アダプタ・デバイス・キュー・パイプラインを初期化（多重呼び出し安全） |
| `wgpuShutdown(): void` | 全 GPU リソースを解放して終了 |
| `wgpuIsInitialized(): bool` | 初期化済みかどうかを返す |
| `wgpuPrintAdapter(): void` | 使用中の GPU アダプタ情報を標準出力に表示 |
| `wgpuAdapterInfo(): string` | GPU アダプタ名・バックエンド情報を文字列で返す |
| `wgpuFlush(): void` | 蓄積されたバッチ描画コマンドを GPU へフラッシュ |
| `wgpuDrawCallCount(): int` | 累計ドローコール数を返す |
| `wgpuResetDrawCallCount(): void` | ドローコールカウンタをリセット |
| `wgpuLastError(): string` | 直近の WGSL シェーダ検証・GPU エラーメッセージを返す |

### High-Level `Surface` / テクスチャ・描画サーフェス

| Symbol | Description |
| --- | --- |
| `newSurface(width: int, height: int): Surface` | GPU テクスチャ兼レンダーターゲットを作成 |
| `Surface.width(): int` / `height(): int` | 幅 / 高さを取得 |
| `Surface.clear(r, g, b, a): void` | 指定 RGBA (0.0–1.0) で全面クリア |
| `Surface.setPixel(x, y, r, g, b, a): void` | CPU ステージングバッファの 1 ピクセルを設定 (0–255) |
| `Surface.upload(): void` | `setPixel` の変更を GPU テクスチャへ転送 |
| `Surface.drawSurface(src, sx, sy, sw, sh, m00, m01, m02, m10, m11, m12, cr, cg, cb, ca, blend, filter): void` | アフィン変換＋乗算色付きで別 `Surface` を描画 |
| `Surface.drawRectShader(shader, w, h, src0Id, src1Id, m00..m12, blend, filter): void` | カスタム WGSL シェーダで矩形描画 |
| `Surface.drawRect(x, y, w, h, r, g, b, a, radius, borderW, br, bg, bb, ba): void` | 角丸・枠線付き SDF 矩形を描画 |
| `Surface.drawCircle(cx, cy, radius, r, g, b, a, strokeW): void` | 塗りつぶしまたはリング SDF 円を描画（`strokeW=0` で塗り） |
| `Surface.drawLine(x0, y0, x1, y1, width, r, g, b, a): void` | アンチエイリアス付きカプセル線分を描画 |
| `Surface.drawText(x, y, text, scale, r, g, b, a): void` | 5×7 ビットマップテキストを描画 |
| `Surface.readRgba(): uint8[]` | GPU テクスチャを RGBA8 バイト配列として読み戻し |
| `Surface.dispose(): void` | GPU テクスチャを破棄 |

### High-Level `WgpuShader` / カスタム WGSL シェーダ

| Symbol | Description |
| --- | --- |
| `newWgpuShader(wgslBody: string): WgpuShader` | WGSL フラグメント本体からシェーダをコンパイル |
| `WgpuShader.setVec4(slot: int, x, y, z, w): void` | uniform スロット `0..7` に `vec4<f32>` を設定 |
| `WgpuShader.dispose(): void` | シェーダリソースを破棄 |

### Compute Shaders / コンピュートシェーダ (Roadmap #34)

カーネル本体は `fn eris_compute(id: u32)` を定義します。ブリッジが `@group(0)` の
`eris_data0`（binding 0）と `eris_data1`（binding 1、`var<storage, read_write>`、
`F32` 版は `array<f32>` / `U32` 版は `array<u32>`）と `@workgroup_size(64)` の
`main` ラッパーを供給します。要系数が 64 の倍数でない場合は本体側で
`arrayLength(&eris_data0)` による境界チェックが必要です。バッファは画像と同じ
CPU ステージング方式（`set*` → `upload` → ディスパッチ → `download` → `get*`）で、
`download` はネイティブでは同期読み戻しです。

```eris
const input = newComputeBufferF32([1.0, 2.0, 3.0, 4.0]);
const output = new ComputeBuffer(wgpuBufferCreateF32(4), 4, WGPU_BUFFER_F32);
const kernel = newComputeShaderF32(
  "fn eris_compute(id: u32) {\n" +
  "  if (id >= arrayLength(&eris_data0)) { return; }\n" +
  "  eris_data1[id] = eris_data0[id] * 2.0;\n" +
  "}\n");
kernel.dispatch2(input, output, wgpuComputeWorkgroups(4));
output.download(); // [2.0, 4.0, 6.0, 8.0]
```

| Symbol | Description |
| --- | --- |
| `newComputeBufferF32(values: float64[]): ComputeBuffer` | `f32` バッファを作成し初期値をアップロード |
| `newComputeBufferU32(values: int[]): ComputeBuffer` | `u32` バッファを作成し初期値をアップロード |
| `ComputeBuffer.setF32/getF32(idx, ...)` / `setU32/getU32` | CPU ステージングへの要素読み書き（型違いはビットキャスト） |
| `ComputeBuffer.upload(): void` / `download(): void` | ステージング → GPU / GPU → ステージング（同期） |
| `ComputeBuffer.dispose(): void` | バッファを破棄 |
| `newComputeShaderF32(wgslBody: string): ComputeShader` | `f32` カーネルをコンパイル（検証エラーは例外＋`wgpuLastError`） |
| `newComputeShaderU32(wgslBody: string): ComputeShader` | `u32` カーネルをコンパイル |
| `ComputeShader.dispatch2(a, b, workgroups): void` | `a`→`eris_data0`、`b`→`eris_data1` でディスパッチ |
| `ComputeShader.dispatch1(a, workgroups): void` | 同一バッファを両バインディングに使うインプレース実行 |
| `ComputeShader.dispose(): void` | パイプラインを破棄 |
| `wgpuComputeWorkgroups(count: int): int` | 要素数から必要なワークグループ数を計算 |
| `wgpuBufferCreate(count, kind): int` ほか `wgpuBuffer*` / `wgpuCompute*` | 低レベル ID ベース API |

### Low-Level Texture, ColorM, Triangles, Shader & SDF API

| Function | Description |
| --- | --- |
| `wgpuColorMReset(): void` | 現在の 5×4 カラー行列を単位行列へリセット |
| `wgpuColorMSetRow(row, c0, c1, c2, c3, c4): void` | カラー行列の指定行 `0..3` を設定 |
| `wgpuTextureCreate(w, h): int` / `wgpuTextureDestroy(id): void` | 生テクスチャ ID を作成 / 破棄 |
| `wgpuTextureWidth(id): int` / `wgpuTextureHeight(id): int` | 生テクスチャの幅 / 高さを取得 |
| `wgpuTextureClear(id, r, g, b, a): void` | 生テクスチャを指定色でクリア |
| `wgpuTextureSetPixel(id, x, y, r, g, b, a): void` / `wgpuTextureUpload(id): void` | 1 ピクセル更新 / GPU アップロード |
| `wgpuTextureReadRgba(id): uint8[]` | 生テクスチャを RGBA8 配列で読み戻し |
| `wgpuDrawTexturedQuad(dst, src, sx, sy, sw, sh, m00..m12, cr, cg, cb, ca, blend, filter): void` | テクスチャ矩形バッチ描画 |
| `wgpuDrawTexturedQuadColorM(dst, src, sx, sy, sw, sh, m00..m12, blend, filter): void` | 5×4 `ColorM` 適用テクスチャ矩形描画 |
| `wgpuTriBegin(): void` | 三角形メッシュバッチを開始 |
| `wgpuTriVertex(dstX, dstY, srcX, srcY, r, g, b, a): void` | 頂点（宛先座標・UV・頂点色）を追加 |
| `wgpuTriIndex(idx: int): void` | 三角形インデックスを追加 |
| `wgpuTriDraw(dst, src, blend, filter, address, useColorM): void` | 構築した三角形メッシュを描画 |
| `wgpuShaderCreate(wgslBody): int` / `wgpuShaderDestroy(id): void` | 生シェーダ ID を作成 / 破棄 |
| `wgpuShaderSetVec4(id, slot, x, y, z, w): void` | 生シェーダの uniform `vec4` を設定 |
| `wgpuDrawRectShader(dst, shader, w, h, src0, src1, m00..m12, blend, filter): void` | 2 テクスチャスロットのカスタムシェーダ矩形描画 |
| `wgpuDrawRectShader4(dst, shader, w, h, src0..src3, m00..m12, blend, filter): void` | 4 テクスチャスロットのカスタムシェーダ矩形描画 |
| `wgpuDrawTrianglesShader(dst, shader, src0, src1, blend, filter): void` | 2 テクスチャスロットのカスタムシェーダ三角形描画 |
| `wgpuDrawTrianglesShader4(dst, shader, src0..src3, blend, filter): void` | 4 テクスチャスロットのカスタムシェーダ三角形描画 |
| `wgpuDrawRect(...)` / `wgpuDrawCircle(...)` / `wgpuDrawLine(...)` / `wgpuDrawText(...)` | 生テクスチャ ID 向け SDF プリミティブ・テキスト描画 |

### 3D Meshes / 3D メッシュ (Roadmap #33)

Indexed triangle meshes with per-vertex colors, rendered into a surface
with a depth buffer (`Depth32Float`, Less compare): nearer fragments win
regardless of draw order. Matrices are row-major `float64[16]`
(`m[row * 4 + col]`, `clip = M * v`); the bridge transposes them into the
WGSL column-major uniform layout.

| Function / Class | Description |
| --- | --- |
| `Mesh3DBuilder().vertex(x, y, z, r, g, b).triangle(a, b, c).build(): Mesh3D` | Stage vertices (position + color) and indices, then commit to GPU buffers |
| `mesh.renderTo(target, mvp, clear, r, g, b, a): void` | Draw into a `Surface`; the depth buffer persists per target across calls so scenes compose by depth, and `clear` resets both color and depth |
| `newCubeMesh3D(halfSize, faceColors): Mesh3D` | Axis-aligned cube; `faceColors` = 18 floats (rgb for +X, -X, +Y, -Y, +Z, -Z) |
| `mat4Identity / mat4Multiply / mat4Translate / mat4Scale / mat4RotateX/Y/Z` | Row-major 4x4 helpers; `mat4Multiply(a, b)` applies `b` first |
| `mat4Perspective(fovY, aspect, near, far)` | Right-handed projection for WebGPU clip space (NDC depth 0..1) |
| `mat4TransformPoint(m, x, y, z): float64[]` | CPU-side transform with perspective divide (returns NDC) |
| `wgpuMesh3dBegin / Vertex / Index / Commit / Destroy / IndexCount / SetMvp / Render` | Low-level bridge functions |
| `LitMesh3DBuilder().vertex(x, y, z, r, g, b, u, v, nx, ny, nz).triangle(a, b, c).build(): Mesh3D` | Stage textured + lit vertices (position + color + uv + normal) and indices, then commit to GPU buffers |
| `mesh.setTexture(texture: Surface): void` / `mesh.clearTexture(): void` / `mesh.textureId(): int` | Bind any `Surface` as the mesh texture (none = white fallback); sampled with the vertex uvs |
| `mesh.setTextureFilter(WGPU_FILTER_NEAREST / WGPU_FILTER_LINEAR): void` | Texture sampling filter (default Linear) |
| `wgpuMesh3dSetLight(dx, dy, dz, diffuse, ambient): void` | Stage the directional light for subsequent lit renders: `(dx, dy, dz)` = direction TO the light in model space; shade = `ambient + diffuse * max(dot(N, L), 0)` (defaults: dir (0,0,1), diffuse 1, ambient 0) |
| `newCubeMesh3DLit(halfSize, faceColors): Mesh3D` | Lit cube: same geometry/colors as `newCubeMesh3D`, plus outward face normals and uvs in corner order (a bound texture appears in Surface pixel orientation on the +Z face) |

```ers
const cube = newCubeMesh3D(1.0, [
  1.0, 0.0, 0.0,  0.0, 1.0, 1.0,  0.0, 1.0, 0.0,
  1.0, 0.0, 1.0,  0.0, 0.0, 1.0,  1.0, 1.0, 0.0,
]);
const mvp = mat4Multiply(
  mat4Perspective(Math.PI / 3.0, 1.0, 0.1, 100.0),
  mat4Multiply(mat4Translate(0.0, 0.0, -4.0), mat4RotateY(0.6)),
);
cube.renderTo(surface, mvp, true, 0.1, 0.1, 0.1, 1.0);
```

Slice 1 scope: fixed standard shader (vertex colors). Slice 2 (v0.7.0)
adds textures and directional lighting through the lit vertex format
above; normals are used in model space (no normal matrix yet). glTF
loading, PBR materials, and shadow maps remain follow-up slices of
Roadmap #33.

### Window & Swapchain / ウィンドウ・入力イベント

| Function | Description |
| --- | --- |
| `wgpuWindowOpen(title, width, height, resizable): bool` | OS ウィンドウと `WGPUSurface` スワップチェーンを作成 |
| `wgpuWindowClose(): void` | ウィンドウとスワップチェーンを閉じる |
| `wgpuWindowIsOpen(): bool` | ウィンドウが開いている間 `true` |
| `wgpuWindowSetTitle(title): void` / `wgpuWindowSetSize(w, h): void` | タイトル / サイズを変更 |
| `wgpuWindowWidth(): int` / `wgpuWindowHeight(): int` | 現在のクライアントサイズを取得 |
| `wgpuWindowPoll(): bool` | OS イベントをポンプ（閉じる要求時 `false`） |
| `wgpuWindowEventCount(): int` | 今フレームのイベント数を返す |
| `wgpuWindowEventType(idx): int` | イベント種別（`WGPU_EVENT_*`）を返す |
| `wgpuWindowEventA(idx): int` / `wgpuWindowEventB(idx): int` | イベント引数 A / B を返す |
| `wgpuWindowPresent(srcId: int): bool` | 指定テクスチャをスワップチェーンへ表示 |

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

Compute API tests (GPU required; numerically verified against CPU results):

```bash
eris build tests/test_compute.ers --release \
  -I native -I native/vendor \
  -L prebuilt/linux-x86_64 \
  --link eris_wgpu --link wgpu_native \
  -o /tmp/test_compute
LD_LIBRARY_PATH="prebuilt/linux-x86_64" /tmp/test_compute
```

3D mesh tests (GPU required; pixel-verified, including the depth-order proof):

```bash
eris build tests/test_mesh3d.ers --release \
  -I native -I native/vendor \
  -L prebuilt/linux-x86_64 \
  --link eris_wgpu --link wgpu_native \
  -o /tmp/test_mesh3d
LD_LIBRARY_PATH="prebuilt/linux-x86_64" /tmp/test_mesh3d
```

Textured + lit 3D mesh tests (GPU required; pixel-verified texture
mapping and directional-light shading):

```bash
eris build tests/test_mesh3d_textured.ers --release \
  -I native -I native/vendor \
  -L prebuilt/linux-x86_64 \
  --link eris_wgpu --link wgpu_native \
  -o /tmp/test_mesh3d_textured
LD_LIBRARY_PATH="prebuilt/linux-x86_64" /tmp/test_mesh3d_textured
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

## Web Support (WebAssembly + WebGPU / Canvas2D Fallback)

`eris-wgpu` v0.4.0 runs directly in web browsers with zero code changes in callers. [`web/eris_wgpu_web.js`](web/eris_wgpu_web.js) implements all 80 `eris_wgpu_*` C FFI symbols in JavaScript using **browser WebGPU (`navigator.gpu`)** with the exact same WGSL shaders and 13 blend modes as native, and automatically falls back to a **Canvas2D / RGBA software rasterizer** when WebGPU is unavailable (older browsers or Node.js).

Compute shaders (v0.5.0) run on the WebGPU backend; on the software backend compute creation fails with an explicit error (no WGSL engine). One Web difference: WebGPU buffer readback is asynchronous, so `ComputeBuffer.download()` starts the readback and staging reflects the results once the map resolves, whereas native blocks until the data is back.

3D meshes (v0.6.0) likewise run on the WebGPU backend (real depth-tested render pipelines); on the software backend `Mesh3D.renderTo` fails with an explicit error (no 3D rasterizer). The target image's CPU staging is refreshed asynchronously after a render, the same readback difference as compute. Textured + lit meshes (v0.7.0) share the same WebGPU-only rule and the same staged-light semantics.

```bash
# Build examples/web_demo.ers -> web/demo.wasm
bash scripts/build-web.sh

# Run automated Node.js verification test
node web/test_web.mjs

# Serve web/ locally and open in a browser
python3 -m http.server 8080 --directory web
```

```js
import { loadErisWgpuApp } from "./eris_wgpu_web.js";
const app = await loadErisWgpuApp("./demo.wasm", { canvas: document.querySelector("canvas") });
app.startLoop();
```

## Used By / 利用プロジェクト

- [ErisScript/wgpui-kit](https://github.com/ErisScript/wgpui-kit) — Hybrid immediate/retained GPU UI toolkit (JSX & fluent API)
- [ErisScript/eriten](https://github.com/ErisScript/eriten) — Ebiten v2-compatible 2D game engine (pure ErisScript)

## License / ライセンス

MIT — Copyright (c) 2026 ErisScript Organization

### Unified entry point (desktop = Web)

Libraries built on eris-wgpu (eriten `runGame`, eris-phaser `Game.run()`, wgpui-kit `App.runWindow`) share **one code path**:
on desktop they block in the native loop; on the Web (`wgpuIsWeb()`) they register a per-frame callback with
`wgpuWebSetFrame(fn)` and return. The JS loader drives it through the exported `eris_web_frame(dtMs)`
(requires ErisScript >= v1.4.3). Write a plain `main()` that calls `runGame(...)` and end the file with `main();`.

### macOS

`eris_wgpu_window_open` now creates a native Cocoa `NSWindow` + `CAMetalLayer` (pure C via the Objective-C runtime) with
keyboard/mouse/wheel/resize events. Link with `-framework Cocoa -framework QuartzCore -framework Metal -lobjc`.
