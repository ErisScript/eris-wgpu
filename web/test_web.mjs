import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { loadErisWgpuApp } from "./eris_wgpu_web.js";

const wasmPath = path.join(import.meta.dirname, "demo.wasm");
const bytes = fs.readFileSync(wasmPath);

const app = await loadErisWgpuApp(bytes, { preferWebGPU: false });
assert.equal(app.runtime.backend, "software");
assert.ok(app.runtime.adapterName.startsWith("Web"), `expected Web adapter, got ${app.runtime.adapterName}`);

// Render initial frame
const draws0 = Number(app.step(16.666));
assert.ok(draws0 >= 3, `expected >= 3 draw calls, got ${draws0}`);
const sum0 = Number(app.exports.web_pixel_checksum());
assert.ok(sum0 > 0, "expected non-blank rendered framebuffer");

// Simulate mouse move + click + Space key and render next frame
app.runtime.pushEvent(3, 250, 180);
app.runtime.pushEvent(4, 0, 0);
app.runtime.pushEvent(1, 32, 0);
const draws1 = Number(app.step(33.333));
assert.ok(draws1 >= 3, `expected >= 3 draw calls on frame 2, got ${draws1}`);
assert.equal(Number(app.exports.web_click_count()), 1, "expected click counter to increment");
const sum1 = Number(app.exports.web_pixel_checksum());
assert.notEqual(sum0, sum1, "expected animation/input to change rendered pixels");

console.log(`PASS eris-wgpu web test: bytes=${bytes.length} draws=${draws1} checksum0=${sum0} checksum1=${sum1} clicks=1`);
