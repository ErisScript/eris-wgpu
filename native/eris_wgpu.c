#include "eris_wgpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "webgpu/webgpu.h"
#include "webgpu/wgpu.h"

#define ERIS_WGPU_MAX_IMAGES 64
#define ERIS_WGPU_MAX_PRIMS  512
#define ERIS_WGPU_MAX_SPANS  256
#define ERIS_WGPU_MAX_CHARS  4096

typedef struct {
    int32_t in_use;
    int32_t width;
    int32_t height;
    int32_t dirty;
    uint8_t *cpu_rgba;
    WGPUTexture tex;
    WGPUTextureView view;
} ErisWgpuImage;

typedef struct {
    float dst_w, dst_h, src_w, src_h;
    float sx, sy, sw, sh;
    float m00, m01, m02, pad0;
    float m10, m11, m12, pad1;
    float cr, cg, cb, ca;
} SpriteUniform;

typedef struct {
    float width, height;
    uint32_t prim_count;
    uint32_t span_count;
} VecGlobals;

/* kind: 0 = rounded rect (optional border), 1 = circle (fill/stroke), 2 = capsule line */
typedef struct {
    float g0, g1, g2, g3;
    float fill_r, fill_g, fill_b, fill_a;
    float border_r, border_g, border_b, border_a;
    float radius, border_w, kind, pad0;
} VecPrim;

typedef struct {
    float x, y, scale, pad0;
    float r, g, b, a;
    uint32_t char_start, char_len, pad1, pad2;
} VecTextSpan;

static WGPUInstance g_instance = NULL;
static WGPUAdapter g_adapter = NULL;
static WGPUDevice g_device = NULL;
static WGPUQueue g_queue = NULL;

static WGPUShaderModule g_sprite_shader = NULL;
static WGPUBindGroupLayout g_sprite_bgl = NULL;
static WGPUPipelineLayout g_sprite_pl = NULL;
static WGPURenderPipeline g_sprite_pipe_over = NULL;
static WGPURenderPipeline g_sprite_pipe_copy = NULL;
static WGPURenderPipeline g_sprite_pipe_add = NULL;
static WGPUBuffer g_sprite_ubuf = NULL;
static WGPUSampler g_sampler_nearest = NULL;
static WGPUSampler g_sampler_linear = NULL;

static WGPUShaderModule g_vec_shader = NULL;
static WGPUBindGroupLayout g_vec_bgl = NULL;
static WGPUPipelineLayout g_vec_pl = NULL;
static WGPURenderPipeline g_vec_pipe = NULL;
static WGPUBuffer g_vec_globals_buf = NULL;
static WGPUBuffer g_vec_prims_buf = NULL;
static WGPUBuffer g_vec_spans_buf = NULL;
static WGPUBuffer g_vec_chars_buf = NULL;
static WGPUBuffer g_vec_font_buf = NULL;
static WGPUBindGroup g_vec_bg = NULL;

static ErisWgpuImage g_images[ERIS_WGPU_MAX_IMAGES];
static char g_adapter_name[256] = "unknown";

static int32_t g_vec_dst = 0;
static VecPrim g_prims[ERIS_WGPU_MAX_PRIMS];
static uint32_t g_prim_count = 0;
static VecTextSpan g_spans[ERIS_WGPU_MAX_SPANS];
static uint32_t g_span_count = 0;
static uint32_t g_chars[ERIS_WGPU_MAX_CHARS];
static uint32_t g_char_count = 0;

static uint8_t *g_read_rgba = NULL;
static int32_t g_read_len = 0;
static int32_t g_read_cap = 0;

/* Standard 5x7 ASCII bitmap font (32..126), bit 4 is leftmost pixel. */
static const uint8_t FONT_5X7[95][7] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00}, /* ' ' */
    {0x04,0x04,0x04,0x04,0x04,0x00,0x04}, /* '!' */
    {0x0A,0x0A,0x00,0x00,0x00,0x00,0x00}, /* '"' */
    {0x0A,0x0A,0x1F,0x0A,0x1F,0x0A,0x0A}, /* '#' */
    {0x04,0x0F,0x14,0x0E,0x05,0x1E,0x04}, /* '$' */
    {0x18,0x19,0x02,0x04,0x08,0x13,0x03}, /* '%' */
    {0x08,0x14,0x14,0x08,0x15,0x12,0x0D}, /* '&' */
    {0x04,0x04,0x08,0x00,0x00,0x00,0x00}, /* ''' */
    {0x02,0x04,0x08,0x08,0x08,0x04,0x02}, /* '(' */
    {0x08,0x04,0x02,0x02,0x02,0x04,0x08}, /* ')' */
    {0x00,0x04,0x15,0x0E,0x15,0x04,0x00}, /* '*' */
    {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}, /* '+' */
    {0x00,0x00,0x00,0x00,0x04,0x04,0x08}, /* ',' */
    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}, /* '-' */
    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}, /* '.' */
    {0x01,0x01,0x02,0x04,0x08,0x10,0x10}, /* '/' */
    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, /* '0' */
    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, /* '1' */
    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, /* '2' */
    {0x1F,0x02,0x04,0x06,0x01,0x11,0x0E}, /* '3' */
    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, /* '4' */
    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}, /* '5' */
    {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, /* '6' */
    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, /* '7' */
    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, /* '8' */
    {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}, /* '9' */
    {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}, /* ':' */
    {0x00,0x04,0x04,0x00,0x04,0x04,0x08}, /* ';' */
    {0x02,0x04,0x08,0x10,0x08,0x04,0x02}, /* '<' */
    {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}, /* '=' */
    {0x08,0x04,0x02,0x01,0x02,0x04,0x08}, /* '>' */
    {0x0E,0x11,0x01,0x02,0x04,0x00,0x04}, /* '?' */
    {0x0E,0x11,0x17,0x15,0x17,0x10,0x0E}, /* '@' */
    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, /* 'A' */
    {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, /* 'B' */
    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, /* 'C' */
    {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}, /* 'D' */
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, /* 'E' */
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}, /* 'F' */
    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, /* 'G' */
    {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, /* 'H' */
    {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, /* 'I' */
    {0x07,0x02,0x02,0x02,0x02,0x12,0x0C}, /* 'J' */
    {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, /* 'K' */
    {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}, /* 'L' */
    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, /* 'M' */
    {0x11,0x19,0x15,0x13,0x11,0x11,0x11}, /* 'N' */
    {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, /* 'O' */
    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, /* 'P' */
    {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, /* 'Q' */
    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}, /* 'R' */
    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, /* 'S' */
    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, /* 'T' */
    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, /* 'U' */
    {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, /* 'V' */
    {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, /* 'W' */
    {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}, /* 'X' */
    {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, /* 'Y' */
    {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, /* 'Z' */
    {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}, /* '[' */
    {0x10,0x10,0x08,0x04,0x02,0x01,0x01}, /* '\' */
    {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}, /* ']' */
    {0x04,0x0A,0x11,0x00,0x00,0x00,0x00}, /* '^' */
    {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}, /* '_' */
    {0x08,0x04,0x02,0x00,0x00,0x00,0x00}, /* '`' */
    {0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F}, /* 'a' */
    {0x10,0x10,0x1E,0x11,0x11,0x11,0x1E}, /* 'b' */
    {0x00,0x00,0x0E,0x11,0x10,0x11,0x0E}, /* 'c' */
    {0x01,0x01,0x0F,0x11,0x11,0x11,0x0F}, /* 'd' */
    {0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E}, /* 'e' */
    {0x06,0x09,0x08,0x1C,0x08,0x08,0x08}, /* 'f' */
    {0x00,0x0F,0x11,0x11,0x0F,0x01,0x0E}, /* 'g' */
    {0x10,0x10,0x16,0x19,0x11,0x11,0x11}, /* 'h' */
    {0x04,0x00,0x0C,0x04,0x04,0x04,0x0E}, /* 'i' */
    {0x02,0x00,0x06,0x02,0x02,0x12,0x0C}, /* 'j' */
    {0x10,0x10,0x12,0x14,0x18,0x14,0x12}, /* 'k' */
    {0x0C,0x04,0x04,0x04,0x04,0x04,0x0E}, /* 'l' */
    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11}, /* 'm' */
    {0x00,0x00,0x16,0x19,0x11,0x11,0x11}, /* 'n' */
    {0x00,0x00,0x0E,0x11,0x11,0x11,0x0E}, /* 'o' */
    {0x00,0x00,0x1E,0x11,0x1E,0x10,0x10}, /* 'p' */
    {0x00,0x00,0x0F,0x11,0x0F,0x01,0x01}, /* 'q' */
    {0x00,0x00,0x16,0x19,0x10,0x10,0x10}, /* 'r' */
    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E}, /* 's' */
    {0x08,0x08,0x1C,0x08,0x08,0x09,0x06}, /* 't' */
    {0x00,0x00,0x11,0x11,0x11,0x13,0x0D}, /* 'u' */
    {0x00,0x00,0x11,0x11,0x11,0x0A,0x04}, /* 'v' */
    {0x00,0x00,0x11,0x11,0x15,0x15,0x0A}, /* 'w' */
    {0x00,0x00,0x11,0x0A,0x04,0x0A,0x11}, /* 'x' */
    {0x00,0x00,0x11,0x11,0x0F,0x01,0x0E}, /* 'y' */
    {0x00,0x00,0x1F,0x02,0x04,0x08,0x1F}, /* 'z' */
    {0x02,0x04,0x04,0x08,0x04,0x04,0x02}, /* '{' */
    {0x04,0x04,0x04,0x04,0x04,0x04,0x04}, /* '|' */
    {0x08,0x04,0x04,0x02,0x04,0x04,0x08}, /* '}' */
    {0x00,0x08,0x15,0x02,0x00,0x00,0x00}, /* '~' */
};

static const char *SPRITE_WGSL =
"struct SpriteU {\n"
"  size: vec4<f32>,\n"
"  src: vec4<f32>,\n"
"  m0: vec4<f32>,\n"
"  m1: vec4<f32>,\n"
"  color: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> u: SpriteU;\n"
"@group(0) @binding(1) var samp: sampler;\n"
"@group(0) @binding(2) var tex: texture_2d<f32>;\n"
"struct VsOut {\n"
"  @builtin(position) pos: vec4<f32>,\n"
"  @location(0) uv: vec2<f32>,\n"
"};\n"
"@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {\n"
"  var corners = array<vec2<f32>, 6>(\n"
"    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),\n"
"    vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0)\n"
"  );\n"
"  let c = corners[vid];\n"
"  let lx = c.x * u.src.z;\n"
"  let ly = c.y * u.src.w;\n"
"  let dx = u.m0.x * lx + u.m0.y * ly + u.m0.z;\n"
"  let dy = u.m1.x * lx + u.m1.y * ly + u.m1.z;\n"
"  let ndc_x = (dx / u.size.x) * 2.0 - 1.0;\n"
"  let ndc_y = 1.0 - (dy / u.size.y) * 2.0;\n"
"  var out: VsOut;\n"
"  out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);\n"
"  out.uv = vec2<f32>((u.src.x + c.x * u.src.z) / u.size.z, (u.src.y + c.y * u.src.w) / u.size.w);\n"
"  return out;\n"
"}\n"
"@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
"  let t = textureSample(tex, samp, in.uv);\n"
"  return t * u.color;\n"
"}\n";

static const char *VECTOR_WGSL =
"struct Globals {\n"
"  width: f32,\n"
"  height: f32,\n"
"  prim_count: u32,\n"
"  span_count: u32,\n"
"};\n"
"struct Prim {\n"
"  geom: vec4<f32>,\n"
"  fill: vec4<f32>,\n"
"  border: vec4<f32>,\n"
"  params: vec4<f32>,\n"
"};\n"
"struct TextSpan {\n"
"  pos_scale: vec4<f32>,\n"
"  color: vec4<f32>,\n"
"  span_info: vec4<u32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> g: Globals;\n"
"@group(0) @binding(1) var<storage, read> prims: array<Prim>;\n"
"@group(0) @binding(2) var<storage, read> spans: array<TextSpan>;\n"
"@group(0) @binding(3) var<storage, read> chars: array<u32>;\n"
"@group(0) @binding(4) var<storage, read> font_rows: array<u32>;\n"
"@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {\n"
"  var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n"
"  return vec4<f32>(pts[vid], 0.0, 1.0);\n"
"}\n"
"fn sd_rbox(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {\n"
"  let rr = min(r, min(b.x, b.y));\n"
"  let q = abs(p) - b + vec2<f32>(rr, rr);\n"
"  return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - rr;\n"
"}\n"
"fn sd_seg(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {\n"
"  let pa = p - a;\n"
"  let ba = b - a;\n"
"  let denom = max(dot(ba, ba), 0.0001);\n"
"  let h = clamp(dot(pa, ba) / denom, 0.0, 1.0);\n"
"  return length(pa - ba * h);\n"
"}\n"
"fn blend_over(dst: vec4<f32>, src: vec3<f32>, sa: f32) -> vec4<f32> {\n"
"  let oa = sa + dst.a * (1.0 - sa);\n"
"  if (oa <= 0.0001) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }\n"
"  let oc = (src * sa + dst.rgb * dst.a * (1.0 - sa)) / oa;\n"
"  return vec4<f32>(oc, oa);\n"
"}\n"
"@fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {\n"
"  let p = frag.xy;\n"
"  var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n"
"  for (var i: u32 = 0u; i < g.prim_count; i = i + 1u) {\n"
"    let pr = prims[i];\n"
"    let kind = pr.params.z;\n"
"    if (kind < 0.5) {\n"
"      let half = pr.geom.zw * 0.5;\n"
"      let center = pr.geom.xy + half;\n"
"      let d = sd_rbox(p - center, half, pr.params.x);\n"
"      if (pr.fill.a > 0.001) {\n"
"        let cov = clamp(0.5 - d, 0.0, 1.0);\n"
"        if (cov > 0.0) { acc = blend_over(acc, pr.fill.rgb, pr.fill.a * cov); }\n"
"      }\n"
"      let bw = pr.params.y;\n"
"      if (bw > 0.0 && pr.border.a > 0.001) {\n"
"        let ring = abs(d + bw * 0.5) - bw * 0.5;\n"
"        let bcov = clamp(0.5 - ring, 0.0, 1.0);\n"
"        if (bcov > 0.0) { acc = blend_over(acc, pr.border.rgb, pr.border.a * bcov); }\n"
"      }\n"
"    } else if (kind < 1.5) {\n"
"      let d = length(p - pr.geom.xy) - pr.params.x;\n"
"      let sw = pr.params.y;\n"
"      if (sw <= 0.0) {\n"
"        let cov = clamp(0.5 - d, 0.0, 1.0);\n"
"        if (cov > 0.0) { acc = blend_over(acc, pr.fill.rgb, pr.fill.a * cov); }\n"
"      } else {\n"
"        let ring = abs(d) - sw * 0.5;\n"
"        let cov = clamp(0.5 - ring, 0.0, 1.0);\n"
"        if (cov > 0.0) { acc = blend_over(acc, pr.fill.rgb, pr.fill.a * cov); }\n"
"      }\n"
"    } else {\n"
"      let d = sd_seg(p, pr.geom.xy, pr.geom.zw) - pr.params.x * 0.5;\n"
"      let cov = clamp(0.5 - d, 0.0, 1.0);\n"
"      if (cov > 0.0) { acc = blend_over(acc, pr.fill.rgb, pr.fill.a * cov); }\n"
"    }\n"
"  }\n"
"  for (var s: u32 = 0u; s < g.span_count; s = s + 1u) {\n"
"    let sp = spans[s];\n"
"    let sc = sp.pos_scale.z;\n"
"    let lx = p.x - sp.pos_scale.x;\n"
"    let ly = p.y - sp.pos_scale.y;\n"
"    let n = sp.span_info.y;\n"
"    if (ly < 0.0 || ly >= 7.0 * sc || lx < 0.0 || lx >= f32(n) * 6.0 * sc) { continue; }\n"
"    let cell = u32(lx / (6.0 * sc));\n"
"    if (cell >= n) { continue; }\n"
"    let gx_f = (lx - f32(cell) * 6.0 * sc) / sc;\n"
"    if (gx_f >= 5.0) { continue; }\n"
"    let gx = u32(gx_f);\n"
"    let gy = u32(ly / sc);\n"
"    let ch = chars[sp.span_info.x + cell];\n"
"    if (ch < 32u || ch > 126u) { continue; }\n"
"    let row_bits = font_rows[(ch - 32u) * 7u + gy];\n"
"    if (((row_bits >> (4u - gx)) & 1u) != 0u) {\n"
"      acc = blend_over(acc, sp.color.rgb, sp.color.a);\n"
"    }\n"
"  }\n"
"  return acc;\n"
"}\n";

static WGPUStringView sv(const char *s) {
    WGPUStringView v;
    v.data = s;
    v.length = s ? strlen(s) : 0;
    return v;
}

static uint32_t align256(uint32_t n) {
    return (n + 255u) & ~255u;
}

static ErisWgpuImage *get_img(int32_t id) {
    if (id < 1 || id > ERIS_WGPU_MAX_IMAGES) return NULL;
    ErisWgpuImage *img = &g_images[id - 1];
    return img->in_use ? img : NULL;
}

typedef struct { int done; WGPURequestAdapterStatus status; WGPUAdapter adapter; } AdapterReq;
static void on_adapter(WGPURequestAdapterStatus st, WGPUAdapter ad, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    AdapterReq *req = (AdapterReq *)u1;
    req->status = st;
    req->adapter = ad;
    req->done = 1;
}

typedef struct { int done; WGPURequestDeviceStatus status; WGPUDevice device; } DeviceReq;
static void on_device(WGPURequestDeviceStatus st, WGPUDevice dv, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    DeviceReq *req = (DeviceReq *)u1;
    req->status = st;
    req->device = dv;
    req->done = 1;
}

typedef struct { int done; WGPUMapAsyncStatus status; } MapReq;
static void on_map(WGPUMapAsyncStatus st, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    MapReq *req = (MapReq *)u1;
    req->status = st;
    req->done = 1;
}

static WGPURenderPipeline make_sprite_pipeline(int32_t blend_mode) {
    WGPUBlendState bs;
    memset(&bs, 0, sizeof(bs));
    bs.color.operation = WGPUBlendOperation_Add;
    bs.alpha.operation = WGPUBlendOperation_Add;
    if (blend_mode == 1) {
        /* Copy / Replace */
        bs.color.srcFactor = WGPUBlendFactor_One;
        bs.color.dstFactor = WGPUBlendFactor_Zero;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_Zero;
    } else if (blend_mode == 2) {
        /* Lighter / Additive */
        bs.color.srcFactor = WGPUBlendFactor_SrcAlpha;
        bs.color.dstFactor = WGPUBlendFactor_One;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_One;
    } else {
        /* SourceOver (standard alpha blending) */
        bs.color.srcFactor = WGPUBlendFactor_SrcAlpha;
        bs.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
    }

    WGPUColorTargetState cts;
    memset(&cts, 0, sizeof(cts));
    cts.format = WGPUTextureFormat_RGBA8Unorm;
    cts.blend = &bs;
    cts.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fs;
    memset(&fs, 0, sizeof(fs));
    fs.module = g_sprite_shader;
    fs.entryPoint = sv("fs_main");
    fs.targetCount = 1;
    fs.targets = &cts;

    WGPURenderPipelineDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.layout = g_sprite_pl;
    rpd.vertex.module = g_sprite_shader;
    rpd.vertex.entryPoint = sv("vs_main");
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &fs;
    return wgpuDeviceCreateRenderPipeline(g_device, &rpd);
}

int32_t eris_wgpu_init(void) {
    if (g_device) return 0;

    g_instance = wgpuCreateInstance(NULL);
    if (!g_instance) return -1;

    AdapterReq ast;
    memset(&ast, 0, sizeof(ast));
    WGPURequestAdapterOptions aopts;
    memset(&aopts, 0, sizeof(aopts));
    WGPURequestAdapterCallbackInfo acb;
    memset(&acb, 0, sizeof(acb));
    acb.mode = WGPUCallbackMode_AllowSpontaneous;
    acb.callback = on_adapter;
    acb.userdata1 = &ast;
    wgpuInstanceRequestAdapter(g_instance, &aopts, acb);
    if (!ast.done || ast.status != WGPURequestAdapterStatus_Success || !ast.adapter) return -2;
    g_adapter = ast.adapter;

    WGPUAdapterInfo info;
    memset(&info, 0, sizeof(info));
    if (wgpuAdapterGetInfo(g_adapter, &info) == WGPUStatus_Success) {
        size_t n = info.device.length;
        if (n >= sizeof(g_adapter_name)) n = sizeof(g_adapter_name) - 1;
        if (info.device.data && n > 0) {
            memcpy(g_adapter_name, info.device.data, n);
            g_adapter_name[n] = '\0';
        }
        wgpuAdapterInfoFreeMembers(info);
    }

    DeviceReq dst;
    memset(&dst, 0, sizeof(dst));
    WGPUDeviceDescriptor ddesc;
    memset(&ddesc, 0, sizeof(ddesc));
    WGPURequestDeviceCallbackInfo dcb;
    memset(&dcb, 0, sizeof(dcb));
    dcb.mode = WGPUCallbackMode_AllowSpontaneous;
    dcb.callback = on_device;
    dcb.userdata1 = &dst;
    wgpuAdapterRequestDevice(g_adapter, &ddesc, dcb);
    if (!dst.done || dst.status != WGPURequestDeviceStatus_Success || !dst.device) return -3;
    g_device = dst.device;
    g_queue = wgpuDeviceGetQueue(g_device);
    if (!g_queue) return -4;

    /* ---- Sprite Pipeline ---- */
    WGPUShaderSourceWGSL s_wgsl;
    memset(&s_wgsl, 0, sizeof(s_wgsl));
    s_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    s_wgsl.code = sv(SPRITE_WGSL);
    WGPUShaderModuleDescriptor s_smd;
    memset(&s_smd, 0, sizeof(s_smd));
    s_smd.nextInChain = &s_wgsl.chain;
    s_smd.label = sv("eriten_sprite_wgsl");
    g_sprite_shader = wgpuDeviceCreateShaderModule(g_device, &s_smd);
    if (!g_sprite_shader) return -5;

    WGPUBindGroupLayoutEntry sbgle[3];
    memset(sbgle, 0, sizeof(sbgle));
    sbgle[0].binding = 0;
    sbgle[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    sbgle[0].buffer.type = WGPUBufferBindingType_Uniform;
    sbgle[1].binding = 1;
    sbgle[1].visibility = WGPUShaderStage_Fragment;
    sbgle[1].sampler.type = WGPUSamplerBindingType_Filtering;
    sbgle[2].binding = 2;
    sbgle[2].visibility = WGPUShaderStage_Fragment;
    sbgle[2].texture.sampleType = WGPUTextureSampleType_Float;
    sbgle[2].texture.viewDimension = WGPUTextureViewDimension_2D;

    WGPUBindGroupLayoutDescriptor sbgld;
    memset(&sbgld, 0, sizeof(sbgld));
    sbgld.entryCount = 3;
    sbgld.entries = sbgle;
    g_sprite_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &sbgld);

    WGPUPipelineLayoutDescriptor spld;
    memset(&spld, 0, sizeof(spld));
    spld.bindGroupLayoutCount = 1;
    spld.bindGroupLayouts = &g_sprite_bgl;
    g_sprite_pl = wgpuDeviceCreatePipelineLayout(g_device, &spld);

    g_sprite_pipe_over = make_sprite_pipeline(0);
    g_sprite_pipe_copy = make_sprite_pipeline(1);
    g_sprite_pipe_add  = make_sprite_pipeline(2);
    if (!g_sprite_pipe_over || !g_sprite_pipe_copy || !g_sprite_pipe_add) return -6;

    WGPUBufferDescriptor bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    bdesc.size = sizeof(SpriteUniform);
    g_sprite_ubuf = wgpuDeviceCreateBuffer(g_device, &bdesc);

    WGPUSamplerDescriptor samp_d;
    memset(&samp_d, 0, sizeof(samp_d));
    samp_d.addressModeU = WGPUAddressMode_ClampToEdge;
    samp_d.addressModeV = WGPUAddressMode_ClampToEdge;
    samp_d.addressModeW = WGPUAddressMode_ClampToEdge;
    samp_d.magFilter = WGPUFilterMode_Nearest;
    samp_d.minFilter = WGPUFilterMode_Nearest;
    samp_d.mipmapFilter = WGPUMipmapFilterMode_Nearest;
    samp_d.maxAnisotropy = 1;
    g_sampler_nearest = wgpuDeviceCreateSampler(g_device, &samp_d);

    samp_d.magFilter = WGPUFilterMode_Linear;
    samp_d.minFilter = WGPUFilterMode_Linear;
    g_sampler_linear = wgpuDeviceCreateSampler(g_device, &samp_d);

    /* ---- Vector SDF & Text Pipeline ---- */
    WGPUShaderSourceWGSL v_wgsl;
    memset(&v_wgsl, 0, sizeof(v_wgsl));
    v_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    v_wgsl.code = sv(VECTOR_WGSL);
    WGPUShaderModuleDescriptor v_smd;
    memset(&v_smd, 0, sizeof(v_smd));
    v_smd.nextInChain = &v_wgsl.chain;
    v_smd.label = sv("eriten_vector_wgsl");
    g_vec_shader = wgpuDeviceCreateShaderModule(g_device, &v_smd);
    if (!g_vec_shader) return -7;

    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    bdesc.size = sizeof(VecGlobals);
    g_vec_globals_buf = wgpuDeviceCreateBuffer(g_device, &bdesc);

    bdesc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    bdesc.size = sizeof(g_prims);
    g_vec_prims_buf = wgpuDeviceCreateBuffer(g_device, &bdesc);

    bdesc.size = sizeof(g_spans);
    g_vec_spans_buf = wgpuDeviceCreateBuffer(g_device, &bdesc);

    bdesc.size = sizeof(g_chars);
    g_vec_chars_buf = wgpuDeviceCreateBuffer(g_device, &bdesc);

    uint32_t font_u32[95 * 7];
    for (int i = 0; i < 95; i++) {
        for (int r = 0; r < 7; r++) {
            font_u32[i * 7 + r] = (uint32_t)FONT_5X7[i][r];
        }
    }
    bdesc.size = sizeof(font_u32);
    g_vec_font_buf = wgpuDeviceCreateBuffer(g_device, &bdesc);
    wgpuQueueWriteBuffer(g_queue, g_vec_font_buf, 0, font_u32, sizeof(font_u32));

    WGPUBindGroupLayoutEntry vbgle[5];
    memset(vbgle, 0, sizeof(vbgle));
    for (uint32_t i = 0; i < 5; i++) {
        vbgle[i].binding = i;
        vbgle[i].visibility = WGPUShaderStage_Fragment;
        vbgle[i].buffer.type = (i == 0) ? WGPUBufferBindingType_Uniform : WGPUBufferBindingType_ReadOnlyStorage;
    }
    WGPUBindGroupLayoutDescriptor vbgld;
    memset(&vbgld, 0, sizeof(vbgld));
    vbgld.entryCount = 5;
    vbgld.entries = vbgle;
    g_vec_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &vbgld);

    WGPUBindGroupEntry vbge[5];
    memset(vbge, 0, sizeof(vbge));
    WGPUBuffer vbufs[5] = { g_vec_globals_buf, g_vec_prims_buf, g_vec_spans_buf, g_vec_chars_buf, g_vec_font_buf };
    uint64_t vsizes[5] = { sizeof(VecGlobals), sizeof(g_prims), sizeof(g_spans), sizeof(g_chars), sizeof(font_u32) };
    for (uint32_t i = 0; i < 5; i++) {
        vbge[i].binding = i;
        vbge[i].buffer = vbufs[i];
        vbge[i].offset = 0;
        vbge[i].size = vsizes[i];
    }
    WGPUBindGroupDescriptor vbgd;
    memset(&vbgd, 0, sizeof(vbgd));
    vbgd.layout = g_vec_bgl;
    vbgd.entryCount = 5;
    vbgd.entries = vbge;
    g_vec_bg = wgpuDeviceCreateBindGroup(g_device, &vbgd);

    WGPUPipelineLayoutDescriptor vpld;
    memset(&vpld, 0, sizeof(vpld));
    vpld.bindGroupLayoutCount = 1;
    vpld.bindGroupLayouts = &g_vec_bgl;
    g_vec_pl = wgpuDeviceCreatePipelineLayout(g_device, &vpld);

    WGPUBlendState vbs;
    memset(&vbs, 0, sizeof(vbs));
    vbs.color.operation = WGPUBlendOperation_Add;
    vbs.color.srcFactor = WGPUBlendFactor_SrcAlpha;
    vbs.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
    vbs.alpha.operation = WGPUBlendOperation_Add;
    vbs.alpha.srcFactor = WGPUBlendFactor_One;
    vbs.alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;

    WGPUColorTargetState vcts;
    memset(&vcts, 0, sizeof(vcts));
    vcts.format = WGPUTextureFormat_RGBA8Unorm;
    vcts.blend = &vbs;
    vcts.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState vfs;
    memset(&vfs, 0, sizeof(vfs));
    vfs.module = g_vec_shader;
    vfs.entryPoint = sv("fs_main");
    vfs.targetCount = 1;
    vfs.targets = &vcts;

    WGPURenderPipelineDescriptor vrpd;
    memset(&vrpd, 0, sizeof(vrpd));
    vrpd.layout = g_vec_pl;
    vrpd.vertex.module = g_vec_shader;
    vrpd.vertex.entryPoint = sv("vs_main");
    vrpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    vrpd.multisample.count = 1;
    vrpd.multisample.mask = 0xFFFFFFFFu;
    vrpd.fragment = &vfs;
    g_vec_pipe = wgpuDeviceCreateRenderPipeline(g_device, &vrpd);
    if (!g_vec_pipe) return -8;

    return 0;
}

void eris_wgpu_shutdown(void) {
    eris_wgpu_flush();
    for (int32_t i = 1; i <= ERIS_WGPU_MAX_IMAGES; i++) {
        eris_wgpu_image_destroy(i);
    }
    free(g_read_rgba);
    g_read_rgba = NULL; g_read_len = 0; g_read_cap = 0;

    if (g_vec_pipe) { wgpuRenderPipelineRelease(g_vec_pipe); g_vec_pipe = NULL; }
    if (g_vec_pl) { wgpuPipelineLayoutRelease(g_vec_pl); g_vec_pl = NULL; }
    if (g_vec_bg) { wgpuBindGroupRelease(g_vec_bg); g_vec_bg = NULL; }
    if (g_vec_bgl) { wgpuBindGroupLayoutRelease(g_vec_bgl); g_vec_bgl = NULL; }
    if (g_vec_font_buf) { wgpuBufferRelease(g_vec_font_buf); g_vec_font_buf = NULL; }
    if (g_vec_chars_buf) { wgpuBufferRelease(g_vec_chars_buf); g_vec_chars_buf = NULL; }
    if (g_vec_spans_buf) { wgpuBufferRelease(g_vec_spans_buf); g_vec_spans_buf = NULL; }
    if (g_vec_prims_buf) { wgpuBufferRelease(g_vec_prims_buf); g_vec_prims_buf = NULL; }
    if (g_vec_globals_buf) { wgpuBufferRelease(g_vec_globals_buf); g_vec_globals_buf = NULL; }
    if (g_vec_shader) { wgpuShaderModuleRelease(g_vec_shader); g_vec_shader = NULL; }

    if (g_sampler_linear) { wgpuSamplerRelease(g_sampler_linear); g_sampler_linear = NULL; }
    if (g_sampler_nearest) { wgpuSamplerRelease(g_sampler_nearest); g_sampler_nearest = NULL; }
    if (g_sprite_ubuf) { wgpuBufferRelease(g_sprite_ubuf); g_sprite_ubuf = NULL; }
    if (g_sprite_pipe_add) { wgpuRenderPipelineRelease(g_sprite_pipe_add); g_sprite_pipe_add = NULL; }
    if (g_sprite_pipe_copy) { wgpuRenderPipelineRelease(g_sprite_pipe_copy); g_sprite_pipe_copy = NULL; }
    if (g_sprite_pipe_over) { wgpuRenderPipelineRelease(g_sprite_pipe_over); g_sprite_pipe_over = NULL; }
    if (g_sprite_pl) { wgpuPipelineLayoutRelease(g_sprite_pl); g_sprite_pl = NULL; }
    if (g_sprite_bgl) { wgpuBindGroupLayoutRelease(g_sprite_bgl); g_sprite_bgl = NULL; }
    if (g_sprite_shader) { wgpuShaderModuleRelease(g_sprite_shader); g_sprite_shader = NULL; }

    if (g_queue) { wgpuQueueRelease(g_queue); g_queue = NULL; }
    if (g_device) { wgpuDeviceRelease(g_device); g_device = NULL; }
    if (g_adapter) { wgpuAdapterRelease(g_adapter); g_adapter = NULL; }
    if (g_instance) { wgpuInstanceRelease(g_instance); g_instance = NULL; }
}

void eris_wgpu_print_adapter(void) {
    printf("eris_wgpu_adapter: %s\n", g_adapter_name);
    fflush(stdout);
}

int32_t eris_wgpu_adapter_len(void) {
    return (int32_t)strlen(g_adapter_name);
}

int32_t eris_wgpu_adapter_u8(int32_t idx) {
    int32_t len = (int32_t)strlen(g_adapter_name);
    if (idx < 0 || idx >= len) return -1;
    return (int32_t)(unsigned char)g_adapter_name[idx];
}

int32_t eris_wgpu_image_create(int32_t width, int32_t height) {
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    if (width <= 0 || height <= 0) return -2;
    int slot = -1;
    for (int i = 0; i < ERIS_WGPU_MAX_IMAGES; i++) {
        if (!g_images[i].in_use) { slot = i; break; }
    }
    if (slot < 0) return -3;

    size_t sz = (size_t)width * (size_t)height * 4u;
    uint8_t *cpu = (uint8_t *)calloc(sz, 1);
    if (!cpu) return -4;

    WGPUTextureDescriptor td;
    memset(&td, 0, sizeof(td));
    td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_RenderAttachment |
               WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
    td.dimension = WGPUTextureDimension_2D;
    td.size.width = (uint32_t)width;
    td.size.height = (uint32_t)height;
    td.size.depthOrArrayLayers = 1;
    td.format = WGPUTextureFormat_RGBA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    WGPUTexture tex = wgpuDeviceCreateTexture(g_device, &td);
    if (!tex) { free(cpu); return -5; }

    WGPUTextureViewDescriptor tvd;
    memset(&tvd, 0, sizeof(tvd));
    tvd.format = WGPUTextureFormat_RGBA8Unorm;
    tvd.dimension = WGPUTextureViewDimension_2D;
    tvd.baseMipLevel = 0;
    tvd.mipLevelCount = 1;
    tvd.baseArrayLayer = 0;
    tvd.arrayLayerCount = 1;
    WGPUTextureView view = wgpuTextureCreateView(tex, &tvd);
    if (!view) { wgpuTextureRelease(tex); free(cpu); return -6; }

    g_images[slot].in_use = 1;
    g_images[slot].width = width;
    g_images[slot].height = height;
    g_images[slot].dirty = 0;
    g_images[slot].cpu_rgba = cpu;
    g_images[slot].tex = tex;
    g_images[slot].view = view;

    /* Initialize GPU texture to transparent black (0,0,0,0) */
    eris_wgpu_image_clear(slot + 1, 0.0, 0.0, 0.0, 0.0);
    return slot + 1;
}

void eris_wgpu_image_destroy(int32_t id) {
    ErisWgpuImage *img = get_img(id);
    if (!img) return;
    if (g_vec_dst == id) eris_wgpu_flush();
    if (img->view) wgpuTextureViewRelease(img->view);
    if (img->tex) wgpuTextureRelease(img->tex);
    free(img->cpu_rgba);
    memset(img, 0, sizeof(*img));
}

int32_t eris_wgpu_image_width(int32_t id) {
    ErisWgpuImage *img = get_img(id);
    return img ? img->width : 0;
}

int32_t eris_wgpu_image_height(int32_t id) {
    ErisWgpuImage *img = get_img(id);
    return img ? img->height : 0;
}

void eris_wgpu_flush(void) {
    if (!g_device || g_vec_dst == 0 || (g_prim_count == 0 && g_span_count == 0)) {
        g_prim_count = 0;
        g_span_count = 0;
        g_char_count = 0;
        g_vec_dst = 0;
        return;
    }
    ErisWgpuImage *dst = get_img(g_vec_dst);
    if (!dst) {
        g_prim_count = 0; g_span_count = 0; g_char_count = 0; g_vec_dst = 0;
        return;
    }
    if (dst->dirty) eris_wgpu_image_upload(g_vec_dst);

    VecGlobals gl;
    gl.width = (float)dst->width;
    gl.height = (float)dst->height;
    gl.prim_count = g_prim_count;
    gl.span_count = g_span_count;
    wgpuQueueWriteBuffer(g_queue, g_vec_globals_buf, 0, &gl, sizeof(gl));
    if (g_prim_count > 0) {
        wgpuQueueWriteBuffer(g_queue, g_vec_prims_buf, 0, g_prims, g_prim_count * sizeof(VecPrim));
    }
    if (g_span_count > 0) {
        wgpuQueueWriteBuffer(g_queue, g_vec_spans_buf, 0, g_spans, g_span_count * sizeof(VecTextSpan));
    }
    if (g_char_count > 0) {
        wgpuQueueWriteBuffer(g_queue, g_vec_chars_buf, 0, g_chars, g_char_count * sizeof(uint32_t));
    }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPURenderPassColorAttachment ca;
    memset(&ca, 0, sizeof(ca));
    ca.view = dst->view;
    ca.loadOp = WGPULoadOp_Load;
    ca.storeOp = WGPUStoreOp_Store;
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;

    WGPURenderPassDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &ca;

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(pass, g_vec_pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, g_vec_bg, 0, NULL);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);

    g_prim_count = 0;
    g_span_count = 0;
    g_char_count = 0;
    g_vec_dst = 0;
}

static void ensure_vec_dst(int32_t dst_id) {
    if (g_vec_dst != 0 && g_vec_dst != dst_id) {
        eris_wgpu_flush();
    }
    g_vec_dst = dst_id;
}

void eris_wgpu_image_clear(int32_t id, double r, double g, double b, double a) {
    ErisWgpuImage *img = get_img(id);
    if (!img || !g_device) return;
    if (g_vec_dst == id) {
        g_prim_count = 0; g_span_count = 0; g_char_count = 0; g_vec_dst = 0;
    } else if (g_vec_dst != 0) {
        eris_wgpu_flush();
    }
    img->dirty = 0;
    if (img->cpu_rgba) {
        double cr = r < 0.0 ? 0.0 : (r > 1.0 ? 1.0 : r);
        double cg = g < 0.0 ? 0.0 : (g > 1.0 ? 1.0 : g);
        double cb = b < 0.0 ? 0.0 : (b > 1.0 ? 1.0 : b);
        double ca_d = a < 0.0 ? 0.0 : (a > 1.0 ? 1.0 : a);
        uint8_t br = (uint8_t)lround(cr * 255.0);
        uint8_t bg = (uint8_t)lround(cg * 255.0);
        uint8_t bb = (uint8_t)lround(cb * 255.0);
        uint8_t ba = (uint8_t)lround(ca_d * 255.0);
        size_t total_px = (size_t)img->width * (size_t)img->height;
        for (size_t i = 0; i < total_px; i++) {
            size_t off = i * 4u;
            img->cpu_rgba[off + 0] = br;
            img->cpu_rgba[off + 1] = bg;
            img->cpu_rgba[off + 2] = bb;
            img->cpu_rgba[off + 3] = ba;
        }
    }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPURenderPassColorAttachment ca;
    memset(&ca, 0, sizeof(ca));
    ca.view = img->view;
    ca.loadOp = WGPULoadOp_Clear;
    ca.storeOp = WGPUStoreOp_Store;
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    ca.clearValue.r = r;
    ca.clearValue.g = g;
    ca.clearValue.b = b;
    ca.clearValue.a = a;

    WGPURenderPassDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &ca;
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
}

void eris_wgpu_image_set_pixel(int32_t id, int32_t x, int32_t y, int32_t r, int32_t g, int32_t b, int32_t a) {
    ErisWgpuImage *img = get_img(id);
    if (!img || x < 0 || y < 0 || x >= img->width || y >= img->height) return;
    size_t off = ((size_t)y * (size_t)img->width + (size_t)x) * 4u;
    img->cpu_rgba[off + 0] = (uint8_t)(r & 0xFF);
    img->cpu_rgba[off + 1] = (uint8_t)(g & 0xFF);
    img->cpu_rgba[off + 2] = (uint8_t)(b & 0xFF);
    img->cpu_rgba[off + 3] = (uint8_t)(a & 0xFF);
    img->dirty = 1;
}

void eris_wgpu_image_upload(int32_t id) {
    ErisWgpuImage *img = get_img(id);
    if (!img || !g_queue || !img->dirty) return;
    WGPUTexelCopyTextureInfo dst;
    memset(&dst, 0, sizeof(dst));
    dst.texture = img->tex;
    dst.aspect = WGPUTextureAspect_All;

    WGPUTexelCopyBufferLayout layout;
    memset(&layout, 0, sizeof(layout));
    layout.offset = 0;
    layout.bytesPerRow = (uint32_t)img->width * 4u;
    layout.rowsPerImage = (uint32_t)img->height;

    WGPUExtent3D ext;
    ext.width = (uint32_t)img->width;
    ext.height = (uint32_t)img->height;
    ext.depthOrArrayLayers = 1;

    size_t sz = (size_t)img->width * (size_t)img->height * 4u;
    wgpuQueueWriteTexture(g_queue, &dst, img->cpu_rgba, sz, &layout, &ext);
    img->dirty = 0;
}

void eris_wgpu_draw_image(
    int32_t dst_id, int32_t src_id,
    double sx, double sy, double sw, double sh,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    double cr, double cg, double cb, double ca,
    int32_t blend_mode, int32_t filter_mode
) {
    if (dst_id == src_id) return;
    ErisWgpuImage *dst = get_img(dst_id);
    ErisWgpuImage *src = get_img(src_id);
    if (!dst || !src || !g_device) return;
    eris_wgpu_flush();
    if (src->dirty) eris_wgpu_image_upload(src_id);
    if (dst->dirty) eris_wgpu_image_upload(dst_id);

    SpriteUniform u;
    memset(&u, 0, sizeof(u));
    u.dst_w = (float)dst->width;
    u.dst_h = (float)dst->height;
    u.src_w = (float)src->width;
    u.src_h = (float)src->height;
    u.sx = (float)sx;
    u.sy = (float)sy;
    u.sw = (float)sw;
    u.sh = (float)sh;
    u.m00 = (float)m00; u.m01 = (float)m01; u.m02 = (float)m02;
    u.m10 = (float)m10; u.m11 = (float)m11; u.m12 = (float)m12;
    u.cr = (float)cr; u.cg = (float)cg; u.cb = (float)cb; u.ca = (float)ca;
    wgpuQueueWriteBuffer(g_queue, g_sprite_ubuf, 0, &u, sizeof(u));

    WGPUBindGroupEntry bge[3];
    memset(bge, 0, sizeof(bge));
    bge[0].binding = 0;
    bge[0].buffer = g_sprite_ubuf;
    bge[0].offset = 0;
    bge[0].size = sizeof(SpriteUniform);
    bge[1].binding = 1;
    bge[1].sampler = (filter_mode == 1) ? g_sampler_linear : g_sampler_nearest;
    bge[2].binding = 2;
    bge[2].textureView = src->view;

    WGPUBindGroupDescriptor bgd;
    memset(&bgd, 0, sizeof(bgd));
    bgd.layout = g_sprite_bgl;
    bgd.entryCount = 3;
    bgd.entries = bge;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(g_device, &bgd);

    WGPURenderPipeline pipe = g_sprite_pipe_over;
    if (blend_mode == 1) pipe = g_sprite_pipe_copy;
    else if (blend_mode == 2) pipe = g_sprite_pipe_add;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPURenderPassColorAttachment att;
    memset(&att, 0, sizeof(att));
    att.view = dst->view;
    att.loadOp = WGPULoadOp_Load;
    att.storeOp = WGPUStoreOp_Store;
    att.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;

    WGPURenderPassDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &att;

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(pass, pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, bg, 0, NULL);
    wgpuRenderPassEncoderDraw(pass, 6, 1, 0, 0);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);
}

void eris_wgpu_draw_rect(
    int32_t dst_id,
    double x, double y, double w, double h,
    double r, double g, double b, double a,
    double radius, double border_w,
    double br, double bg, double bb, double ba
) {
    if (!get_img(dst_id)) return;
    ensure_vec_dst(dst_id);
    if (g_span_count > 0 || g_prim_count >= ERIS_WGPU_MAX_PRIMS) eris_wgpu_flush();
    g_vec_dst = dst_id;
    VecPrim *p = &g_prims[g_prim_count++];
    p->g0 = (float)x; p->g1 = (float)y; p->g2 = (float)w; p->g3 = (float)h;
    p->fill_r = (float)r; p->fill_g = (float)g; p->fill_b = (float)b; p->fill_a = (float)a;
    p->border_r = (float)br; p->border_g = (float)bg; p->border_b = (float)bb; p->border_a = (float)ba;
    p->radius = (float)radius; p->border_w = (float)border_w; p->kind = 0.0f; p->pad0 = 0.0f;
}

void eris_wgpu_draw_circle(
    int32_t dst_id,
    double cx, double cy, double radius,
    double r, double g, double b, double a,
    double stroke_w
) {
    if (!get_img(dst_id)) return;
    ensure_vec_dst(dst_id);
    if (g_span_count > 0 || g_prim_count >= ERIS_WGPU_MAX_PRIMS) eris_wgpu_flush();
    g_vec_dst = dst_id;
    VecPrim *p = &g_prims[g_prim_count++];
    memset(p, 0, sizeof(*p));
    p->g0 = (float)cx; p->g1 = (float)cy;
    p->fill_r = (float)r; p->fill_g = (float)g; p->fill_b = (float)b; p->fill_a = (float)a;
    p->radius = (float)radius; p->border_w = (float)stroke_w; p->kind = 1.0f;
}

void eris_wgpu_draw_line(
    int32_t dst_id,
    double x0, double y0, double x1, double y1,
    double width, double r, double g, double b, double a
) {
    if (!get_img(dst_id)) return;
    ensure_vec_dst(dst_id);
    if (g_span_count > 0 || g_prim_count >= ERIS_WGPU_MAX_PRIMS) eris_wgpu_flush();
    g_vec_dst = dst_id;
    VecPrim *p = &g_prims[g_prim_count++];
    memset(p, 0, sizeof(*p));
    p->g0 = (float)x0; p->g1 = (float)y0; p->g2 = (float)x1; p->g3 = (float)y1;
    p->fill_r = (float)r; p->fill_g = (float)g; p->fill_b = (float)b; p->fill_a = (float)a;
    p->radius = (float)(width > 0.0 ? width : 1.0); p->kind = 2.0f;
}

void eris_wgpu_draw_text(
    int32_t dst_id,
    double x, double y, const char *text,
    double scale, double r, double g, double b, double a
) {
    if (!get_img(dst_id) || !text) return;
    size_t n = strlen(text);
    if (n == 0) return;
    ensure_vec_dst(dst_id);
    if (g_span_count >= ERIS_WGPU_MAX_SPANS || g_char_count + n > ERIS_WGPU_MAX_CHARS) {
        eris_wgpu_flush();
    }
    g_vec_dst = dst_id;
    if (n > ERIS_WGPU_MAX_CHARS) n = ERIS_WGPU_MAX_CHARS;
    VecTextSpan *sp = &g_spans[g_span_count++];
    sp->x = (float)x; sp->y = (float)y; sp->scale = (float)(scale > 0.0 ? scale : 1.0); sp->pad0 = 0.0f;
    sp->r = (float)r; sp->g = (float)g; sp->b = (float)b; sp->a = (float)a;
    sp->char_start = g_char_count;
    sp->char_len = (uint32_t)n;
    sp->pad1 = 0; sp->pad2 = 0;
    for (size_t i = 0; i < n; i++) {
        g_chars[g_char_count++] = (uint32_t)(unsigned char)text[i];
    }
}

int32_t eris_wgpu_read_image(int32_t id) {
    ErisWgpuImage *img = get_img(id);
    if (!img || !g_device) return -1;
    eris_wgpu_flush();
    if (img->dirty) eris_wgpu_image_upload(id);

    uint32_t row_bytes = (uint32_t)img->width * 4u;
    uint32_t padded_row = align256(row_bytes);
    uint64_t buf_sz = (uint64_t)padded_row * (uint64_t)img->height;

    int32_t need = img->width * img->height * 4;
    if (!g_read_rgba || g_read_cap < need) {
        free(g_read_rgba);
        g_read_rgba = (uint8_t *)malloc((size_t)need);
        if (!g_read_rgba) { g_read_cap = 0; g_read_len = 0; return -2; }
        g_read_cap = need;
    }

    WGPUBufferDescriptor bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    bdesc.size = buf_sz;
    WGPUBuffer rbuf = wgpuDeviceCreateBuffer(g_device, &bdesc);
    if (!rbuf) return -3;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPUTexelCopyTextureInfo src_tex;
    memset(&src_tex, 0, sizeof(src_tex));
    src_tex.texture = img->tex;
    src_tex.aspect = WGPUTextureAspect_All;

    WGPUTexelCopyBufferInfo dst_buf;
    memset(&dst_buf, 0, sizeof(dst_buf));
    dst_buf.buffer = rbuf;
    dst_buf.layout.offset = 0;
    dst_buf.layout.bytesPerRow = padded_row;
    dst_buf.layout.rowsPerImage = (uint32_t)img->height;

    WGPUExtent3D ext;
    ext.width = (uint32_t)img->width;
    ext.height = (uint32_t)img->height;
    ext.depthOrArrayLayers = 1;
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src_tex, &dst_buf, &ext);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);

    MapReq mst;
    memset(&mst, 0, sizeof(mst));
    WGPUBufferMapCallbackInfo mcb;
    memset(&mcb, 0, sizeof(mcb));
    mcb.mode = WGPUCallbackMode_AllowSpontaneous;
    mcb.callback = on_map;
    mcb.userdata1 = &mst;
    wgpuBufferMapAsync(rbuf, WGPUMapMode_Read, 0, (size_t)buf_sz, mcb);
    wgpuDevicePoll(g_device, true, NULL);
    if (!mst.done || mst.status != WGPUMapAsyncStatus_Success) {
        wgpuBufferRelease(rbuf);
        return -4;
    }
    const uint8_t *mapped = (const uint8_t *)wgpuBufferGetConstMappedRange(rbuf, 0, (size_t)buf_sz);
    if (!mapped) {
        wgpuBufferUnmap(rbuf);
        wgpuBufferRelease(rbuf);
        return -5;
    }
    for (int32_t y = 0; y < img->height; y++) {
        memcpy(g_read_rgba + (size_t)y * row_bytes, mapped + (size_t)y * padded_row, row_bytes);
    }
    wgpuBufferUnmap(rbuf);
    wgpuBufferRelease(rbuf);
    g_read_len = need;
    return need;
}

int32_t eris_wgpu_read_u8(int32_t idx) {
    if (!g_read_rgba || idx < 0 || idx >= g_read_len) return 0;
    return (int32_t)g_read_rgba[idx];
}
