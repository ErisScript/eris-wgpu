#include "eris_wgpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <dlfcn.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "webgpu/webgpu.h"
#include "webgpu/wgpu.h"

#define ERIS_WGPU_INIT_IMAGES     256
#define ERIS_WGPU_INIT_SHADERS    64
#define ERIS_WGPU_BLEND_COUNT     13
#define ERIS_WGPU_MAX_PRIMS       512
#define ERIS_WGPU_MAX_SPANS       256
#define ERIS_WGPU_MAX_CHARS       4096
#define ERIS_WGPU_MAX_BATCH_QUADS 4096
#define ERIS_WGPU_MAX_EVENTS      256
#define ERIS_WGPU_INIT_CBUFFERS   64
#define ERIS_WGPU_INIT_COMPUTES   32
#define ERIS_WGPU_INIT_MESHES3D   32
#define ERIS_WGPU_COMPUTE_WG      64 /* must match @workgroup_size in COMPUTE_SUFFIX */

typedef struct {
    int32_t in_use;
    int32_t width;
    int32_t height;
    int32_t dirty;
    uint8_t *cpu_rgba;
    WGPUTexture tex;
    WGPUTextureView view;
    WGPUBindGroup tri_bg[2]; /* 0=nearest, 1=linear */
    /* Lazily created depth attachment for the 3D mesh API; persists
     * across render calls so multi-mesh scenes compose by depth.
     * depth_valid is reset by image_clear (scene reset). */
    WGPUTexture depth_tex;
    WGPUTextureView depth_view;
    int32_t depth_valid;
} ErisWgpuImage;

typedef struct {
    int32_t type;
    int32_t a;
    int32_t b;
} ErisWinEvent;

typedef struct {
    float dst_w, dst_h, src_w, src_h;
    float sx, sy, sw, sh;
    float m00, m01, m02, pad0;
    float m10, m11, m12, pad1;
    float cm0[4];
    float cm1[4];
    float cm2[4];
    float cm3[4];
    float cmt[4];
} SpriteUniform;

typedef struct {
    float dst_x, dst_y;
    float src_x, src_y;
    float r, g, b, a;
} ErisWgpuVertex;

typedef struct {
    float dst_w, dst_h, src_w, src_h;
    float address_mode, use_tex, pad0, pad1;
    float cm0[4];
    float cm1[4];
    float cm2[4];
    float cm3[4];
    float cmt[4];
} TriUniform;

typedef struct {
    float dims[4]; /* dst_w, dst_h, src0_w, src0_h */
    float rect[4]; /* w, h, src1_w, src1_h */
    float row0[4]; /* m00, m01, m02, 0 */
    float row1[4]; /* m10, m11, m12, 0 */
    float u[8][4]; /* user vec4 uniforms 0..7 */
} ShaderUniforms;

typedef struct {
    int32_t in_use;
    WGPUShaderModule mod;
    WGPURenderPipeline rect_pipes[ERIS_WGPU_BLEND_COUNT];
    WGPURenderPipeline tri_pipes[ERIS_WGPU_BLEND_COUNT];
    float u[8][4];
} ErisWgpuShader;

typedef struct {
    int32_t in_use;
    int32_t count;     /* element count (4 bytes per element) */
    int32_t elem_kind; /* 0 = f32, 1 = u32 (create-time label; staging is bit-level) */
    int32_t dirty;
    uint32_t *stage;   /* CPU staging, count * 4 bytes */
    WGPUBuffer buf;
} ErisWgpuCBuffer;

typedef struct {
    int32_t in_use;
    WGPUShaderModule mod;
    WGPUBindGroupLayout bgl;
    WGPUPipelineLayout pl;
    WGPUComputePipeline pipe;
} ErisWgpuCompute;

/* 3D mesh (Roadmap #33 slice 1): interleaved vertices, 6 x f32 each
 * (position xyz + color rgb), u32 indices, per-draw MVP uniform.
 * Slice 2 adds the lit format (11 x f32: + uv + normal): lit meshes
 * carry an optional texture image and cached bind groups for the lit
 * pipeline (one per sampler filter, keyed by the texture image id). */
typedef struct {
    int32_t in_use;
    WGPUBuffer vbuf;
    WGPUBuffer ibuf;
    uint32_t vcount;
    uint32_t icount;
    int32_t lit;        /* 0 = slice-1 format, 1 = textured/lit format */
    int32_t texture_id; /* image handle bound as texture, 0 = none */
    int32_t filter;     /* 0 = nearest, 1 = linear (lit meshes) */
    WGPUBindGroup tex_bg[2];
    int32_t tex_bg_for[2]; /* image id each tex_bg was built for */
    WGPUTextureView tex_bg_view[2]; /* view each tex_bg was built for */
} ErisWgpuMesh3d;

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

static const char *BLIT_WGSL =
"@group(0) @binding(0) var samp: sampler;\n"
"@group(0) @binding(1) var tex: texture_2d<f32>;\n"
"struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, };\n"
"@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {\n"
"  var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n"
"  var uv = array<vec2<f32>, 3>(vec2<f32>(0.0, 1.0), vec2<f32>(2.0, 1.0), vec2<f32>(0.0, -1.0));\n"
"  var out: VsOut;\n"
"  out.pos = vec4<f32>(pos[vid], 0.0, 1.0);\n"
"  out.uv = uv[vid];\n"
"  return out;\n"
"}\n"
"@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
"  return textureSample(tex, samp, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)));\n"
"}\n";

static WGPUInstance g_instance = NULL;
static WGPUAdapter g_adapter = NULL;
static WGPUDevice g_device = NULL;
static WGPUQueue g_queue = NULL;

static WGPUTexture g_white_tex = NULL;
static WGPUTextureView g_white_view = NULL;

static WGPUShaderModule g_sprite_shader = NULL;
static WGPUBindGroupLayout g_sprite_bgl = NULL;
static WGPUPipelineLayout g_sprite_pl = NULL;
static WGPURenderPipeline g_sprite_pipes[ERIS_WGPU_BLEND_COUNT];
static WGPUBuffer g_sprite_ubuf = NULL;
static WGPUSampler g_sampler_nearest = NULL;
static WGPUSampler g_sampler_linear = NULL;

static WGPUShaderModule g_tri_shader = NULL;
static WGPUBindGroupLayout g_tri_bgl = NULL;
static WGPUPipelineLayout g_tri_pl = NULL;
static WGPURenderPipeline g_tri_pipes[ERIS_WGPU_BLEND_COUNT];
static WGPUBuffer g_tri_ubuf = NULL;
static WGPUBuffer g_tri_vbuf = NULL;
static uint64_t g_tri_vbuf_cap = 0;
static WGPUBuffer g_tri_ibuf = NULL;
static uint64_t g_tri_ibuf_cap = 0;

static ErisWgpuVertex *g_tri_verts = NULL;
static uint32_t g_tri_vert_count = 0;
static uint32_t g_tri_vert_cap = 0;
static uint32_t *g_tri_indices = NULL;
static uint32_t g_tri_idx_count = 0;
static uint32_t g_tri_idx_cap = 0;

static int32_t g_qbatch_dst = 0;
static int32_t g_qbatch_src = 0;
static int32_t g_qbatch_blend = 0;
static int32_t g_qbatch_filter = 0;
static float g_qbatch_cm[4][4];
static float g_qbatch_cmt[4];
static ErisWgpuVertex *g_qbatch_verts = NULL;
static uint32_t *g_qbatch_indices = NULL;
static uint32_t g_qbatch_count = 0;
static uint32_t g_qbatch_cap = 0;

static WGPUBindGroupLayout g_shader_bgl = NULL;
static WGPUPipelineLayout g_shader_pl = NULL;
static WGPUBuffer g_shader_ubuf = NULL;
static ErisWgpuShader *g_shaders = NULL;
static int32_t g_shader_cap = 0;

static float g_cm[4][4] = {
    {1.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 1.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 1.0f},
};
static float g_cmt[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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

static ErisWgpuImage *g_images = NULL;
static int32_t g_image_cap = 0;
static ErisWgpuCBuffer *g_cbuffers = NULL;
static int32_t g_cbuffer_cap = 0;
static ErisWgpuCompute *g_computes = NULL;
static int32_t g_compute_cap = 0;
static ErisWgpuMesh3d *g_meshes3d = NULL;
static int32_t g_mesh3d_cap = 0;
/* Mesh3D builder staging (single builder, like the tri staging). */
static float *g_m3d_stage_verts = NULL; /* 6 floats per vertex */
static uint32_t g_m3d_stage_vcount = 0;
static uint32_t g_m3d_stage_vcap = 0;
static uint32_t *g_m3d_stage_idx = NULL;
static uint32_t g_m3d_stage_icount = 0;
static uint32_t g_m3d_stage_icap = 0;
/* Staged MVP, row-major (m[row*4+col]); transposed to the WGSL
 * column-major uniform layout at render time. */
static float g_m3d_mvp[16] = {
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f,
};
/* Shared 3D pipeline state, created lazily on first render. */
static WGPUShaderModule g_m3d_shader = NULL;
static WGPUBindGroupLayout g_m3d_bgl = NULL;
static WGPUPipelineLayout g_m3d_pl = NULL;
static WGPURenderPipeline g_m3d_pipe = NULL;
static WGPUBuffer g_m3d_ubuf = NULL;
static WGPUBindGroup g_m3d_bg = NULL;
/* Lit mesh builder staging (slice 2): 11 floats per vertex
 * (position xyz + color rgb + uv + normal xyz). The index staging
 * above is shared with the slice-1 builder. */
static float *g_m3dl_stage_verts = NULL;
static uint32_t g_m3dl_stage_vcount = 0;
static uint32_t g_m3dl_stage_vcap = 0;
/* Staged directional light for lit renders: xyz = direction TO the
 * light (model space), w = diffuse intensity; ambient kept apart. */
static float g_m3dl_light[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
static float g_m3dl_ambient = 0.0f;
/* Shared lit pipeline state, created lazily on first lit render. */
static WGPUShaderModule g_m3dl_shader = NULL;
static WGPUBindGroupLayout g_m3dl_bgl = NULL;
static WGPUPipelineLayout g_m3dl_pl = NULL;
static WGPURenderPipeline g_m3dl_pipe = NULL;
static WGPUBuffer g_m3dl_ubuf = NULL;
/* Lazily created 1x1 white image used when a lit mesh has no texture. */
static int32_t g_m3dl_white_id = 0;
static char g_adapter_name[256] = "unknown";
static char g_last_error[1024] = "";
static int32_t g_draw_call_count = 0;

static WGPUSurface g_surface = NULL;
static int32_t g_surface_configured = 0;
static WGPUTextureFormat g_surface_format = WGPUTextureFormat_BGRA8Unorm;
static WGPUShaderModule g_blit_shader = NULL;
static WGPUBindGroupLayout g_blit_bgl = NULL;
static WGPUPipelineLayout g_blit_pl = NULL;
static WGPURenderPipeline g_blit_pipe = NULL;
static int32_t g_win_open = 0;
static int32_t g_win_w = 0;
static int32_t g_win_h = 0;
static ErisWinEvent g_events[ERIS_WGPU_MAX_EVENTS];
static int32_t g_event_count = 0;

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
"  cm0: vec4<f32>,\n"
"  cm1: vec4<f32>,\n"
"  cm2: vec4<f32>,\n"
"  cm3: vec4<f32>,\n"
"  cmt: vec4<f32>,\n"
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
"  let r = dot(t, u.cm0) + u.cmt.x;\n"
"  let g = dot(t, u.cm1) + u.cmt.y;\n"
"  let b = dot(t, u.cm2) + u.cmt.z;\n"
"  let a = dot(t, u.cm3) + u.cmt.w;\n"
"  return clamp(vec4<f32>(r, g, b, a), vec4<f32>(0.0), vec4<f32>(1.0));\n"
"}\n";

static const char *TRI_WGSL =
"struct TriU {\n"
"  dims: vec4<f32>,\n"
"  modes: vec4<f32>,\n"
"  cm0: vec4<f32>,\n"
"  cm1: vec4<f32>,\n"
"  cm2: vec4<f32>,\n"
"  cm3: vec4<f32>,\n"
"  cmt: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> tu: TriU;\n"
"@group(0) @binding(1) var samp: sampler;\n"
"@group(0) @binding(2) var tex: texture_2d<f32>;\n"
"struct VsIn {\n"
"  @location(0) dst_pos: vec2<f32>,\n"
"  @location(1) src_pos: vec2<f32>,\n"
"  @location(2) color: vec4<f32>,\n"
"};\n"
"struct VsOut {\n"
"  @builtin(position) pos: vec4<f32>,\n"
"  @location(0) uv: vec2<f32>,\n"
"  @location(1) color: vec4<f32>,\n"
"};\n"
"@vertex fn vs_main(in: VsIn) -> VsOut {\n"
"  var out: VsOut;\n"
"  let ndc_x = (in.dst_pos.x / tu.dims.x) * 2.0 - 1.0;\n"
"  let ndc_y = 1.0 - (in.dst_pos.y / tu.dims.y) * 2.0;\n"
"  out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);\n"
"  out.uv = vec2<f32>(in.src_pos.x / max(tu.dims.z, 1.0), in.src_pos.y / max(tu.dims.w, 1.0));\n"
"  out.color = in.color;\n"
"  return out;\n"
"}\n"
"@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
"  var sample_uv = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0));\n"
"  let addr = tu.modes.x;\n"
"  if (addr > 0.5 && addr < 1.5) {\n"
"    sample_uv = fract(in.uv);\n"
"  }\n"
"  let tex_c = textureSample(tex, samp, sample_uv);\n"
"  var c = in.color;\n"
"  if (tu.modes.y > 0.5) {\n"
"    c = tex_c * in.color;\n"
"    if (addr < 0.5) {\n"
"      if (in.uv.x < 0.0 || in.uv.x > 1.0 || in.uv.y < 0.0 || in.uv.y > 1.0) {\n"
"        c = vec4<f32>(0.0);\n"
"      }\n"
"    }\n"
"  }\n"
"  let r = dot(c, tu.cm0) + tu.cmt.x;\n"
"  let g = dot(c, tu.cm1) + tu.cmt.y;\n"
"  let b = dot(c, tu.cm2) + tu.cmt.z;\n"
"  let a = dot(c, tu.cm3) + tu.cmt.w;\n"
"  return clamp(vec4<f32>(r, g, b, a), vec4<f32>(0.0), vec4<f32>(1.0));\n"
"}\n";

static const char *SHADER_PREFIX_WGSL =
"struct ShaderU {\n"
"  dims: vec4<f32>,\n"
"  rect: vec4<f32>,\n"
"  row0: vec4<f32>,\n"
"  row1: vec4<f32>,\n"
"  u: array<vec4<f32>, 8>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> su: ShaderU;\n"
"@group(0) @binding(1) var samp: sampler;\n"
"@group(0) @binding(2) var tex0: texture_2d<f32>;\n"
"@group(0) @binding(3) var tex1: texture_2d<f32>;\n"
"@group(0) @binding(4) var tex2: texture_2d<f32>;\n"
"@group(0) @binding(5) var tex3: texture_2d<f32>;\n"
"struct VsIn {\n"
"  @location(0) dst_pos: vec2<f32>,\n"
"  @location(1) src_pos: vec2<f32>,\n"
"  @location(2) color: vec4<f32>,\n"
"};\n"
"struct VsOut {\n"
"  @builtin(position) pos: vec4<f32>,\n"
"  @location(0) local_pos: vec2<f32>,\n"
"  @location(1) uv: vec2<f32>,\n"
"  @location(2) color: vec4<f32>,\n"
"};\n";

static const char *SHADER_SUFFIX_WGSL =
"\n@vertex fn vs_rect(@builtin(vertex_index) vid: u32) -> VsOut {\n"
"  var corners = array<vec2<f32>, 6>(\n"
"    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),\n"
"    vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0)\n"
"  );\n"
"  let c = corners[vid];\n"
"  let lx = c.x * su.rect.x;\n"
"  let ly = c.y * su.rect.y;\n"
"  let dx = su.row0.x * lx + su.row0.y * ly + su.row0.z;\n"
"  let dy = su.row1.x * lx + su.row1.y * ly + su.row1.z;\n"
"  let ndc_x = (dx / su.dims.x) * 2.0 - 1.0;\n"
"  let ndc_y = 1.0 - (dy / su.dims.y) * 2.0;\n"
"  var out: VsOut;\n"
"  out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);\n"
"  out.local_pos = vec2<f32>(lx, ly);\n"
"  out.uv = c;\n"
"  out.color = vec4<f32>(1.0);\n"
"  return out;\n"
"}\n"
"@vertex fn vs_tri(in: VsIn) -> VsOut {\n"
"  var out: VsOut;\n"
"  let ndc_x = (in.dst_pos.x / su.dims.x) * 2.0 - 1.0;\n"
"  let ndc_y = 1.0 - (in.dst_pos.y / su.dims.y) * 2.0;\n"
"  out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);\n"
"  out.local_pos = in.dst_pos;\n"
"  out.uv = vec2<f32>(in.src_pos.x / max(su.dims.z, 1.0), in.src_pos.y / max(su.dims.w, 1.0));\n"
"  out.color = in.color;\n"
"  return out;\n"
"}\n"
"@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
"  return eris_fragment(in.local_pos, in.uv, in.color);\n"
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

static void flush_sprite_batch(void);
static void flush_vec_batch(void);

static int ensure_image_cap(int32_t min_cap) {
    if (min_cap <= g_image_cap) return 1;
    int32_t ncap = g_image_cap == 0 ? ERIS_WGPU_INIT_IMAGES : g_image_cap;
    while (ncap < min_cap) ncap *= 2;
    ErisWgpuImage *arr = (ErisWgpuImage *)realloc(g_images, (size_t)ncap * sizeof(ErisWgpuImage));
    if (!arr) return 0;
    memset(arr + g_image_cap, 0, (size_t)(ncap - g_image_cap) * sizeof(ErisWgpuImage));
    g_images = arr;
    g_image_cap = ncap;
    return 1;
}

static int ensure_shader_cap(int32_t min_cap) {
    if (min_cap <= g_shader_cap) return 1;
    int32_t ncap = g_shader_cap == 0 ? ERIS_WGPU_INIT_SHADERS : g_shader_cap;
    while (ncap < min_cap) ncap *= 2;
    ErisWgpuShader *arr = (ErisWgpuShader *)realloc(g_shaders, (size_t)ncap * sizeof(ErisWgpuShader));
    if (!arr) return 0;
    memset(arr + g_shader_cap, 0, (size_t)(ncap - g_shader_cap) * sizeof(ErisWgpuShader));
    g_shaders = arr;
    g_shader_cap = ncap;
    return 1;
}

static ErisWgpuImage *get_img(int32_t id) {
    if (!g_images || id < 1 || id > g_image_cap) return NULL;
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

typedef struct { int done; WGPUErrorType type; } ErrorScopeReq;
static void on_error_scope(WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message, void *u1, void *u2) {
    (void)status; (void)u2;
    ErrorScopeReq *req = (ErrorScopeReq *)u1;
    req->type = type;
    if (type != WGPUErrorType_NoError && message.data && message.length > 0) {
        size_t n = message.length;
        if (n >= sizeof(g_last_error)) n = sizeof(g_last_error) - 1u;
        memcpy(g_last_error, message.data, n);
        g_last_error[n] = '\0';
    }
    req->done = 1;
}

static void fill_blend_state(int32_t blend_mode, WGPUBlendState *bs) {
    memset(bs, 0, sizeof(*bs));
    bs->color.operation = WGPUBlendOperation_Add;
    bs->alpha.operation = WGPUBlendOperation_Add;
    switch (blend_mode) {
        case 1: /* Copy */
            bs->color.srcFactor = WGPUBlendFactor_One;
            bs->color.dstFactor = WGPUBlendFactor_Zero;
            bs->alpha.srcFactor = WGPUBlendFactor_One;
            bs->alpha.dstFactor = WGPUBlendFactor_Zero;
            break;
        case 2: /* Lighter (Additive) */
            bs->color.srcFactor = WGPUBlendFactor_SrcAlpha;
            bs->color.dstFactor = WGPUBlendFactor_One;
            bs->alpha.srcFactor = WGPUBlendFactor_One;
            bs->alpha.dstFactor = WGPUBlendFactor_One;
            break;
        case 3: /* Clear */
            bs->color.srcFactor = WGPUBlendFactor_Zero;
            bs->color.dstFactor = WGPUBlendFactor_Zero;
            bs->alpha.srcFactor = WGPUBlendFactor_Zero;
            bs->alpha.dstFactor = WGPUBlendFactor_Zero;
            break;
        case 4: /* DestinationOver */
            bs->color.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->color.dstFactor = WGPUBlendFactor_One;
            bs->alpha.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_One;
            break;
        case 5: /* SourceIn */
            bs->color.srcFactor = WGPUBlendFactor_DstAlpha;
            bs->color.dstFactor = WGPUBlendFactor_Zero;
            bs->alpha.srcFactor = WGPUBlendFactor_DstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_Zero;
            break;
        case 6: /* DestinationIn */
            bs->color.srcFactor = WGPUBlendFactor_Zero;
            bs->color.dstFactor = WGPUBlendFactor_SrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_Zero;
            bs->alpha.dstFactor = WGPUBlendFactor_SrcAlpha;
            break;
        case 7: /* SourceOut */
            bs->color.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->color.dstFactor = WGPUBlendFactor_Zero;
            bs->alpha.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_Zero;
            break;
        case 8: /* DestinationOut */
            bs->color.srcFactor = WGPUBlendFactor_Zero;
            bs->color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_Zero;
            bs->alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            break;
        case 9: /* SourceAtop */
            bs->color.srcFactor = WGPUBlendFactor_DstAlpha;
            bs->color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_DstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            break;
        case 10: /* DestinationAtop */
            bs->color.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->color.dstFactor = WGPUBlendFactor_SrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_SrcAlpha;
            break;
        case 11: /* Xor */
            bs->color.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_OneMinusDstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            break;
        case 12: /* Multiply */
            bs->color.srcFactor = WGPUBlendFactor_Dst;
            bs->color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_DstAlpha;
            bs->alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            break;
        default: /* 0: SourceOver */
            bs->color.srcFactor = WGPUBlendFactor_SrcAlpha;
            bs->color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            bs->alpha.srcFactor = WGPUBlendFactor_One;
            bs->alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
            break;
    }
}

static int32_t clamp_blend(int32_t blend_mode) {
    if (blend_mode < 0 || blend_mode >= ERIS_WGPU_BLEND_COUNT) return 0;
    return blend_mode;
}

static void fill_vertex_layout(WGPUVertexAttribute attrs[3], WGPUVertexBufferLayout *vbl) {
    memset(attrs, 0, sizeof(WGPUVertexAttribute) * 3);
    attrs[0].format = WGPUVertexFormat_Float32x2;
    attrs[0].offset = 0;
    attrs[0].shaderLocation = 0;
    attrs[1].format = WGPUVertexFormat_Float32x2;
    attrs[1].offset = sizeof(float) * 2;
    attrs[1].shaderLocation = 1;
    attrs[2].format = WGPUVertexFormat_Float32x4;
    attrs[2].offset = sizeof(float) * 4;
    attrs[2].shaderLocation = 2;

    memset(vbl, 0, sizeof(*vbl));
    vbl->arrayStride = sizeof(ErisWgpuVertex);
    vbl->stepMode = WGPUVertexStepMode_Vertex;
    vbl->attributeCount = 3;
    vbl->attributes = attrs;
}

static WGPURenderPipeline get_sprite_pipeline(int32_t blend_mode) {
    int32_t bm = clamp_blend(blend_mode);
    if (g_sprite_pipes[bm]) return g_sprite_pipes[bm];

    WGPUBlendState bs;
    fill_blend_state(bm, &bs);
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
    g_sprite_pipes[bm] = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    return g_sprite_pipes[bm];
}

static WGPURenderPipeline get_tri_pipeline(int32_t blend_mode) {
    int32_t bm = clamp_blend(blend_mode);
    if (g_tri_pipes[bm]) return g_tri_pipes[bm];

    WGPUVertexAttribute attrs[3];
    WGPUVertexBufferLayout vbl;
    fill_vertex_layout(attrs, &vbl);

    WGPUBlendState bs;
    fill_blend_state(bm, &bs);
    WGPUColorTargetState cts;
    memset(&cts, 0, sizeof(cts));
    cts.format = WGPUTextureFormat_RGBA8Unorm;
    cts.blend = &bs;
    cts.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fs;
    memset(&fs, 0, sizeof(fs));
    fs.module = g_tri_shader;
    fs.entryPoint = sv("fs_main");
    fs.targetCount = 1;
    fs.targets = &cts;

    WGPURenderPipelineDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.layout = g_tri_pl;
    rpd.vertex.module = g_tri_shader;
    rpd.vertex.entryPoint = sv("vs_main");
    rpd.vertex.bufferCount = 1;
    rpd.vertex.buffers = &vbl;
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &fs;
    g_tri_pipes[bm] = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    return g_tri_pipes[bm];
}

static ErisWgpuShader *get_shader(int32_t shader_id) {
    if (!g_shaders || shader_id < 1 || shader_id > g_shader_cap) return NULL;
    ErisWgpuShader *sh = &g_shaders[shader_id - 1];
    return sh->in_use ? sh : NULL;
}

static int ensure_cbuffer_cap(int32_t min_cap) {
    if (min_cap <= g_cbuffer_cap) return 1;
    int32_t ncap = g_cbuffer_cap == 0 ? ERIS_WGPU_INIT_CBUFFERS : g_cbuffer_cap;
    while (ncap < min_cap) ncap *= 2;
    ErisWgpuCBuffer *arr = (ErisWgpuCBuffer *)realloc(g_cbuffers, (size_t)ncap * sizeof(ErisWgpuCBuffer));
    if (!arr) return 0;
    memset(arr + g_cbuffer_cap, 0, (size_t)(ncap - g_cbuffer_cap) * sizeof(ErisWgpuCBuffer));
    g_cbuffers = arr;
    g_cbuffer_cap = ncap;
    return 1;
}

static int ensure_compute_cap(int32_t min_cap) {
    if (min_cap <= g_compute_cap) return 1;
    int32_t ncap = g_compute_cap == 0 ? ERIS_WGPU_INIT_COMPUTES : g_compute_cap;
    while (ncap < min_cap) ncap *= 2;
    ErisWgpuCompute *arr = (ErisWgpuCompute *)realloc(g_computes, (size_t)ncap * sizeof(ErisWgpuCompute));
    if (!arr) return 0;
    memset(arr + g_compute_cap, 0, (size_t)(ncap - g_compute_cap) * sizeof(ErisWgpuCompute));
    g_computes = arr;
    g_compute_cap = ncap;
    return 1;
}

static ErisWgpuCBuffer *get_cbuffer(int32_t id) {
    if (!g_cbuffers || id < 1 || id > g_cbuffer_cap) return NULL;
    ErisWgpuCBuffer *cb = &g_cbuffers[id - 1];
    return cb->in_use ? cb : NULL;
}

static ErisWgpuCompute *get_compute(int32_t id) {
    if (!g_computes || id < 1 || id > g_compute_cap) return NULL;
    ErisWgpuCompute *cp = &g_computes[id - 1];
    return cp->in_use ? cp : NULL;
}

static int ensure_mesh3d_cap(int32_t min_cap) {
    if (min_cap <= g_mesh3d_cap) return 1;
    int32_t ncap = g_mesh3d_cap == 0 ? ERIS_WGPU_INIT_MESHES3D : g_mesh3d_cap;
    while (ncap < min_cap) ncap *= 2;
    ErisWgpuMesh3d *arr = (ErisWgpuMesh3d *)realloc(g_meshes3d, (size_t)ncap * sizeof(ErisWgpuMesh3d));
    if (!arr) return 0;
    memset(arr + g_mesh3d_cap, 0, (size_t)(ncap - g_mesh3d_cap) * sizeof(ErisWgpuMesh3d));
    g_meshes3d = arr;
    g_mesh3d_cap = ncap;
    return 1;
}

static ErisWgpuMesh3d *get_mesh3d(int32_t id) {
    if (!g_meshes3d || id < 1 || id > g_mesh3d_cap) return NULL;
    ErisWgpuMesh3d *m = &g_meshes3d[id - 1];
    return m->in_use ? m : NULL;
}

static WGPURenderPipeline get_shader_rect_pipe(ErisWgpuShader *sh, int32_t blend_mode) {
    int32_t bm = clamp_blend(blend_mode);
    if (sh->rect_pipes[bm]) return sh->rect_pipes[bm];

    WGPUBlendState bs;
    fill_blend_state(bm, &bs);
    WGPUColorTargetState cts;
    memset(&cts, 0, sizeof(cts));
    cts.format = WGPUTextureFormat_RGBA8Unorm;
    cts.blend = &bs;
    cts.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fs;
    memset(&fs, 0, sizeof(fs));
    fs.module = sh->mod;
    fs.entryPoint = sv("fs_main");
    fs.targetCount = 1;
    fs.targets = &cts;

    WGPURenderPipelineDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.layout = g_shader_pl;
    rpd.vertex.module = sh->mod;
    rpd.vertex.entryPoint = sv("vs_rect");
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &fs;
    sh->rect_pipes[bm] = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    return sh->rect_pipes[bm];
}

static WGPURenderPipeline get_shader_tri_pipe(ErisWgpuShader *sh, int32_t blend_mode) {
    int32_t bm = clamp_blend(blend_mode);
    if (sh->tri_pipes[bm]) return sh->tri_pipes[bm];

    WGPUVertexAttribute attrs[3];
    WGPUVertexBufferLayout vbl;
    fill_vertex_layout(attrs, &vbl);

    WGPUBlendState bs;
    fill_blend_state(bm, &bs);
    WGPUColorTargetState cts;
    memset(&cts, 0, sizeof(cts));
    cts.format = WGPUTextureFormat_RGBA8Unorm;
    cts.blend = &bs;
    cts.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fs;
    memset(&fs, 0, sizeof(fs));
    fs.module = sh->mod;
    fs.entryPoint = sv("fs_main");
    fs.targetCount = 1;
    fs.targets = &cts;

    WGPURenderPipelineDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.layout = g_shader_pl;
    rpd.vertex.module = sh->mod;
    rpd.vertex.entryPoint = sv("vs_tri");
    rpd.vertex.bufferCount = 1;
    rpd.vertex.buffers = &vbl;
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &fs;
    sh->tri_pipes[bm] = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    return sh->tri_pipes[bm];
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

    memset(g_sprite_pipes, 0, sizeof(g_sprite_pipes));
    memset(g_tri_pipes, 0, sizeof(g_tri_pipes));
    if (!get_sprite_pipeline(0) || !get_sprite_pipeline(1) || !get_sprite_pipeline(2)) return -6;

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

    /* ---- Built-in 1x1 white texture (used for untextured tris & unused shader slots) ---- */
    WGPUTextureDescriptor wtd;
    memset(&wtd, 0, sizeof(wtd));
    wtd.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
    wtd.dimension = WGPUTextureDimension_2D;
    wtd.size.width = 1;
    wtd.size.height = 1;
    wtd.size.depthOrArrayLayers = 1;
    wtd.format = WGPUTextureFormat_RGBA8Unorm;
    wtd.mipLevelCount = 1;
    wtd.sampleCount = 1;
    g_white_tex = wgpuDeviceCreateTexture(g_device, &wtd);
    if (!g_white_tex) return -9;
    uint8_t white_px[4] = {255, 255, 255, 255};
    WGPUTexelCopyTextureInfo wdst;
    memset(&wdst, 0, sizeof(wdst));
    wdst.texture = g_white_tex;
    wdst.aspect = WGPUTextureAspect_All;
    WGPUTexelCopyBufferLayout wlay;
    memset(&wlay, 0, sizeof(wlay));
    wlay.bytesPerRow = 4;
    wlay.rowsPerImage = 1;
    WGPUExtent3D wext = {1, 1, 1};
    wgpuQueueWriteTexture(g_queue, &wdst, white_px, 4, &wlay, &wext);
    WGPUTextureViewDescriptor wtvd;
    memset(&wtvd, 0, sizeof(wtvd));
    wtvd.format = WGPUTextureFormat_RGBA8Unorm;
    wtvd.dimension = WGPUTextureViewDimension_2D;
    wtvd.mipLevelCount = 1;
    wtvd.arrayLayerCount = 1;
    g_white_view = wgpuTextureCreateView(g_white_tex, &wtvd);
    if (!g_white_view) return -10;

    /* ---- Triangle Mesh Pipeline ---- */
    WGPUShaderSourceWGSL t_wgsl;
    memset(&t_wgsl, 0, sizeof(t_wgsl));
    t_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    t_wgsl.code = sv(TRI_WGSL);
    WGPUShaderModuleDescriptor t_smd;
    memset(&t_smd, 0, sizeof(t_smd));
    t_smd.nextInChain = &t_wgsl.chain;
    t_smd.label = sv("eris_wgpu_tri_wgsl");
    g_tri_shader = wgpuDeviceCreateShaderModule(g_device, &t_smd);
    if (!g_tri_shader) return -11;

    WGPUBindGroupLayoutEntry tbgle[3];
    memset(tbgle, 0, sizeof(tbgle));
    tbgle[0].binding = 0;
    tbgle[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    tbgle[0].buffer.type = WGPUBufferBindingType_Uniform;
    tbgle[1].binding = 1;
    tbgle[1].visibility = WGPUShaderStage_Fragment;
    tbgle[1].sampler.type = WGPUSamplerBindingType_Filtering;
    tbgle[2].binding = 2;
    tbgle[2].visibility = WGPUShaderStage_Fragment;
    tbgle[2].texture.sampleType = WGPUTextureSampleType_Float;
    tbgle[2].texture.viewDimension = WGPUTextureViewDimension_2D;
    WGPUBindGroupLayoutDescriptor tbgld;
    memset(&tbgld, 0, sizeof(tbgld));
    tbgld.entryCount = 3;
    tbgld.entries = tbgle;
    g_tri_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &tbgld);

    WGPUPipelineLayoutDescriptor tpld;
    memset(&tpld, 0, sizeof(tpld));
    tpld.bindGroupLayoutCount = 1;
    tpld.bindGroupLayouts = &g_tri_bgl;
    g_tri_pl = wgpuDeviceCreatePipelineLayout(g_device, &tpld);

    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    bdesc.size = sizeof(TriUniform);
    g_tri_ubuf = wgpuDeviceCreateBuffer(g_device, &bdesc);
    if (!get_tri_pipeline(0)) return -12;

    /* ---- Custom Shader Layout (uniform + sampler + tex0..tex3) ---- */
    WGPUBindGroupLayoutEntry cbgle[6];
    memset(cbgle, 0, sizeof(cbgle));
    cbgle[0].binding = 0;
    cbgle[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    cbgle[0].buffer.type = WGPUBufferBindingType_Uniform;
    cbgle[1].binding = 1;
    cbgle[1].visibility = WGPUShaderStage_Fragment;
    cbgle[1].sampler.type = WGPUSamplerBindingType_Filtering;
    for (uint32_t ti = 2; ti <= 5; ti++) {
        cbgle[ti].binding = ti;
        cbgle[ti].visibility = WGPUShaderStage_Fragment;
        cbgle[ti].texture.sampleType = WGPUTextureSampleType_Float;
        cbgle[ti].texture.viewDimension = WGPUTextureViewDimension_2D;
    }
    WGPUBindGroupLayoutDescriptor cbgld;
    memset(&cbgld, 0, sizeof(cbgld));
    cbgld.entryCount = 6;
    cbgld.entries = cbgle;
    g_shader_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &cbgld);

    WGPUPipelineLayoutDescriptor cpld;
    memset(&cpld, 0, sizeof(cpld));
    cpld.bindGroupLayoutCount = 1;
    cpld.bindGroupLayouts = &g_shader_bgl;
    g_shader_pl = wgpuDeviceCreatePipelineLayout(g_device, &cpld);

    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    bdesc.size = sizeof(ShaderUniforms);
    g_shader_ubuf = wgpuDeviceCreateBuffer(g_device, &bdesc);

    return 0;
}

void eris_wgpu_shutdown(void) {
    eris_wgpu_flush();
    eris_wgpu_window_close();
    for (int32_t i = 1; i <= g_shader_cap; i++) {
        eris_wgpu_shader_destroy(i);
    }
    free(g_shaders);
    g_shaders = NULL;
    g_shader_cap = 0;
    for (int32_t i = 1; i <= g_image_cap; i++) {
        eris_wgpu_image_destroy(i);
    }
    free(g_images);
    g_images = NULL;
    g_image_cap = 0;
    for (int32_t i = 1; i <= g_compute_cap; i++) {
        eris_wgpu_compute_destroy(i);
    }
    free(g_computes);
    g_computes = NULL;
    g_compute_cap = 0;
    for (int32_t i = 1; i <= g_cbuffer_cap; i++) {
        eris_wgpu_cbuffer_destroy(i);
    }
    free(g_cbuffers);
    g_cbuffers = NULL;
    g_cbuffer_cap = 0;
    for (int32_t i = 1; i <= g_mesh3d_cap; i++) {
        eris_wgpu_mesh3d_destroy(i);
    }
    free(g_meshes3d);
    g_meshes3d = NULL;
    g_mesh3d_cap = 0;
    free(g_m3d_stage_verts);
    g_m3d_stage_verts = NULL;
    g_m3d_stage_vcount = 0; g_m3d_stage_vcap = 0;
    free(g_m3d_stage_idx);
    g_m3d_stage_idx = NULL;
    g_m3d_stage_icount = 0; g_m3d_stage_icap = 0;
    if (g_m3d_bg) { wgpuBindGroupRelease(g_m3d_bg); g_m3d_bg = NULL; }
    if (g_m3d_ubuf) { wgpuBufferRelease(g_m3d_ubuf); g_m3d_ubuf = NULL; }
    if (g_m3d_pipe) { wgpuRenderPipelineRelease(g_m3d_pipe); g_m3d_pipe = NULL; }
    if (g_m3d_pl) { wgpuPipelineLayoutRelease(g_m3d_pl); g_m3d_pl = NULL; }
    if (g_m3d_bgl) { wgpuBindGroupLayoutRelease(g_m3d_bgl); g_m3d_bgl = NULL; }
    if (g_m3d_shader) { wgpuShaderModuleRelease(g_m3d_shader); g_m3d_shader = NULL; }
    free(g_m3dl_stage_verts);
    g_m3dl_stage_verts = NULL;
    g_m3dl_stage_vcount = 0; g_m3dl_stage_vcap = 0;
    if (g_m3dl_ubuf) { wgpuBufferRelease(g_m3dl_ubuf); g_m3dl_ubuf = NULL; }
    if (g_m3dl_pipe) { wgpuRenderPipelineRelease(g_m3dl_pipe); g_m3dl_pipe = NULL; }
    if (g_m3dl_pl) { wgpuPipelineLayoutRelease(g_m3dl_pl); g_m3dl_pl = NULL; }
    if (g_m3dl_bgl) { wgpuBindGroupLayoutRelease(g_m3dl_bgl); g_m3dl_bgl = NULL; }
    if (g_m3dl_shader) { wgpuShaderModuleRelease(g_m3dl_shader); g_m3dl_shader = NULL; }
    g_m3dl_white_id = 0;
    free(g_qbatch_verts);
    g_qbatch_verts = NULL;
    free(g_qbatch_indices);
    g_qbatch_indices = NULL;
    g_qbatch_count = 0; g_qbatch_cap = 0; g_qbatch_dst = 0; g_qbatch_src = 0;

    free(g_read_rgba);
    g_read_rgba = NULL; g_read_len = 0; g_read_cap = 0;
    free(g_tri_verts);
    g_tri_verts = NULL; g_tri_vert_count = 0; g_tri_vert_cap = 0;
    free(g_tri_indices);
    g_tri_indices = NULL; g_tri_idx_count = 0; g_tri_idx_cap = 0;

    if (g_shader_ubuf) { wgpuBufferRelease(g_shader_ubuf); g_shader_ubuf = NULL; }
    if (g_shader_pl) { wgpuPipelineLayoutRelease(g_shader_pl); g_shader_pl = NULL; }
    if (g_shader_bgl) { wgpuBindGroupLayoutRelease(g_shader_bgl); g_shader_bgl = NULL; }

    if (g_tri_ibuf) { wgpuBufferRelease(g_tri_ibuf); g_tri_ibuf = NULL; g_tri_ibuf_cap = 0; }
    if (g_tri_vbuf) { wgpuBufferRelease(g_tri_vbuf); g_tri_vbuf = NULL; g_tri_vbuf_cap = 0; }
    if (g_tri_ubuf) { wgpuBufferRelease(g_tri_ubuf); g_tri_ubuf = NULL; }
    for (int i = 0; i < ERIS_WGPU_BLEND_COUNT; i++) {
        if (g_tri_pipes[i]) { wgpuRenderPipelineRelease(g_tri_pipes[i]); g_tri_pipes[i] = NULL; }
    }
    if (g_tri_pl) { wgpuPipelineLayoutRelease(g_tri_pl); g_tri_pl = NULL; }
    if (g_tri_bgl) { wgpuBindGroupLayoutRelease(g_tri_bgl); g_tri_bgl = NULL; }
    if (g_tri_shader) { wgpuShaderModuleRelease(g_tri_shader); g_tri_shader = NULL; }

    if (g_white_view) { wgpuTextureViewRelease(g_white_view); g_white_view = NULL; }
    if (g_white_tex) { wgpuTextureRelease(g_white_tex); g_white_tex = NULL; }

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
    for (int i = 0; i < ERIS_WGPU_BLEND_COUNT; i++) {
        if (g_sprite_pipes[i]) { wgpuRenderPipelineRelease(g_sprite_pipes[i]); g_sprite_pipes[i] = NULL; }
    }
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
    int32_t slot = -1;
    for (int32_t i = 0; i < g_image_cap; i++) {
        if (!g_images[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        int32_t old_cap = g_image_cap;
        if (!ensure_image_cap(old_cap == 0 ? ERIS_WGPU_INIT_IMAGES : old_cap * 2)) return -3;
        slot = old_cap;
    }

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

    memset(&g_images[slot], 0, sizeof(ErisWgpuImage));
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
    if (g_qbatch_count > 0 && (g_qbatch_dst == id || g_qbatch_src == id)) flush_sprite_batch();
    if (g_vec_dst == id) flush_vec_batch();
    if (img->tri_bg[0]) wgpuBindGroupRelease(img->tri_bg[0]);
    if (img->tri_bg[1]) wgpuBindGroupRelease(img->tri_bg[1]);
    if (img->depth_view) wgpuTextureViewRelease(img->depth_view);
    if (img->depth_tex) wgpuTextureRelease(img->depth_tex);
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

static void flush_vec_batch(void) {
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
    g_draw_call_count++;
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

void eris_wgpu_flush(void) {
    if (g_qbatch_count > 0) flush_sprite_batch();
    if (g_vec_dst != 0 || g_prim_count > 0 || g_span_count > 0) flush_vec_batch();
}

static void ensure_vec_dst(int32_t dst_id) {
    if (g_vec_dst != 0 && g_vec_dst != dst_id) {
        flush_vec_batch();
    }
    g_vec_dst = dst_id;
}

void eris_wgpu_image_clear(int32_t id, double r, double g, double b, double a) {
    ErisWgpuImage *img = get_img(id);
    if (!img || !g_device) return;
    if (g_qbatch_count > 0) flush_sprite_batch();
    if (g_vec_dst == id) {
        g_prim_count = 0; g_span_count = 0; g_char_count = 0; g_vec_dst = 0;
    } else if (g_vec_dst != 0) {
        flush_vec_batch();
    }
    img->dirty = 0;
    img->depth_valid = 0; /* clearing the color resets the 3D scene */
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
    if (g_qbatch_count > 0 && (g_qbatch_dst == id || g_qbatch_src == id)) flush_sprite_batch();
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

void eris_wgpu_colorm_reset(void) {
    memset(g_cm, 0, sizeof(g_cm));
    g_cm[0][0] = 1.0f;
    g_cm[1][1] = 1.0f;
    g_cm[2][2] = 1.0f;
    g_cm[3][3] = 1.0f;
    memset(g_cmt, 0, sizeof(g_cmt));
}

void eris_wgpu_colorm_set_row(int32_t row, double c0, double c1, double c2, double c3, double c4) {
    if (row < 0 || row > 3) return;
    g_cm[row][0] = (float)c0;
    g_cm[row][1] = (float)c1;
    g_cm[row][2] = (float)c2;
    g_cm[row][3] = (float)c3;
    g_cmt[row] = (float)c4;
}

static int upload_verts_indices(const ErisWgpuVertex *verts, uint32_t vcount, const uint32_t *indices, uint32_t icount) {
    if (vcount == 0 || icount == 0) return 0;
    uint64_t vbytes = (uint64_t)vcount * sizeof(ErisWgpuVertex);
    uint64_t ibytes = (uint64_t)icount * sizeof(uint32_t);
    uint64_t v_aligned = (vbytes + 15u) & ~15u;
    uint64_t i_aligned = (ibytes + 15u) & ~15u;

    if (!g_tri_vbuf || g_tri_vbuf_cap < v_aligned) {
        if (g_tri_vbuf) wgpuBufferRelease(g_tri_vbuf);
        uint64_t cap = v_aligned < 4096u ? 4096u : v_aligned * 2u;
        WGPUBufferDescriptor bd;
        memset(&bd, 0, sizeof(bd));
        bd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
        bd.size = cap;
        g_tri_vbuf = wgpuDeviceCreateBuffer(g_device, &bd);
        g_tri_vbuf_cap = g_tri_vbuf ? cap : 0;
    }
    if (!g_tri_ibuf || g_tri_ibuf_cap < i_aligned) {
        if (g_tri_ibuf) wgpuBufferRelease(g_tri_ibuf);
        uint64_t cap = i_aligned < 4096u ? 4096u : i_aligned * 2u;
        WGPUBufferDescriptor bd;
        memset(&bd, 0, sizeof(bd));
        bd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
        bd.size = cap;
        g_tri_ibuf = wgpuDeviceCreateBuffer(g_device, &bd);
        g_tri_ibuf_cap = g_tri_ibuf ? cap : 0;
    }
    if (!g_tri_vbuf || !g_tri_ibuf) return 0;
    wgpuQueueWriteBuffer(g_queue, g_tri_vbuf, 0, verts, (size_t)vbytes);
    wgpuQueueWriteBuffer(g_queue, g_tri_ibuf, 0, indices, (size_t)ibytes);
    return 1;
}

static int upload_tri_buffers(void) {
    return upload_verts_indices(g_tri_verts, g_tri_vert_count, g_tri_indices, g_tri_idx_count);
}

static WGPUBindGroup get_tri_bindgroup(ErisWgpuImage *src, int32_t filter_mode) {
    int fi = (filter_mode == 1) ? 1 : 0;
    if (src->tri_bg[fi]) return src->tri_bg[fi];

    WGPUBindGroupEntry bge[3];
    memset(bge, 0, sizeof(bge));
    bge[0].binding = 0;
    bge[0].buffer = g_tri_ubuf;
    bge[0].offset = 0;
    bge[0].size = sizeof(TriUniform);
    bge[1].binding = 1;
    bge[1].sampler = fi ? g_sampler_linear : g_sampler_nearest;
    bge[2].binding = 2;
    bge[2].textureView = src->view;

    WGPUBindGroupDescriptor bgd;
    memset(&bgd, 0, sizeof(bgd));
    bgd.layout = g_tri_bgl;
    bgd.entryCount = 3;
    bgd.entries = bge;
    src->tri_bg[fi] = wgpuDeviceCreateBindGroup(g_device, &bgd);
    return src->tri_bg[fi];
}

static void flush_sprite_batch(void) {
    if (g_qbatch_count == 0) {
        g_qbatch_dst = 0;
        g_qbatch_src = 0;
        return;
    }
    int32_t dst_id = g_qbatch_dst;
    int32_t src_id = g_qbatch_src;
    uint32_t qcount = g_qbatch_count;
    g_qbatch_count = 0;
    g_qbatch_dst = 0;
    g_qbatch_src = 0;

    if (!g_device) return;
    ErisWgpuImage *dst = get_img(dst_id);
    ErisWgpuImage *src = get_img(src_id);
    if (!dst || !src) return;
    if (src->dirty) eris_wgpu_image_upload(src_id);
    if (dst->dirty) eris_wgpu_image_upload(dst_id);

    uint32_t vcount = qcount * 4u;
    uint32_t icount = qcount * 6u;
    if (!upload_verts_indices(g_qbatch_verts, vcount, g_qbatch_indices, icount)) return;

    TriUniform tu;
    memset(&tu, 0, sizeof(tu));
    tu.dst_w = (float)dst->width;
    tu.dst_h = (float)dst->height;
    tu.src_w = (float)src->width;
    tu.src_h = (float)src->height;
    tu.address_mode = 2.0f; /* ClampToEdge */
    tu.use_tex = 1.0f;
    memcpy(tu.cm0, g_qbatch_cm[0], sizeof(float) * 4);
    memcpy(tu.cm1, g_qbatch_cm[1], sizeof(float) * 4);
    memcpy(tu.cm2, g_qbatch_cm[2], sizeof(float) * 4);
    memcpy(tu.cm3, g_qbatch_cm[3], sizeof(float) * 4);
    memcpy(tu.cmt, g_qbatch_cmt, sizeof(float) * 4);
    wgpuQueueWriteBuffer(g_queue, g_tri_ubuf, 0, &tu, sizeof(tu));

    WGPUBindGroup bg = get_tri_bindgroup(src, g_qbatch_filter);
    WGPURenderPipeline pipe = get_tri_pipeline(g_qbatch_blend);
    if (!bg || !pipe) return;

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
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, g_tri_vbuf, 0, (uint64_t)vcount * sizeof(ErisWgpuVertex));
    wgpuRenderPassEncoderSetIndexBuffer(pass, g_tri_ibuf, WGPUIndexFormat_Uint32, 0, (uint64_t)icount * sizeof(uint32_t));
    wgpuRenderPassEncoderDrawIndexed(pass, icount, 1, 0, 0, 0);
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
}

static int cm_matches_qbatch(const float cm0[4], const float cm1[4], const float cm2[4], const float cm3[4], const float cmt[4]) {
    return memcmp(g_qbatch_cm[0], cm0, sizeof(float) * 4) == 0 &&
           memcmp(g_qbatch_cm[1], cm1, sizeof(float) * 4) == 0 &&
           memcmp(g_qbatch_cm[2], cm2, sizeof(float) * 4) == 0 &&
           memcmp(g_qbatch_cm[3], cm3, sizeof(float) * 4) == 0 &&
           memcmp(g_qbatch_cmt, cmt, sizeof(float) * 4) == 0;
}

static int ensure_qbatch_cap(uint32_t need_quads) {
    if (need_quads <= g_qbatch_cap) return 1;
    uint32_t ncap = g_qbatch_cap == 0 ? 64u : g_qbatch_cap * 2u;
    while (ncap < need_quads && ncap < ERIS_WGPU_MAX_BATCH_QUADS) ncap *= 2u;
    if (ncap > ERIS_WGPU_MAX_BATCH_QUADS) ncap = ERIS_WGPU_MAX_BATCH_QUADS;
    if (ncap < need_quads) return 0;
    ErisWgpuVertex *nv = (ErisWgpuVertex *)realloc(g_qbatch_verts, (size_t)ncap * 4u * sizeof(ErisWgpuVertex));
    if (!nv) return 0;
    g_qbatch_verts = nv;
    uint32_t *ni = (uint32_t *)realloc(g_qbatch_indices, (size_t)ncap * 6u * sizeof(uint32_t));
    if (!ni) return 0;
    g_qbatch_indices = ni;
    g_qbatch_cap = ncap;
    return 1;
}

static void draw_image_internal(
    int32_t dst_id, int32_t src_id,
    double sx, double sy, double sw, double sh,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    const float cm0[4], const float cm1[4], const float cm2[4], const float cm3[4], const float cmt[4],
    int32_t blend_mode, int32_t filter_mode
) {
    if (dst_id == src_id) return;
    ErisWgpuImage *dst = get_img(dst_id);
    ErisWgpuImage *src = get_img(src_id);
    if (!dst || !src || !g_device) return;
    if (g_vec_dst != 0) flush_vec_batch();
    if (src->dirty) {
        if (g_qbatch_count > 0) flush_sprite_batch();
        eris_wgpu_image_upload(src_id);
    }
    if (dst->dirty) {
        if (g_qbatch_count > 0) flush_sprite_batch();
        eris_wgpu_image_upload(dst_id);
    }

    int32_t bm = clamp_blend(blend_mode);
    int32_t fm = (filter_mode == 1) ? 1 : 0;

    if (g_qbatch_count > 0 &&
        (g_qbatch_dst != dst_id || g_qbatch_src != src_id ||
         g_qbatch_blend != bm || g_qbatch_filter != fm ||
         g_qbatch_count >= ERIS_WGPU_MAX_BATCH_QUADS ||
         !cm_matches_qbatch(cm0, cm1, cm2, cm3, cmt))) {
        flush_sprite_batch();
    }

    if (!ensure_qbatch_cap(g_qbatch_count + 1u)) return;

    if (g_qbatch_count == 0) {
        g_qbatch_dst = dst_id;
        g_qbatch_src = src_id;
        g_qbatch_blend = bm;
        g_qbatch_filter = fm;
        memcpy(g_qbatch_cm[0], cm0, sizeof(float) * 4);
        memcpy(g_qbatch_cm[1], cm1, sizeof(float) * 4);
        memcpy(g_qbatch_cm[2], cm2, sizeof(float) * 4);
        memcpy(g_qbatch_cm[3], cm3, sizeof(float) * 4);
        memcpy(g_qbatch_cmt, cmt, sizeof(float) * 4);
    }

    float lx[4] = {0.0f, (float)sw, (float)sw, 0.0f};
    float ly[4] = {0.0f, 0.0f, (float)sh, (float)sh};
    float u[4] = {(float)sx, (float)(sx + sw), (float)(sx + sw), (float)sx};
    float v[4] = {(float)sy, (float)sy, (float)(sy + sh), (float)(sy + sh)};
    uint32_t base_v = g_qbatch_count * 4u;
    uint32_t base_i = g_qbatch_count * 6u;

    for (int i = 0; i < 4; i++) {
        ErisWgpuVertex *vt = &g_qbatch_verts[base_v + (uint32_t)i];
        vt->dst_x = (float)(m00 * lx[i] + m01 * ly[i] + m02);
        vt->dst_y = (float)(m10 * lx[i] + m11 * ly[i] + m12);
        vt->src_x = u[i];
        vt->src_y = v[i];
        vt->r = 1.0f; vt->g = 1.0f; vt->b = 1.0f; vt->a = 1.0f;
    }
    g_qbatch_indices[base_i + 0u] = base_v + 0u;
    g_qbatch_indices[base_i + 1u] = base_v + 1u;
    g_qbatch_indices[base_i + 2u] = base_v + 2u;
    g_qbatch_indices[base_i + 3u] = base_v + 0u;
    g_qbatch_indices[base_i + 4u] = base_v + 2u;
    g_qbatch_indices[base_i + 5u] = base_v + 3u;
    g_qbatch_count++;
}

void eris_wgpu_draw_image(
    int32_t dst_id, int32_t src_id,
    double sx, double sy, double sw, double sh,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    double cr, double cg, double cb, double ca,
    int32_t blend_mode, int32_t filter_mode
) {
    float cm0[4] = {(float)cr, 0.0f, 0.0f, 0.0f};
    float cm1[4] = {0.0f, (float)cg, 0.0f, 0.0f};
    float cm2[4] = {0.0f, 0.0f, (float)cb, 0.0f};
    float cm3[4] = {0.0f, 0.0f, 0.0f, (float)ca};
    float cmt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    draw_image_internal(dst_id, src_id, sx, sy, sw, sh, m00, m01, m02, m10, m11, m12, cm0, cm1, cm2, cm3, cmt, blend_mode, filter_mode);
}

void eris_wgpu_draw_image_cm(
    int32_t dst_id, int32_t src_id,
    double sx, double sy, double sw, double sh,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    int32_t blend_mode, int32_t filter_mode
) {
    draw_image_internal(dst_id, src_id, sx, sy, sw, sh, m00, m01, m02, m10, m11, m12, g_cm[0], g_cm[1], g_cm[2], g_cm[3], g_cmt, blend_mode, filter_mode);
}

void eris_wgpu_tri_begin(void) {
    g_tri_vert_count = 0;
    g_tri_idx_count = 0;
}

void eris_wgpu_tri_vertex(
    double dst_x, double dst_y,
    double src_x, double src_y,
    double r, double g, double b, double a
) {
    if (g_tri_vert_count >= g_tri_vert_cap) {
        uint32_t ncap = g_tri_vert_cap == 0 ? 256u : g_tri_vert_cap * 2u;
        ErisWgpuVertex *nv = (ErisWgpuVertex *)realloc(g_tri_verts, (size_t)ncap * sizeof(ErisWgpuVertex));
        if (!nv) return;
        g_tri_verts = nv;
        g_tri_vert_cap = ncap;
    }
    ErisWgpuVertex *v = &g_tri_verts[g_tri_vert_count++];
    v->dst_x = (float)dst_x;
    v->dst_y = (float)dst_y;
    v->src_x = (float)src_x;
    v->src_y = (float)src_y;
    v->r = (float)r;
    v->g = (float)g;
    v->b = (float)b;
    v->a = (float)a;
}

void eris_wgpu_tri_index(int32_t idx) {
    if (idx < 0) return;
    if (g_tri_idx_count >= g_tri_idx_cap) {
        uint32_t ncap = g_tri_idx_cap == 0 ? 512u : g_tri_idx_cap * 2u;
        uint32_t *ni = (uint32_t *)realloc(g_tri_indices, (size_t)ncap * sizeof(uint32_t));
        if (!ni) return;
        g_tri_indices = ni;
        g_tri_idx_cap = ncap;
    }
    g_tri_indices[g_tri_idx_count++] = (uint32_t)idx;
}

void eris_wgpu_tri_draw(
    int32_t dst_id, int32_t src_id,
    int32_t blend_mode, int32_t filter_mode,
    int32_t address_mode, int32_t use_colorm
) {
    ErisWgpuImage *dst = get_img(dst_id);
    if (!dst || !g_device || g_tri_vert_count == 0 || g_tri_idx_count == 0) return;
    ErisWgpuImage *src = (src_id > 0 && src_id != dst_id) ? get_img(src_id) : NULL;
    eris_wgpu_flush();
    if (src && src->dirty) eris_wgpu_image_upload(src_id);
    if (dst->dirty) eris_wgpu_image_upload(dst_id);
    if (!upload_tri_buffers()) return;

    TriUniform tu;
    memset(&tu, 0, sizeof(tu));
    tu.dst_w = (float)dst->width;
    tu.dst_h = (float)dst->height;
    tu.src_w = src ? (float)src->width : 1.0f;
    tu.src_h = src ? (float)src->height : 1.0f;
    tu.address_mode = (float)address_mode;
    tu.use_tex = src ? 1.0f : 0.0f;
    if (use_colorm) {
        memcpy(tu.cm0, g_cm[0], sizeof(float) * 4);
        memcpy(tu.cm1, g_cm[1], sizeof(float) * 4);
        memcpy(tu.cm2, g_cm[2], sizeof(float) * 4);
        memcpy(tu.cm3, g_cm[3], sizeof(float) * 4);
        memcpy(tu.cmt, g_cmt, sizeof(float) * 4);
    } else {
        tu.cm0[0] = 1.0f; tu.cm1[1] = 1.0f; tu.cm2[2] = 1.0f; tu.cm3[3] = 1.0f;
    }
    wgpuQueueWriteBuffer(g_queue, g_tri_ubuf, 0, &tu, sizeof(tu));

    WGPUBindGroup cached_bg = NULL;
    WGPUBindGroup temp_bg = NULL;
    if (src) {
        cached_bg = get_tri_bindgroup(src, filter_mode);
    } else {
        WGPUBindGroupEntry bge[3];
        memset(bge, 0, sizeof(bge));
        bge[0].binding = 0;
        bge[0].buffer = g_tri_ubuf;
        bge[0].offset = 0;
        bge[0].size = sizeof(TriUniform);
        bge[1].binding = 1;
        bge[1].sampler = (filter_mode == 1) ? g_sampler_linear : g_sampler_nearest;
        bge[2].binding = 2;
        bge[2].textureView = g_white_view;
        WGPUBindGroupDescriptor bgd;
        memset(&bgd, 0, sizeof(bgd));
        bgd.layout = g_tri_bgl;
        bgd.entryCount = 3;
        bgd.entries = bge;
        temp_bg = wgpuDeviceCreateBindGroup(g_device, &bgd);
    }
    WGPUBindGroup bg = cached_bg ? cached_bg : temp_bg;
    WGPURenderPipeline pipe = get_tri_pipeline(blend_mode);
    if (!pipe || !bg) { if (temp_bg) wgpuBindGroupRelease(temp_bg); return; }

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
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, g_tri_vbuf, 0, (uint64_t)g_tri_vert_count * sizeof(ErisWgpuVertex));
    wgpuRenderPassEncoderSetIndexBuffer(pass, g_tri_ibuf, WGPUIndexFormat_Uint32, 0, (uint64_t)g_tri_idx_count * sizeof(uint32_t));
    wgpuRenderPassEncoderDrawIndexed(pass, g_tri_idx_count, 1, 0, 0, 0);
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    if (temp_bg) wgpuBindGroupRelease(temp_bg);
}

int32_t eris_wgpu_shader_create(const char *wgsl_body) {
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    if (!wgsl_body || wgsl_body[0] == '\0') return -2;
    int32_t slot = -1;
    for (int32_t i = 0; i < g_shader_cap; i++) {
        if (!g_shaders[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        int32_t old_cap = g_shader_cap;
        if (!ensure_shader_cap(old_cap == 0 ? ERIS_WGPU_INIT_SHADERS : old_cap * 2)) return -3;
        slot = old_cap;
    }

    size_t lp = strlen(SHADER_PREFIX_WGSL);
    size_t lb = strlen(wgsl_body);
    size_t ls = strlen(SHADER_SUFFIX_WGSL);
    char *full = (char *)malloc(lp + lb + ls + 2u);
    if (!full) return -4;
    memcpy(full, SHADER_PREFIX_WGSL, lp);
    memcpy(full + lp, wgsl_body, lb);
    memcpy(full + lp + lb, SHADER_SUFFIX_WGSL, ls);
    full[lp + lb + ls] = '\0';

    g_last_error[0] = '\0';
    ErrorScopeReq es;
    memset(&es, 0, sizeof(es));
    wgpuDevicePushErrorScope(g_device, WGPUErrorFilter_Validation);

    WGPUShaderSourceWGSL src_wgsl;
    memset(&src_wgsl, 0, sizeof(src_wgsl));
    src_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    src_wgsl.code = sv(full);
    WGPUShaderModuleDescriptor smd;
    memset(&smd, 0, sizeof(smd));
    smd.nextInChain = &src_wgsl.chain;
    smd.label = sv("eris_wgpu_custom_shader");
    WGPUShaderModule mod = wgpuDeviceCreateShaderModule(g_device, &smd);
    free(full);

    WGPUPopErrorScopeCallbackInfo pcb;
    memset(&pcb, 0, sizeof(pcb));
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_error_scope;
    pcb.userdata1 = &es;
    wgpuDevicePopErrorScope(g_device, pcb);
    wgpuDevicePoll(g_device, true, NULL);

    if (es.done && es.type != WGPUErrorType_NoError) {
        if (mod) wgpuShaderModuleRelease(mod);
        return -6;
    }
    if (!mod) return -5;

    memset(&g_shaders[slot], 0, sizeof(ErisWgpuShader));
    g_shaders[slot].in_use = 1;
    g_shaders[slot].mod = mod;
    return slot + 1;
}

void eris_wgpu_shader_destroy(int32_t shader_id) {
    ErisWgpuShader *sh = get_shader(shader_id);
    if (!sh) return;
    for (int i = 0; i < ERIS_WGPU_BLEND_COUNT; i++) {
        if (sh->rect_pipes[i]) wgpuRenderPipelineRelease(sh->rect_pipes[i]);
        if (sh->tri_pipes[i]) wgpuRenderPipelineRelease(sh->tri_pipes[i]);
    }
    if (sh->mod) wgpuShaderModuleRelease(sh->mod);
    memset(sh, 0, sizeof(*sh));
}

void eris_wgpu_shader_set_vec4(int32_t shader_id, int32_t slot, double x, double y, double z, double w) {
    ErisWgpuShader *sh = get_shader(shader_id);
    if (!sh || slot < 0 || slot >= 8) return;
    sh->u[slot][0] = (float)x;
    sh->u[slot][1] = (float)y;
    sh->u[slot][2] = (float)z;
    sh->u[slot][3] = (float)w;
}

void eris_wgpu_draw_rect_shader4(
    int32_t dst_id, int32_t shader_id,
    double w, double h,
    int32_t src0_id, int32_t src1_id, int32_t src2_id, int32_t src3_id,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    int32_t blend_mode, int32_t filter_mode
) {
    ErisWgpuImage *dst = get_img(dst_id);
    ErisWgpuShader *sh = get_shader(shader_id);
    if (!dst || !sh || !g_device) return;
    ErisWgpuImage *s0 = (src0_id > 0 && src0_id != dst_id) ? get_img(src0_id) : NULL;
    ErisWgpuImage *s1 = (src1_id > 0 && src1_id != dst_id) ? get_img(src1_id) : NULL;
    ErisWgpuImage *s2 = (src2_id > 0 && src2_id != dst_id) ? get_img(src2_id) : NULL;
    ErisWgpuImage *s3 = (src3_id > 0 && src3_id != dst_id) ? get_img(src3_id) : NULL;
    eris_wgpu_flush();
    if (s0 && s0->dirty) eris_wgpu_image_upload(src0_id);
    if (s1 && s1->dirty) eris_wgpu_image_upload(src1_id);
    if (s2 && s2->dirty) eris_wgpu_image_upload(src2_id);
    if (s3 && s3->dirty) eris_wgpu_image_upload(src3_id);
    if (dst->dirty) eris_wgpu_image_upload(dst_id);

    ShaderUniforms su;
    memset(&su, 0, sizeof(su));
    su.dims[0] = (float)dst->width;
    su.dims[1] = (float)dst->height;
    su.dims[2] = s0 ? (float)s0->width : 1.0f;
    su.dims[3] = s0 ? (float)s0->height : 1.0f;
    su.rect[0] = (float)w;
    su.rect[1] = (float)h;
    su.rect[2] = s1 ? (float)s1->width : 1.0f;
    su.rect[3] = s1 ? (float)s1->height : 1.0f;
    su.row0[0] = (float)m00; su.row0[1] = (float)m01; su.row0[2] = (float)m02;
    su.row1[0] = (float)m10; su.row1[1] = (float)m11; su.row1[2] = (float)m12;
    memcpy(su.u, sh->u, sizeof(su.u));
    wgpuQueueWriteBuffer(g_queue, g_shader_ubuf, 0, &su, sizeof(su));

    WGPUBindGroupEntry bge[6];
    memset(bge, 0, sizeof(bge));
    bge[0].binding = 0; bge[0].buffer = g_shader_ubuf; bge[0].size = sizeof(ShaderUniforms);
    bge[1].binding = 1; bge[1].sampler = (filter_mode == 1) ? g_sampler_linear : g_sampler_nearest;
    bge[2].binding = 2; bge[2].textureView = s0 ? s0->view : g_white_view;
    bge[3].binding = 3; bge[3].textureView = s1 ? s1->view : g_white_view;
    bge[4].binding = 4; bge[4].textureView = s2 ? s2->view : g_white_view;
    bge[5].binding = 5; bge[5].textureView = s3 ? s3->view : g_white_view;
    WGPUBindGroupDescriptor bgd;
    memset(&bgd, 0, sizeof(bgd));
    bgd.layout = g_shader_bgl;
    bgd.entryCount = 6;
    bgd.entries = bge;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(g_device, &bgd);

    WGPURenderPipeline pipe = get_shader_rect_pipe(sh, blend_mode);
    if (!pipe) { wgpuBindGroupRelease(bg); return; }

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
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);
}

void eris_wgpu_draw_rect_shader(
    int32_t dst_id, int32_t shader_id,
    double w, double h,
    int32_t src0_id, int32_t src1_id,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    int32_t blend_mode, int32_t filter_mode
) {
    eris_wgpu_draw_rect_shader4(dst_id, shader_id, w, h, src0_id, src1_id, 0, 0, m00, m01, m02, m10, m11, m12, blend_mode, filter_mode);
}

void eris_wgpu_draw_triangles_shader4(
    int32_t dst_id, int32_t shader_id,
    int32_t src0_id, int32_t src1_id, int32_t src2_id, int32_t src3_id,
    int32_t blend_mode, int32_t filter_mode
) {
    ErisWgpuImage *dst = get_img(dst_id);
    ErisWgpuShader *sh = get_shader(shader_id);
    if (!dst || !sh || !g_device || g_tri_vert_count == 0 || g_tri_idx_count == 0) return;
    ErisWgpuImage *s0 = (src0_id > 0 && src0_id != dst_id) ? get_img(src0_id) : NULL;
    ErisWgpuImage *s1 = (src1_id > 0 && src1_id != dst_id) ? get_img(src1_id) : NULL;
    ErisWgpuImage *s2 = (src2_id > 0 && src2_id != dst_id) ? get_img(src2_id) : NULL;
    ErisWgpuImage *s3 = (src3_id > 0 && src3_id != dst_id) ? get_img(src3_id) : NULL;
    eris_wgpu_flush();
    if (s0 && s0->dirty) eris_wgpu_image_upload(src0_id);
    if (s1 && s1->dirty) eris_wgpu_image_upload(src1_id);
    if (s2 && s2->dirty) eris_wgpu_image_upload(src2_id);
    if (s3 && s3->dirty) eris_wgpu_image_upload(src3_id);
    if (dst->dirty) eris_wgpu_image_upload(dst_id);
    if (!upload_tri_buffers()) return;

    ShaderUniforms su;
    memset(&su, 0, sizeof(su));
    su.dims[0] = (float)dst->width;
    su.dims[1] = (float)dst->height;
    su.dims[2] = s0 ? (float)s0->width : 1.0f;
    su.dims[3] = s0 ? (float)s0->height : 1.0f;
    su.rect[2] = s1 ? (float)s1->width : 1.0f;
    su.rect[3] = s1 ? (float)s1->height : 1.0f;
    memcpy(su.u, sh->u, sizeof(su.u));
    wgpuQueueWriteBuffer(g_queue, g_shader_ubuf, 0, &su, sizeof(su));

    WGPUBindGroupEntry bge[6];
    memset(bge, 0, sizeof(bge));
    bge[0].binding = 0; bge[0].buffer = g_shader_ubuf; bge[0].size = sizeof(ShaderUniforms);
    bge[1].binding = 1; bge[1].sampler = (filter_mode == 1) ? g_sampler_linear : g_sampler_nearest;
    bge[2].binding = 2; bge[2].textureView = s0 ? s0->view : g_white_view;
    bge[3].binding = 3; bge[3].textureView = s1 ? s1->view : g_white_view;
    bge[4].binding = 4; bge[4].textureView = s2 ? s2->view : g_white_view;
    bge[5].binding = 5; bge[5].textureView = s3 ? s3->view : g_white_view;
    WGPUBindGroupDescriptor bgd;
    memset(&bgd, 0, sizeof(bgd));
    bgd.layout = g_shader_bgl;
    bgd.entryCount = 6;
    bgd.entries = bge;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(g_device, &bgd);

    WGPURenderPipeline pipe = get_shader_tri_pipe(sh, blend_mode);
    if (!pipe) { wgpuBindGroupRelease(bg); return; }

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
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, g_tri_vbuf, 0, (uint64_t)g_tri_vert_count * sizeof(ErisWgpuVertex));
    wgpuRenderPassEncoderSetIndexBuffer(pass, g_tri_ibuf, WGPUIndexFormat_Uint32, 0, (uint64_t)g_tri_idx_count * sizeof(uint32_t));
    wgpuRenderPassEncoderDrawIndexed(pass, g_tri_idx_count, 1, 0, 0, 0);
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);
}

void eris_wgpu_draw_triangles_shader(
    int32_t dst_id, int32_t shader_id,
    int32_t src0_id, int32_t src1_id,
    int32_t blend_mode, int32_t filter_mode
) {
    eris_wgpu_draw_triangles_shader4(dst_id, shader_id, src0_id, src1_id, 0, 0, blend_mode, filter_mode);
}

/* ---- Compute Shader API (Roadmap #34) ---- */
static const char *COMPUTE_PREFIX_F32 =
"@group(0) @binding(0) var<storage, read_write> eris_data0: array<f32>;\n"
"@group(0) @binding(1) var<storage, read_write> eris_data1: array<f32>;\n";
static const char *COMPUTE_PREFIX_U32 =
"@group(0) @binding(0) var<storage, read_write> eris_data0: array<u32>;\n"
"@group(0) @binding(1) var<storage, read_write> eris_data1: array<u32>;\n";
static const char *COMPUTE_SUFFIX =
"\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"  eris_compute(gid.x);\n"
"}\n";

int32_t eris_wgpu_cbuffer_create(int32_t count, int32_t elem_kind) {
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    if (count <= 0 || count > (1 << 28)) return -2;
    if (elem_kind != 0 && elem_kind != 1) return -2;
    int32_t slot = -1;
    for (int32_t i = 0; i < g_cbuffer_cap; i++) {
        if (!g_cbuffers[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        int32_t old_cap = g_cbuffer_cap;
        if (!ensure_cbuffer_cap(old_cap == 0 ? ERIS_WGPU_INIT_CBUFFERS : old_cap * 2)) return -3;
        slot = old_cap;
    }
    uint32_t *stage = (uint32_t *)calloc((size_t)count, 4u);
    if (!stage) return -4;
    WGPUBufferDescriptor bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.label = sv("eris_wgpu_cbuffer");
    bdesc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    bdesc.size = (uint64_t)count * 4u;
    WGPUBuffer buf = wgpuDeviceCreateBuffer(g_device, &bdesc);
    if (!buf) { free(stage); return -5; }
    ErisWgpuCBuffer *cb = &g_cbuffers[slot];
    memset(cb, 0, sizeof(*cb));
    cb->in_use = 1;
    cb->count = count;
    cb->elem_kind = elem_kind;
    cb->dirty = 0;
    cb->stage = stage;
    cb->buf = buf;
    return slot + 1;
}

void eris_wgpu_cbuffer_destroy(int32_t id) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb) return;
    if (cb->buf) wgpuBufferRelease(cb->buf);
    free(cb->stage);
    memset(cb, 0, sizeof(*cb));
}

int32_t eris_wgpu_cbuffer_count(int32_t id) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    return cb ? cb->count : 0;
}

void eris_wgpu_cbuffer_set_f32(int32_t id, int32_t idx, double value) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb || idx < 0 || idx >= cb->count) return;
    float f = (float)value;
    memcpy(&cb->stage[idx], &f, 4u);
    cb->dirty = 1;
}

double eris_wgpu_cbuffer_get_f32(int32_t id, int32_t idx) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb || idx < 0 || idx >= cb->count) return 0.0;
    float f;
    memcpy(&f, &cb->stage[idx], 4u);
    return (double)f;
}

void eris_wgpu_cbuffer_set_u32(int32_t id, int32_t idx, int32_t value) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb || idx < 0 || idx >= cb->count) return;
    cb->stage[idx] = (uint32_t)value;
    cb->dirty = 1;
}

int32_t eris_wgpu_cbuffer_get_u32(int32_t id, int32_t idx) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb || idx < 0 || idx >= cb->count) return 0;
    return (int32_t)cb->stage[idx];
}

void eris_wgpu_cbuffer_upload(int32_t id) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb || !cb->dirty || !g_queue) return;
    wgpuQueueWriteBuffer(g_queue, cb->buf, 0, cb->stage, (size_t)cb->count * 4u);
    cb->dirty = 0;
}

int32_t eris_wgpu_cbuffer_download(int32_t id) {
    ErisWgpuCBuffer *cb = get_cbuffer(id);
    if (!cb || !g_device) return -1;
    uint64_t byte_size = (uint64_t)cb->count * 4u;
    WGPUBufferDescriptor bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.label = sv("eris_wgpu_cbuffer_readback");
    bdesc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    bdesc.size = byte_size;
    WGPUBuffer rbuf = wgpuDeviceCreateBuffer(g_device, &bdesc);
    if (!rbuf) return -2;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    wgpuCommandEncoderCopyBufferToBuffer(enc, cb->buf, 0, rbuf, 0, byte_size);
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
    wgpuBufferMapAsync(rbuf, WGPUMapMode_Read, 0, (size_t)byte_size, mcb);
    wgpuDevicePoll(g_device, true, NULL);
    if (!mst.done || mst.status != WGPUMapAsyncStatus_Success) {
        wgpuBufferRelease(rbuf);
        return -3;
    }
    const void *mapped = wgpuBufferGetConstMappedRange(rbuf, 0, (size_t)byte_size);
    if (!mapped) {
        wgpuBufferUnmap(rbuf);
        wgpuBufferRelease(rbuf);
        return -4;
    }
    memcpy(cb->stage, mapped, (size_t)byte_size);
    wgpuBufferUnmap(rbuf);
    wgpuBufferRelease(rbuf);
    cb->dirty = 0;
    return 0;
}

static int32_t compute_create_impl(const char *wgsl_body, int32_t elem_kind) {
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    if (!wgsl_body || wgsl_body[0] == '\0') return -2;
    int32_t slot = -1;
    for (int32_t i = 0; i < g_compute_cap; i++) {
        if (!g_computes[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        int32_t old_cap = g_compute_cap;
        if (!ensure_compute_cap(old_cap == 0 ? ERIS_WGPU_INIT_COMPUTES : old_cap * 2)) return -3;
        slot = old_cap;
    }
    const char *prefix = elem_kind == 1 ? COMPUTE_PREFIX_U32 : COMPUTE_PREFIX_F32;
    size_t lp = strlen(prefix);
    size_t lb = strlen(wgsl_body);
    size_t ls = strlen(COMPUTE_SUFFIX);
    char *full = (char *)malloc(lp + lb + ls + 1u);
    if (!full) return -4;
    memcpy(full, prefix, lp);
    memcpy(full + lp, wgsl_body, lb);
    memcpy(full + lp + lb, COMPUTE_SUFFIX, ls);
    full[lp + lb + ls] = '\0';

    g_last_error[0] = '\0';
    ErrorScopeReq es;
    memset(&es, 0, sizeof(es));
    wgpuDevicePushErrorScope(g_device, WGPUErrorFilter_Validation);

    WGPUShaderSourceWGSL src_wgsl;
    memset(&src_wgsl, 0, sizeof(src_wgsl));
    src_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    src_wgsl.code = sv(full);
    WGPUShaderModuleDescriptor smd;
    memset(&smd, 0, sizeof(smd));
    smd.nextInChain = &src_wgsl.chain;
    smd.label = sv("eris_wgpu_compute_shader");
    WGPUShaderModule mod = wgpuDeviceCreateShaderModule(g_device, &smd);
    free(full);

    WGPUBindGroupLayoutEntry entries[2];
    memset(entries, 0, sizeof(entries));
    for (int i = 0; i < 2; i++) {
        entries[i].binding = (uint32_t)i;
        entries[i].visibility = WGPUShaderStage_Compute;
        entries[i].buffer.type = WGPUBufferBindingType_Storage;
        entries[i].buffer.hasDynamicOffset = WGPU_FALSE;
        entries[i].buffer.minBindingSize = 0;
    }
    WGPUBindGroupLayoutDescriptor bgld;
    memset(&bgld, 0, sizeof(bgld));
    bgld.label = sv("eris_wgpu_compute_bgl");
    bgld.entryCount = 2;
    bgld.entries = entries;
    WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(g_device, &bgld);

    WGPUPipelineLayout pl = NULL;
    if (bgl) {
        WGPUPipelineLayoutDescriptor pld;
        memset(&pld, 0, sizeof(pld));
        pld.label = sv("eris_wgpu_compute_pl");
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &bgl;
        pl = wgpuDeviceCreatePipelineLayout(g_device, &pld);
    }

    WGPUComputePipeline pipe = NULL;
    if (mod && pl) {
        WGPUComputePipelineDescriptor cpd;
        memset(&cpd, 0, sizeof(cpd));
        cpd.label = sv("eris_wgpu_compute_pipe");
        cpd.layout = pl;
        cpd.compute.module = mod;
        cpd.compute.entryPoint = sv("main");
        pipe = wgpuDeviceCreateComputePipeline(g_device, &cpd);
    }

    WGPUPopErrorScopeCallbackInfo pcb;
    memset(&pcb, 0, sizeof(pcb));
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_error_scope;
    pcb.userdata1 = &es;
    wgpuDevicePopErrorScope(g_device, pcb);
    wgpuDevicePoll(g_device, true, NULL);

    if ((es.done && es.type != WGPUErrorType_NoError) || !mod || !bgl || !pl || !pipe) {
        if (pipe) wgpuComputePipelineRelease(pipe);
        if (pl) wgpuPipelineLayoutRelease(pl);
        if (bgl) wgpuBindGroupLayoutRelease(bgl);
        if (mod) wgpuShaderModuleRelease(mod);
        return -6;
    }
    ErisWgpuCompute *cp = &g_computes[slot];
    memset(cp, 0, sizeof(*cp));
    cp->in_use = 1;
    cp->mod = mod;
    cp->bgl = bgl;
    cp->pl = pl;
    cp->pipe = pipe;
    return slot + 1;
}

int32_t eris_wgpu_compute_create_f32(const char *wgsl_body) {
    return compute_create_impl(wgsl_body, 0);
}

int32_t eris_wgpu_compute_create_u32(const char *wgsl_body) {
    return compute_create_impl(wgsl_body, 1);
}

void eris_wgpu_compute_destroy(int32_t id) {
    ErisWgpuCompute *cp = get_compute(id);
    if (!cp) return;
    if (cp->pipe) wgpuComputePipelineRelease(cp->pipe);
    if (cp->pl) wgpuPipelineLayoutRelease(cp->pl);
    if (cp->bgl) wgpuBindGroupLayoutRelease(cp->bgl);
    if (cp->mod) wgpuShaderModuleRelease(cp->mod);
    memset(cp, 0, sizeof(*cp));
}

int32_t eris_wgpu_compute_dispatch(int32_t compute_id, int32_t buf0, int32_t buf1, int32_t workgroups_x) {
    ErisWgpuCompute *cp = get_compute(compute_id);
    ErisWgpuCBuffer *b0 = get_cbuffer(buf0);
    ErisWgpuCBuffer *b1 = buf1 > 0 ? get_cbuffer(buf1) : b0;
    if (!cp || !b0 || !b1 || !g_device) return -1;
    if (workgroups_x <= 0) return -2;
    eris_wgpu_cbuffer_upload(buf0);
    if (buf1 > 0 && buf1 != buf0) eris_wgpu_cbuffer_upload(buf1);

    WGPUBindGroupEntry entries[2];
    memset(entries, 0, sizeof(entries));
    entries[0].binding = 0;
    entries[0].buffer = b0->buf;
    entries[0].offset = 0;
    entries[0].size = (uint64_t)b0->count * 4u;
    entries[1].binding = 1;
    entries[1].buffer = b1->buf;
    entries[1].offset = 0;
    entries[1].size = (uint64_t)b1->count * 4u;
    WGPUBindGroupDescriptor bgd;
    memset(&bgd, 0, sizeof(bgd));
    bgd.label = sv("eris_wgpu_compute_bg");
    bgd.layout = cp->bgl;
    bgd.entryCount = 2;
    bgd.entries = entries;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(g_device, &bgd);
    if (!bg) return -3;

    g_last_error[0] = '\0';
    ErrorScopeReq es;
    memset(&es, 0, sizeof(es));
    wgpuDevicePushErrorScope(g_device, WGPUErrorFilter_Validation);

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPUComputePassDescriptor pass_desc;
    memset(&pass_desc, 0, sizeof(pass_desc));
    pass_desc.label = sv("eris_wgpu_compute_pass");
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pass_desc);
    wgpuComputePassEncoderSetPipeline(pass, cp->pipe);
    wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, (uint32_t)workgroups_x, 1, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);

    WGPUPopErrorScopeCallbackInfo pcb;
    memset(&pcb, 0, sizeof(pcb));
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_error_scope;
    pcb.userdata1 = &es;
    wgpuDevicePopErrorScope(g_device, pcb);
    wgpuDevicePoll(g_device, true, NULL);

    if (es.done && es.type != WGPUErrorType_NoError) return -4;
    return 0;
}

/* ================= 3D Mesh API (Roadmap #33, slice 1) =================
 * Indexed triangle meshes (position xyz + color rgb per vertex) rendered
 * into an existing image with a Depth32Float depth buffer and Less
 * compare, so nearer fragments win regardless of draw order. One shared
 * pipeline with a per-draw MVP uniform (column-major mat4 in WGSL). */

static const char *MESH3D_WGSL =
"struct ErisUniforms { mvp: mat4x4<f32>, };\n"
"@group(0) @binding(0) var<uniform> u: ErisUniforms;\n"
"struct ErisVIn { @location(0) pos: vec3<f32>, @location(1) color: vec3<f32>, };\n"
"struct ErisVOut { @builtin(position) clip: vec4<f32>, @location(0) color: vec3<f32>, };\n"
"@vertex fn vs_main(v: ErisVIn) -> ErisVOut {\n"
"  var o: ErisVOut;\n"
"  o.clip = u.mvp * vec4<f32>(v.pos, 1.0);\n"
"  o.color = v.color;\n"
"  return o;\n"
"}\n"
"@fragment fn fs_main(v: ErisVOut) -> @location(0) vec4<f32> {\n"
"  return vec4<f32>(v.color, 1.0);\n"
"}\n";

static int ensure_m3d_pipeline(void) {
    if (g_m3d_pipe) return 1;
    if (!g_device) return 0;

    g_last_error[0] = '\0';
    ErrorScopeReq es;
    memset(&es, 0, sizeof(es));
    wgpuDevicePushErrorScope(g_device, WGPUErrorFilter_Validation);

    WGPUShaderSourceWGSL src_wgsl;
    memset(&src_wgsl, 0, sizeof(src_wgsl));
    src_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    src_wgsl.code = sv(MESH3D_WGSL);
    WGPUShaderModuleDescriptor smd;
    memset(&smd, 0, sizeof(smd));
    smd.nextInChain = &src_wgsl.chain;
    smd.label = sv("eris_wgpu_mesh3d_shader");
    g_m3d_shader = wgpuDeviceCreateShaderModule(g_device, &smd);

    WGPUBindGroupLayoutEntry entry;
    memset(&entry, 0, sizeof(entry));
    entry.binding = 0;
    entry.visibility = WGPUShaderStage_Vertex;
    entry.buffer.type = WGPUBufferBindingType_Uniform;
    entry.buffer.hasDynamicOffset = WGPU_FALSE;
    entry.buffer.minBindingSize = 64;
    WGPUBindGroupLayoutDescriptor bgld;
    memset(&bgld, 0, sizeof(bgld));
    bgld.label = sv("eris_wgpu_mesh3d_bgl");
    bgld.entryCount = 1;
    bgld.entries = &entry;
    g_m3d_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &bgld);

    if (g_m3d_bgl) {
        WGPUPipelineLayoutDescriptor pld;
        memset(&pld, 0, sizeof(pld));
        pld.label = sv("eris_wgpu_mesh3d_pl");
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &g_m3d_bgl;
        g_m3d_pl = wgpuDeviceCreatePipelineLayout(g_device, &pld);
    }

    if (g_m3d_pl) {
        WGPUBufferDescriptor bd;
        memset(&bd, 0, sizeof(bd));
        bd.label = sv("eris_wgpu_mesh3d_uniform");
        bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
        bd.size = 64;
        g_m3d_ubuf = wgpuDeviceCreateBuffer(g_device, &bd);
    }
    if (g_m3d_ubuf) {
        WGPUBindGroupEntry bge;
        memset(&bge, 0, sizeof(bge));
        bge.binding = 0;
        bge.buffer = g_m3d_ubuf;
        bge.offset = 0;
        bge.size = 64;
        WGPUBindGroupDescriptor bgd;
        memset(&bgd, 0, sizeof(bgd));
        bgd.label = sv("eris_wgpu_mesh3d_bg");
        bgd.layout = g_m3d_bgl;
        bgd.entryCount = 1;
        bgd.entries = &bge;
        g_m3d_bg = wgpuDeviceCreateBindGroup(g_device, &bgd);
    }

    if (g_m3d_shader && g_m3d_pl && g_m3d_bg) {
        WGPUVertexAttribute attrs[2];
        memset(attrs, 0, sizeof(attrs));
        attrs[0].format = WGPUVertexFormat_Float32x3;
        attrs[0].offset = 0;
        attrs[0].shaderLocation = 0;
        attrs[1].format = WGPUVertexFormat_Float32x3;
        attrs[1].offset = 12;
        attrs[1].shaderLocation = 1;
        WGPUVertexBufferLayout vbl;
        memset(&vbl, 0, sizeof(vbl));
        vbl.arrayStride = 24;
        vbl.stepMode = WGPUVertexStepMode_Vertex;
        vbl.attributeCount = 2;
        vbl.attributes = attrs;

        WGPUBlendState bs;
        memset(&bs, 0, sizeof(bs));
        bs.color.operation = WGPUBlendOperation_Add;
        bs.color.srcFactor = WGPUBlendFactor_One;
        bs.color.dstFactor = WGPUBlendFactor_Zero;
        bs.alpha.operation = WGPUBlendOperation_Add;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_Zero;
        WGPUColorTargetState cts;
        memset(&cts, 0, sizeof(cts));
        cts.format = WGPUTextureFormat_RGBA8Unorm;
        cts.blend = &bs;
        cts.writeMask = WGPUColorWriteMask_All;

        WGPUFragmentState fs;
        memset(&fs, 0, sizeof(fs));
        fs.module = g_m3d_shader;
        fs.entryPoint = sv("fs_main");
        fs.targetCount = 1;
        fs.targets = &cts;

        WGPUDepthStencilState dss;
        memset(&dss, 0, sizeof(dss));
        dss.format = WGPUTextureFormat_Depth32Float;
        dss.depthWriteEnabled = WGPUOptionalBool_True;
        dss.depthCompare = WGPUCompareFunction_Less;
        dss.stencilReadMask = 0xFFFFFFFFu;
        dss.stencilWriteMask = 0xFFFFFFFFu;

        WGPURenderPipelineDescriptor rpd;
        memset(&rpd, 0, sizeof(rpd));
        rpd.label = sv("eris_wgpu_mesh3d_pipe");
        rpd.layout = g_m3d_pl;
        rpd.vertex.module = g_m3d_shader;
        rpd.vertex.entryPoint = sv("vs_main");
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.depthStencil = &dss;
        rpd.multisample.count = 1;
        rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &fs;
        g_m3d_pipe = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    }

    WGPUPopErrorScopeCallbackInfo pcb;
    memset(&pcb, 0, sizeof(pcb));
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_error_scope;
    pcb.userdata1 = &es;
    wgpuDevicePopErrorScope(g_device, pcb);
    wgpuDevicePoll(g_device, true, NULL);

    if ((es.done && es.type != WGPUErrorType_NoError) || !g_m3d_pipe) {
        if (g_m3d_pipe) { wgpuRenderPipelineRelease(g_m3d_pipe); g_m3d_pipe = NULL; }
        if (g_m3d_bg) { wgpuBindGroupRelease(g_m3d_bg); g_m3d_bg = NULL; }
        if (g_m3d_ubuf) { wgpuBufferRelease(g_m3d_ubuf); g_m3d_ubuf = NULL; }
        if (g_m3d_pl) { wgpuPipelineLayoutRelease(g_m3d_pl); g_m3d_pl = NULL; }
        if (g_m3d_bgl) { wgpuBindGroupLayoutRelease(g_m3d_bgl); g_m3d_bgl = NULL; }
        if (g_m3d_shader) { wgpuShaderModuleRelease(g_m3d_shader); g_m3d_shader = NULL; }
        return 0;
    }
    return 1;
}

void eris_wgpu_mesh3d_begin(void) {
    g_m3d_stage_vcount = 0;
    g_m3d_stage_icount = 0;
}

void eris_wgpu_mesh3d_vertex(double x, double y, double z, double r, double g, double b) {
    if (g_m3d_stage_vcount >= g_m3d_stage_vcap) {
        uint32_t ncap = g_m3d_stage_vcap == 0 ? 256u : g_m3d_stage_vcap * 2u;
        float *nv = (float *)realloc(g_m3d_stage_verts, (size_t)ncap * 6u * sizeof(float));
        if (!nv) return;
        g_m3d_stage_verts = nv;
        g_m3d_stage_vcap = ncap;
    }
    float *v = g_m3d_stage_verts + (size_t)g_m3d_stage_vcount * 6u;
    v[0] = (float)x; v[1] = (float)y; v[2] = (float)z;
    v[3] = (float)r; v[4] = (float)g; v[5] = (float)b;
    g_m3d_stage_vcount++;
}

void eris_wgpu_mesh3d_index(int32_t index) {
    if (index < 0) return;
    if (g_m3d_stage_icount >= g_m3d_stage_icap) {
        uint32_t ncap = g_m3d_stage_icap == 0 ? 384u : g_m3d_stage_icap * 2u;
        uint32_t *ni = (uint32_t *)realloc(g_m3d_stage_idx, (size_t)ncap * sizeof(uint32_t));
        if (!ni) return;
        g_m3d_stage_idx = ni;
        g_m3d_stage_icap = ncap;
    }
    g_m3d_stage_idx[g_m3d_stage_icount++] = (uint32_t)index;
}

int32_t eris_wgpu_mesh3d_commit(void) {
    if (!g_device) return -1;
    if (g_m3d_stage_vcount == 0 || g_m3d_stage_icount == 0) return -2;
    int32_t slot = -1;
    for (int32_t i = 0; i < g_mesh3d_cap; i++) {
        if (!g_meshes3d[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        int32_t old_cap = g_mesh3d_cap;
        if (!ensure_mesh3d_cap(old_cap == 0 ? ERIS_WGPU_INIT_MESHES3D : old_cap * 2)) return -3;
        slot = old_cap;
    }
    WGPUBufferDescriptor bd;
    memset(&bd, 0, sizeof(bd));
    bd.label = sv("eris_wgpu_mesh3d_vbuf");
    bd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    bd.size = (uint64_t)g_m3d_stage_vcount * 6u * sizeof(float);
    WGPUBuffer vbuf = wgpuDeviceCreateBuffer(g_device, &bd);
    if (!vbuf) return -4;
    wgpuQueueWriteBuffer(g_queue, vbuf, 0, g_m3d_stage_verts, (size_t)bd.size);

    memset(&bd, 0, sizeof(bd));
    bd.label = sv("eris_wgpu_mesh3d_ibuf");
    bd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    bd.size = (uint64_t)g_m3d_stage_icount * sizeof(uint32_t);
    WGPUBuffer ibuf = wgpuDeviceCreateBuffer(g_device, &bd);
    if (!ibuf) { wgpuBufferRelease(vbuf); return -5; }
    wgpuQueueWriteBuffer(g_queue, ibuf, 0, g_m3d_stage_idx, (size_t)bd.size);

    ErisWgpuMesh3d *m = &g_meshes3d[slot];
    memset(m, 0, sizeof(*m));
    m->in_use = 1;
    m->vbuf = vbuf;
    m->ibuf = ibuf;
    m->vcount = g_m3d_stage_vcount;
    m->icount = g_m3d_stage_icount;
    return slot + 1;
}

void eris_wgpu_mesh3d_destroy(int32_t id) {
    ErisWgpuMesh3d *m = get_mesh3d(id);
    if (!m) return;
    if (m->vbuf) wgpuBufferRelease(m->vbuf);
    if (m->ibuf) wgpuBufferRelease(m->ibuf);
    for (int f = 0; f < 2; f++) {
        if (m->tex_bg[f]) wgpuBindGroupRelease(m->tex_bg[f]);
    }
    memset(m, 0, sizeof(*m));
}

int32_t eris_wgpu_mesh3d_index_count(int32_t id) {
    ErisWgpuMesh3d *m = get_mesh3d(id);
    return m ? (int32_t)m->icount : 0;
}

void eris_wgpu_mesh3d_set_mvp_row(int32_t row, double c0, double c1, double c2, double c3) {
    if (row < 0 || row > 3) return;
    g_m3d_mvp[row * 4 + 0] = (float)c0;
    g_m3d_mvp[row * 4 + 1] = (float)c1;
    g_m3d_mvp[row * 4 + 2] = (float)c2;
    g_m3d_mvp[row * 4 + 3] = (float)c3;
}

/* ================= 3D Mesh API, slice 2: textured + lit =================
 * Extended vertex format (position xyz + color rgb + uv + normal xyz,
 * 11 x f32) rendered by a second pipeline: the fragment shader samples
 * the mesh's texture (an existing image, or a 1x1 white fallback) and
 * shades it with a staged directional light:
 *   out.rgb = texel.rgb * vcolor * (ambient + diffuse * max(dot(N, L), 0))
 * Normals pass through in model space (no normal matrix in this
 * slice). The depth buffer handling mirrors the unlit render exactly
 * (cached per target, persistent across calls). */

static const char *MESH3D_LIT_WGSL =
"struct ErisUniforms { mvp: mat4x4<f32>, light: vec4<f32>, params: vec4<f32>, };\n"
"@group(0) @binding(0) var<uniform> u: ErisUniforms;\n"
"@group(0) @binding(1) var tex: texture_2d<f32>;\n"
"@group(0) @binding(2) var samp: sampler;\n"
"struct ErisVIn { @location(0) pos: vec3<f32>, @location(1) color: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) nrm: vec3<f32>, };\n"
"struct ErisVOut { @builtin(position) clip: vec4<f32>, @location(0) color: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) nrm: vec3<f32>, };\n"
"@vertex fn vs_main(v: ErisVIn) -> ErisVOut {\n"
"  var o: ErisVOut;\n"
"  o.clip = u.mvp * vec4<f32>(v.pos, 1.0);\n"
"  o.color = v.color;\n"
"  o.uv = v.uv;\n"
"  o.nrm = v.nrm;\n"
"  return o;\n"
"}\n"
"@fragment fn fs_main(v: ErisVOut) -> @location(0) vec4<f32> {\n"
"  let texel = textureSample(tex, samp, v.uv);\n"
"  let n = normalize(v.nrm);\n"
"  let l = normalize(u.light.xyz);\n"
"  let diff = max(dot(n, l), 0.0) * u.light.w;\n"
"  let shade = u.params.x + diff;\n"
"  return vec4<f32>(texel.rgb * v.color * shade, texel.a);\n"
"}\n";

static int ensure_m3dl_pipeline(void) {
    if (g_m3dl_pipe) return 1;
    if (!g_device) return 0;

    g_last_error[0] = '\0';
    ErrorScopeReq es;
    memset(&es, 0, sizeof(es));
    wgpuDevicePushErrorScope(g_device, WGPUErrorFilter_Validation);

    WGPUShaderSourceWGSL src_wgsl;
    memset(&src_wgsl, 0, sizeof(src_wgsl));
    src_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    src_wgsl.code = sv(MESH3D_LIT_WGSL);
    WGPUShaderModuleDescriptor smd;
    memset(&smd, 0, sizeof(smd));
    smd.nextInChain = &src_wgsl.chain;
    smd.label = sv("eris_wgpu_mesh3d_lit_shader");
    g_m3dl_shader = wgpuDeviceCreateShaderModule(g_device, &smd);

    WGPUBindGroupLayoutEntry entries[3];
    memset(entries, 0, sizeof(entries));
    entries[0].binding = 0;
    entries[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    entries[0].buffer.type = WGPUBufferBindingType_Uniform;
    entries[0].buffer.hasDynamicOffset = WGPU_FALSE;
    entries[0].buffer.minBindingSize = 96;
    entries[1].binding = 1;
    entries[1].visibility = WGPUShaderStage_Fragment;
    entries[1].texture.sampleType = WGPUTextureSampleType_Float;
    entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
    entries[1].texture.multisampled = WGPU_FALSE;
    entries[2].binding = 2;
    entries[2].visibility = WGPUShaderStage_Fragment;
    entries[2].sampler.type = WGPUSamplerBindingType_Filtering;
    WGPUBindGroupLayoutDescriptor bgld;
    memset(&bgld, 0, sizeof(bgld));
    bgld.label = sv("eris_wgpu_mesh3d_lit_bgl");
    bgld.entryCount = 3;
    bgld.entries = entries;
    g_m3dl_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &bgld);

    if (g_m3dl_bgl) {
        WGPUPipelineLayoutDescriptor pld;
        memset(&pld, 0, sizeof(pld));
        pld.label = sv("eris_wgpu_mesh3d_lit_pl");
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &g_m3dl_bgl;
        g_m3dl_pl = wgpuDeviceCreatePipelineLayout(g_device, &pld);
    }

    if (g_m3dl_pl) {
        WGPUBufferDescriptor bd;
        memset(&bd, 0, sizeof(bd));
        bd.label = sv("eris_wgpu_mesh3d_lit_uniform");
        bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
        bd.size = 96;
        g_m3dl_ubuf = wgpuDeviceCreateBuffer(g_device, &bd);
    }

    if (g_m3dl_shader && g_m3dl_pl && g_m3dl_ubuf) {
        WGPUVertexAttribute attrs[4];
        memset(attrs, 0, sizeof(attrs));
        attrs[0].format = WGPUVertexFormat_Float32x3;
        attrs[0].offset = 0;
        attrs[0].shaderLocation = 0;
        attrs[1].format = WGPUVertexFormat_Float32x3;
        attrs[1].offset = 12;
        attrs[1].shaderLocation = 1;
        attrs[2].format = WGPUVertexFormat_Float32x2;
        attrs[2].offset = 24;
        attrs[2].shaderLocation = 2;
        attrs[3].format = WGPUVertexFormat_Float32x3;
        attrs[3].offset = 32;
        attrs[3].shaderLocation = 3;
        WGPUVertexBufferLayout vbl;
        memset(&vbl, 0, sizeof(vbl));
        vbl.arrayStride = 44;
        vbl.stepMode = WGPUVertexStepMode_Vertex;
        vbl.attributeCount = 4;
        vbl.attributes = attrs;

        WGPUBlendState bs;
        memset(&bs, 0, sizeof(bs));
        bs.color.operation = WGPUBlendOperation_Add;
        bs.color.srcFactor = WGPUBlendFactor_One;
        bs.color.dstFactor = WGPUBlendFactor_Zero;
        bs.alpha.operation = WGPUBlendOperation_Add;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_Zero;
        WGPUColorTargetState cts;
        memset(&cts, 0, sizeof(cts));
        cts.format = WGPUTextureFormat_RGBA8Unorm;
        cts.blend = &bs;
        cts.writeMask = WGPUColorWriteMask_All;

        WGPUFragmentState fs;
        memset(&fs, 0, sizeof(fs));
        fs.module = g_m3dl_shader;
        fs.entryPoint = sv("fs_main");
        fs.targetCount = 1;
        fs.targets = &cts;

        WGPUDepthStencilState dss;
        memset(&dss, 0, sizeof(dss));
        dss.format = WGPUTextureFormat_Depth32Float;
        dss.depthWriteEnabled = WGPUOptionalBool_True;
        dss.depthCompare = WGPUCompareFunction_Less;
        dss.stencilReadMask = 0xFFFFFFFFu;
        dss.stencilWriteMask = 0xFFFFFFFFu;

        WGPURenderPipelineDescriptor rpd;
        memset(&rpd, 0, sizeof(rpd));
        rpd.label = sv("eris_wgpu_mesh3d_lit_pipe");
        rpd.layout = g_m3dl_pl;
        rpd.vertex.module = g_m3dl_shader;
        rpd.vertex.entryPoint = sv("vs_main");
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.depthStencil = &dss;
        rpd.multisample.count = 1;
        rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &fs;
        g_m3dl_pipe = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    }

    WGPUPopErrorScopeCallbackInfo pcb;
    memset(&pcb, 0, sizeof(pcb));
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_error_scope;
    pcb.userdata1 = &es;
    wgpuDevicePopErrorScope(g_device, pcb);
    wgpuDevicePoll(g_device, true, NULL);

    if ((es.done && es.type != WGPUErrorType_NoError) || !g_m3dl_pipe) {
        if (g_m3dl_pipe) { wgpuRenderPipelineRelease(g_m3dl_pipe); g_m3dl_pipe = NULL; }
        if (g_m3dl_ubuf) { wgpuBufferRelease(g_m3dl_ubuf); g_m3dl_ubuf = NULL; }
        if (g_m3dl_pl) { wgpuPipelineLayoutRelease(g_m3dl_pl); g_m3dl_pl = NULL; }
        if (g_m3dl_bgl) { wgpuBindGroupLayoutRelease(g_m3dl_bgl); g_m3dl_bgl = NULL; }
        if (g_m3dl_shader) { wgpuShaderModuleRelease(g_m3dl_shader); g_m3dl_shader = NULL; }
        return 0;
    }
    return 1;
}

void eris_wgpu_mesh3d_begin_lit(void) {
    g_m3dl_stage_vcount = 0;
    g_m3d_stage_icount = 0;
}

void eris_wgpu_mesh3d_vertex_lit(double x, double y, double z,
                                  double r, double g, double b,
                                  double u, double v,
                                  double nx, double ny, double nz) {
    if (g_m3dl_stage_vcount >= g_m3dl_stage_vcap) {
        uint32_t ncap = g_m3dl_stage_vcap == 0 ? 256u : g_m3dl_stage_vcap * 2u;
        float *nv = (float *)realloc(g_m3dl_stage_verts, (size_t)ncap * 11u * sizeof(float));
        if (!nv) return;
        g_m3dl_stage_verts = nv;
        g_m3dl_stage_vcap = ncap;
    }
    float *p = g_m3dl_stage_verts + (size_t)g_m3dl_stage_vcount * 11u;
    p[0] = (float)x; p[1] = (float)y; p[2] = (float)z;
    p[3] = (float)r; p[4] = (float)g; p[5] = (float)b;
    p[6] = (float)u; p[7] = (float)v;
    p[8] = (float)nx; p[9] = (float)ny; p[10] = (float)nz;
    g_m3dl_stage_vcount++;
}

int32_t eris_wgpu_mesh3d_commit_lit(void) {
    if (!g_device) return -1;
    if (g_m3dl_stage_vcount == 0 || g_m3d_stage_icount == 0) return -2;
    int32_t slot = -1;
    for (int32_t i = 0; i < g_mesh3d_cap; i++) {
        if (!g_meshes3d[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        int32_t old_cap = g_mesh3d_cap;
        if (!ensure_mesh3d_cap(old_cap == 0 ? ERIS_WGPU_INIT_MESHES3D : old_cap * 2)) return -3;
        slot = old_cap;
    }
    WGPUBufferDescriptor bd;
    memset(&bd, 0, sizeof(bd));
    bd.label = sv("eris_wgpu_mesh3d_lit_vbuf");
    bd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    bd.size = (uint64_t)g_m3dl_stage_vcount * 11u * sizeof(float);
    WGPUBuffer vbuf = wgpuDeviceCreateBuffer(g_device, &bd);
    if (!vbuf) return -4;
    wgpuQueueWriteBuffer(g_queue, vbuf, 0, g_m3dl_stage_verts, (size_t)bd.size);

    memset(&bd, 0, sizeof(bd));
    bd.label = sv("eris_wgpu_mesh3d_lit_ibuf");
    bd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    bd.size = (uint64_t)g_m3d_stage_icount * sizeof(uint32_t);
    WGPUBuffer ibuf = wgpuDeviceCreateBuffer(g_device, &bd);
    if (!ibuf) { wgpuBufferRelease(vbuf); return -5; }
    wgpuQueueWriteBuffer(g_queue, ibuf, 0, g_m3d_stage_idx, (size_t)bd.size);

    ErisWgpuMesh3d *m = &g_meshes3d[slot];
    memset(m, 0, sizeof(*m));
    m->in_use = 1;
    m->vbuf = vbuf;
    m->ibuf = ibuf;
    m->vcount = g_m3dl_stage_vcount;
    m->icount = g_m3d_stage_icount;
    m->lit = 1;
    m->filter = 1;
    return slot + 1;
}

void eris_wgpu_mesh3d_set_texture(int32_t mesh_id, int32_t image_id) {
    ErisWgpuMesh3d *m = get_mesh3d(mesh_id);
    if (!m) return;
    m->texture_id = image_id > 0 ? image_id : 0;
}

int32_t eris_wgpu_mesh3d_texture(int32_t mesh_id) {
    ErisWgpuMesh3d *m = get_mesh3d(mesh_id);
    return m ? m->texture_id : 0;
}

void eris_wgpu_mesh3d_set_filter(int32_t mesh_id, int32_t filter_mode) {
    ErisWgpuMesh3d *m = get_mesh3d(mesh_id);
    if (!m) return;
    m->filter = filter_mode == 0 ? 0 : 1;
}

void eris_wgpu_mesh3d_set_light(double dx, double dy, double dz,
                                 double diffuse, double ambient) {
    g_m3dl_light[0] = (float)dx;
    g_m3dl_light[1] = (float)dy;
    g_m3dl_light[2] = (float)dz;
    g_m3dl_light[3] = (float)diffuse;
    g_m3dl_ambient = (float)ambient;
}

/* The 1x1 white fallback texture for lit meshes without a texture. */
static ErisWgpuImage *m3dl_white_image(void) {
    if (g_m3dl_white_id <= 0 || !get_img(g_m3dl_white_id)) {
        int32_t id = eris_wgpu_image_create(1, 1);
        if (id <= 0) return NULL;
        eris_wgpu_image_set_pixel(id, 0, 0, 255, 255, 255, 255);
        eris_wgpu_image_upload(id);
        g_m3dl_white_id = id;
    }
    return get_img(g_m3dl_white_id);
}

static int32_t render_mesh3d_lit(ErisWgpuMesh3d *m, ErisWgpuImage *dst, int32_t target_id,
                                  int32_t clear, double r, double g, double b, double a) {
    if (!ensure_m3dl_pipeline()) return -2;
    if (!clear && dst->dirty) eris_wgpu_image_upload(target_id);

    int32_t tex_id = m->texture_id;
    ErisWgpuImage *tex_img = tex_id > 0 ? get_img(tex_id) : NULL;
    if (!tex_img) {
        tex_img = m3dl_white_image();
        tex_id = g_m3dl_white_id;
    }
    if (!tex_img || !tex_img->view) return -4;
    if (tex_img->dirty) eris_wgpu_image_upload(tex_id);

    /* Uniform block: transposed MVP + staged light (dir xyz, diffuse
     * w) + params (ambient in x). */
    float uni[24];
    for (int row = 0; row < 4; row++) {
        for (int col = 0; col < 4; col++) {
            uni[col * 4 + row] = g_m3d_mvp[row * 4 + col];
        }
    }
    uni[16] = g_m3dl_light[0];
    uni[17] = g_m3dl_light[1];
    uni[18] = g_m3dl_light[2];
    uni[19] = g_m3dl_light[3];
    uni[20] = g_m3dl_ambient;
    uni[21] = 0.0f;
    uni[22] = 0.0f;
    uni[23] = 0.0f;
    wgpuQueueWriteBuffer(g_queue, g_m3dl_ubuf, 0, uni, sizeof(uni));

    const int32_t f = m->filter ? 1 : 0;
    WGPUSampler samp = f ? g_sampler_linear : g_sampler_nearest;
    if (!samp) return -5;
    if (!m->tex_bg[f] || m->tex_bg_for[f] != tex_id || m->tex_bg_view[f] != tex_img->view) {
        if (m->tex_bg[f]) {
            wgpuBindGroupRelease(m->tex_bg[f]);
            m->tex_bg[f] = NULL;
        }
        WGPUBindGroupEntry bge[3];
        memset(bge, 0, sizeof(bge));
        bge[0].binding = 0;
        bge[0].buffer = g_m3dl_ubuf;
        bge[0].offset = 0;
        bge[0].size = 96;
        bge[1].binding = 1;
        bge[1].textureView = tex_img->view;
        bge[2].binding = 2;
        bge[2].sampler = samp;
        WGPUBindGroupDescriptor bgd;
        memset(&bgd, 0, sizeof(bgd));
        bgd.label = sv("eris_wgpu_mesh3d_lit_bg");
        bgd.layout = g_m3dl_bgl;
        bgd.entryCount = 3;
        bgd.entries = bge;
        m->tex_bg[f] = wgpuDeviceCreateBindGroup(g_device, &bgd);
        if (!m->tex_bg[f]) return -6;
        m->tex_bg_for[f] = tex_id;
        m->tex_bg_view[f] = tex_img->view;
    }

    /* Depth buffer handling identical to the unlit render: cached per
     * target, persistent across calls, (re)cleared on clear/first use. */
    if (!dst->depth_tex) {
        WGPUTextureDescriptor td;
        memset(&td, 0, sizeof(td));
        td.label = sv("eris_wgpu_mesh3d_depth");
        td.usage = WGPUTextureUsage_RenderAttachment;
        td.dimension = WGPUTextureDimension_2D;
        td.size.width = (uint32_t)dst->width;
        td.size.height = (uint32_t)dst->height;
        td.size.depthOrArrayLayers = 1;
        td.format = WGPUTextureFormat_Depth32Float;
        td.mipLevelCount = 1;
        td.sampleCount = 1;
        dst->depth_tex = wgpuDeviceCreateTexture(g_device, &td);
        if (!dst->depth_tex) return -3;
        dst->depth_view = wgpuTextureCreateView(dst->depth_tex, NULL);
        if (!dst->depth_view) {
            wgpuTextureRelease(dst->depth_tex);
            dst->depth_tex = NULL;
            return -4;
        }
        dst->depth_valid = 0;
    }
    const int clear_depth = clear || !dst->depth_valid;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPURenderPassColorAttachment ca;
    memset(&ca, 0, sizeof(ca));
    ca.view = dst->view;
    ca.loadOp = clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
    ca.storeOp = WGPUStoreOp_Store;
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    ca.clearValue.r = r;
    ca.clearValue.g = g;
    ca.clearValue.b = b;
    ca.clearValue.a = a;
    WGPURenderPassDepthStencilAttachment dsa;
    memset(&dsa, 0, sizeof(dsa));
    dsa.view = dst->depth_view;
    dsa.depthLoadOp = clear_depth ? WGPULoadOp_Clear : WGPULoadOp_Load;
    dsa.depthStoreOp = WGPUStoreOp_Store;
    dsa.depthClearValue = 1.0f;
    WGPURenderPassDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &ca;
    rpd.depthStencilAttachment = &dsa;

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(pass, g_m3dl_pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, m->tex_bg[f], 0, NULL);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, m->vbuf, 0, (uint64_t)m->vcount * 11u * sizeof(float));
    wgpuRenderPassEncoderSetIndexBuffer(pass, m->ibuf, WGPUIndexFormat_Uint32, 0, (uint64_t)m->icount * sizeof(uint32_t));
    wgpuRenderPassEncoderDrawIndexed(pass, m->icount, 1, 0, 0, 0);
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);

    dst->depth_valid = 1;
    dst->dirty = 0;
    return 0;
}

int32_t eris_wgpu_mesh3d_render(int32_t mesh_id, int32_t target_id, int32_t clear,
                                 double r, double g, double b, double a) {
    ErisWgpuMesh3d *m = get_mesh3d(mesh_id);
    ErisWgpuImage *dst = get_img(target_id);
    if (!m || !dst || !g_device) return -1;
    eris_wgpu_flush();
    if (m->lit) return render_mesh3d_lit(m, dst, target_id, clear, r, g, b, a);
    if (!ensure_m3d_pipeline()) return -2;
    if (!clear && dst->dirty) eris_wgpu_image_upload(target_id);

    /* Transpose the staged row-major MVP into WGSL column-major order. */
    float uni[16];
    for (int row = 0; row < 4; row++) {
        for (int col = 0; col < 4; col++) {
            uni[col * 4 + row] = g_m3d_mvp[row * 4 + col];
        }
    }
    wgpuQueueWriteBuffer(g_queue, g_m3d_ubuf, 0, uni, sizeof(uni));

    /* The depth buffer is cached per target image and persists across
     * render calls, so a scene composed of several meshes resolves by
     * depth. It is (re)cleared when clear != 0 or when no valid depth
     * exists yet for this target. */
    if (!dst->depth_tex) {
        WGPUTextureDescriptor td;
        memset(&td, 0, sizeof(td));
        td.label = sv("eris_wgpu_mesh3d_depth");
        td.usage = WGPUTextureUsage_RenderAttachment;
        td.dimension = WGPUTextureDimension_2D;
        td.size.width = (uint32_t)dst->width;
        td.size.height = (uint32_t)dst->height;
        td.size.depthOrArrayLayers = 1;
        td.format = WGPUTextureFormat_Depth32Float;
        td.mipLevelCount = 1;
        td.sampleCount = 1;
        dst->depth_tex = wgpuDeviceCreateTexture(g_device, &td);
        if (!dst->depth_tex) return -3;
        dst->depth_view = wgpuTextureCreateView(dst->depth_tex, NULL);
        if (!dst->depth_view) {
            wgpuTextureRelease(dst->depth_tex);
            dst->depth_tex = NULL;
            return -4;
        }
        dst->depth_valid = 0;
    }
    const int clear_depth = clear || !dst->depth_valid;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPURenderPassColorAttachment ca;
    memset(&ca, 0, sizeof(ca));
    ca.view = dst->view;
    ca.loadOp = clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
    ca.storeOp = WGPUStoreOp_Store;
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    ca.clearValue.r = r;
    ca.clearValue.g = g;
    ca.clearValue.b = b;
    ca.clearValue.a = a;
    WGPURenderPassDepthStencilAttachment dsa;
    memset(&dsa, 0, sizeof(dsa));
    dsa.view = dst->depth_view;
    dsa.depthLoadOp = clear_depth ? WGPULoadOp_Clear : WGPULoadOp_Load;
    dsa.depthStoreOp = WGPUStoreOp_Store;
    dsa.depthClearValue = 1.0f;
    WGPURenderPassDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &ca;
    rpd.depthStencilAttachment = &dsa;

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(pass, g_m3d_pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, g_m3d_bg, 0, NULL);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, m->vbuf, 0, (uint64_t)m->vcount * 6u * sizeof(float));
    wgpuRenderPassEncoderSetIndexBuffer(pass, m->ibuf, WGPUIndexFormat_Uint32, 0, (uint64_t)m->icount * sizeof(uint32_t));
    wgpuRenderPassEncoderDrawIndexed(pass, m->icount, 1, 0, 0, 0);
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);

    dst->depth_valid = 1;
    dst->dirty = 0;
    return 0;
}

void eris_wgpu_draw_rect(
    int32_t dst_id,
    double x, double y, double w, double h,
    double r, double g, double b, double a,
    double radius, double border_w,
    double br, double bg, double bb, double ba
) {
    if (!get_img(dst_id)) return;
    if (g_qbatch_count > 0) flush_sprite_batch();
    ensure_vec_dst(dst_id);
    if (g_span_count > 0 || g_prim_count >= ERIS_WGPU_MAX_PRIMS) flush_vec_batch();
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
    if (g_qbatch_count > 0) flush_sprite_batch();
    ensure_vec_dst(dst_id);
    if (g_span_count > 0 || g_prim_count >= ERIS_WGPU_MAX_PRIMS) flush_vec_batch();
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
    if (g_qbatch_count > 0) flush_sprite_batch();
    ensure_vec_dst(dst_id);
    if (g_span_count > 0 || g_prim_count >= ERIS_WGPU_MAX_PRIMS) flush_vec_batch();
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
    if (g_qbatch_count > 0) flush_sprite_batch();
    ensure_vec_dst(dst_id);
    if (g_span_count >= ERIS_WGPU_MAX_SPANS || g_char_count + n > ERIS_WGPU_MAX_CHARS) {
        flush_vec_batch();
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

/* ---- Draw call instrumentation ---- */
int32_t eris_wgpu_draw_call_count(void) {
    return g_draw_call_count;
}

void eris_wgpu_reset_draw_call_count(void) {
    g_draw_call_count = 0;
}

/* ---- Last validation/shader error ---- */
int32_t eris_wgpu_last_error_len(void) {
    return (int32_t)strlen(g_last_error);
}

int32_t eris_wgpu_last_error_u8(int32_t idx) {
    int32_t len = (int32_t)strlen(g_last_error);
    if (idx < 0 || idx >= len) return -1;
    return (int32_t)(unsigned char)g_last_error[idx];
}

/* ---- Window event queue & swapchain blit ---- */
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
static void push_win_event(int32_t type, int32_t a, int32_t b) {
    if (g_event_count >= ERIS_WGPU_MAX_EVENTS) return;
    g_events[g_event_count].type = type;
    g_events[g_event_count].a = a;
    g_events[g_event_count].b = b;
    g_event_count++;
}
#endif

int32_t eris_wgpu_window_event_count(void) {
    return g_event_count;
}

int32_t eris_wgpu_window_event_type(int32_t idx) {
    if (idx < 0 || idx >= g_event_count) return 0;
    return g_events[idx].type;
}

int32_t eris_wgpu_window_event_a(int32_t idx) {
    if (idx < 0 || idx >= g_event_count) return 0;
    return g_events[idx].a;
}

int32_t eris_wgpu_window_event_b(int32_t idx) {
    if (idx < 0 || idx >= g_event_count) return 0;
    return g_events[idx].b;
}

static void release_blit_pipeline(void) {
    if (g_blit_pipe) { wgpuRenderPipelineRelease(g_blit_pipe); g_blit_pipe = NULL; }
    if (g_blit_pl) { wgpuPipelineLayoutRelease(g_blit_pl); g_blit_pl = NULL; }
    if (g_blit_bgl) { wgpuBindGroupLayoutRelease(g_blit_bgl); g_blit_bgl = NULL; }
    if (g_blit_shader) { wgpuShaderModuleRelease(g_blit_shader); g_blit_shader = NULL; }
}

static int ensure_blit_pipeline(WGPUTextureFormat fmt) {
    if (g_blit_pipe && g_surface_format == fmt) return 1;
    release_blit_pipeline();
    g_surface_format = fmt;

    WGPUShaderSourceWGSL src_wgsl;
    memset(&src_wgsl, 0, sizeof(src_wgsl));
    src_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    src_wgsl.code = sv(BLIT_WGSL);
    WGPUShaderModuleDescriptor smd;
    memset(&smd, 0, sizeof(smd));
    smd.nextInChain = &src_wgsl.chain;
    smd.label = sv("eris_wgpu_blit_wgsl");
    g_blit_shader = wgpuDeviceCreateShaderModule(g_device, &smd);
    if (!g_blit_shader) return 0;

    WGPUBindGroupLayoutEntry bgle[2];
    memset(bgle, 0, sizeof(bgle));
    bgle[0].binding = 0;
    bgle[0].visibility = WGPUShaderStage_Fragment;
    bgle[0].sampler.type = WGPUSamplerBindingType_Filtering;
    bgle[1].binding = 1;
    bgle[1].visibility = WGPUShaderStage_Fragment;
    bgle[1].texture.sampleType = WGPUTextureSampleType_Float;
    bgle[1].texture.viewDimension = WGPUTextureViewDimension_2D;

    WGPUBindGroupLayoutDescriptor bgld;
    memset(&bgld, 0, sizeof(bgld));
    bgld.entryCount = 2;
    bgld.entries = bgle;
    g_blit_bgl = wgpuDeviceCreateBindGroupLayout(g_device, &bgld);

    WGPUPipelineLayoutDescriptor pld;
    memset(&pld, 0, sizeof(pld));
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &g_blit_bgl;
    g_blit_pl = wgpuDeviceCreatePipelineLayout(g_device, &pld);

    WGPUColorTargetState cts;
    memset(&cts, 0, sizeof(cts));
    cts.format = fmt;
    cts.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fs;
    memset(&fs, 0, sizeof(fs));
    fs.module = g_blit_shader;
    fs.entryPoint = sv("fs_main");
    fs.targetCount = 1;
    fs.targets = &cts;

    WGPURenderPipelineDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.layout = g_blit_pl;
    rpd.vertex.module = g_blit_shader;
    rpd.vertex.entryPoint = sv("vs_main");
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &fs;
    g_blit_pipe = wgpuDeviceCreateRenderPipeline(g_device, &rpd);
    return g_blit_pipe != NULL;
}

static int configure_surface(int32_t width, int32_t height) {
    if (!g_surface || !g_adapter || !g_device) return 0;
    if (width <= 0) width = 1;
    if (height <= 0) height = 1;

    WGPUSurfaceCapabilities caps;
    memset(&caps, 0, sizeof(caps));
    WGPUTextureFormat fmt = WGPUTextureFormat_BGRA8Unorm;
    WGPUCompositeAlphaMode alpha_mode = WGPUCompositeAlphaMode_Auto;
    WGPUPresentMode present_mode = WGPUPresentMode_Fifo;
    if (wgpuSurfaceGetCapabilities(g_surface, g_adapter, &caps) == WGPUStatus_Success) {
        if (caps.formatCount > 0 && caps.formats) {
            fmt = caps.formats[0];
            for (size_t i = 0; i < caps.formatCount; i++) {
                if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm ||
                    caps.formats[i] == WGPUTextureFormat_RGBA8Unorm) {
                    fmt = caps.formats[i];
                    break;
                }
            }
        }
        if (caps.alphaModeCount > 0 && caps.alphaModes) {
            alpha_mode = caps.alphaModes[0];
        }
        wgpuSurfaceCapabilitiesFreeMembers(caps);
    }

    WGPUSurfaceConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device = g_device;
    cfg.format = fmt;
    cfg.usage = WGPUTextureUsage_RenderAttachment;
    cfg.width = (uint32_t)width;
    cfg.height = (uint32_t)height;
    cfg.alphaMode = alpha_mode;
    cfg.presentMode = present_mode;
    wgpuSurfaceConfigure(g_surface, &cfg);
    g_surface_configured = 1;
    g_win_w = width;
    g_win_h = height;
    return ensure_blit_pipeline(fmt);
}

static void release_surface_resources(void) {
    WGPUSurface surf = g_surface;
    int configured = g_surface_configured;
    g_surface = NULL;
    g_surface_configured = 0;
    if (surf) {
        if (configured) {
            if (g_device) {
                wgpuDevicePoll(g_device, 1, NULL);
            }
            wgpuSurfaceUnconfigure(surf);
        }
        wgpuSurfaceRelease(surf);
    }
    release_blit_pipeline();
}

int32_t eris_wgpu_window_present(int32_t src_id) {
    if (!g_surface || !g_surface_configured || !g_device) return -1;
    ErisWgpuImage *src = get_img(src_id);
    if (!src) return -2;
    eris_wgpu_flush();
    if (src->dirty) eris_wgpu_image_upload(src_id);

    WGPUSurfaceTexture st;
    memset(&st, 0, sizeof(st));
    wgpuSurfaceGetCurrentTexture(g_surface, &st);
    if (st.status == WGPUSurfaceGetCurrentTextureStatus_Outdated ||
        st.status == WGPUSurfaceGetCurrentTextureStatus_Lost) {
        if (st.texture) wgpuTextureRelease(st.texture);
        if (!configure_surface(g_win_w, g_win_h)) return -3;
        memset(&st, 0, sizeof(st));
        wgpuSurfaceGetCurrentTexture(g_surface, &st);
    }
    if ((st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
         st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) || !st.texture) {
        if (st.texture) wgpuTextureRelease(st.texture);
        return -4;
    }

    WGPUTextureView view = wgpuTextureCreateView(st.texture, NULL);
    if (!view) {
        wgpuTextureRelease(st.texture);
        return -5;
    }

    WGPUBindGroupEntry bge[2];
    memset(bge, 0, sizeof(bge));
    bge[0].binding = 0;
    bge[0].sampler = g_sampler_linear;
    bge[1].binding = 1;
    bge[1].textureView = src->view;
    WGPUBindGroupDescriptor bgd;
    memset(&bgd, 0, sizeof(bgd));
    bgd.layout = g_blit_bgl;
    bgd.entryCount = 2;
    bgd.entries = bge;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(g_device, &bgd);

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPURenderPassColorAttachment att;
    memset(&att, 0, sizeof(att));
    att.view = view;
    att.loadOp = WGPULoadOp_Clear;
    att.storeOp = WGPUStoreOp_Store;
    att.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    att.clearValue.a = 1.0;

    WGPURenderPassDescriptor rpd;
    memset(&rpd, 0, sizeof(rpd));
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &att;

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(pass, g_blit_pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, bg, 0, NULL);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    g_draw_call_count++;
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuBindGroupRelease(bg);

    WGPUStatus pst = wgpuSurfacePresent(g_surface);
    wgpuTextureViewRelease(view);
    wgpuTextureRelease(st.texture);
    if (st.status == WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        configure_surface(g_win_w, g_win_h);
    }
    return pst == WGPUStatus_Success ? 0 : -6;
}

int32_t eris_wgpu_window_is_open(void) {
    return g_win_open;
}

int32_t eris_wgpu_window_width(void) {
    return g_win_w;
}

int32_t eris_wgpu_window_height(void) {
    return g_win_h;
}

#if defined(__ANDROID__)
/* ---- Android (ANativeWindow) ----
 * The Activity owns the OS window; the app never creates one. The standard
 * window API is driven by the ErisScript runtime bridge
 * (eris_android_bridge.c in the erisscript repo), which owns the
 * android_native_app_glue state and publishes the current window through a
 * small contract:
 *   void *eris_android_native_window(void)    current ANativeWindow* or NULL
 *   void  eris_android_pump_events(void)      drive the glue looper once
 *   int   eris_android_destroy_requested(void) activity is finishing
 * The contract symbols are weak: against a runtime that predates them they
 * resolve to NULL and window_open reports -2 (no surface ever attaches)
 * instead of failing the link. */
#include <android/native_window.h>
#include <time.h>

extern void *eris_android_native_window(void) __attribute__((weak));
extern void eris_android_pump_events(void) __attribute__((weak));
extern int eris_android_destroy_requested(void) __attribute__((weak));

static ANativeWindow *g_android_window = NULL; /* acquired ref of the attached window */

/* Last window size reported to the app via a resize event. Resize events
 * are reported from eris_wgpu_window_poll (see there), not at attach
 * time, so this starts at 0x0: the first poll after a surface attaches
 * always reports the real size. Reset on detach so a re-attach reports
 * again. */
static int32_t g_android_reported_w = 0;
static int32_t g_android_reported_h = 0;

int32_t eris_wgpu_surface_attach_android_window(void *native_window, int32_t width, int32_t height) {
    if (!native_window) return -1;
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -2;
    }
    release_surface_resources();
    WGPUSurfaceSourceAndroidNativeWindow asrc;
    memset(&asrc, 0, sizeof(asrc));
    asrc.chain.sType = WGPUSType_SurfaceSourceAndroidNativeWindow;
    asrc.window = native_window;
    WGPUSurfaceDescriptor sdesc;
    memset(&sdesc, 0, sizeof(sdesc));
    sdesc.nextInChain = &asrc.chain;
    g_surface = wgpuInstanceCreateSurface(g_instance, &sdesc);
    if (!g_surface || !configure_surface(width, height)) {
        release_surface_resources();
        return -3;
    }
    g_win_open = 1;
    return 0;
}

/* Drop the swapchain and the acquired ANativeWindow reference, if any. */
static void android_detach_window(void) {
    ANativeWindow *win = g_android_window;
    g_android_window = NULL;
    g_android_reported_w = 0;
    g_android_reported_h = 0;
    release_surface_resources();
    if (win) {
        ANativeWindow_release(win);
    }
}
/* Synchronous detach hook for the Android glue's APP_CMD_TERM_WINDOW handler.
 * Must be called before onAppCmd returns so the wgpu surface is unconfigured
 * and released before the framework tears down the ANativeWindow /
 * BLASTBufferQueue (Issue #8). Safe to call multiple times (idempotent). */
void eris_wgpu_android_on_term_window(void) {
    android_detach_window();
}
/* Reconcile the attached surface with the bridge's current window: attach on
 * arrival, detach on removal, reconfigure (plus a resize event) on resize. */
static void android_reconcile_window(void) {
    void *cur = eris_android_native_window ? eris_android_native_window() : NULL;
    if (cur != (void *)g_android_window) {
        android_detach_window();
        if (cur) {
            ANativeWindow *win = (ANativeWindow *)cur;
            ANativeWindow_acquire(win);
            int32_t w = ANativeWindow_getWidth(win);
            int32_t h = ANativeWindow_getHeight(win);
            if (w <= 0) w = 1;
            if (h <= 0) h = 1;
            if (eris_wgpu_surface_attach_android_window(cur, w, h) == 0) {
                g_android_window = win;
                /* No resize event here: window_poll reports the size
                 * (see there). A push at this point, from inside
                 * window_open's wait loop, is wiped by the app's first
                 * poll before it is ever read. */
            } else {
                ANativeWindow_release(win);
            }
        }
        return;
    }
    if (g_android_window && g_surface) {
        int32_t w = ANativeWindow_getWidth(g_android_window);
        int32_t h = ANativeWindow_getHeight(g_android_window);
        if (w > 0 && h > 0 && (w != g_win_w || h != g_win_h)) {
            configure_surface(w, h); /* window_poll reports the new size */
        }
    }
}

int32_t eris_wgpu_window_open(const char *title, int32_t width, int32_t height, int32_t resizable) {
    (void)title; (void)width; (void)height; (void)resizable; /* the Activity owns all of these */
    if (g_win_open) return 0;
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    if (!eris_android_native_window) return -2; /* runtime bridge predates the contract */
    g_win_open = 1;
    g_event_count = 0;
    /* The Activity delivers its ANativeWindow asynchronously via
     * APP_CMD_INIT_WINDOW, unlike the desktop backends where the window
     * exists by the time open returns. Pump the glue looper until the
     * first window arrives and the surface is attached, so the caller
     * can draw from the very first frame; without this wait a caller
     * polling in a tight loop burns through its whole frame budget
     * before the window is ever delivered (measured on device: init
     * completes, open returns "surface pending", and the demo's main
     * exits ~70 ms later without a single frame). Bail out if the
     * activity is finishing, or after a generous timeout. */
    {
        int waited_ms = 0;
        while (!g_surface) {
            if (eris_android_destroy_requested && eris_android_destroy_requested()) {
                g_win_open = 0;
                return -4;
            }
            if (eris_android_pump_events) eris_android_pump_events();
            android_reconcile_window();
            if (g_surface) break;
            if (waited_ms >= 30000) {
                g_win_open = 0;
                return -5;
            }
            {
                struct timespec ts;
                ts.tv_sec = 0;
                ts.tv_nsec = 5 * 1000 * 1000; /* 5 ms */
                nanosleep(&ts, 0);
            }
            waited_ms += 5;
        }
    }
    return 0;
}

void eris_wgpu_window_close(void) {
    android_detach_window();
    g_win_open = 0;
    g_event_count = 0;
}

void eris_wgpu_window_set_title(const char *title) {
    (void)title; /* the Activity owns the title on Android */
}

void eris_wgpu_window_set_size(int32_t width, int32_t height) {
    (void)width; (void)height; /* the Activity owns the window size on Android */
}

int32_t eris_wgpu_window_poll(void) {
    g_event_count = 0;
    if (!g_win_open) return 0;
    if (eris_android_pump_events) eris_android_pump_events();
    if (eris_android_destroy_requested && eris_android_destroy_requested()) {
        eris_wgpu_window_close();
        return 0;
    }
    android_reconcile_window();
    /* Report the window size to the app from here, after the queue reset
     * above: whenever the configured size has not been reported yet,
     * emit the resize event now, where the app is about to read it.
     * Pushing the event at attach time (inside window_open's wait loop)
     * never reached the app: open returned with the event queued, and
     * the reset at the head of the app's first poll wiped it before it
     * was read — and since the size never changed again, no second
     * event ever came. Measured on device: the demo's frame texture
     * stayed at its initial 800x480 while the surface was 1096x2560,
     * so content laid out in surface coordinates (its circle, centered
     * below y=768) was clipped by the 480px-tall texture on every
     * frame and the presented frames were pixel-identical. */
    if (g_surface && (g_win_w != g_android_reported_w || g_win_h != g_android_reported_h)) {
        push_win_event(7, g_win_w, g_win_h);
        g_android_reported_w = g_win_w;
        g_android_reported_h = g_win_h;
    }
    return g_win_open;
}

#elif defined(__linux__)
/* Dynamically loaded X11 (zero link-time -lX11 dependency; degrades cleanly headless). */
typedef void ErisXDisplay;
typedef unsigned long ErisXWindow;
typedef unsigned long ErisXAtom;
typedef unsigned long ErisXKeySym;

typedef struct {
    long flags;
    int x, y;
    int width, height;
    int min_width, min_height;
    int max_width, max_height;
    int pad[10];
} ErisXSizeHints;

typedef union {
    int type;
    char pad[192];
} ErisXEvent;

typedef struct {
    void *lib;
    ErisXDisplay *(*open_display)(const char *);
    int (*close_display)(ErisXDisplay *);
    int (*default_screen)(ErisXDisplay *);
    ErisXWindow (*root_window)(ErisXDisplay *, int);
    unsigned long (*black_pixel)(ErisXDisplay *, int);
    ErisXWindow (*create_simple_window)(ErisXDisplay *, ErisXWindow, int, int, unsigned int, unsigned int, unsigned int, unsigned long, unsigned long);
    int (*destroy_window)(ErisXDisplay *, ErisXWindow);
    int (*store_name)(ErisXDisplay *, ErisXWindow, const char *);
    int (*resize_window)(ErisXDisplay *, ErisXWindow, unsigned int, unsigned int);
    int (*select_input)(ErisXDisplay *, ErisXWindow, long);
    int (*map_window)(ErisXDisplay *, ErisXWindow);
    int (*flush)(ErisXDisplay *);
    int (*pending)(ErisXDisplay *);
    int (*next_event)(ErisXDisplay *, ErisXEvent *);
    ErisXAtom (*intern_atom)(ErisXDisplay *, const char *, int);
    int (*set_wm_protocols)(ErisXDisplay *, ErisXWindow, ErisXAtom *, int);
    void (*set_wm_normal_hints)(ErisXDisplay *, ErisXWindow, ErisXSizeHints *);
    ErisXKeySym (*keycode_to_keysym)(ErisXDisplay *, unsigned int, int);
} ErisX11Api;

static ErisX11Api g_x11;
static ErisXDisplay *g_x_display = NULL;
static ErisXWindow g_x_window = 0;
static ErisXAtom g_x_wm_delete = 0;

static void x11_load_sym(void *dst, const char *name) {
    void *sym = dlsym(g_x11.lib, name);
    memcpy(dst, &sym, sizeof(void *));
}

static int x11_ensure_loaded(void) {
    if (g_x11.lib) return 1;
    g_x11.lib = dlopen("libX11.so.6", RTLD_LAZY);
    if (!g_x11.lib) return 0;
    x11_load_sym(&g_x11.open_display, "XOpenDisplay");
    x11_load_sym(&g_x11.close_display, "XCloseDisplay");
    x11_load_sym(&g_x11.default_screen, "XDefaultScreen");
    x11_load_sym(&g_x11.root_window, "XRootWindow");
    x11_load_sym(&g_x11.black_pixel, "XBlackPixel");
    x11_load_sym(&g_x11.create_simple_window, "XCreateSimpleWindow");
    x11_load_sym(&g_x11.destroy_window, "XDestroyWindow");
    x11_load_sym(&g_x11.store_name, "XStoreName");
    x11_load_sym(&g_x11.resize_window, "XResizeWindow");
    x11_load_sym(&g_x11.select_input, "XSelectInput");
    x11_load_sym(&g_x11.map_window, "XMapWindow");
    x11_load_sym(&g_x11.flush, "XFlush");
    x11_load_sym(&g_x11.pending, "XPending");
    x11_load_sym(&g_x11.next_event, "XNextEvent");
    x11_load_sym(&g_x11.intern_atom, "XInternAtom");
    x11_load_sym(&g_x11.set_wm_protocols, "XSetWMProtocols");
    x11_load_sym(&g_x11.set_wm_normal_hints, "XSetWMNormalHints");
    x11_load_sym(&g_x11.keycode_to_keysym, "XKeycodeToKeysym");
    if (!g_x11.open_display || !g_x11.create_simple_window || !g_x11.map_window ||
        !g_x11.pending || !g_x11.next_event || !g_x11.destroy_window || !g_x11.close_display) {
        dlclose(g_x11.lib);
        memset(&g_x11, 0, sizeof(g_x11));
        return 0;
    }
    return 1;
}

static int32_t x11_keysym_to_eris(ErisXKeySym ks) {
    if (ks >= 'a' && ks <= 'z') return (int32_t)(ks - 'a' + 'A');
    if (ks >= 'A' && ks <= 'Z') return (int32_t)ks;
    if (ks >= '0' && ks <= '9') return (int32_t)ks;
    switch (ks) {
        case 0x0020: return 32;  /* space */
        case 0xff09: return 128; /* Tab */
        case 0xff0d: return 129; /* Return */
        case 0xff1b: return 130; /* Escape */
        case 0xff08: return 131; /* BackSpace */
        case 0xff51: return 132; /* Left */
        case 0xff53: return 133; /* Right */
        case 0xff52: return 134; /* Up */
        case 0xff54: return 135; /* Down */
        case 0xffe1: case 0xffe2: return 136; /* Shift */
        case 0xffe3: case 0xffe4: return 137; /* Control */
        case 0xffe9: case 0xffea: return 138; /* Alt */
        default: return 0;
    }
}

int32_t eris_wgpu_window_open(const char *title, int32_t width, int32_t height, int32_t resizable) {
    if (g_win_open) return 0;
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    if (!x11_ensure_loaded()) return -2;
    const char *disp_env = getenv("DISPLAY");
    if (!disp_env || disp_env[0] == '\0') return -3;
    g_x_display = g_x11.open_display(NULL);
    if (!g_x_display) return -4;

    int32_t w = width > 0 ? width : 640;
    int32_t h = height > 0 ? height : 480;
    int scr = g_x11.default_screen ? g_x11.default_screen(g_x_display) : 0;
    ErisXWindow root = g_x11.root_window(g_x_display, scr);
    unsigned long black = g_x11.black_pixel ? g_x11.black_pixel(g_x_display, scr) : 0ul;
    g_x_window = g_x11.create_simple_window(g_x_display, root, 0, 0, (unsigned int)w, (unsigned int)h, 0u, black, black);
    if (!g_x_window) {
        g_x11.close_display(g_x_display);
        g_x_display = NULL;
        return -5;
    }
    if (g_x11.store_name && title) g_x11.store_name(g_x_display, g_x_window, title);
    if (!resizable && g_x11.set_wm_normal_hints) {
        ErisXSizeHints hints;
        memset(&hints, 0, sizeof(hints));
        hints.flags = 16L | 32L; /* PMinSize | PMaxSize */
        hints.min_width = w; hints.min_height = h;
        hints.max_width = w; hints.max_height = h;
        g_x11.set_wm_normal_hints(g_x_display, g_x_window, &hints);
    }
    if (g_x11.intern_atom && g_x11.set_wm_protocols) {
        g_x_wm_delete = g_x11.intern_atom(g_x_display, "WM_DELETE_WINDOW", 0);
        g_x11.set_wm_protocols(g_x_display, g_x_window, &g_x_wm_delete, 1);
    }
    if (g_x11.select_input) {
        /* KeyPress|KeyRelease|ButtonPress|ButtonRelease|PointerMotion|StructureNotify */
        g_x11.select_input(g_x_display, g_x_window, 1L | 2L | 4L | 8L | 64L | 131072L);
    }
    g_x11.map_window(g_x_display, g_x_window);
    if (g_x11.flush) g_x11.flush(g_x_display);

    WGPUSurfaceSourceXlibWindow xsrc;
    memset(&xsrc, 0, sizeof(xsrc));
    xsrc.chain.sType = WGPUSType_SurfaceSourceXlibWindow;
    xsrc.display = g_x_display;
    xsrc.window = (uint64_t)g_x_window;
    WGPUSurfaceDescriptor sdesc;
    memset(&sdesc, 0, sizeof(sdesc));
    sdesc.nextInChain = &xsrc.chain;
    g_surface = wgpuInstanceCreateSurface(g_instance, &sdesc);
    if (!g_surface || !configure_surface(w, h)) {
        release_surface_resources();
        g_x11.destroy_window(g_x_display, g_x_window);
        g_x11.close_display(g_x_display);
        g_x_window = 0;
        g_x_display = NULL;
        return -6;
    }
    g_win_open = 1;
    g_event_count = 0;
    return 0;
}

void eris_wgpu_window_close(void) {
    release_surface_resources();
    if (g_x_display) {
        if (g_x_window && g_x11.destroy_window) g_x11.destroy_window(g_x_display, g_x_window);
        if (g_x11.close_display) g_x11.close_display(g_x_display);
        g_x_window = 0;
        g_x_display = NULL;
    }
    g_win_open = 0;
    g_event_count = 0;
}

void eris_wgpu_window_set_title(const char *title) {
    if (g_x_display && g_x_window && g_x11.store_name && title) {
        g_x11.store_name(g_x_display, g_x_window, title);
        if (g_x11.flush) g_x11.flush(g_x_display);
    }
}

void eris_wgpu_window_set_size(int32_t width, int32_t height) {
    if (g_x_display && g_x_window && g_x11.resize_window && width > 0 && height > 0) {
        g_x11.resize_window(g_x_display, g_x_window, (unsigned int)width, (unsigned int)height);
        if (g_x11.flush) g_x11.flush(g_x_display);
        configure_surface(width, height);
    }
}

int32_t eris_wgpu_window_poll(void) {
    g_event_count = 0;
    if (!g_win_open || !g_x_display) return 0;
    while (g_x11.pending(g_x_display) > 0) {
        ErisXEvent ev;
        memset(&ev, 0, sizeof(ev));
        g_x11.next_event(g_x_display, &ev);
        if (ev.type == 2 || ev.type == 3) { /* KeyPress / KeyRelease */
            unsigned int keycode = 0;
            unsigned int state = 0;
            memcpy(&state, ev.pad + 80, sizeof(state));
            memcpy(&keycode, ev.pad + 84, sizeof(keycode));
            ErisXKeySym ks = g_x11.keycode_to_keysym ? g_x11.keycode_to_keysym(g_x_display, keycode, (state & 1u) ? 1 : 0) : 0;
            int32_t ek = x11_keysym_to_eris(ks);
            push_win_event(ev.type == 2 ? 1 : 2, ek, 0);
            if (ev.type == 2 && ks >= 32 && ks <= 126) {
                push_win_event(8, (int32_t)ks, 0);
            }
        } else if (ev.type == 6) { /* MotionNotify */
            int x = 0, y = 0;
            memcpy(&x, ev.pad + 64, sizeof(x));
            memcpy(&y, ev.pad + 68, sizeof(y));
            push_win_event(3, (int32_t)x, (int32_t)y);
        } else if (ev.type == 4 || ev.type == 5) { /* ButtonPress / ButtonRelease */
            unsigned int btn = 0;
            memcpy(&btn, ev.pad + 84, sizeof(btn));
            if (ev.type == 4 && (btn == 4u || btn == 5u)) {
                push_win_event(6, 0, btn == 4u ? 1 : -1);
            } else if (btn >= 1u && btn <= 3u) {
                int32_t mb = (btn == 1u) ? 0 : (btn == 2u ? 1 : 2);
                push_win_event(ev.type == 4 ? 4 : 5, mb, 0);
            }
        } else if (ev.type == 22) { /* ConfigureNotify */
            int w = 0, h = 0;
            memcpy(&w, ev.pad + 56, sizeof(w));
            memcpy(&h, ev.pad + 60, sizeof(h));
            if (w > 0 && h > 0 && (w != g_win_w || h != g_win_h)) {
                configure_surface((int32_t)w, (int32_t)h);
                push_win_event(7, (int32_t)w, (int32_t)h);
            }
        } else if (ev.type == 33) { /* ClientMessage */
            long atom_val = 0;
            memcpy(&atom_val, ev.pad + 56, sizeof(atom_val));
            if ((ErisXAtom)atom_val == g_x_wm_delete) {
                eris_wgpu_window_close();
                return 0;
            }
        }
    }
    return g_win_open;
}

#elif defined(_WIN32)
#pragma comment(lib, "user32.lib")
static HWND g_hwnd = NULL;
static HINSTANCE g_hinstance = NULL;
static const wchar_t *ERIS_WGPU_WND_CLASS = L"ErisWgpuWindowClass";

static int32_t win_vk_to_eris(unsigned int vk) {
    if (vk >= 'A' && vk <= 'Z') return (int32_t)vk;
    if (vk >= '0' && vk <= '9') return (int32_t)vk;
    switch (vk) {
        case VK_SPACE: return 32;
        case VK_TAB: return 128;
        case VK_RETURN: return 129;
        case VK_ESCAPE: return 130;
        case VK_BACK: return 131;
        case VK_LEFT: return 132;
        case VK_RIGHT: return 133;
        case VK_UP: return 134;
        case VK_DOWN: return 135;
        case VK_SHIFT: case VK_LSHIFT: case VK_RSHIFT: return 136;
        case VK_CONTROL: case VK_LCONTROL: case VK_RCONTROL: return 137;
        case VK_MENU: case VK_LMENU: case VK_RMENU: return 138;
        default: return 0;
    }
}

static LRESULT CALLBACK eris_wgpu_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CLOSE:
            g_win_open = 0;
            return 0;
        case WM_SIZE: {
            int32_t nw = (int32_t)(LOWORD(lp));
            int32_t nh = (int32_t)(HIWORD(lp));
            if (nw > 0 && nh > 0 && (nw != g_win_w || nh != g_win_h)) {
                configure_surface(nw, nh);
                push_win_event(7, nw, nh);
            }
            return 0;
        }
        case WM_KEYDOWN:
            push_win_event(1, win_vk_to_eris((unsigned int)wp), 0);
            return 0;
        case WM_KEYUP:
            push_win_event(2, win_vk_to_eris((unsigned int)wp), 0);
            return 0;
        case WM_CHAR:
            if (wp >= 32 && wp <= 126) push_win_event(8, (int32_t)wp, 0);
            return 0;
        case WM_MOUSEMOVE:
            push_win_event(3, (int32_t)(short)LOWORD(lp), (int32_t)(short)HIWORD(lp));
            return 0;
        case WM_LBUTTONDOWN: push_win_event(4, 0, 0); return 0;
        case WM_LBUTTONUP:   push_win_event(5, 0, 0); return 0;
        case WM_MBUTTONDOWN: push_win_event(4, 1, 0); return 0;
        case WM_MBUTTONUP:   push_win_event(5, 1, 0); return 0;
        case WM_RBUTTONDOWN: push_win_event(4, 2, 0); return 0;
        case WM_RBUTTONUP:   push_win_event(5, 2, 0); return 0;
        case WM_MOUSEWHEEL:
            push_win_event(6, 0, GET_WHEEL_DELTA_WPARAM(wp) / WHEEL_DELTA);
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wp, lp);
    }
}

int32_t eris_wgpu_window_open(const char *title, int32_t width, int32_t height, int32_t resizable) {
    if (g_win_open) return 0;
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    g_hinstance = GetModuleHandleW(NULL);
    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = eris_wgpu_wndproc;
    wc.hInstance = g_hinstance;
    wc.lpszClassName = ERIS_WGPU_WND_CLASS;
    wc.hCursor = LoadCursorW(NULL, MAKEINTRESOURCEW(32512));
    RegisterClassExW(&wc);

    int32_t w = width > 0 ? width : 640;
    int32_t h = height > 0 ? height : 480;
    DWORD style = resizable ? WS_OVERLAPPEDWINDOW : (WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX);
    RECT rc = {0, 0, w, h};
    AdjustWindowRect(&rc, style, FALSE);

    wchar_t wtitle[256];
    wtitle[0] = L'\0';
    if (title) MultiByteToWideChar(CP_UTF8, 0, title, -1, wtitle, 255);

    g_hwnd = CreateWindowExW(
        0, ERIS_WGPU_WND_CLASS, wtitle[0] ? wtitle : L"ErisScript",
        style, CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        NULL, NULL, g_hinstance, NULL
    );
    if (!g_hwnd) return -2;
    ShowWindow(g_hwnd, SW_SHOW);

    WGPUSurfaceSourceWindowsHWND wsrc;
    memset(&wsrc, 0, sizeof(wsrc));
    wsrc.chain.sType = WGPUSType_SurfaceSourceWindowsHWND;
    wsrc.hinstance = g_hinstance;
    wsrc.hwnd = g_hwnd;
    WGPUSurfaceDescriptor sdesc;
    memset(&sdesc, 0, sizeof(sdesc));
    sdesc.nextInChain = &wsrc.chain;
    g_surface = wgpuInstanceCreateSurface(g_instance, &sdesc);
    if (!g_surface || !configure_surface(w, h)) {
        release_surface_resources();
        DestroyWindow(g_hwnd);
        g_hwnd = NULL;
        return -3;
    }
    g_win_open = 1;
    g_event_count = 0;
    return 0;
}

void eris_wgpu_window_close(void) {
    release_surface_resources();
    if (g_hwnd) {
        DestroyWindow(g_hwnd);
        g_hwnd = NULL;
    }
    g_win_open = 0;
    g_event_count = 0;
}

void eris_wgpu_window_set_title(const char *title) {
    if (!g_hwnd || !title) return;
    wchar_t wtitle[256];
    wtitle[0] = L'\0';
    MultiByteToWideChar(CP_UTF8, 0, title, -1, wtitle, 255);
    SetWindowTextW(g_hwnd, wtitle);
}

void eris_wgpu_window_set_size(int32_t width, int32_t height) {
    if (!g_hwnd || width <= 0 || height <= 0) return;
    SetWindowPos(g_hwnd, NULL, 0, 0, width, height, SWP_NOMOVE | SWP_NOZORDER);
    configure_surface(width, height);
}

int32_t eris_wgpu_window_poll(void) {
    g_event_count = 0;
    if (!g_win_open || !g_hwnd) return 0;
    MSG msg;
    while (PeekMessageW(&msg, g_hwnd, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (!g_win_open) {
        eris_wgpu_window_close();
    }
    return g_win_open;
}

#elif defined(__APPLE__)
/* macOS: Cocoa window + CAMetalLayer, driven through the Objective-C runtime (pure C, no .m file).
 * Link with: -framework Cocoa -framework QuartzCore -framework Metal -lobjc */
#include <objc/objc.h>
#include <objc/runtime.h>
#include <objc/message.h>

typedef struct { double x, y, w, h; } ErisNSRect;
typedef struct { double x, y; } ErisNSPoint;
typedef struct { double w, h; } ErisNSSize;

static id g_nswin = NULL;
static id g_nsview = NULL;
static id g_nslayer = NULL;
static id g_nsapp = NULL;
static unsigned long g_mac_flags = 0;

#define MSG_FN(R, ...) ((R (*)(id, SEL, ##__VA_ARGS__))objc_msgSend)
static id mac_cls(const char *n) { return (id)objc_getClass(n); }
static SEL mac_sel(const char *n) { return sel_registerName(n); }
static id mac_send0(id r, const char *s) { return MSG_FN(id)(r, mac_sel(s)); }
static id mac_send1(id r, const char *s, id a) { return MSG_FN(id, id)(r, mac_sel(s), a); }
static void mac_send_bool(id r, const char *s, BOOL a) { MSG_FN(void, BOOL)(r, mac_sel(s), a); }
static id mac_nsstring(const char *s) {
    return MSG_FN(id, const char *)(mac_cls("NSString"), mac_sel("stringWithUTF8String:"), s ? s : "");
}
static ErisNSRect mac_rect(id obj, const char *s) {
    ErisNSRect r;
    memset(&r, 0, sizeof(r));
#if defined(__x86_64__)
    ((void (*)(ErisNSRect *, id, SEL))objc_msgSend_stret)(&r, obj, mac_sel(s));
#else
    r = ((ErisNSRect (*)(id, SEL))objc_msgSend)(obj, mac_sel(s));
#endif
    return r;
}

static int32_t mac_keycode_to_eris(unsigned short kc) {
    switch (kc) {
        case 0: return 'A'; case 1: return 'S'; case 2: return 'D'; case 3: return 'F';
        case 4: return 'H'; case 5: return 'G'; case 6: return 'Z'; case 7: return 'X';
        case 8: return 'C'; case 9: return 'V'; case 11: return 'B'; case 12: return 'Q';
        case 13: return 'W'; case 14: return 'E'; case 15: return 'R'; case 16: return 'Y';
        case 17: return 'T'; case 18: return '1'; case 19: return '2'; case 20: return '3';
        case 21: return '4'; case 22: return '6'; case 23: return '5'; case 25: return '9';
        case 26: return '7'; case 28: return '8'; case 29: return '0'; case 31: return 'O';
        case 32: return 'U'; case 34: return 'I'; case 35: return 'P'; case 37: return 'L';
        case 38: return 'J'; case 40: return 'K'; case 45: return 'N'; case 46: return 'M';
        case 49: return 32;  case 48: return 128; case 36: case 76: return 129;
        case 53: return 130; case 51: return 131;
        case 123: return 132; case 124: return 133; case 126: return 134; case 125: return 135;
        case 56: case 60: return 136;
        case 59: case 62: case 55: case 54: return 137;
        case 58: case 61: return 138;
        default: return 0;
    }
}

static void mac_flags_changed(unsigned long flags) {
    static const struct { unsigned long mask; int32_t code; } m[] = {
        {1UL << 17, 136}, {1UL << 18, 137}, {1UL << 19, 138}, {1UL << 20, 137},
    };
    for (int i = 0; i < 4; i++) {
        int was = (g_mac_flags & m[i].mask) != 0;
        int now = (flags & m[i].mask) != 0;
        if (was != now) push_win_event(now ? 1 : 2, m[i].code, 0);
    }
    g_mac_flags = flags;
}

int32_t eris_wgpu_surface_attach_metal_layer(void *metal_layer, int32_t width, int32_t height) {
    if (!metal_layer) return -1;
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -2;
    }
    release_surface_resources();
    WGPUSurfaceSourceMetalLayer msrc;
    memset(&msrc, 0, sizeof(msrc));
    msrc.chain.sType = WGPUSType_SurfaceSourceMetalLayer;
    msrc.layer = metal_layer;
    WGPUSurfaceDescriptor sdesc;
    memset(&sdesc, 0, sizeof(sdesc));
    sdesc.nextInChain = &msrc.chain;
    g_surface = wgpuInstanceCreateSurface(g_instance, &sdesc);
    if (!g_surface || !configure_surface(width, height)) {
        release_surface_resources();
        return -3;
    }
    g_win_open = 1;
    return 0;
}

int32_t eris_wgpu_window_open(const char *title, int32_t width, int32_t height, int32_t resizable) {
    if (g_win_open) return 0;
    if (!g_device) {
        if (eris_wgpu_init() != 0) return -1;
    }
    int32_t w = width > 0 ? width : 640;
    int32_t h = height > 0 ? height : 480;

    g_nsapp = mac_send0(mac_cls("NSApplication"), "sharedApplication");
    if (!g_nsapp) return -2;
    MSG_FN(BOOL, long)(g_nsapp, mac_sel("setActivationPolicy:"), 0 /* Regular */);

    unsigned long style = 1 | 2 | 4 | (resizable ? 8 : 0); /* titled|closable|miniaturizable|resizable */
    ErisNSRect frame = {120.0, 120.0, (double)w, (double)h};
    id win = mac_send0(mac_cls("NSWindow"), "alloc");
    win = MSG_FN(id, ErisNSRect, unsigned long, unsigned long, BOOL)(
        win, mac_sel("initWithContentRect:styleMask:backing:defer:"),
        frame, style, 2UL /* buffered */, NO);
    if (!win) return -2;
    mac_send_bool(win, "setReleasedWhenClosed:", NO);
    mac_send_bool(win, "setAcceptsMouseMovedEvents:", YES);
    MSG_FN(void, id)(win, mac_sel("setTitle:"), mac_nsstring(title && title[0] ? title : "ErisScript"));

    id view = mac_send0(win, "contentView");
    mac_send_bool(view, "setWantsLayer:", YES);
    id layer = mac_send0(mac_cls("CAMetalLayer"), "layer");
    if (!layer) return -3;
    mac_send1(view, "setLayer:", layer);

    MSG_FN(void, id)(win, mac_sel("makeKeyAndOrderFront:"), (id)NULL);
    mac_send_bool(g_nsapp, "activateIgnoringOtherApps:", YES);
    mac_send0(g_nsapp, "finishLaunching");

    g_nswin = win; g_nsview = view; g_nslayer = layer;
    int32_t rc = eris_wgpu_surface_attach_metal_layer((void *)layer, w, h);
    if (rc != 0) {
        MSG_FN(void, id)(win, mac_sel("orderOut:"), (id)NULL);
        g_nswin = g_nsview = g_nslayer = NULL;
        return rc;
    }
    g_win_open = 1;
    g_event_count = 0;
    g_mac_flags = 0;
    return 0;
}

void eris_wgpu_window_close(void) {
    release_surface_resources();
    if (g_nswin) {
        MSG_FN(void)(g_nswin, mac_sel("close"));
        g_nswin = g_nsview = g_nslayer = NULL;
    }
    g_win_open = 0;
    g_event_count = 0;
}

void eris_wgpu_window_set_title(const char *title) {
    if (!g_nswin || !title) return;
    MSG_FN(void, id)(g_nswin, mac_sel("setTitle:"), mac_nsstring(title));
}

void eris_wgpu_window_set_size(int32_t width, int32_t height) {
    if (!g_nswin || width <= 0 || height <= 0) return;
    ErisNSSize sz = {(double)width, (double)height};
    MSG_FN(void, ErisNSSize)(g_nswin, mac_sel("setContentSize:"), sz);
    configure_surface(width, height);
}

int32_t eris_wgpu_window_poll(void) {
    g_event_count = 0;
    if (!g_win_open || !g_nswin) return 0;
    id pool = mac_send0(mac_send0(mac_cls("NSAutoreleasePool"), "alloc"), "init");
    id mode = mac_nsstring("kCFRunLoopDefaultMode");
    for (;;) {
        id ev = MSG_FN(id, unsigned long, id, id, BOOL)(
            g_nsapp, mac_sel("nextEventMatchingMask:untilDate:inMode:dequeue:"),
            (unsigned long)-1, (id)NULL, mode, YES);
        if (!ev) break;
        unsigned long type = MSG_FN(unsigned long)(ev, mac_sel("type"));
        id evwin = mac_send0(ev, "window");
        int ours = (evwin == g_nswin);
        int swallow = 0;
        ErisNSRect cr = mac_rect(mac_send0(g_nswin, "contentView"), "frame");
        double cw = cr.w, ch = cr.h;
        if (ours) {
            ErisNSPoint p;
            p.x = p.y = 0;
            int is_mouse = (type >= 1 && type <= 7) || type == 22 || type == 25 || type == 26 || type == 27;
            int32_t mx = 0, my = 0, inside = 0;
            if (is_mouse) {
                p = MSG_FN(ErisNSPoint)(ev, mac_sel("locationInWindow"));
                mx = (int32_t)p.x;
                my = (int32_t)(ch - p.y);
                inside = (p.x >= 0 && p.y >= 0 && p.x < cw && p.y < ch);
            }
            switch (type) {
                case 5: case 6: case 7: case 27: /* moved / dragged */
                    if (inside) push_win_event(3, mx, my);
                    swallow = 1; break;
                case 1: case 3: case 25:
                    if (inside) {
                        int32_t b = (type == 1) ? 0 : (type == 3 ? 2 : 1);
                        push_win_event(3, mx, my);
                        push_win_event(4, b, 0);
                        swallow = 1;
                    }
                    break;
                case 2: case 4: case 26:
                    if (inside) {
                        int32_t b = (type == 2) ? 0 : (type == 4 ? 2 : 1);
                        push_win_event(5, b, 0);
                        swallow = 1;
                    }
                    break;
                case 22: {
                    double dy = MSG_FN(double)(ev, mac_sel("scrollingDeltaY"));
                    if (dy > 0.0) push_win_event(6, 0, 1);
                    else if (dy < 0.0) push_win_event(6, 0, -1);
                    swallow = 1; break;
                }
                case 10: case 11: {
                    unsigned short kc = MSG_FN(unsigned short)(ev, mac_sel("keyCode"));
                    int32_t code = mac_keycode_to_eris(kc);
                    push_win_event(type == 10 ? 1 : 2, code, 0);
                    if (type == 10) {
                        id chars = mac_send0(ev, "characters");
                        const char *u = chars ? MSG_FN(const char *)(chars, mac_sel("UTF8String")) : NULL;
                        if (u && u[0] && !u[1] && (unsigned char)u[0] >= 32 && (unsigned char)u[0] <= 126)
                            push_win_event(8, (int32_t)(unsigned char)u[0], 0);
                    }
                    swallow = 1; break;
                }
                case 12:
                    mac_flags_changed(MSG_FN(unsigned long)(ev, mac_sel("modifierFlags")));
                    swallow = 1; break;
                default: break;
            }
        }
        if (!swallow) MSG_FN(void, id)(g_nsapp, mac_sel("sendEvent:"), ev);
    }
    MSG_FN(void)(g_nsapp, mac_sel("updateWindows"));

    /* closed by the user? (hidden and not minimized) */
    BOOL vis = MSG_FN(BOOL)(g_nswin, mac_sel("isVisible"));
    BOOL mini = MSG_FN(BOOL)(g_nswin, mac_sel("isMiniaturized"));
    if (!vis && !mini) {
        g_win_open = 0;
    } else {
        ErisNSRect r = mac_rect(mac_send0(g_nswin, "contentView"), "frame");
        int32_t nw = (int32_t)r.w, nh = (int32_t)r.h;
        if (nw > 0 && nh > 0 && (nw != g_win_w || nh != g_win_h)) {
            configure_surface(nw, nh);
            push_win_event(7, nw, nh);
        }
    }
    MSG_FN(void)(pool, mac_sel("drain"));
    if (!g_win_open) eris_wgpu_window_close();
    return g_win_open;
}

#else
/* Other platforms: clean no-op window API. */
int32_t eris_wgpu_window_open(const char *title, int32_t width, int32_t height, int32_t resizable) {
    (void)title; (void)width; (void)height; (void)resizable;
    return -1;
}

void eris_wgpu_window_close(void) {
    release_surface_resources();
    g_win_open = 0;
    g_event_count = 0;
}

void eris_wgpu_window_set_title(const char *title) {
    (void)title;
}

void eris_wgpu_window_set_size(int32_t width, int32_t height) {
    (void)width; (void)height;
}

int32_t eris_wgpu_window_poll(void) {
    g_event_count = 0;
    return g_win_open;
}

#endif

static double g_win_scale_factor = 1.0;

double eris_wgpu_window_scale_factor(void) {
#ifdef _WIN32
    if (g_hwnd) {
        HMODULE u32 = GetModuleHandleW(L"user32.dll");
        if (u32) {
            typedef UINT (WINAPI *GetDpiForWindowFn)(HWND);
            FARPROC raw = GetProcAddress(u32, "GetDpiForWindow");
            if (raw) {
                GetDpiForWindowFn fn = NULL;
                memcpy(&fn, &raw, sizeof(fn));
                UINT dpi = fn(g_hwnd);
                if (dpi > 0) {
                    g_win_scale_factor = (double)dpi / 96.0;
                }
            }
        }
    }
#elif defined(__APPLE__)
    if (g_nswin) {
        double sf = MSG_FN(double)(g_nswin, mac_sel("backingScaleFactor"));
        if (sf > 0.0) {
            g_win_scale_factor = sf;
        }
    }
#endif
    return g_win_scale_factor > 0.0 ? g_win_scale_factor : 1.0;
}

