#ifndef ERIS_WGPU_H
#define ERIS_WGPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize headless wgpu-native device, queue, sprite/triangle/shader pipelines, vector SDF pipeline, and samplers.
 * Returns 0 on success, negative error code on failure. */
int32_t eris_wgpu_init(void);

/* Shut down and release all wgpu-native resources, images, and shaders. */
void eris_wgpu_shutdown(void);

/* Print active GPU adapter name to stdout. */
void eris_wgpu_print_adapter(void);

/* Copy active GPU adapter name into internal buffer and read one byte (-1 at end). */
int32_t eris_wgpu_adapter_len(void);
int32_t eris_wgpu_adapter_u8(int32_t idx);

/* Create a GPU RGBA8 texture image (returns handle >= 1, or negative on failure). */
int32_t eris_wgpu_image_create(int32_t width, int32_t height);

/* Destroy a GPU image handle and free its texture/CPU staging memory. */
void eris_wgpu_image_destroy(int32_t id);

int32_t eris_wgpu_image_width(int32_t id);
int32_t eris_wgpu_image_height(int32_t id);

/* Clear a GPU image using a real WebGPU render pass (RGBA in 0.0..1.0) and sync CPU staging buffer. */
void eris_wgpu_image_clear(int32_t id, double r, double g, double b, double a);

/* Set a single RGBA pixel (0..255) in the image's CPU staging buffer (marks dirty). */
void eris_wgpu_image_set_pixel(int32_t id, int32_t x, int32_t y, int32_t r, int32_t g, int32_t b, int32_t a);

/* Upload dirty CPU staging pixels to the GPU WGPUTexture via wgpuQueueWriteTexture. */
void eris_wgpu_image_upload(int32_t id);

/* Flush any pending batched vector/text commands immediately. */
void eris_wgpu_flush(void);

/* 5x4 Color Matrix (ColorM) state for eris_wgpu_draw_image_cm and eris_wgpu_tri_draw.
 * Output: c' = clamp(M * c + T, 0, 1). row in 0..3: (c0,c1,c2,c3) = row coeffs, c4 = translate. */
void eris_wgpu_colorm_reset(void);
void eris_wgpu_colorm_set_row(int32_t row, double c0, double c1, double c2, double c3, double c4);

/* Draw a textured sub-rectangle of src_id onto dst_id with a 2x3 affine GeoM and ColorScale.
 * blend_mode: 0..12 (Ebiten Blend: SourceOver, Copy, Lighter, Clear, DestinationOver,
 *   SourceIn, DestinationIn, SourceOut, DestinationOut, SourceAtop, DestinationAtop, Xor, Multiply)
 * filter_mode: 0 = Nearest, 1 = Linear */
void eris_wgpu_draw_image(
    int32_t dst_id, int32_t src_id,
    double sx, double sy, double sw, double sh,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    double cr, double cg, double cb, double ca,
    int32_t blend_mode, int32_t filter_mode
);

/* Draw a textured sub-rectangle using the active 5x4 ColorM matrix. */
void eris_wgpu_draw_image_cm(
    int32_t dst_id, int32_t src_id,
    double sx, double sy, double sw, double sh,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    int32_t blend_mode, int32_t filter_mode
);

/* 2D Triangle Mesh pipeline (DrawTriangles).
 * address_mode: 0 = ClampToZero, 1 = Repeat, 2 = ClampToEdge
 * src_id <= 0 draws untextured vertex-colored triangles.
 * use_colorm != 0 applies the active 5x4 ColorM matrix. */
void eris_wgpu_tri_begin(void);
void eris_wgpu_tri_vertex(
    double dst_x, double dst_y,
    double src_x, double src_y,
    double r, double g, double b, double a
);
void eris_wgpu_tri_index(int32_t idx);
void eris_wgpu_tri_draw(
    int32_t dst_id, int32_t src_id,
    int32_t blend_mode, int32_t filter_mode,
    int32_t address_mode, int32_t use_colorm
);

/* Custom WGSL Fragment Shader API.
 * wgsl_body must define:
 *   fn eris_fragment(pos: vec2<f32>, uv: vec2<f32>, color: vec4<f32>) -> vec4<f32>
 * Available globals inside eris_fragment:
 *   su (ShaderU with dims, rect, row0, row1, u: array<vec4<f32>, 8>), samp, tex0, tex1.
 * Returns shader handle >= 1, or negative on failure. */
int32_t eris_wgpu_shader_create(const char *wgsl_body);
void eris_wgpu_shader_destroy(int32_t shader_id);
void eris_wgpu_shader_set_vec4(int32_t shader_id, int32_t slot, double x, double y, double z, double w);
void eris_wgpu_draw_rect_shader(
    int32_t dst_id, int32_t shader_id,
    double w, double h,
    int32_t src0_id, int32_t src1_id,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    int32_t blend_mode, int32_t filter_mode
);
void eris_wgpu_draw_triangles_shader(
    int32_t dst_id, int32_t shader_id,
    int32_t src0_id, int32_t src1_id,
    int32_t blend_mode, int32_t filter_mode
);

/* Queue a filled or bordered rounded rectangle (SDF) on dst_id. */
void eris_wgpu_draw_rect(
    int32_t dst_id,
    double x, double y, double w, double h,
    double r, double g, double b, double a,
    double radius, double border_w,
    double br, double bg, double bb, double ba
);

/* Queue a filled or stroked circle (SDF) on dst_id (stroke_w <= 0 means filled). */
void eris_wgpu_draw_circle(
    int32_t dst_id,
    double cx, double cy, double radius,
    double r, double g, double b, double a,
    double stroke_w
);

/* Queue an anti-aliased line segment (capsule SDF) on dst_id. */
void eris_wgpu_draw_line(
    int32_t dst_id,
    double x0, double y0, double x1, double y1,
    double width, double r, double g, double b, double a
);

/* Queue a GPU-rendered 5x7 bitmap text span on dst_id. */
void eris_wgpu_draw_text(
    int32_t dst_id,
    double x, double y, const char *text,
    double scale, double r, double g, double b, double a
);

/* Flush pending passes and read back dst_id RGBA8 pixels from GPU into internal read buffer.
 * Returns total byte length (w*h*4) on success, or negative on failure. */
int32_t eris_wgpu_read_image(int32_t id);

/* Read one RGBA byte from the last read_image() call. */
int32_t eris_wgpu_read_u8(int32_t idx);

/* Draw call instrumentation for batching verification and profiling. */
int32_t eris_wgpu_draw_call_count(void);
void eris_wgpu_reset_draw_call_count(void);

/* Last validation/shader error message captured via wgpu error scopes. */
int32_t eris_wgpu_last_error_len(void);
int32_t eris_wgpu_last_error_u8(int32_t idx);

/* 4-texture custom WGSL shader draw variants (tex0..tex3). */
void eris_wgpu_draw_rect_shader4(
    int32_t dst_id, int32_t shader_id,
    double w, double h,
    int32_t src0_id, int32_t src1_id, int32_t src2_id, int32_t src3_id,
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    int32_t blend_mode, int32_t filter_mode
);
void eris_wgpu_draw_triangles_shader4(
    int32_t dst_id, int32_t shader_id,
    int32_t src0_id, int32_t src1_id, int32_t src2_id, int32_t src3_id,
    int32_t blend_mode, int32_t filter_mode
);

/* ---- Compute Shader API (Roadmap #34) ----
 * Storage buffers hold 4-byte elements with CPU staging, mirroring the image
 * staging model: set_* writes staging (marks dirty), upload pushes staging to
 * the GPU, download pulls GPU contents back into staging synchronously.
 * Staging is bit-level: set_f32/get_u32 (and vice versa) bitcast.
 * elem_kind: 0 = f32, 1 = u32. Handles >= 1, negative on failure. */
int32_t eris_wgpu_cbuffer_create(int32_t count, int32_t elem_kind);
void eris_wgpu_cbuffer_destroy(int32_t id);
int32_t eris_wgpu_cbuffer_count(int32_t id);
void eris_wgpu_cbuffer_set_f32(int32_t id, int32_t idx, double value);
double eris_wgpu_cbuffer_get_f32(int32_t id, int32_t idx);
void eris_wgpu_cbuffer_set_u32(int32_t id, int32_t idx, int32_t value);
int32_t eris_wgpu_cbuffer_get_u32(int32_t id, int32_t idx);
void eris_wgpu_cbuffer_upload(int32_t id);
/* Copy GPU contents back into CPU staging, blocking until complete.
 * Returns 0 on success, negative on failure. */
int32_t eris_wgpu_cbuffer_download(int32_t id);

/* Compute pipelines from a WGSL body defining `fn eris_compute(id: u32)`.
 * The bridge prepends group(0) bindings eris_data0 (binding 0) and
 * eris_data1 (binding 1), both var<storage, read_write> arrays typed f32
 * (create_f32) or u32 (create_u32), and appends a @workgroup_size(64)
 * main wrapper calling eris_compute(gid.x). Bodies must bounds-check id
 * against arrayLength. Returns handle >= 1, or negative on failure
 * (validation detail in eris_wgpu_last_error). */
int32_t eris_wgpu_compute_create_f32(const char *wgsl_body);
int32_t eris_wgpu_compute_create_u32(const char *wgsl_body);
void eris_wgpu_compute_destroy(int32_t id);
/* Dispatch workgroups_x workgroups of 64 threads. Binds buf0 -> eris_data0
 * and buf1 -> eris_data1 (buf1 <= 0 reuses buf0, for in-place kernels).
 * Dirty staging is uploaded first. Returns 0 on success, negative on
 * failure (validation detail in eris_wgpu_last_error). */
int32_t eris_wgpu_compute_dispatch(int32_t compute_id, int32_t buf0, int32_t buf1, int32_t workgroups_x);

/* ---- 3D Mesh API (Roadmap #33, slice 1) ----
 * Indexed triangle meshes with interleaved vertices (position xyz +
 * color rgb, 6 x f32 per vertex), rendered into an existing image with
 * a Depth32Float depth buffer (Less compare): nearer fragments win
 * regardless of draw order. Built through a staging builder mirroring
 * the other staged APIs: begin -> vertex/index calls -> commit creates
 * the GPU buffers. The MVP is staged by row (row-major mat4, mirroring
 * eris_wgpu_colorm_set_row) and transposed by the bridge into the WGSL
 * column-major uniform layout. Handles >= 1, negative on failure
 * (validation detail in eris_wgpu_last_error). */
void eris_wgpu_mesh3d_begin(void);
void eris_wgpu_mesh3d_vertex(double x, double y, double z, double r, double g, double b);
void eris_wgpu_mesh3d_index(int32_t index);
int32_t eris_wgpu_mesh3d_commit(void);
void eris_wgpu_mesh3d_destroy(int32_t id);
int32_t eris_wgpu_mesh3d_index_count(int32_t id);
void eris_wgpu_mesh3d_set_mvp_row(int32_t row, double c0, double c1, double c2, double c3);
/* Render the mesh into the target image. clear != 0 clears the color to
 * (r, g, b, a) at pass start. The depth buffer is cached per target
 * image and persists across render calls, so multi-mesh scenes compose
 * by depth; it is (re)cleared when clear != 0, on first use, and after
 * eris_wgpu_image_clear. Returns 0 on success, negative on failure. */
int32_t eris_wgpu_mesh3d_render(int32_t mesh_id, int32_t target_id, int32_t clear,
                                 double r, double g, double b, double a);

/* ---- 3D Mesh API, slice 2: textured + lit meshes (Roadmap #33) ----
 * Extended vertex format: position xyz + color rgb + uv + normal xyz
 * (11 x f32 per vertex), staged through the lit builder below; indices
 * still go through eris_wgpu_mesh3d_index (the index staging is shared
 * and reset by both begin calls). A lit mesh samples an optional
 * texture (any existing image handle; none = a 1x1 white fallback)
 * modulated by the vertex color and a staged directional light:
 *   out.rgb = texel.rgb * vcolor * (ambient + diffuse * max(dot(N, L), 0))
 * L is the direction TO the light, in model space (normals pass
 * through untransformed in this slice, so the rotation part of the
 * MVP is not accounted for). Light state is staged globally, like the
 * MVP, and applies to subsequent lit renders; defaults are dir
 * (0,0,1), diffuse 1, ambient 0. Lit vertices must carry non-zero
 * normals. filter_mode: 0 = Nearest, 1 = Linear (default). */
void eris_wgpu_mesh3d_begin_lit(void);
void eris_wgpu_mesh3d_vertex_lit(double x, double y, double z,
                                 double r, double g, double b,
                                 double u, double v,
                                 double nx, double ny, double nz);
int32_t eris_wgpu_mesh3d_commit_lit(void);
void eris_wgpu_mesh3d_set_texture(int32_t mesh_id, int32_t image_id);
int32_t eris_wgpu_mesh3d_texture(int32_t mesh_id);
void eris_wgpu_mesh3d_set_filter(int32_t mesh_id, int32_t filter_mode);
void eris_wgpu_mesh3d_set_light(double dx, double dy, double dz,
                                double diffuse, double ambient);

/* OS window + WGPUSurface swapchain & input event pump.
 * Event types: 1=keyDown, 2=keyUp, 3=mouseMove, 4=mouseDown, 5=mouseUp, 6=wheel,
 * 7=resize, 8=char, 9=touchDown, 10=touchMove, 11=touchUp, 12=dropFile. */
int32_t eris_wgpu_window_open(const char *title, int32_t width, int32_t height, int32_t resizable);
void eris_wgpu_window_close(void);
int32_t eris_wgpu_window_is_open(void);
void eris_wgpu_window_set_title(const char *title);
void eris_wgpu_window_set_size(int32_t width, int32_t height);
int32_t eris_wgpu_window_width(void);
int32_t eris_wgpu_window_height(void);
double eris_wgpu_window_scale_factor(void);
int32_t eris_wgpu_window_poll(void);
int32_t eris_wgpu_window_event_count(void);
int32_t eris_wgpu_window_event_type(int32_t idx);
int32_t eris_wgpu_window_event_a(int32_t idx);
int32_t eris_wgpu_window_event_b(int32_t idx);
int32_t eris_wgpu_window_present(int32_t src_id);

#ifdef __APPLE__
/* Attach an external CAMetalLayer to eris-wgpu's swapchain surface on macOS. */
int32_t eris_wgpu_surface_attach_metal_layer(void *metal_layer, int32_t width, int32_t height);
#endif

#ifdef __ANDROID__
/* Attach an external ANativeWindow (passed as void *, mirroring the Metal
 * layer attach) to eris-wgpu's swapchain surface on Android. The standard
 * window API (open/poll/present) acquires the Activity's window on its own
 * through the ErisScript runtime bridge; this entry point is for hosts with
 * a custom glue that already holds the ANativeWindow. */
int32_t eris_wgpu_surface_attach_android_window(void *native_window, int32_t width, int32_t height);
void eris_wgpu_android_on_term_window(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
