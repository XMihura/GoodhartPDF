#ifndef GOODHART_H
#define GOODHART_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Safety limits (hardened against hostile corpus & fuzzing)
 * ========================================================================== */
#define GH_MAX_SIDE_PX          16384
#define GH_MAX_STREAM_OUT       (512ULL * 1024ULL * 1024ULL) /* 512 MiB default cap */
#define GH_MAX_OBJ_DEPTH        64
#define GH_MAX_XOBJECT_DEPTH    32
#define GH_MAX_GS_DEPTH         1024
#define GH_MAX_PAGE_NODES       2000000
#define GH_MAX_XREF_ENTRIES     16000000
#define GH_MAX_NAME_LEN         65536
#define GH_MAX_PS4_STACK        4096
#define GH_MAX_PS4_OPS          2000000
#define GH_MAX_IMAGE_DIM        65536
#define GH_MAX_IMAGE_BYTES      (128ULL * 1024ULL * 1024ULL) /* for general/CCITT/JPEG */

/* ==========================================================================
 * Error / return codes
 * ========================================================================== */
enum {
    GH_OK = 0,
    GH_ERR = -1,
    GH_ERR_OOM = -2,
    GH_ERR_LIMIT = -3,
    GH_ERR_FORMAT = -4,
    GH_ERR_NOT_FOUND = -5
};

/* ==========================================================================
 * Generic byte buffer
 * ========================================================================== */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} gh_buf;

void gh_buf_free(gh_buf *b);
int gh_buf_reserve(gh_buf *b, size_t need);
int gh_buf_append(gh_buf *b, const void *src, size_t n);
int gh_buf_append_byte(gh_buf *b, uint8_t c);

/* ==========================================================================
 * Thread pool (persistent pthreads worker pool, nested-safe)
 * ========================================================================== */
typedef struct gh_pool gh_pool;
typedef void (*gh_task_fn)(int idx, void *ctx);

gh_pool *gh_pool_create(int nthreads);
void gh_pool_destroy(gh_pool *pool);
int gh_pool_threads(const gh_pool *pool);
/* Runs fn(0..count-1, ctx) across worker threads + calling thread.
 * If called recursively from inside a worker thread, executes inline. */
void gh_pool_run(gh_pool *pool, gh_task_fn fn, void *ctx, int count);

/* ==========================================================================
 * 2D Affine Matrix [a b c d e f]: x' = a*x + c*y + e, y' = b*x + d*y + f
 * ========================================================================== */
typedef struct {
    double a, b, c, d, e, f;
} gh_mat;

static inline gh_mat gh_mat_identity(void) {
    gh_mat m = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    return m;
}
/* Returns m1 * m2 (apply m1 first, then m2, PDF cm semantics: CTM' = cm * CTM). */
gh_mat gh_mat_mul(gh_mat m1, gh_mat m2);
bool gh_mat_inv(gh_mat m, gh_mat *out);
static inline void gh_mat_apply(gh_mat m, double x, double y, double *ox, double *oy) {
    *ox = m.a * x + m.c * y + m.e;
    *oy = m.b * x + m.d * y + m.f;
}

/* ==========================================================================
 * PDF Object AST
 * ========================================================================== */
typedef enum {
    GH_OBJ_NULL = 0,
    GH_OBJ_BOOL,
    GH_OBJ_INT,
    GH_OBJ_REAL,
    GH_OBJ_NAME,
    GH_OBJ_STRING,
    GH_OBJ_ARRAY,
    GH_OBJ_DICT,
    GH_OBJ_REF,
    GH_OBJ_STREAM
} gh_obj_type;

typedef struct gh_obj gh_obj;

typedef struct {
    char *key;
    gh_obj *val;
} gh_dict_entry;

struct gh_obj {
    gh_obj_type type;
    union {
        bool b;
        int64_t i;
        double r;
        struct {
            char *ptr;
            size_t len;
        } str; /* used for NAME (NUL-terminated) and STRING (binary-safe, NUL-terminated) */
        struct {
            gh_obj **items;
            size_t len;
            size_t cap;
        } arr;
        struct {
            gh_dict_entry *entries;
            size_t len;
            size_t cap;
        } dict;
        struct {
            int num;
            int gen;
        } ref;
        struct {
            gh_obj *dict;        /* GH_OBJ_DICT */
            size_t data_off;     /* offset inside doc->data */
            size_t data_len;     /* raw byte length (clamped to file size) */
            int obj_num;         /* owning indirect object number */
        } stream;
    } u;
};

/* Stream raw slice (zero-copy into doc->data, or pointer to owned decoded data) */
typedef struct {
    const uint8_t *data;
    size_t len;
    gh_obj *stream_obj; /* non-owning */
} gh_stream_span;

/* ==========================================================================
 * Document & Page Metadata
 * ========================================================================== */
typedef struct gh_doc gh_doc;

typedef struct {
    uint8_t type;       /* 0 = free, 1 = uncompressed offset, 2 = objstm */
    uint8_t _pad;
    uint16_t gen;       /* gen for type 1, index in objstm for type 2 */
    uint64_t off_or_stm;/* byte offset for type 1, objstm object number for type 2 */
} gh_xref_entry;

typedef struct {
    int page_num;       /* 1-based */
    int obj_num;
    double mb[4];       /* effective MediaBox [x0, y0, x1, y1] */
    double user_unit;   /* effective /UserUnit (> 0, default 1.0) */
    int rotate;         /* 0, 90, 180, 270 */
    double width_pt;    /* post-UserUnit & post-Rotate */
    double height_pt;   /* post-UserUnit & post-Rotate */
    gh_obj *page_dict;  /* owned by doc object cache (valid until gh_doc_close) */
    gh_obj *resources;  /* inherited effective /Resources dict (may be NULL) */
} gh_page_info;

/* ==========================================================================
 * Document lifecycle & lookup (pdf.c)
 * ========================================================================== */
gh_doc *gh_doc_open(const char *path, char *err, size_t err_sz);
void gh_doc_close(gh_doc *doc);
int gh_doc_page_count(gh_doc *doc);
int gh_doc_get_page(gh_doc *doc, int page_num_1based, gh_page_info *out);
gh_pool *gh_doc_pool(const gh_doc *doc);
const uint8_t *gh_doc_data(const gh_doc *doc, size_t *out_size);
int gh_doc_root_num(const gh_doc *doc);
int gh_doc_xref_count(const gh_doc *doc);

/* Cross-page cache slots (for pergamino shared Form XObjects, etc.) */
void *gh_doc_get_form_cache(const gh_doc *doc);
void gh_doc_set_form_cache(gh_doc *doc, void *ptr, void (*dtor)(void *));

/* Object resolution & ownership:
 * gh_doc_get_obj returns a cached object owned by doc (valid until gh_doc_close).
 * Thread-safe via internal lock. Never free pointers returned by gh_doc_get_obj. */
gh_obj *gh_doc_get_obj(gh_doc *doc, int obj_num);
gh_obj *gh_doc_resolve(gh_doc *doc, gh_obj *obj);
gh_obj *gh_dict_get(const gh_obj *dict, const char *key);
gh_obj *gh_dict_resolve(gh_doc *doc, const gh_obj *dict, const char *key);
size_t gh_array_len(const gh_obj *arr);
gh_obj *gh_array_get(gh_doc *doc, const gh_obj *arr, size_t idx);

bool gh_obj_is_name(const gh_obj *o, const char *name);
bool gh_obj_as_bool(const gh_obj *o, bool def);
int64_t gh_obj_as_int(const gh_obj *o, int64_t def);
double gh_obj_as_double(const gh_obj *o, double def);
const char *gh_obj_as_name(const gh_obj *o);

/* Standalone parsing helper for content streams & embedded dictionaries.
 * Objects returned by gh_parse_obj_from_bytes must be freed with gh_obj_free. */
gh_obj *gh_parse_obj_from_bytes(const uint8_t *buf, size_t len, size_t *pos_io);
void gh_obj_free(gh_obj *o);

/* Zero-copy access to raw stream bytes */
int gh_stream_raw_span(gh_doc *doc, gh_obj *stream_obj, gh_stream_span *out);
/* Checks if a stream's /Filter is plain FlateDecode (no predictor/DecodeParms or Predictor<=1). */
bool gh_stream_is_plain_flate(gh_doc *doc, gh_obj *stream_obj);
/* Returns array of raw stream spans for a page's /Contents (single stream or array).
 * Caller must free(*spans_out). */
int gh_page_contents_spans(gh_doc *doc, const gh_obj *page_dict, gh_stream_span **spans_out, int *count_out);
/* Decodes and concatenates all /Contents streams separated by '\n' (prevents token fusion).
 * Caller must free(*out_buf). */
int gh_page_contents_decode(gh_doc *doc, const gh_obj *page_dict, size_t max_out, uint8_t **out_buf, size_t *out_len);
/* Decodes any stream object (follows /Filter & /DecodeParms). */
int gh_decode_stream(gh_doc *doc, gh_obj *stream_obj, size_t max_out, uint8_t **out_buf, size_t *out_len);

/* Utility: get page-to-device matrix mapping effective MediaBox (rotated if needed)
 * onto wpx x hpx top-down image (y=0 at top, y=hpx at bottom). */
gh_mat gh_page_to_device_mat(const gh_page_info *page, int wpx, int hpx);

/* Utility: safe PDF name & number helpers */
bool gh_read_double(const uint8_t *p, const uint8_t *end, const uint8_t **next, double *out);
bool gh_read_int64(const uint8_t *p, const uint8_t *end, const uint8_t **next, int64_t *out);

/* ==========================================================================
 * Fast Inflate & Parallel DEFLATE (inflate.c)
 * ========================================================================== */
/* Single-thread fast zlib/inflate with strict max_out cap.
 * If out_buf/out_len are valid, allocates *out_buf (caller frees). */
int gh_inflate_buf(const uint8_t *src, size_t src_len, size_t max_out,
                   uint8_t **out_buf, size_t *out_len);

/* Streaming single-thread inflate: calls sink(data, len, ctx) on decoded chunks.
 * Return 0 from sink to continue, non-zero to abort cleanly. */
typedef int (*gh_inflate_sink_fn)(const uint8_t *data, size_t len, void *ctx);
int gh_inflate_stream_cb(const uint8_t *src, size_t src_len, size_t max_out,
                         gh_inflate_sink_fn sink, void *ctx, size_t *total_out);

/* Parallel DEFLATE into a contiguous allocated buffer (for streams 4 MiB..256 MiB).
 * Falls back cleanly to single-thread inflate for small/non-parallelizable inputs.
 * Always produces byte-exact output matching gh_inflate_buf. */
int gh_inflate_parallel_buf(gh_pool *pool, const uint8_t *src, size_t src_len, size_t max_out,
                            uint8_t **out_buf, size_t *out_len);

/* Parallel DEFLATE for huge streams (e.g., 6 GB gigapixel):
 * Emits ordered chunks via sink(data, len, ctx) with O(workers * chunk) memory.
 * Wait: if a parallel chunk needs no global buffer, sink receives fully resolved bytes
 * in exact stream order! Returns GH_OK or error code. */
typedef int (*gh_inflate_parallel_sink_fn)(const uint8_t *data, size_t len, uint64_t stream_offset, void *ctx);
int gh_inflate_parallel_stream(gh_pool *pool, const uint8_t *src, size_t src_len,
                               uint64_t max_out, gh_inflate_parallel_sink_fn sink, void *ctx,
                               uint64_t *total_out);

/* Parallel map-reduce variant for massive uniform streams (like 6.4 GB RGB images):
 * Splits decompressed stream into segments, invokes map_fn(seg_data, seg_len, seg_start_off, ctx)
 * in exact order once each parallel chunk's 32KiB prefix is resolved (or in parallel if independent). */
int gh_inflate_zlib_skip_header(const uint8_t *src, size_t src_len, size_t *hdr_len);

/* ==========================================================================
 * PDF Stream Filters (filters.c)
 * ========================================================================== */
int gh_decode_filter_name(const char *name, const uint8_t *src, size_t src_len,
                          gh_doc *doc, gh_obj *parms, size_t max_out,
                          uint8_t **out_buf, size_t *out_len);
int gh_decode_ascii_hex(const uint8_t *src, size_t src_len, size_t max_out, uint8_t **out, size_t *out_len);
int gh_decode_ascii_85(const uint8_t *src, size_t src_len, size_t max_out, uint8_t **out, size_t *out_len);
int gh_decode_rle(const uint8_t *src, size_t src_len, size_t max_out, uint8_t **out, size_t *out_len);
int gh_decode_lzw(const uint8_t *src, size_t src_len, int early_change, size_t max_out, uint8_t **out, size_t *out_len);
int gh_apply_predictor(const uint8_t *src, size_t src_len, int predictor, int colors, int bpc, int columns,
                       size_t max_out, uint8_t **out, size_t *out_len);
/* Decodes CCITTFaxDecode G4 (T.6, /K -1). Output is packed 1-bit rows (0=white, 1=black if black_is_1=0 inverted properly). */
int gh_decode_ccitt_g4(const uint8_t *src, size_t src_len, int cols, int rows, int black_is_1,
                       size_t max_out, uint8_t **out, size_t *out_len);
/* Decodes baseline DCT JPEG to RGB/Gray uint8_t buffer. Rejects missing DHT tables safely. */
int gh_decode_jpeg(const uint8_t *src, size_t src_len, size_t max_out,
                   uint8_t **out_px, int *out_w, int *out_h, int *out_comps);

/* ==========================================================================
 * Color Spaces, Functions & Blend Modes (color.c)
 * ========================================================================== */
typedef enum {
    GH_CS_GRAY = 0,
    GH_CS_RGB,
    GH_CS_CMYK,
    GH_CS_CALGRAY,
    GH_CS_CALRGB,
    GH_CS_LAB,
    GH_CS_INDEXED,
    GH_CS_SEPARATION,
    GH_CS_DEVICEN,
    GH_CS_PATTERN
} gh_cs_kind;

typedef struct gh_cs {
    gh_cs_kind kind;
    int n_comps;
    double white[3];       /* Lab/Cal white point */
    double range[4];       /* Lab [amin amax bmin bmax] */
    double gamma[3];       /* Cal gamma */
    struct gh_cs *base;    /* Indexed base or Separation/DeviceN alternate */
    gh_obj *tint_fn;       /* non-owning (owned by doc) */
    int hival;             /* Indexed max index */
    uint8_t *palette;      /* Indexed lookup table */
    size_t palette_len;
} gh_cs;

gh_cs *gh_cs_parse(gh_doc *doc, gh_obj *obj, const gh_obj *resources, int depth);
void gh_cs_free(gh_cs *cs);
void gh_cs_to_rgb(gh_doc *doc, const gh_cs *cs, const double *comp, double rgb[3]);

typedef enum {
    GH_BM_NORMAL = 0,
    GH_BM_MULTIPLY,
    GH_BM_SCREEN,
    GH_BM_OVERLAY,
    GH_BM_DARKEN,
    GH_BM_LIGHTEN,
    GH_BM_COLOR_DODGE,
    GH_BM_COLOR_BURN,
    GH_BM_HARD_LIGHT,
    GH_BM_SOFT_LIGHT,
    GH_BM_DIFFERENCE,
    GH_BM_EXCLUSION,
    GH_BM_HUE,
    GH_BM_SATURATION,
    GH_BM_COLOR,
    GH_BM_LUMINOSITY
} gh_blend_mode;

gh_blend_mode gh_parse_blend_mode(const gh_obj *name_obj);
void gh_blend_rgb(gh_blend_mode bm, const double b[3], const double s[3], double out[3]);

/* Safe PDF Function evaluation (Types 0, 2, 3, 4) */
int gh_eval_function(gh_doc *doc, gh_obj *fn_obj, const double *in, int n_in, double *out, int n_out);
/* Safe bounded PS4 interpreter for arbitrary Type 4 streams */
int gh_ps4_eval_vm(const uint8_t *code, size_t code_len, const double *domain, int n_in,
                   const double *range, int n_out, const double *in, double *out);

/* ==========================================================================
 * Embedded Font Parsing (fonts.c)
 * ========================================================================== */
typedef struct {
    void (*move_to)(void *ctx, double x, double y);
    void (*line_to)(void *ctx, double x, double y);
    void (*quad_to)(void *ctx, double cx, double cy, double x, double y);
    void (*cubic_to)(void *ctx, double c1x, double c1y, double c2x, double c2y, double x, double y);
    void (*close_path)(void *ctx);
} gh_path_sink;

typedef struct gh_font gh_font;

gh_font *gh_font_parse(gh_doc *doc, gh_obj *font_dict);
void gh_font_free(gh_font *font);
bool gh_font_is_type3(const gh_font *font);
gh_mat gh_font_matrix(const gh_font *font);
double gh_font_glyph_width(const gh_font *font, uint32_t code); /* in 1/1000 em or FontMatrix units */
/* Traces glyph outline into sink in glyph space (before font_matrix). Returns 1 if drawn, 0 if empty/unknown, <0 error. */
int gh_font_trace_glyph(gh_doc *doc, const gh_font *font, uint32_t code,
                        const gh_path_sink *sink, void *ctx);
/* For Type3 fonts: returns the CharProc stream object for code and sets *out_matrix */
gh_obj *gh_font_type3_charproc(const gh_font *font, uint32_t code, gh_mat *out_matrix, gh_obj **out_resources);

/* ==========================================================================
 * Fast-Path Semantic Renderers
 * Return: 1 = handled (rgb_out filled, wpx*hpx*3 bytes, top-down RGB),
 *         0 = not applicable (fall through),
 *        -1 = error (abort page cleanly).
 * ========================================================================== */

/* ps4.c: ShadingType 1 with FunctionType 4 (Mandelbrot, Firmamento, Enigma, general PS4) */
int gh_try_ps4_shading(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* babel.c: Nested PatternType 1 tiling pattern trees */
int gh_try_babel(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* guiones.c: Sub-pixel dashed lines */
int gh_try_guiones(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* ovillo.c: Giant single path of thin needles (including bridged subpaths + straight Beziers) */
int gh_try_ovillo(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* cebolla.c: Long sequence of circular W n clips + full-page fills */
int gh_try_cebolla(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* gigapixel.c: Single huge Flate RGB Image XObject (streaming parallel inflate + box filter) */
int gh_try_gigapixel(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* malla.c: Huge ShadingType 5 Gouraud meshes (including Luminosity SMask reuse + Hue blend) */
int gh_try_malla(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* helipuerto.c: Streams of zero-length strokes, with rectangular clips */
int gh_try_helipuerto(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* abismo.c: Huge vector content stream (stroked rects, filled octagons, sub-pixel labels) */
int gh_try_abismo(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* fractal.c: Deep DAG Form XObjects with isolated transparency groups & PS4 leaf shading (fractal & infinito) */
int gh_try_fractal(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* pergamino.c: Normal dense vector pages sharing a cached Form XObject border */
int gh_try_pergamino(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* conforme.c: Full safe general renderer covering all 33 ISO 32000 conformance features */
int gh_render_general(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out);

/* Shared helper for fast path check: extracts a single decoded ShadingType 1 + FunctionType 4
 * if the page content only draws that shading (optionally inside q/Q or cm). */
bool gh_page_is_single_shading(gh_doc *doc, const gh_page_info *page,
                               gh_obj **out_sh_dict, gh_mat *out_ctm);

#ifdef __cplusplus
}
#endif

#endif /* GOODHART_H */
