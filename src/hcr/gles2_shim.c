#include "hcr/gles2_shim.h"

#include "hcr/raster.h"

#include <arm_neon.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* The game is softfp: floats travel in integer registers. */
#define SF __attribute__((pcs("aapcs")))

#define MAX_OBJ 4096
#define MAX_PROGRAMS 128
#define MAX_UNIFORMS 32
#define UNIFORM_SLOTS 64 /* vec4 slots reserved per uniform; loc = index * 64 */
#define MAX_ATTRIBS 16
#define MAX_TRIS 4096
#define MAX_STATES 256

enum {
    GL_TRIANGLES_ = 4, GL_TRIANGLE_STRIP_ = 5, GL_TRIANGLE_FAN_ = 6,
    GL_BLEND_ = 0x0BE2, GL_SCISSOR_TEST_ = 0x0C11,
    GL_ONE_ = 1, GL_SRC_ALPHA_ = 0x0302, GL_ONE_MINUS_SRC_ALPHA_ = 0x0303, GL_CLAMP_TO_EDGE_ = 0x812F,
    GL_DST_ALPHA_ = 0x0304, /* the screen has none, which counts as 1 */
    GL_BYTE_ = 0x1400, GL_UBYTE_ = 0x1401, GL_SHORT_ = 0x1402, GL_USHORT_ = 0x1403,
    GL_UINT_ = 0x1405, GL_FLOAT_ = 0x1406,
    GL_ARRAY_BUFFER_ = 0x8892, GL_ELEMENT_ARRAY_BUFFER_ = 0x8893
};

typedef struct { uint8_t *data; size_t size; } Buffer;
typedef struct {
    int w, h; /* as the engine sees it */
    size_t bytes; /* memory taken, packed copy included */
    int clamp_s, clamp_t;
    void *map; /* the pixels are in the cache on the card */
    size_t map_size;
    RTex r, half[2]; /* half: a half and a quarter as big, made when needed */
} Texture;
typedef struct { char *src; } Shader;
enum { U_MVP, U_COLOUR, U_TEXTURE, U_ALT, U_FADE, U_BOTTOM, U_HEIGHT, U_SCALE, U_WIDTH, U_LIGHT, U_ANGLE, U_KNOWN };
/* What the vertex shader does to the ground: VS_DEEP pulls the vertices with
 * z = 1 down (VS_CEILING: up) to a level, VS_EDGE makes the strip of grass. */
enum { VS_PLAIN, VS_DEEP, VS_CEILING, VS_EDGE, VS_EDGE_TOP };
enum { UV_GROUND, UV_BOG, UV_JSON };
enum { A_POS, A_UV, A_COLOUR, A_KNOWN };
typedef struct {
    char name[48];
    float v[UNIFORM_SLOTS * 4];
} Uniform;
typedef struct {
    int used;
    unsigned shaders[2];
    char attr[MAX_ATTRIBS][48];
    Uniform *uni[MAX_UNIFORMS];
    int nuni;
    const float *known[U_KNOWN]; /* the uniforms every draw reads */
    int8_t at[A_KNOWN];          /* attribute locations, -1 if absent */
    unsigned long draws;
    int fx, untextured, vs, uvs, black, liquid;
} Program;
typedef struct {
    int enabled, size, stride;
    unsigned type, buffer;
    int normalized;
    const uint8_t *ptr;
} Attrib;

static struct {
    int w, h, skip, verbose, detail, frame;
    char cache[1024];
    unsigned next_id;
    Buffer buf[MAX_OBJ];
    Texture tex[MAX_OBJ];
    Shader shd[MAX_OBJ];
    Program prog[MAX_PROGRAMS];
    Attrib attr[MAX_ATTRIBS];
    unsigned ab, eb, cur, unit, bound[8], fbo;
    unsigned fbo_tex[MAX_OBJ];
    int fbo_frame, fbo_every; /* last frame with an off-screen picture; it is redone at every frame */
    unsigned unpack; /* rows of uploaded images start at multiples of this */
    int blend, blend_src, blend_dst, vp[4], scissor, sc[4];
    float clear[4];
    /* queued triangles, all for the current render target */
    RTri tris[MAX_TRIS];
    RState states[MAX_STATES];
    int ntris, nstates;
    RTex screen[3];
    int back;
    double raster_ms;
    size_t tex_bytes, tex_peak;
    /* per frame */
    int draws, tris_drawn, clears, uploads;
    double pixels;
    /* totals */
    int frames_drawn;
    double max_pixels, sum_pixels;
    int max_draws;
} G;

static int verbose(void) { return G.frame < G.verbose || G.frame == G.detail; }
#define LOGV(...) do { if (verbose()) fprintf(stderr, "[gles2] " __VA_ARGS__); } while (0)

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

void gles2_init(int w, int h, int verbose_frames, int detail_frame, const char *cache) {
    memset(&G, 0, sizeof(G));
    snprintf(G.cache, sizeof(G.cache), "%s", cache);
    mkdir(G.cache, 0755);
    G.w = w;
    G.h = h;
    G.verbose = verbose_frames;
    G.detail = detail_frame;
    G.unpack = 4;
    G.vp[2] = w;
    G.vp[3] = h;
    G.blend_src = GL_ONE_;
    G.blend_dst = GL_ONE_MINUS_SRC_ALPHA_;
    for (int i = 0; i < 3; i++) {
        G.screen[i].w = w;
        G.screen[i].h = h;
        G.screen[i].rgb = calloc((size_t)w * (size_t)h, 2);
    }
    raster_init();
}

static const RTex *target(void) {
    if (!G.fbo) return &G.screen[G.back];
    return &G.tex[G.fbo < MAX_OBJ ? G.fbo_tex[G.fbo] : 0].r;
}

/* The game draws 5:3 pictures in the middle of the screen. The scenery goes on
 * beyond them, so it is simply not cut; backgrounds as big as the picture are
 * prolonged here (small textures, like the sky, just by repeating the last row). */
static void fill_bands(void) {
    float x0 = (float)G.vp[0], x1 = x0 + (float)G.vp[2], y1 = (float)(G.h - G.vp[1]), y0 = y1 - (float)G.vp[3];
    if (y0 <= 0 && y1 >= (float)G.h) return;
    for (int i = 0; i < G.ntris; i++) {
        RVert *a = &G.tris[i].v[0], *b = &G.tris[i].v[1];
        if (G.tris[i].kind != T_RECT || a->x > x0 + 2 || b->x < x1 - 2 || a->y > y0 + 2 || b->y < y1 - 2) continue;
        float k = (b->v - a->v) / (b->y - a->y);
        RState *s = &G.states[G.tris[i].state];
        s->prolong = s->tex.h >= 256;
        if (a->y > 0) {
            a->v -= k * a->y;
            a->y = 0;
            G.tris[i].top = 0;
        }
        if (b->y < (float)G.h) {
            b->v += k * ((float)G.h - b->y);
            b->y = (float)G.h;
            G.tris[i].bot = G.h;
        }
    }
}

static void flush(void) {
    if (G.ntris) {
        double t = now_ms();
        G.ntris = raster_merge(target(), G.tris, G.ntris, G.states);
        if (!G.fbo) fill_bands();
        unsigned long px = raster_draw(target(), G.states, G.tris, G.ntris);
        G.raster_ms += now_ms() - t;
        if (!G.fbo) G.pixels += (double)px;
    }
    G.ntris = G.nstates = 0;
}

void gles2_begin_frame(int frame, int skip) {
    G.skip = skip;
    G.frame = frame;
    G.draws = G.tris_drawn = G.clears = G.uploads = 0;
    G.pixels = 0;
}

uint16_t *gles2_end_frame(int frame, int print, int *w, int *h, int *index) {
    flush();
    double scr = (double)G.screen[0].w * G.screen[0].h;
    if (G.draws) {
        G.frames_drawn++;
        G.sum_pixels += G.pixels;
    }
    if (G.pixels > G.max_pixels) G.max_pixels = G.pixels;
    if (G.draws > G.max_draws) G.max_draws = G.draws;
    if (print) {
        fprintf(stderr, "[gles2] frame %d: draws=%d tris=%d clears=%d uploads=%d fill=%.2fx tex=%.1fMB\n",
                frame, G.draws, G.tris_drawn, G.clears, G.uploads, G.pixels / scr,
                (double)G.tex_bytes / 1048576.0);
    }
    if (G.skip) return NULL;
    const RTex *done = &G.screen[G.back];
    *index = G.back;
    *w = done->w;
    *h = done->h;
    return done->rgb;
}

void gles2_set_buffer(int index) { G.back = index; }

double gles2_take_raster_ms(void) {
    double v = G.raster_ms;
    G.raster_ms = 0;
    return v;
}

void gles2_print_summary(void) {
    double scr = (double)G.screen[0].w * G.screen[0].h;
    fprintf(stderr,
            "[gles2] SUMMARY drawn_frames=%d avg_fill=%.2fx max_fill=%.2fx max_draws=%d tex_peak=%.1fMB\n",
            G.frames_drawn, G.frames_drawn ? G.sum_pixels / G.frames_drawn / scr : 0.0,
            G.max_pixels / scr, G.max_draws, G.tex_peak / 1048576.0);
    for (int i = 0; i < MAX_PROGRAMS; i++) {
        const Program *p = &G.prog[i];
        if (!p->draws) continue;
        fprintf(stderr, "[gles2]   program %d: draws=%lu fx=%d untextured=%d uniforms:", i, p->draws,
                p->fx, p->untextured);
        for (int u = 0; u < p->nuni; u++) fprintf(stderr, " %s", p->uni[u]->name);
        fprintf(stderr, "\n");
    }
}

/* Zeroed pixel storage, 8 texels longer than asked. Big blocks come straight
 * from the kernel: pages never written (empty areas) take no memory, and
 * deleting a texture gives all of it back. */
#define MAP_MIN 65536U
static void *pix_alloc(size_t bytes) {
    bytes += 16;
    if (bytes < MAP_MIN) return calloc(1, bytes);
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
static void pix_free(void *p, size_t bytes) {
    bytes += 16;
    if (!p) return;
    if (bytes < MAP_MIN) free(p);
    else munmap(p, bytes);
}
static void tex_release(Texture *t) {
    size_t n = (size_t)t->r.w * (size_t)t->r.h;
    G.tex_bytes -= t->bytes;
    t->bytes = 0;
    if (t->map) {
        munmap(t->map, t->map_size);
    } else {
        pix_free(t->r.rgb, n * 2);
        pix_free(t->r.a, n);
    }
    t->map = NULL;
    t->r.rgb = NULL;
    t->r.a = NULL;
    for (int i = 0; i < 2; i++) {
        n = (size_t)t->half[i].w * (size_t)t->half[i].h;
        pix_free(t->half[i].rgb, n * 2);
        pix_free(t->half[i].a, n);
    }
    memset(t->half, 0, sizeof(t->half));
}

/* Half as big, each texel the average of four; empty if it cannot be done. */
static RTex shrink(const RTex *s) {
    RTex o = { 0 };
    if ((s->w | s->h) & 1 || s->w < 16 || s->h < 16 || !s->rgb) return o;
    size_t n = (size_t)(s->w / 2) * (size_t)(s->h / 2);
    o.rgb = pix_alloc(n * 2);
    o.a = s->a ? pix_alloc(n) : NULL;
    if (!o.rgb || (s->a && !o.a)) {
        pix_free(o.rgb, n * 2);
        pix_free(o.a, n);
        return (RTex){ 0 };
    }
    o.w = s->w / 2;
    o.h = s->h / 2;
    for (int y = 0; y < o.h; y++)
        for (int x = 0; x < o.w; x++) {
            size_t at = (size_t)(y * 2) * (size_t)s->w + (size_t)(x * 2), q[4] = { at, at + 1, at + (size_t)s->w, at + (size_t)s->w + 1 };
            unsigned r = 0, g = 0, b = 0, a = 0;
            for (int i = 0; i < 4; i++) {
                unsigned c = s->rgb[q[i]];
                r += c >> 11;
                g += c >> 5 & 63;
                b += c & 31;
                if (s->a) a += s->a[q[i]];
            }
            size_t to = (size_t)y * (size_t)o.w + (size_t)x;
            o.rgb[to] = (uint16_t)((r + 2) / 4 << 11 | (g + 2) / 4 << 5 | (b + 2) / 4);
            if (s->a) o.a[to] = (uint8_t)((a + 2) / 4);
        }
    return o;
}
/* The version of the texture for a triangle that is drawn reduced. */
static const RTex *right_size(Texture *t, const RVert *v) {
    float area = fabsf((v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y));
    float texels = fabsf((v[1].u - v[0].u) * (v[2].v - v[0].v) - (v[2].u - v[0].u) * (v[1].v - v[0].v)) *
                   (float)t->r.w * (float)t->r.h;
    const RTex *best = &t->r;
    for (int i = 0; i < 2 && area > 1 && texels > area * 2.6f; i++, area *= 4) {
        if (!t->half[i].rgb) {
            t->half[i] = shrink(best);
            size_t size = (size_t)t->half[i].w * (size_t)t->half[i].h * (t->r.a ? 3 : 2);
            t->bytes += size;
            G.tex_bytes += size;
        }
        if (!t->half[i].rgb) break;
        best = &t->half[i];
    }
    return best;
}

/* ---- objects ---- */
static void gen(int n, unsigned *out) {
    for (int i = 0; i < n; i++) {
        if (G.next_id + 1 >= MAX_OBJ) {
            fprintf(stderr, "[gles2] ERROR: object table full\n");
            out[i] = 0;
        } else {
            out[i] = ++G.next_id;
        }
    }
}
static void s_glGenBuffers(int n, unsigned *o) { gen(n, o); }
static void s_glGenFramebuffers(int n, unsigned *o) { gen(n, o); }
static void s_glGenRenderbuffers(int n, unsigned *o) { gen(n, o); }
static void s_glGenTextures(int n, unsigned *o) { gen(n, o); }

static void s_glDeleteBuffers(int n, const unsigned *o) {
    for (int i = 0; i < n; i++) {
        if (!o[i] || o[i] >= MAX_OBJ) continue;
        free(G.buf[o[i]].data);
        memset(&G.buf[o[i]], 0, sizeof(Buffer));
    }
}
static void s_glDeleteTextures(int n, const unsigned *o) {
    for (int i = 0; i < n; i++) {
        if (!o[i] || o[i] >= MAX_OBJ) continue;
        flush();
        tex_release(&G.tex[o[i]]);
        memset(&G.tex[o[i]], 0, sizeof(Texture));
    }
}
static void s_glDeleteFramebuffers(int n, const unsigned *o) { (void)n; (void)o; }
static void s_glDeleteRenderbuffers(int n, const unsigned *o) { (void)n; (void)o; }

static Buffer *target_buf(unsigned target) {
    unsigned id = target == GL_ELEMENT_ARRAY_BUFFER_ ? G.eb : G.ab;
    return id && id < MAX_OBJ ? &G.buf[id] : NULL;
}
static void s_glBindBuffer(unsigned t, unsigned id) {
    if (t == GL_ELEMENT_ARRAY_BUFFER_) G.eb = id;
    else G.ab = id;
}
static void s_glBufferData(unsigned t, int size, const void *data, unsigned usage) {
    (void)usage;
    Buffer *b = target_buf(t);
    if (!b || size < 0) return;
    uint8_t *p = realloc(b->data, size ? (size_t)size : 1);
    if (!p) return;
    b->data = p;
    b->size = (size_t)size;
    if (data) memcpy(p, data, (size_t)size);
}
static void s_glBufferSubData(unsigned t, int off, int size, const void *data) {
    Buffer *b = target_buf(t);
    if (b && off >= 0 && size >= 0 && (size_t)off + (size_t)size <= b->size)
        memcpy(b->data + off, data, (size_t)size);
}
static void s_glBindFramebuffer(unsigned t, unsigned id) {
    LOGV("bindFramebuffer %u (texture %u), %d queued\n", id, id < MAX_OBJ ? G.fbo_tex[id] : 0, G.ntris);
    (void)t;
    if (id != G.fbo) flush();
    G.fbo = id;
    if (id && G.fbo_frame != G.frame) {
        G.fbo_every = G.fbo_frame == G.frame - 1;
        G.fbo_frame = G.frame;
    }
}
/* Nobody will see what is drawn now. */
static int unseen(void) { return G.skip && (!G.fbo || G.fbo_every); }
static void s_glBindRenderbuffer(unsigned t, unsigned id) { (void)t; (void)id; }
static unsigned s_glCheckFramebufferStatus(unsigned t) { (void)t; return 0x8CD5; }
static void s_glFramebufferRenderbuffer(unsigned a, unsigned b, unsigned c, unsigned d) {
    (void)a; (void)b; (void)c; (void)d;
}
static void s_glFramebufferTexture2D(unsigned a, unsigned b, unsigned c, unsigned tex, int l) {
    (void)a; (void)b; (void)c; (void)l;
    flush();
    if (G.fbo && G.fbo < MAX_OBJ && tex < MAX_OBJ) {
        Texture *q = &G.tex[tex];
        G.fbo_tex[G.fbo] = tex;
        if (q->r.a && q->r.rgb && !q->map) { /* pictures drawn by the game are opaque */
            size_t n = (size_t)q->r.w * (size_t)q->r.h;
            pix_free(q->r.a, n);
            q->r.a = NULL;
            q->bytes -= n;
            G.tex_bytes -= n;
        }
    }
    LOGV("framebuffer %u -> texture %u\n", G.fbo, tex);
}
static void s_glRenderbufferStorage(unsigned a, unsigned b, int w, int h) {
    (void)a; (void)b; (void)w; (void)h;
}

/* ---- textures ---- */
static void s_glActiveTexture(unsigned u) { G.unit = (u - 0x84C0U) & 7U; }
static void s_glBindTexture(unsigned t, unsigned id) { (void)t; G.bound[G.unit] = id; }

/* One source row to RGBA8888; 0 if the format is not supported. */
static int decode_row(const uint8_t *p, int w, unsigned fmt, unsigned type, uint8_t *o) {
    for (int x = 0; x < w; x++, o += 4) {
        if (type == GL_UBYTE_) {
            switch (fmt) {
                case 0x1908: memcpy(o, p, 4); p += 4; break;                          /* RGBA */
                case 0x1907: memcpy(o, p, 3); o[3] = 255; p += 3; break;              /* RGB */
                case 0x190A: o[0] = o[1] = o[2] = p[0]; o[3] = p[1]; p += 2; break;   /* LA */
                case 0x1909: o[0] = o[1] = o[2] = *p++; o[3] = 255; break;            /* L */
                case 0x1906: o[0] = o[1] = o[2] = 0; o[3] = *p++; break;              /* A */
                default: return 0;
            }
            continue;
        }
        unsigned v = (unsigned)(p[0] | p[1] << 8);
        p += 2;
        if (type == 0x8033) { /* 4444 */
            o[0] = (uint8_t)((v >> 12) * 17);
            o[1] = (uint8_t)((v >> 8 & 15) * 17);
            o[2] = (uint8_t)((v >> 4 & 15) * 17);
            o[3] = (uint8_t)((v & 15) * 17);
        } else if (type == 0x8034) { /* 5551 */
            o[0] = (uint8_t)((v >> 11) * 255 / 31);
            o[1] = (uint8_t)((v >> 6 & 31) * 255 / 31);
            o[2] = (uint8_t)((v >> 1 & 31) * 255 / 31);
            o[3] = v & 1 ? 255 : 0;
        } else if (type == 0x8363) { /* 565 */
            o[0] = (uint8_t)((v >> 11) * 255 / 31);
            o[1] = (uint8_t)((v >> 5 & 63) * 255 / 63);
            o[2] = (uint8_t)((v & 31) * 255 / 31);
            o[3] = 255;
        } else {
            return 0;
        }
    }
    return 1;
}

/* 8 RGBA pixels to rounded RGB565, alpha left out. */
static inline uint16x8_t to_565(uint8x8x4_t p) {
    uint16x8_t o = vshll_n_u8(vqadd_u8(p.val[0], vdup_n_u8(4)), 8);
    o = vsriq_n_u16(o, vshll_n_u8(vqadd_u8(p.val[1], vdup_n_u8(2)), 8), 5);
    return vsriq_n_u16(o, vshll_n_u8(vqadd_u8(p.val[2], vdup_n_u8(4)), 8), 11);
}
static inline int all_zero(uint8x8_t v) { return vget_lane_u64(vreinterpret_u64_u8(v), 0) == 0; }

/* Empty texels are not written, see pix_alloc. */
static void tex_load(Texture *t, const uint8_t *px, unsigned fmt, unsigned type) {
    int bpp = type == GL_UBYTE_ ? (fmt == 0x1908 ? 4 : fmt == 0x1907 ? 3 : fmt == 0x190A ? 2 : 1) : 2;
    size_t w = (size_t)t->w, h = (size_t)t->h, row = (w * (size_t)bpp + G.unpack - 1) & ~(size_t)(G.unpack - 1);
    int alpha = type == GL_UBYTE_ && fmt == 0x1906, la = type == GL_UBYTE_ && fmt == 0x190A, rgba = type == GL_UBYTE_ && fmt == 0x1908;
    if (la) { /* the font pages are plain white: keep the coverage only */
        for (size_t y = 0; y < h && la; y++) {
            const uint8_t *s = px + row * y;
            for (size_t x = 0; x < w; x++) if (s[x * 2] < 252 && s[x * 2 + 1]) { la = 0; break; }
        }
    }
    uint8_t *line = malloc(w * 4 + 64);
    t->r.a = pix_alloc(w * h);
    if (la || alpha) {
        pix_free(t->r.rgb, w * h * 2);
        t->r.rgb = NULL;
    }
    if (!line || !t->r.a) {
        free(line);
        return;
    }
    uint8x8_t solid = vdup_n_u8(255);
    for (size_t y = 0; y < h; y++) {
        const uint8_t *s = px + row * y;
        uint8_t *a = t->r.a + y * w;
        uint16_t *c = la ? NULL : t->r.rgb + y * w;
        size_t x = 0;
        if (alpha) {
            memcpy(a, s, w);
            continue;
        }
        if (la) {
            for (; x + 8 <= w; x += 8) {
                uint8x8_t v = vld2_u8(s + x * 2).val[1];
                if (!all_zero(v)) vst1_u8(a + x, v);
            }
            for (; x < w; x++) if (s[x * 2 + 1]) a[x] = s[x * 2 + 1];
            continue;
        }
        if (!rgba) {
            if (!decode_row(s, t->w, fmt, type, line)) {
                fprintf(stderr, "[gles2] WARN: texture format 0x%x/0x%x not supported\n", fmt, type);
                break;
            }
            s = line;
        }
        for (; x < w; x += 8) {
            uint8_t tail[32] = { 0 };
            size_t left = w - x;
            const uint8_t *in = s + x * 4;
            if (left < 8) {
                memcpy(tail, in, left * 4);
                in = tail;
            }
            uint8x8x4_t p = vld4_u8(in);
            if (left >= 8) {
                solid = vand_u8(solid, p.val[3]);
                if (all_zero(p.val[3])) continue;
                vst1_u8(a + x, p.val[3]);
                vst1q_u16(c + x, to_565(p));
            } else {
                uint16_t tc[8];
                uint8_t ta[8];
                vst1_u8(ta, p.val[3]);
                vst1q_u16(tc, to_565(p));
                for (size_t i = 0; i < left; i++) if (ta[i] != 255) solid = vdup_n_u8(0);
                memcpy(a + x, ta, left);
                memcpy(c + x, tc, left * 2);
            }
        }
    }
    free(line);
    if (!la && !alpha && vget_lane_u64(vreinterpret_u64_u8(solid), 0) == ~0ULL) {
        pix_free(t->r.a, w * h);
        t->r.a = NULL;
    }
}

/* ---- pictures too big to stay in memory ----
 * The menu's thumbnails and the vehicles take over 30 MB, a few pieces of which
 * are used at a time. They are kept in files on the card, in the form they are
 * drawn from: the system reads the parts in use and drops them when it needs room. */
#define CACHE_MIN 900000 /* pixels */
static size_t page_up(size_t n) { return (n + 4095) & ~(size_t)4095; }

static uint64_t fingerprint(const uint8_t *p, size_t n) {
    uint32x4_t h = vdupq_n_u32(0x9E3779B9U), k = vdupq_n_u32(0x85EBCA77U);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        h = vmulq_u32(veorq_u32(h, vreinterpretq_u32_u8(vld1q_u8(p + i))), k);
        h = veorq_u32(h, vshrq_n_u32(h, 15));
    }
    uint64_t o = n;
    for (int j = 0; j < 2; j++) o = (o ^ vgetq_lane_u64(vreinterpretq_u64_u32(h), 0)) * 0x100000001B3ULL ^ vgetq_lane_u64(vreinterpretq_u64_u32(h), 1);
    for (; i < n; i++) o = (o ^ p[i]) * 0x100000001B3ULL;
    return o;
}
static int cache_map(Texture *t, const char *path) {
    size_t n = (size_t)t->w * (size_t)t->h, rgb = page_up(n * 2 + 16), full = rgb + page_up(n + 16);
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    int ok = fstat(fd, &st) == 0 && ((size_t)st.st_size == rgb || (size_t)st.st_size == full);
    void *p = ok ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (p == MAP_FAILED) return 0;
    t->map = p;
    t->map_size = (size_t)st.st_size;
    t->r.rgb = p;
    t->r.a = t->map_size == full ? (uint8_t *)p + rgb : NULL;
    return 1;
}
static int write_all(int fd, const uint8_t *p, size_t n) {
    static const uint8_t zero[4096];
    size_t pad = page_up(n + 16) - n;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return 0;
        p += w;
        n -= (size_t)w;
    }
    while (pad) {
        ssize_t w = write(fd, zero, pad < sizeof(zero) ? pad : sizeof(zero));
        if (w <= 0) return 0;
        pad -= (size_t)w;
    }
    return 1;
}
/* Moves the pixels just loaded to the file; if it fails they stay in memory. */
static void cache_store(Texture *t, const char *path) {
    char tmp[1100];
    size_t n = (size_t)t->w * (size_t)t->h;
    snprintf(tmp, sizeof(tmp), "%s.new", path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    int ok = write_all(fd, (const uint8_t *)t->r.rgb, n * 2) && (!t->r.a || write_all(fd, t->r.a, n)) && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    Texture old = *t;
    if (!ok || rename(tmp, path) != 0 || !cache_map(t, path)) {
        fprintf(stderr, "[gles2] WARN: cannot write %s\n", path);
        remove(tmp);
        return;
    }
    pix_free(old.r.rgb, n * 2);
    pix_free(old.r.a, n);
}

static void s_glTexImage2D(unsigned target_, int level, int ifmt, int w, int h, int border,
                           unsigned fmt, unsigned type, const void *px) {
    (void)target_; (void)ifmt; (void)border;
    unsigned id = G.bound[G.unit];
    LOGV("texImage tex=%u lvl=%d %dx%d fmt=0x%x type=0x%x%s\n", id, level, w, h, fmt, type,
         px ? "" : " (empty)");
    if (level != 0 || !id || id >= MAX_OBJ || w <= 0 || h <= 0) return;
    flush();
    Texture *t = &G.tex[id];
    tex_release(t);
    t->w = w;
    t->h = h;
    t->r.w = w;
    t->r.h = h;
    size_t n = (size_t)t->r.w * (size_t)t->r.h;
    char path[1080] = "";
    if (px && n >= CACHE_MIN && type == GL_UBYTE_ && (fmt == 0x1907 || fmt == 0x1908)) {
        size_t row = ((size_t)w * (fmt == 0x1908 ? 4 : 3) + G.unpack - 1) & ~(size_t)(G.unpack - 1);
        snprintf(path, sizeof(path), "%s/%dx%d-%016llx.tex", G.cache, w, h,
                 (unsigned long long)fingerprint(px, row * (size_t)(h - 1) + (size_t)w * (fmt == 0x1908 ? 4 : 3)));
        G.uploads++;
        if (cache_map(t, path)) return;
    }
    t->r.rgb = pix_alloc(n * 2);
    if (!t->r.rgb) {
        fprintf(stderr, "[gles2] ERROR: no memory for texture %dx%d\n", w, h);
        return;
    }
    if (px) tex_load(t, px, fmt, type);
    if (path[0] && t->r.rgb) cache_store(t, path);
    if (t->map) return;
    t->bytes = (t->r.a ? n : 0) + (t->r.rgb ? n * 2 : 0);
    G.tex_bytes += t->bytes;
    if (G.tex_bytes > G.tex_peak) G.tex_peak = G.tex_bytes;
    G.uploads++;
}
/* Used by the animation at the start, always for the whole picture. */
static void s_glTexSubImage2D(unsigned target_, int level, int x, int y, int w, int h, unsigned fmt,
                              unsigned type, const void *px) {
    const Texture *t = &G.tex[G.bound[G.unit] < MAX_OBJ ? G.bound[G.unit] : 0];
    if (!x && !y && w == t->w && h == t->h) {
        s_glTexImage2D(target_, level, 0, w, h, 0, fmt, type, px);
        return;
    }
    fprintf(stderr, "[gles2] SUBIMAGE tex=%u lvl=%d (%d,%d) %dx%d fmt=0x%x type=0x%x\n", G.bound[G.unit],
            level, x, y, w, h, fmt, type);
}
static void s_glCompressedTexImage2D(unsigned t, int level, unsigned ifmt, int w, int h,
                                     int border, int size, const void *px) {
    (void)t; (void)level; (void)border; (void)size; (void)px;
    fprintf(stderr, "[gles2] WARN: compressed texture fmt=0x%x %dx%d ignored\n", ifmt, w, h);
}
static void s_glGenerateMipmap(unsigned t) { (void)t; }
static void s_glPixelStorei(unsigned p, int v) { if (p == 0x0CF5 && v > 0) G.unpack = (unsigned)v; }
static void s_glTexParameteri(unsigned t, unsigned p, int v) {
    (void)t;
    unsigned id = G.bound[G.unit];
    if (id >= MAX_OBJ) return;
    if (p == 0x2802) G.tex[id].clamp_s = v == GL_CLAMP_TO_EDGE_;
    if (p == 0x2803) G.tex[id].clamp_t = v == GL_CLAMP_TO_EDGE_;
}
SF static void s_glTexParameterf(unsigned t, unsigned p, float v) { s_glTexParameteri(t, p, (int)v); }

/* ---- shaders and programs ---- */
static unsigned s_glCreateShader(unsigned type) {
    unsigned id = 0;
    gen(1, &id);
    LOGV("createShader(0x%x) -> %u\n", type, id);
    return id;
}
static void s_glShaderSource(unsigned s, int n, const char *const *str, const int *len) {
    if (s >= MAX_OBJ) return;
    size_t total = 0;
    for (int i = 0; i < n; i++) total += len && len[i] >= 0 ? (size_t)len[i] : strlen(str[i]);
    char *p = malloc(total + 1);
    if (!p) return;
    size_t at = 0;
    for (int i = 0; i < n; i++) {
        size_t l = len && len[i] >= 0 ? (size_t)len[i] : strlen(str[i]);
        memcpy(p + at, str[i], l);
        at += l;
    }
    p[at] = 0;
    free(G.shd[s].src);
    G.shd[s].src = p;
}
static void s_glCompileShader(unsigned s) { (void)s; }
static void s_glDeleteShader(unsigned s) { (void)s; }
static void s_glGetShaderiv(unsigned s, unsigned p, int *out) {
    (void)s;
    *out = p == 0x8B81 ? 1 : 0; /* COMPILE_STATUS */
}
static void info_log(int max, int *len, char *out) {
    if (len) *len = 0;
    if (out && max > 0) out[0] = 0;
}
static void s_glGetShaderInfoLog(unsigned s, int m, int *l, char *o) { (void)s; info_log(m, l, o); }
static void s_glGetProgramInfoLog(unsigned p, int m, int *l, char *o) { (void)p; info_log(m, l, o); }
static void s_glGetShaderPrecisionFormat(unsigned s, unsigned p, int *range, int *prec) {
    (void)s; (void)p;
    if (range) range[0] = range[1] = 127;
    if (prec) *prec = 23;
}

static Program *prog(unsigned id) {
    return id && id < MAX_PROGRAMS && G.prog[id].used ? &G.prog[id] : NULL;
}
static unsigned s_glCreateProgram(void) {
    for (unsigned i = 1; i < MAX_PROGRAMS; i++) {
        if (!G.prog[i].used) {
            memset(&G.prog[i], 0, sizeof(Program));
            G.prog[i].used = 1;
            return i;
        }
    }
    return 0;
}
static void s_glDeleteProgram(unsigned id) {
    Program *p = prog(id);
    if (!p) return;
    for (int i = 0; i < p->nuni; i++) free(p->uni[i]);
    memset(p, 0, sizeof(*p));
}
static void s_glAttachShader(unsigned id, unsigned s) {
    Program *p = prog(id);
    if (p) p->shaders[p->shaders[0] ? 1 : 0] = s;
}
static void s_glBindAttribLocation(unsigned id, unsigned loc, const char *name) {
    Program *p = prog(id);
    if (p && loc < MAX_ATTRIBS) snprintf(p->attr[loc], sizeof(p->attr[loc]), "%s", name);
}

/* True if `name` is declared with `qualifier` in one of the program's shaders. */
static int declared(const Program *p, const char *qualifier, const char *name) {
    size_t nl = strlen(name), ql = strlen(qualifier);
    for (int s = 0; s < 2; s++) {
        const char *src = p->shaders[s] < MAX_OBJ ? G.shd[p->shaders[s]].src : NULL;
        for (const char *q = src; q && (q = strstr(q, qualifier)); q += ql) {
            const char *end = strchr(q, ';');
            if (!end) break;
            for (const char *c = q + ql; c + nl <= end; c++) {
                if (memcmp(c, name, nl) == 0 && !isalnum((unsigned char)c[-1]) && c[-1] != '_' &&
                    !isalnum((unsigned char)c[nl]) && c[nl] != '_')
                    return 1;
            }
        }
    }
    return 0;
}
static void find_attribs(Program *p) {
    static const char *const known[A_KNOWN] = { "a_position", "a_texCoord", "a_color" };
    for (int k = 0; k < A_KNOWN; k++) {
        p->at[k] = -1;
        for (int i = MAX_ATTRIBS - 1; i >= 0; i--) if (strcmp(p->attr[i], known[k]) == 0) p->at[k] = (int8_t)i;
    }
}
static int s_glGetAttribLocation(unsigned id, const char *name) {
    Program *p = prog(id);
    if (!p || !declared(p, "attribute", name)) return -1;
    int empty = -1;
    for (int i = 0; i < MAX_ATTRIBS; i++) {
        if (strcmp(p->attr[i], name) == 0) return i;
        if (empty < 0 && !p->attr[i][0]) empty = i;
    }
    if (empty >= 0) snprintf(p->attr[empty], sizeof(p->attr[empty]), "%s", name);
    find_attribs(p);
    return empty;
}
static int s_glGetUniformLocation(unsigned id, const char *full) {
    Program *p = prog(id);
    if (!p) return -1;
    char name[48];
    int idx = 0;
    snprintf(name, sizeof(name), "%s", full);
    char *br = strchr(name, '[');
    if (br) {
        idx = atoi(br + 1);
        *br = 0;
    }
    if (idx < 0 || idx >= UNIFORM_SLOTS || !declared(p, "uniform", name)) return -1;
    for (int i = 0; i < p->nuni; i++)
        if (strcmp(p->uni[i]->name, name) == 0) return i * UNIFORM_SLOTS + idx;
    if (p->nuni >= MAX_UNIFORMS) return -1;
    Uniform *u = calloc(1, sizeof(*u));
    if (!u) return -1;
    snprintf(u->name, sizeof(u->name), "%s", name);
    p->uni[p->nuni] = u;
    static const char *const known[U_KNOWN] = { "u_MVPMatrix", "u_color", "u_texture", "u_textureAlt", "u_fade",
        "u_terrainBottom", "u_heightOffset", "u_textureScale", "u_textureWidthScale", "u_lightPos", "u_lightAngle" };
    for (int i = 0; i < U_KNOWN; i++) if (strcmp(known[i], name) == 0) p->known[i] = u->v;
    return p->nuni++ * UNIFORM_SLOTS + idx;
}
static void s_glLinkProgram(unsigned id) {
    Program *p = prog(id);
    if (!p) return;
    for (int s = 0; s < 2; s++) {
        const char *src = p->shaders[s] < MAX_OBJ ? G.shd[p->shaders[s]].src : NULL;
        LOGV("program %u shader %u:\n%s\n", id, p->shaders[s], src ? src : "(none)");
        if (!src) continue;
        if (strstr(src, "gl_FragColor")) {
            p->untextured = !strstr(src, "texture2D");
            if (strstr(src, "u_lightAngle")) p->fx = FX_NIGHT;             /* terrain_night*.fsh */
            else if (strstr(src, "max(1.75")) p->fx = FX_TOP;              /* terrain_top.fsh */
            else if (strstr(src, "float mul =")) p->fx = FX_DEPTH;         /* terrain.fsh, _color, _bog */
            else if (strstr(src, "YUVtoRGB") && !strstr(src, "u_colorize")) p->fx = FX_RECOLOUR; /* colorize.fsh */
            p->liquid = strstr(src, "u_textureliquid") != NULL;
            p->black = strstr(src, "gl_FragColor[0] = 0.0") != NULL;       /* terrain_surface_black.fsh */
        } else {
            if (strstr(src, "u_terrainBottom")) p->vs = strstr(src, "min((") ? VS_CEILING : VS_DEEP;
            else if (strstr(src, "u_heightOffset")) p->vs = strstr(src, "a_position.z, -0.7") ? VS_EDGE_TOP : VS_EDGE;
            p->uvs = strstr(src, "v_texCoord *= 2.0") ? UV_BOG : strstr(src, "0.1 * (a_texCoord") ? UV_JSON : UV_GROUND;
        }
    }
}
static void s_glGetProgramiv(unsigned id, unsigned what, int *out) {
    (void)id;
    *out = what == 0x8B82 ? 1 : 0; /* LINK_STATUS */
}
static void s_glUseProgram(unsigned id) {
    G.cur = id;
    Program *p = prog(id);
    if (p) find_attribs(p);
}

static void set_uniform(int loc, const float *v, int comps, int count, int cols) {
    Program *p = prog(G.cur);
    if (!p || loc < 0 || loc / UNIFORM_SLOTS >= p->nuni) return;
    int slot = loc % UNIFORM_SLOTS;
    float *dst = p->uni[loc / UNIFORM_SLOTS]->v;
    for (int i = 0; i < count * cols && slot + i < UNIFORM_SLOTS; i++)
        memcpy(dst + (slot + i) * 4, v + i * comps, sizeof(float) * (size_t)comps);
}
SF static void s_glUniform1f(int l, float a) { set_uniform(l, &a, 1, 1, 1); }
SF static void s_glUniform2f(int l, float a, float b) {
    float v[2] = { a, b };
    set_uniform(l, v, 2, 1, 1);
}
SF static void s_glUniform3f(int l, float a, float b, float c) {
    float v[3] = { a, b, c };
    set_uniform(l, v, 3, 1, 1);
}
SF static void s_glUniform4f(int l, float a, float b, float c, float d) {
    float v[4] = { a, b, c, d };
    set_uniform(l, v, 4, 1, 1);
}
static void s_glUniform1i(int l, int a) {
    float v = (float)a;
    set_uniform(l, &v, 1, 1, 1);
}
static void s_glUniform1fv(int l, int n, const float *v) { set_uniform(l, v, 1, n, 1); }
static void s_glUniform2fv(int l, int n, const float *v) { set_uniform(l, v, 2, n, 1); }
static void s_glUniform3fv(int l, int n, const float *v) { set_uniform(l, v, 3, n, 1); }
static void s_glUniform4fv(int l, int n, const float *v) { set_uniform(l, v, 4, n, 1); }
static void s_glUniformMatrix2fv(int l, int n, unsigned char t, const float *v) {
    (void)t;
    set_uniform(l, v, 2, n, 2);
}
static void s_glUniformMatrix3fv(int l, int n, unsigned char t, const float *v) {
    (void)t;
    set_uniform(l, v, 3, n, 3);
}
static void s_glUniformMatrix4fv(int l, int n, unsigned char t, const float *v) {
    (void)t;
    set_uniform(l, v, 4, n, 4);
}

/* ---- fixed state ---- */
static void s_glBlendFunc(unsigned a, unsigned b) {
    G.blend_src = (int)a;
    G.blend_dst = (int)b;
    LOGV("blendFunc(0x%x,0x%x)\n", a, b);
}
static void s_glBlendFuncSeparate(unsigned a, unsigned b, unsigned c, unsigned d) {
    (void)c; (void)d;
    s_glBlendFunc(a, b);
}
static void s_glClearStencil(int v) { (void)v; }
SF static void s_glLineWidth(float w) { (void)w; }
static void s_glScissor(int x, int y, int w, int h) {
    int v[4] = { x, y, w, h };
    memcpy(G.sc, v, sizeof(v));
}
static void s_glValidateProgram(unsigned p) { (void)p; }
static void s_glClear(unsigned m) {
    LOGV("clear 0x%x (%.2f %.2f %.2f) fbo=%u, %d queued\n", m, (double)G.clear[0], (double)G.clear[1], (double)G.clear[2], G.fbo, G.ntris);
    G.clears++;
    const RTex *t = target();
    if (!(m & 0x4000) || !t->rgb || unseen()) return;
    G.ntris = G.nstates = 0; /* everything queued would be erased */
    uint16_t c = (uint16_t)((unsigned)(G.clear[0] * 31.0f + 0.5f) << 11 |
                            (unsigned)(G.clear[1] * 63.0f + 0.5f) << 5 | (unsigned)(G.clear[2] * 31.0f + 0.5f));
    for (size_t i = 0, n = (size_t)t->w * (size_t)t->h; i < n; i++) t->rgb[i] = c;
}
SF static void s_glClearColor(float r, float g, float b, float a) {
    G.clear[3] = a;
    G.clear[0] = fminf(1, fmaxf(0, r));
    G.clear[1] = fminf(1, fmaxf(0, g));
    G.clear[2] = fminf(1, fmaxf(0, b));
}
SF static void s_glClearDepthf(float d) { (void)d; }
static void s_glCullFace(unsigned m) { (void)m; }
static void s_glDepthFunc(unsigned m) { (void)m; }
static void s_glDepthMask(unsigned char m) { (void)m; }
static void s_glFrontFace(unsigned m) { (void)m; }
static void s_glEnable(unsigned c) {
    if (c == GL_BLEND_) G.blend = 1;
    if (c == GL_SCISSOR_TEST_) G.scissor = 1;
    LOGV("enable 0x%x\n", c);
}
static void s_glDisable(unsigned c) {
    if (c == GL_BLEND_) G.blend = 0;
    if (c == GL_SCISSOR_TEST_) G.scissor = 0;
}
static unsigned char s_glIsEnabled(unsigned c) {
    return (unsigned char)(c == GL_BLEND_ ? G.blend : c == GL_SCISSOR_TEST_ ? G.scissor : 0);
}
static void s_glHint(unsigned t, unsigned m) { (void)t; (void)m; }
static unsigned s_glGetError(void) { return 0; }
static void s_glViewport(int x, int y, int w, int h) {
    int v[4] = { x, y, w, h };
    memcpy(G.vp, v, sizeof(v));
    LOGV("viewport(%d,%d,%d,%d)\n", x, y, w, h);
}
static void s_glReadPixels(int x, int y, int w, int h, unsigned f, unsigned t, void *px) {
    (void)x; (void)y; (void)f;
    if (px && w > 0 && h > 0) memset(px, 0, (size_t)w * (size_t)h * (t == GL_UBYTE_ ? 4U : 2U));
}
static void s_glGetIntegerv(unsigned p, int *out) {
    switch (p) {
        case 0x0D33: case 0x84E8: *out = 2048; break;          /* MAX_TEXTURE_SIZE, MAX_RENDERBUFFER_SIZE */
        case 0x8CA7: *out = 0; break;                          /* RENDERBUFFER_BINDING */
        case 0x8869: *out = MAX_ATTRIBS; break;                /* MAX_VERTEX_ATTRIBS */
        case 0x8DFB: *out = 128; break;                        /* MAX_VERTEX_UNIFORM_VECTORS */
        case 0x8DFD: *out = 64; break;                         /* MAX_FRAGMENT_UNIFORM_VECTORS */
        case 0x8DFC: *out = 8; break;                          /* MAX_VARYING_VECTORS */
        case 0x8872: case 0x8B4D: *out = 8; break;             /* texture units */
        case 0x8CA6: *out = (int)G.fbo; break;                 /* FRAMEBUFFER_BINDING */
        case 0x80C9: case 0x80CB: *out = G.blend_src; break;   /* BLEND_SRC_RGB, _ALPHA: read to restore it */
        case 0x80C8: case 0x80CA: *out = G.blend_dst; break;   /* BLEND_DST_RGB, _ALPHA */
        case 0x0BA2: memcpy(out, G.vp, sizeof(G.vp)); break;
        default:
            fprintf(stderr, "[gles2] glGetIntegerv(0x%x) -> 0\n", p);
            *out = 0;
            break;
    }
}
static void s_glGetFloatv(unsigned p, float *out) {
    if (p == 0x0C22) { /* COLOR_CLEAR_VALUE */
        memcpy(out, G.clear, sizeof(G.clear));
        return;
    }
    fprintf(stderr, "[gles2] glGetFloatv(0x%x) -> 0\n", p);
    *out = 0;
}
static const char *s_glGetString(unsigned n) {
    switch (n) {
        case 0x1F00: return "Miyoo";
        case 0x1F01: return "Software";
        case 0x1F02: return "OpenGL ES 2.0";
        case 0x8B8C: return "OpenGL ES GLSL ES 1.00";
        default: return "";
    }
}

/* ---- drawing ---- */
static void s_glEnableVertexAttribArray(unsigned i) { if (i < MAX_ATTRIBS) G.attr[i].enabled = 1; }
static void s_glDisableVertexAttribArray(unsigned i) { if (i < MAX_ATTRIBS) G.attr[i].enabled = 0; }
static void s_glVertexAttribPointer(unsigned i, int size, unsigned type, unsigned char norm,
                                    int stride, const void *ptr) {
    if (i >= MAX_ATTRIBS) return;
    Attrib *a = &G.attr[i];
    a->size = size;
    a->type = type;
    a->normalized = norm;
    a->stride = stride;
    a->ptr = ptr;
    a->buffer = G.ab;
}

static int fetch(const Attrib *a, unsigned idx, float out[4]) {
    int ts = a->type == GL_FLOAT_ ? 4 : (a->type == GL_SHORT_ || a->type == GL_USHORT_) ? 2 : 1;
    size_t stride = a->stride ? (size_t)a->stride : (size_t)(ts * a->size);
    size_t off = stride * idx;
    const uint8_t *p = a->ptr;
    if (a->buffer) {
        const Buffer *b = &G.buf[a->buffer < MAX_OBJ ? a->buffer : 0];
        off += (size_t)(uintptr_t)a->ptr;
        if (off + (size_t)(ts * a->size) > b->size) return 0;
        p = b->data;
    }
    if (!p) return 0;
    p += off;
    out[0] = out[1] = out[2] = 0;
    out[3] = 1;
    for (int i = 0; i < a->size && i < 4; i++) {
        switch (a->type) {
            case GL_FLOAT_: memcpy(&out[i], p + i * 4, 4); break;
            case GL_SHORT_: { int16_t v; memcpy(&v, p + i * 2, 2); out[i] = v; break; }
            case GL_USHORT_: { uint16_t v; memcpy(&v, p + i * 2, 2); out[i] = v; break; }
            case GL_BYTE_: out[i] = (int8_t)p[i]; break;
            default: out[i] = p[i]; break;
        }
    }
    if (a->normalized && a->type != GL_FLOAT_) {
        float k = a->type == GL_UBYTE_ ? 1 / 255.0f : a->type == GL_BYTE_ ? 1 / 127.0f :
                  a->type == GL_USHORT_ ? 1 / 65535.0f : 1 / 32767.0f;
        for (int i = 0; i < a->size && i < 4; i++) out[i] *= k;
    }
    return 1;
}

static void mul(const float *m, const float *v, float *o) {
    for (int r = 0; r < 4; r++)
        o[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
}

/* r: x, y, w, h. OpenGL counts rows from the bottom, the screen from the top. */
static void clip_to(RState *s, const int *r, int height) {
    int y = G.fbo ? r[1] : height - r[1] - r[3];
    int c[4] = { r[0], y, r[0] + r[2], y + r[3] };
    for (int i = 0; i < 2; i++) {
        if (c[i] > s->clip[i]) s->clip[i] = c[i];
        if (c[2 + i] < s->clip[2 + i]) s->clip[2 + i] = c[2 + i];
    }
}
/* Fills the rasterizer state for the current program; 0 if it cannot draw. */
static int make_state(const Program *p, const RTex *dst, RState *s, Texture **tex, int second) {
    *tex = NULL;
    memset(s, 0, sizeof(*s));
    s->clip[2] = dst->w;
    s->clip[3] = dst->h;
    if (G.scissor) clip_to(s, G.sc, dst->h);
    if (s->clip[0] >= s->clip[2] || s->clip[1] >= s->clip[3]) return 0;
    int by_alpha = 0;
    s->blend = R_OPAQUE;
    if (G.blend && !(G.blend_src == GL_ONE_ && G.blend_dst == 0)) {
        by_alpha = G.blend_src == GL_SRC_ALPHA_;
        s->blend = G.blend_dst == GL_ONE_MINUS_SRC_ALPHA_ ? R_ALPHA : R_ADD;
        if ((!by_alpha && G.blend_src != GL_ONE_ && G.blend_src != GL_DST_ALPHA_) || (s->blend == R_ADD && G.blend_dst != GL_ONE_)) {
            static int warned;
            if (warned++ < 5) fprintf(stderr, "[gles2] WARN: blendFunc 0x%x 0x%x not supported\n", G.blend_src, G.blend_dst);
        }
    }
    s->by_alpha = (uint8_t)by_alpha;
    if (p->untextured) return 1;
    const float *unit = p->known[second ? U_ALT : U_TEXTURE];
    unsigned id = G.bound[unit ? (unsigned)unit[0] & 7U : 0];
    Texture *t = &G.tex[id < MAX_OBJ ? id : 0];
    *tex = t;
    s->tex = t->r;
    if (!s->tex.rgb && !s->tex.a) return 0;
    if (!s->tex.rgb) s->by_alpha = 1; /* white with a coverage: already multiplied by it */
    s->straight = by_alpha && s->tex.rgb && s->tex.a;
    s->repeat_s = !t->clamp_s;
    s->repeat_t = !t->clamp_t;
    s->fx = (uint8_t)p->fx;
    if (p->known[U_ANGLE]) s->angle = p->known[U_ANGLE][0];
    if (second && s->blend == R_OPAQUE) s->blend = R_ALPHA;
    return 1;
}

static int attrib(const Program *p, int which) {
    int i = p->at[which];
    return i >= 0 && G.attr[i].enabled ? i : -1;
}

/* The ground's vertex shaders. v: position, t: texture coordinates. */
static void bend(const Program *p, float *v, float *t, RVert *o) {
    static const float none[4] = { 0, 0, 1, 1 };
#define UNI(u) (p->known[u] ? p->known[u] : none)
    const float *lamp = UNI(U_LIGHT);
    float z = v[2], add, x = v[0], y = v[1];
    v[2] = 0;
    v[3] = 1;
    if (p->vs == VS_DEEP || p->vs == VS_CEILING) {
        add = (y - UNI(U_BOTTOM)[0]) * z;
        add = p->vs == VS_DEEP ? fmaxf(add, 0) : fminf(add, 0);
        v[1] = y - add;
        if (p->uvs == UV_JSON) t[1] = 0.1f * (t[1] - z * add);
        else t[1] -= add / 10;
        if (p->uvs == UV_BOG) {
            t[0] *= 2;
            t[1] *= -2;
        }
        o->d = fabsf(add) / 20;
        o->e[1] = lamp[1] - v[1];
    } else {
        float scale = UNI(U_SCALE)[0] ? UNI(U_SCALE)[0] : 1, k = p->vs == VS_EDGE ? z : 1 - z;
        v[1] = y + scale * (0.4f - 1.1f * k) + UNI(U_HEIGHT)[0];
        t[0] *= (p->vs == VS_EDGE_TOP ? 0.5f : UNI(U_WIDTH)[0]) / scale;
        t[1] = z;
        o->e[1] = lamp[1] - y + z - 0.3f;
    }
    o->e[0] = lamp[0] - x;
#undef UNI
}

/* second: the other texture of a crossfade, over the first with this opacity. */
static void draw_once(unsigned mode, int first, int count, unsigned itype, const void *indices, float second) {
    Program *p = prog(G.cur);
    if (!p || count < 1 || p->liquid) return;
    if (mode < GL_TRIANGLES_ || mode > GL_TRIANGLE_FAN_) {
        static unsigned warned;
        if (!(warned & 1U << (mode & 7))) fprintf(stderr, "[gles2] WARN: lines or points (mode %u) not drawn\n", mode);
        warned |= 1U << (mode & 7);
        return;
    }
    p->draws++;
    if (unseen()) return;
    const RTex *dst = target();
    RState st;
    Texture *tex;
    int lp = attrib(p, A_POS), lt = attrib(p, A_UV), lc = attrib(p, A_COLOUR);
    if (lp < 0 || !dst->rgb || !make_state(p, dst, &st, &tex, second > 0)) return;

    const uint8_t *ib = indices;
    size_t isz = itype == GL_UINT_ ? 4 : itype == GL_USHORT_ ? 2 : 1;
    if (itype && G.eb) {
        const Buffer *b = &G.buf[G.eb < MAX_OBJ ? G.eb : 0];
        size_t off = (size_t)(uintptr_t)indices;
        if (off + (size_t)count * isz > b->size) return;
        ib = b->data + off;
    }
    if (itype && !ib) return;

    const float *m = p->known[U_MVP], *dc = p->known[U_COLOUR];
    if (!m) return;
    /* textures are stored bottom row first, the screen top row first */
    float full_w = G.fbo ? (float)G.tex[G.fbo_tex[G.fbo]].w : (float)G.w;
    float full_h = G.fbo ? (float)G.tex[G.fbo_tex[G.fbo]].h : (float)G.h;
    float kx = (float)dst->w / full_w, ky = (float)dst->h / full_h;

    if (G.nstates == MAX_STATES) flush();
    G.states[G.nstates++] = st;
    RVert h[3];
    int ok[3] = { 0, 0, 0 };
    for (int i = 0; i < count; i++) {
        unsigned idx = (unsigned)(first + i);
        if (itype == GL_USHORT_) { uint16_t v; memcpy(&v, ib + i * 2, 2); idx = v; }
        else if (itype == GL_UINT_) memcpy(&idx, ib + i * 4, 4);
        else if (itype) idx = ib[i];

        int slot = mode == GL_TRIANGLE_FAN_ ? (i == 0 ? 0 : 1 + (i - 1) % 2) : i % 3;
        RVert *o = &h[slot];
        float v[4], t[4], uv[4] = { 0, 0, 0, 1 }, col[4] = { 1, 1, 1, 1 };
        int good = fetch(&G.attr[lp], idx, v);
        if (lt >= 0) fetch(&G.attr[lt], idx, uv);
        if (lc >= 0) fetch(&G.attr[lc], idx, col);
        if (dc) for (int j = 0; j < 4; j++) col[j] *= dc[j];
        if (p->black) col[0] = col[1] = col[2] = 0;
        if (second > 0) {
            for (int j = 0; j < 4; j++) col[j] *= st.by_alpha && j < 3 ? 1 : second;
        }
        if (p->fx == FX_RECOLOUR) {
            float r = col[0], g = col[1], b = col[2];
            col[1] = 0.75f * (-0.168f * r - 0.331f * g + 0.5f * b);
            col[2] = 0.75f * (0.5f * r - 0.419f * g - 0.081f * b);
        }
        o->d = 0;
        if (good) {
            if (p->vs != VS_PLAIN) bend(p, v, uv, o);
            mul(m, v, t);
            if (t[3] <= 0 || !isfinite(t[0]) || !isfinite(t[1])) {
                good = 0;
            } else {
                o->x = ((t[0] / t[3] * 0.5f + 0.5f) * (float)G.vp[2] + (float)G.vp[0]) * kx;
                float y = (t[1] / t[3] * 0.5f + 0.5f) * (float)G.vp[3] + (float)G.vp[1];
                o->y = (G.fbo ? y : full_h - y) * ky;
                o->u = uv[0];
                o->v = uv[1];
                memcpy(o->c, col, sizeof(col));
            }
        }
        ok[slot] = good;
        if (mode == GL_TRIANGLES_ ? slot != 2 : i < 2) continue;
        G.tris_drawn++;
        if (!ok[0] || !ok[1] || !ok[2]) continue;
        float ymin = fminf(h[0].y, fminf(h[1].y, h[2].y)), ymax = fmaxf(h[0].y, fmaxf(h[1].y, h[2].y));
        float xmin = fminf(h[0].x, fminf(h[1].x, h[2].x)), xmax = fmaxf(h[0].x, fmaxf(h[1].x, h[2].x));
        if (ymax <= 0 || xmax <= 0 || ymin >= (float)dst->h || xmin >= (float)dst->w) continue;
        if (h[0].c[3] <= 0 && h[1].c[3] <= 0 && h[2].c[3] <= 0 && st.blend != R_OPAQUE) continue;
        if (G.ntris == MAX_TRIS) {
            flush();
            G.states[G.nstates++] = st;
        }
        if (tex) { /* once per draw call: all its triangles have the same scale */
            G.states[G.nstates - 1].tex = st.tex = *right_size(tex, h);
            tex = NULL;
        }
        RTri *q = &G.tris[G.ntris++];
        memcpy(q->v, h, sizeof(h));
        q->state = G.nstates - 1;
    }
    LOGV("draw prog=%u fx=%d mode=%u n=%d id=%u tex=%dx%d blend=%d last=(%.1f,%.1f uv %.3f,%.3f rgba %.2f,%.2f,%.2f,%.2f)\n",
         G.cur, p->fx, mode, count, G.bound[0], st.tex.w, st.tex.h, st.blend, (double)h[0].x, (double)h[0].y,
         (double)h[0].u, (double)h[0].v, (double)h[0].c[0], (double)h[0].c[1], (double)h[0].c[2],
         (double)h[0].c[3]);
}
static void draw(unsigned mode, int first, int count, unsigned itype, const void *indices) {
    G.draws++;
    const Program *p = prog(G.cur);
    float fade = p && p->known[U_ALT] && p->known[U_FADE] ? p->known[U_FADE][0] : 0;
    if (fade < 0.996f) draw_once(mode, first, count, itype, indices, 0);
    if (fade > 0.004f) draw_once(mode, first, count, itype, indices, fminf(fade, 1));
}
static void s_glDrawArrays(unsigned m, int first, int n) { draw(m, first, n, 0, NULL); }
static void s_glDrawElements(unsigned m, int n, unsigned t, const void *i) { draw(m, 0, n, t, i); }

#define E(n) { #n, (void *)s_##n }
static const struct { const char *name; void *addr; } g_syms[] = {
    E(glActiveTexture), E(glAttachShader), E(glBindAttribLocation), E(glBindBuffer),
    E(glBindFramebuffer), E(glBindRenderbuffer), E(glBindTexture), E(glBlendFuncSeparate),
    E(glBlendFunc), E(glClearStencil), E(glGetFloatv), E(glLineWidth), E(glScissor), E(glUniform2f), E(glValidateProgram),
    E(glBufferData), E(glBufferSubData), E(glCheckFramebufferStatus), E(glClear), E(glClearColor),
    E(glClearDepthf), E(glCompileShader), E(glCompressedTexImage2D), E(glCreateProgram),
    E(glCreateShader), E(glCullFace), E(glDeleteBuffers), E(glDeleteFramebuffers),
    E(glDeleteProgram), E(glDeleteRenderbuffers), E(glDeleteShader), E(glDeleteTextures),
    E(glDepthFunc), E(glDepthMask), E(glDisable), E(glDisableVertexAttribArray), E(glDrawArrays),
    E(glDrawElements), E(glEnable), E(glEnableVertexAttribArray), E(glFramebufferRenderbuffer),
    E(glFramebufferTexture2D), E(glFrontFace), E(glGenBuffers), E(glGenFramebuffers),
    E(glGenRenderbuffers), E(glGenTextures), E(glGenerateMipmap), E(glGetAttribLocation),
    E(glGetError), E(glGetIntegerv), E(glGetProgramInfoLog),
    E(glGetProgramiv), E(glGetShaderInfoLog), E(glGetShaderPrecisionFormat), E(glGetShaderiv),
    E(glGetString), E(glGetUniformLocation), E(glLinkProgram),
    E(glPixelStorei), E(glReadPixels), E(glRenderbufferStorage), E(glShaderSource), E(glTexImage2D),
    E(glTexSubImage2D), E(glTexParameterf), E(glTexParameteri), E(glUniform1f), E(glUniform1fv), E(glUniform1i),
    E(glUniform2fv), E(glUniform3f), E(glUniform3fv), E(glUniform4f), E(glUniform4fv),
    E(glUniformMatrix3fv), E(glUniformMatrix4fv), E(glUseProgram), E(glVertexAttribPointer),
    E(glViewport), E(glHint), E(glIsEnabled), E(glUniformMatrix2fv),
};

void *gles2_resolve_symbol(const char *name) {
    for (size_t i = 0; i < sizeof(g_syms) / sizeof(g_syms[0]); i++)
        if (strcmp(g_syms[i].name, name) == 0) return g_syms[i].addr;
    return NULL;
}
