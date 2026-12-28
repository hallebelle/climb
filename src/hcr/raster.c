#include "hcr/raster.h"

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define MAX_W 1024
#define BANDS 8
#define SMOOTH_MAX 60000 /* bigger sprites are drawn with the nearest texel */

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int unit8(float f) { return f <= 0 ? 0 : f >= 1 ? 255 : (int)(f * 255.0f + 0.5f); }

static inline uint16_t pack(int r, int g, int b) {
    return (uint16_t)((r >> 3) << 11 | (g >> 2) << 5 | b >> 3);
}

/* ---- blending: dst = src * k + dst * (1 - alpha * k.a) ---- */
static inline uint8x8_t mul255(uint8x8_t a, uint8x8_t b) {
    uint16x8_t p = vmull_u8(a, b);
    return vraddhn_u16(p, vrshrq_n_u16(p, 8));
}
static inline uint8x8x3_t unpack8(uint16x8_t c) {
    uint8x8x3_t o;
    o.val[0] = vshrn_n_u16(c, 8);
    o.val[0] = vsri_n_u8(o.val[0], o.val[0], 5);
    o.val[1] = vshrn_n_u16(c, 3);
    o.val[1] = vsri_n_u8(o.val[1], o.val[1], 6);
    o.val[2] = vmovn_u16(vshlq_n_u16(c, 3));
    o.val[2] = vsri_n_u8(o.val[2], o.val[2], 5);
    return o;
}
static inline uint16x8_t pack8(uint8x8x3_t c) {
    uint16x8_t o = vshll_n_u8(c.val[0], 8);
    o = vsriq_n_u16(o, vshll_n_u8(c.val[1], 8), 5);
    return vsriq_n_u16(o, vshll_n_u8(c.val[2], 8), 11);
}

/* c NULL: the source is white times its coverage a. straight: the colours still
 * have to be multiplied by a. */
static inline void blend8(uint16_t *d, const uint16_t *c, const uint8_t *a, uint8x8x4_t k,
                          int white, int blend, int straight) {
    uint8x8_t al = a ? vld1_u8(a) : vdup_n_u8(255);
    uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(al), 0);
    if (bits == 0 && blend != R_OPAQUE) return;
    uint8x8x3_t s;
    if (c) {
        uint16x8_t src = vld1q_u16(c);
        if (white && blend != R_ADD && (blend == R_OPAQUE || bits == ~0ULL)) {
            vst1q_u16(d, src);
            return;
        }
        s = unpack8(src);
        if (straight) for (int j = 0; j < 3; j++) s.val[j] = mul255(s.val[j], al);
    } else {
        s.val[0] = s.val[1] = s.val[2] = al;
    }
    if (!white) {
        s.val[0] = mul255(s.val[0], k.val[0]);
        s.val[1] = mul255(s.val[1], k.val[1]);
        s.val[2] = mul255(s.val[2], k.val[2]);
        al = mul255(al, k.val[3]);
    }
    if (blend != R_OPAQUE) {
        uint8x8x3_t t = unpack8(vld1q_u16(d));
        if (blend == R_ALPHA) {
            uint8x8_t inv = vmvn_u8(al);
            t.val[0] = mul255(t.val[0], inv);
            t.val[1] = mul255(t.val[1], inv);
            t.val[2] = mul255(t.val[2], inv);
        }
        s.val[0] = vqadd_u8(s.val[0], t.val[0]);
        s.val[1] = vqadd_u8(s.val[1], t.val[1]);
        s.val[2] = vqadd_u8(s.val[2], t.val[2]);
    }
    vst1q_u16(d, pack8(s));
}

static void blend_span(uint16_t *d, const uint16_t *c, const uint8_t *a, int n, const uint8_t k[4],
                       int blend, int straight) {
    if (k[3] == 0 && blend != R_OPAQUE) return;
    int white = (k[0] & k[1] & k[2] & k[3]) == 255;
    if (white && c && (blend == R_OPAQUE || (!a && blend == R_ALPHA))) {
        memcpy(d, c, (size_t)n * 2);
        return;
    }
    uint8x8x4_t kv = { { vdup_n_u8(k[0]), vdup_n_u8(k[1]), vdup_n_u8(k[2]), vdup_n_u8(k[3]) } };
    int i = 0;
    for (; i + 8 <= n; i += 8) blend8(d + i, c ? c + i : NULL, a ? a + i : NULL, kv, white, blend, straight);
    if (i < n) {
        uint16_t td[8] = { 0 }, tc[8] = { 0 };
        uint8_t ta[8] = { 0 };
        size_t m = (size_t)(n - i);
        memcpy(td, d + i, m * 2);
        if (c) memcpy(tc, c + i, m * 2);
        if (a) memcpy(ta, a + i, m);
        blend8(td, c ? tc : NULL, a ? ta : NULL, kv, white, blend, straight);
        memcpy(d + i, td, m * 2);
    }
}

/* ---- texture fetch: u, v in 16.16 texels ---- */
static inline int wrap(int t, int size, int repeat) {
    if ((unsigned)t < (unsigned)size) return t;
    if (!repeat) return t < 0 ? 0 : size - 1;
    if ((size & (size - 1)) == 0) return t & (size - 1);
    t %= size;
    return t < 0 ? t + size : t;
}
static inline size_t texel(const RState *s, int u, int v) {
    return (size_t)wrap(v >> 16, s->tex.h, s->repeat_t) * (size_t)s->tex.w +
           (size_t)wrap(u >> 16, s->tex.w, s->repeat_s);
}

static void fetch(const RState *s, int u, int v, int du, int dv, int n, uint16_t *cb, uint8_t *ab,
                  const uint16_t **c, const uint8_t **a) {
    const RTex *t = &s->tex;
    int64_t ue = (int64_t)u + (int64_t)du * (n - 1), ve = (int64_t)v + (int64_t)dv * (n - 1);
    int inside = u >= 0 && ue >= 0 && v >= 0 && ve >= 0 && (u >> 16) < t->w && (ue >> 16) < t->w &&
                 (v >> 16) < t->h && (ve >> 16) < t->h;
    *c = cb;
    *a = t->a ? ab : NULL;
    if (!t->rgb) {
        for (int i = 0; i < n; i++, u += du, v += dv) {
            ab[i] = t->a[texel(s, u, v)];
            cb[i] = pack(ab[i], ab[i], ab[i]);
        }
        return;
    }
    if (inside && dv == 0) {
        size_t row = (size_t)(v >> 16) * (size_t)t->w;
        const uint16_t *rc = t->rgb + row;
        const uint8_t *ra = t->a ? t->a + row : NULL;
        if (du == 65536) {
            *c = rc + (u >> 16);
            if (ra) *a = ra + (u >> 16);
            return;
        }
        if (ra) for (int i = 0, x = u; i < n; i++, x += du) ab[i] = ra[x >> 16];
        for (int i = 0, x = u; i < n; i++, x += du) cb[i] = rc[x >> 16];
    } else if (inside) {
        for (int i = 0; i < n; i++, u += du, v += dv) {
            size_t o = (size_t)(v >> 16) * (size_t)t->w + (size_t)(u >> 16);
            cb[i] = t->rgb[o];
            if (t->a) ab[i] = t->a[o];
        }
    } else if (s->repeat_s && s->repeat_t && !(t->w & (t->w - 1)) && !(t->h & (t->h - 1))) {
        int mu = t->w - 1, mv = t->h - 1;
        if (dv == 0) {
            size_t row = (size_t)(v >> 16 & mv) * (size_t)t->w;
            const uint16_t *rc = t->rgb + row;
            const uint8_t *ra = t->a ? t->a + row : NULL;
            if (ra) for (int i = 0, x = u; i < n; i++, x += du) ab[i] = ra[x >> 16 & mu];
            for (int i = 0; i < n; i++, u += du) cb[i] = rc[u >> 16 & mu];
            return;
        }
        for (int i = 0; i < n; i++, u += du, v += dv) {
            size_t o = (size_t)(v >> 16 & mv) * (size_t)t->w + (size_t)(u >> 16 & mu);
            cb[i] = t->rgb[o];
            if (t->a) ab[i] = t->a[o];
        }
    } else {
        for (int i = 0; i < n; i++, u += du, v += dv) {
            size_t o = texel(s, u, v);
            cb[i] = t->rgb[o];
            if (t->a) ab[i] = t->a[o];
        }
    }
}

/* The same blending the four nearest texels, for textures with both colour and
 * alpha. The three colours are blended together, spread over 32 bits. */
#define SPREAD(p) (((uint32_t)(p) | (uint32_t)(p) << 16) & 0x07E0F81FU)
static inline uint32_t mix565(uint32_t a, uint32_t b, uint32_t f) { return (a + ((b - a) * f >> 5)) & 0x07E0F81FU; }
static void fetch_smooth(const RState *s, int u, int v, int du, int dv, int n, uint16_t *cb, uint8_t *ab) {
    const RTex *t = &s->tex;
    u -= 32768;
    v -= 32768;
    for (int i = 0; i < n; i++, u += du, v += dv) {
        int x0 = u >> 16, y0 = v >> 16, x1 = x0 + 1, y1 = y0 + 1;
        if ((unsigned)x0 >= (unsigned)(t->w - 1)) {
            x1 = wrap(x1, t->w, s->repeat_s);
            x0 = wrap(x0, t->w, s->repeat_s);
        }
        if ((unsigned)y0 >= (unsigned)(t->h - 1)) {
            y1 = wrap(y1, t->h, s->repeat_t);
            y0 = wrap(y0, t->h, s->repeat_t);
        }
        size_t r0 = (size_t)y0 * (size_t)t->w, r1 = (size_t)y1 * (size_t)t->w;
        const uint8_t *a0 = t->a + r0, *a1 = t->a + r1;
        int a00 = a0[x0], a01 = a0[x1], a10 = a1[x0], a11 = a1[x1];
        if (!(a00 | a01 | a10 | a11)) {
            cb[i] = 0;
            ab[i] = 0;
            continue;
        }
        int fx = u >> 11 & 31, fy = v >> 11 & 31;
        int top = (a00 << 5) + (a01 - a00) * fx, low = (a10 << 5) + (a11 - a10) * fx;
        ab[i] = (uint8_t)(((top << 5) + (low - top) * fy + 512) >> 10);
        const uint16_t *c0 = t->rgb + r0, *c1 = t->rgb + r1;
        uint32_t c = mix565(mix565(SPREAD(c0[x0]), SPREAD(c0[x1]), (uint32_t)fx),
                            mix565(SPREAD(c1[x0]), SPREAD(c1[x1]), (uint32_t)fx), (uint32_t)fy);
        cb[i] = (uint16_t)(c | c >> 16);
    }
}

/* The ground: brightness depends on the depth below the surface (the game's
 * terrain.fsh and terrain_top.fsh), up to 1.76. */
static inline float ground_light(float d) {
    return (0.7f + fminf(1, fmaxf(0, d * 12)) * 0.4f) * fmaxf(0, 1.6f - d * 0.7f);
}
static inline float ceiling_light(float d) { return fmaxf(1.75f - d * 0.5f, 0.75f); }

static inline float sign(float x) { return x > 0 ? 1.0f : x < 0 ? -1.0f : 0.0f; }
/* terrain_night.fsh: a cone of light from (0, 0), `dx`, `dy` away. */
static float night_light(float dx, float dy, float aim) {
    const float right = 1.570796f;
    float xx = dx * dx, yy = dy * dy, xy = dx * dy, a;
    if (xx > yy) a = -xy / (xx + 0.28088f * yy) + right * sign(dx);
    else a = right * (sign(dx) - sign(xy)) + xy / (yy + 0.28088f * xx + 1e-9f);
    float light = 1 - fminf(0.6f, 0.004f * (xx + yy));
    light *= fminf(1, fmaxf(0, (0.7f - fabsf(-a - right - aim)) / 0.3f));
    light *= fminf(1, fmaxf(0, (370 - xx - yy) / 170));
    return fmaxf(0.1f, light);
}
static void shade_night(const uint16_t *c, uint16_t *o, float x, float dx, float y, float dy, float aim, int n) {
    for (int i = 0; i < n; i += 8, x += dx * 8, y += dy * 8) {
        uint8x8_t k = vdup_n_u8((uint8_t)(night_light(x + dx * 3.5f, y + dy * 3.5f, aim) * 128.0f));
        uint8x8x3_t s = unpack8(vld1q_u16(c + i));
        for (int j = 0; j < 3; j++) s.val[j] = vqrshrn_n_u16(vmull_u8(s.val[j], k), 7);
        vst1q_u16(o + i, pack8(s));
    }
}
/* colorize.fsh: keeps the brightness, takes the hue (u, v) from the vertices. */
static void recolour(const uint16_t *c, uint16_t *o, const float *hue, int n) {
    int r = (int)(1.402f * hue[2] * 255), g = (int)((-0.344f * hue[1] - 0.714f * hue[2]) * 255), b = (int)(1.772f * hue[1] * 255);
    for (int i = 0; i < n; i++) {
        int p = c[i], y = ((p >> 11) * 8 * 77 + (p >> 5 & 63) * 4 * 150 + (p & 31) * 8 * 29) >> 8;
        o[i] = pack(imin(255, imax(0, y + r)), imin(255, imax(0, y + g)), imin(255, imax(0, y + b)));
    }
}
/* The light (128: full) for depths in steps of 1/128, by raster_init. */
#define LIGHTS 512
static uint8_t g_light[2][LIGHTS];
static inline uint8_t light_at(const uint8_t *table, int d) { return table[d < 0 ? 0 : d >= LIGHTS << 9 ? LIGHTS - 1 : d >> 9]; }
/* `t` is the depth, `dt` its change per pixel. */
static void shade(const uint16_t *c, uint16_t *o, float t, float dt, int n, int fx) {
    int d = (int)((t + dt * 3.5f) * 65536.0f), step = (int)(dt * 8 * 65536.0f);
    for (int i = 0; i < n; i += 8, d += step) {
        uint8x8_t k = vdup_n_u8(light_at(g_light[fx == FX_TOP], d));
        uint8x8x3_t s = unpack8(vld1q_u16(c + i));
        for (int j = 0; j < 3; j++) s.val[j] = vqrshrn_n_u16(vmull_u8(s.val[j], k), 7);
        vst1q_u16(o + i, pack8(s));
    }
}

typedef struct { float dx, dy, at; } Plane;
static Plane plane(const RVert *v, float inv, float f0, float f1, float f2) {
    float x1 = v[1].x - v[0].x, y1 = v[1].y - v[0].y, x2 = v[2].x - v[0].x, y2 = v[2].y - v[0].y;
    Plane p;
    p.dx = ((f1 - f0) * y2 - (f2 - f0) * y1) * inv;
    p.dy = ((f2 - f0) * x1 - (f1 - f0) * x2) * inv;
    p.at = f0 - p.dx * v[0].x - p.dy * v[0].y;
    return p;
}

/* The factors for the blender. by_alpha: the blend function multiplies by alpha. */
static void factors(const float c[4], int by_alpha, uint8_t k[4]) {
    float a = fmaxf(0, fminf(1, c[3])), m = by_alpha ? a : 1;
    for (int j = 0; j < 3; j++) k[j] = (uint8_t)unit8(fmaxf(0, fminf(1, c[j])) * m);
    k[3] = (uint8_t)unit8(a);
}

static unsigned long draw_tri(const RTex *dst, const RState *s, const RTri *t, int y0, int y1) {
    const RVert *v = t->v, *a = &v[0], *b = &v[1], *c = &v[2], *q;
    if (a->y > b->y) { q = a; a = b; b = q; }
    if (b->y > c->y) { q = b; b = c; c = q; }
    if (a->y > b->y) { q = a; a = b; b = q; }
    y0 = imax(y0, s->clip[1]);
    y1 = imin(y1, s->clip[3]);
    int top = imax(y0, (int)ceilf(fmaxf(a->y, -1.0f) - 0.5f));
    int bot = imin(y1, (int)ceilf(fminf(c->y, 32000.0f) - 0.5f));
    if (top >= bot) return 0;
    float det = (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
    if (fabsf(det) < 1e-6f) return 0;
    float inv = 1.0f / det;

    Plane pu = { 0, 0, 0 }, pv = { 0, 0, 0 }, pd = { 0, 0, 0 }, pe = { 0, 0, 0 }, pc[4];
    int textured = s->tex.rgb || s->tex.a;
    if (textured) {
        float w = (float)s->tex.w, h = (float)s->tex.h;
        pu = plane(v, inv, v[0].u * w, v[1].u * w, v[2].u * w);
        pv = plane(v, inv, v[0].v * h, v[1].v * h, v[2].v * h);
    }
    /* snap away rounding noise, so that sprites take the straight-copy path */
    int du = (int)lrintf(pu.dx * 65536.0f), dv = (int)lrintf(pv.dx * 65536.0f);
    if (du > 65536 - 64 && du < 65536 + 64) du = 65536;
    if (dv > -64 && dv < 64) dv = 0;

    int varying = memcmp(v[0].c, v[1].c, sizeof(v[0].c)) != 0 ||
                  memcmp(v[0].c, v[2].c, sizeof(v[0].c)) != 0;
    if (varying)
        for (int j = 0; j < 4; j++) pc[j] = plane(v, inv, v[0].c[j], v[1].c[j], v[2].c[j]);
    uint8_t k[4];
    factors(v[0].c, s->by_alpha, k);
    int fx = textured && s->tex.rgb ? s->fx : FX_NONE;
    if (fx == FX_DEPTH || fx == FX_TOP) pd = plane(v, inv, v[0].d, v[1].d, v[2].d);
    if (fx == FX_NIGHT) {
        pd = plane(v, inv, v[0].e[0], v[1].e[0], v[2].e[0]);
        pe = plane(v, inv, v[0].e[1], v[1].e[1], v[2].e[1]);
    }
    if (fx == FX_RECOLOUR) {
        memset(k, 255, sizeof(k));
        varying = 0;
    }

    float long_k = (c->x - a->x) / (c->y - a->y);
    float up_k = b->y > a->y ? (b->x - a->x) / (b->y - a->y) : 0;
    float lo_k = c->y > b->y ? (c->x - b->x) / (c->y - b->y) : 0;
    uint16_t cb[MAX_W] __attribute__((aligned(16)));
    uint8_t ab[MAX_W] __attribute__((aligned(16)));
    if (!textured) memset(cb, 0xFF, (size_t)dst->w * 2);
    unsigned long pixels = 0;

    for (int y = top; y < bot; y++) {
        float yc = (float)y + 0.5f;
        float xa = a->x + (yc - a->y) * long_k;
        float xb = yc < b->y ? a->x + (yc - a->y) * up_k : b->x + (yc - b->y) * lo_k;
        if (xa > xb) { float z = xa; xa = xb; xb = z; }
        int x0 = (int)ceilf(fminf(fmaxf(xa, (float)s->clip[0]), (float)s->clip[2]) - 0.5f);
        int x1 = (int)ceilf(fminf(fmaxf(xb, (float)s->clip[0]), (float)s->clip[2]) - 0.5f);
        int n = x1 - x0;
        if (n <= 0) continue;
        pixels += (unsigned long)n;
        uint16_t *d = dst->rgb + y * dst->w + x0;
        float xc = (float)x0 + 0.5f;
        const uint16_t *pcol = cb;
        const uint8_t *pal = NULL;
        if (textured) {
            /* the bias keeps samples that fall on a texel border stable */
            int u = (int)floorf((pu.at + pu.dx * xc + pu.dy * yc) * 65536.0f) + 256;
            int w = (int)floorf((pv.at + pv.dx * xc + pv.dy * yc) * 65536.0f) + 256;
            if (s->tex.rgb && s->tex.a && !t->coarse) {
                fetch_smooth(s, u, w, du, dv, n, cb, ab);
                pal = ab;
            } else {
                fetch(s, u, w, du, dv, n, cb, ab, &pcol, &pal);
            }
            if (fx == FX_DEPTH || fx == FX_TOP) shade(pcol, cb, pd.at + pd.dx * (float)x0 + pd.dy * yc, pd.dx, n, fx);
            if (fx == FX_NIGHT) shade_night(pcol, cb, pd.at + pd.dx * (float)x0 + pd.dy * yc, pd.dx,
                                            pe.at + pe.dx * (float)x0 + pe.dy * yc, pe.dx, s->angle, n);
            if (fx == FX_RECOLOUR) recolour(pcol, cb, v[0].c, n);
            if (fx != FX_NONE) pcol = cb;
        }
        if (!varying) {
            blend_span(d, pcol, pal, n, k, s->blend, s->straight);
            continue;
        }
        for (int i = 0; i < n; i += 8) {
            int m = imin(8, n - i);
            float col[4], xm = xc + (float)i + (float)(m - 1) * 0.5f;
            for (int j = 0; j < 4; j++) col[j] = pc[j].at + pc[j].dx * xm + pc[j].dy * yc;
            factors(col, s->by_alpha, k);
            blend_span(d + i, pcol + i, pal ? pal + i : NULL, m, k, s->blend, s->straight);
        }
    }
    return pixels;
}

/* ---- rectangles: nearly everything the game draws ---- */
static float area2(const RVert *v) {
    return fabsf((v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y));
}

/* Do the k triangles at t tile an axis-aligned rectangle with one straight
 * texture mapping, and a colour that changes at most from top to bottom? */
static int tiles_rect(const RTri *t, int k, const RState *s, RVert *tl, RVert *br) {
    float x0 = t->v[0].x, x1 = x0, y0 = t->v[0].y, y1 = y0, sum = 0;
    for (int i = 0; i < k; i++) {
        for (int c = 0; c < 3; c++) {
            const RVert *v = &t[i].v[c];
            x0 = fminf(x0, v->x); x1 = fmaxf(x1, v->x);
            y0 = fminf(y0, v->y); y1 = fmaxf(y1, v->y);
        }
        sum += area2(t[i].v);
    }
    float box = 2 * (x1 - x0) * (y1 - y0);
    if (box < 0.02f || fabsf(sum - box) > box * 1e-3f + 0.002f) return 0;
    const RVert *left = NULL, *right = NULL, *up = NULL, *low = NULL;
    for (int i = 0; i < k * 3; i++) {
        const RVert *v = &t[i / 3].v[i % 3];
        if (!left || v->x < left->x) left = v;
        if (!right || v->x > right->x) right = v;
        if (!up || v->y < up->y) up = v;
        if (!low || v->y > low->y) low = v;
    }
    int plain = memcmp(up->c, low->c, sizeof(up->c)) == 0;
    float iw = 1 / (x1 - x0), ih = 1 / (y1 - y0);
    float tu = 0.02f / (float)imax(1, s->tex.w), tv = 0.02f / (float)imax(1, s->tex.h);
    for (int i = 0; i < k * 3; i++) {
        const RVert *v = &t[i / 3].v[i % 3];
        float fx = (v->x - x0) * iw, fy = (v->y - y0) * ih;
        if (fabsf(left->u + (right->u - left->u) * fx - v->u) > tu ||
            fabsf(up->v + (low->v - up->v) * fy - v->v) > tv) return 0;
        for (int j = 0; j < 4; j++)
            if (fabsf(up->c[j] + (low->c[j] - up->c[j]) * fy - v->c[j]) > 0.004f) return 0;
    }
    tl->x = x0; tl->y = y0; tl->u = left->u; tl->v = up->v;
    br->x = x1; br->y = y1; br->u = right->u; br->v = low->v;
    memcpy(tl->c, up->c, sizeof(tl->c));
    memcpy(br->c, plain ? up->c : low->c, sizeof(br->c));
    return 1;
}

/* ---- strips of columns ----
 * The ground, the grass on it and the ceilings are strips of hundreds of narrow
 * triangles with vertical sides. They are joined into sets of pixel columns, each
 * with its first and last row and its place in the texture, and drawn row by row. */
#define MAX_COLS 24
typedef struct {
    int x0, x1, y0, y1;   /* columns and rows in use */
    int dv, flat, smooth; /* texture step per row, 16.16; flat: the same row for every column */
    int dd;               /* change per row of d, 16.16 */
    float de;             /* and of e[1] */
    int16_t top[MAX_W], bot[MAX_W];
    int32_t u[MAX_W], v[MAX_W]; /* 16.16 texels; v at row 0 */
    int32_t d[MAX_W];     /* at row 0, 16.16 */
    float e0[MAX_W], e1[MAX_W]; /* e[1] at row 0 */
    int16_t top_lo[MAX_W / 8], top_hi[MAX_W / 8], bot_lo[MAX_W / 8], bot_hi[MAX_W / 8]; /* of 8 columns */
} Cols;
static Cols g_cols[MAX_COLS];
static int g_ncols;

/* Adds a triangle; 0 if it does not fit with the ones before (nothing is changed). */
static int add_columns(const RTex *dst, Cols *c, const RTri *t, const RState *s) {
    const RVert *v = t->v, *l = &v[0], *m = &v[1], *r = &v[2], *q;
    if (l->x > m->x) { q = l; l = m; m = q; }
    if (m->x > r->x) { q = m; m = r; r = q; }
    if (l->x > m->x) { q = l; l = m; m = q; }
    int x0 = imax(s->clip[0], (int)ceilf(fmaxf(l->x, -1) - 0.5f)), x1 = imin(s->clip[2], (int)ceilf(fminf(r->x, 32000) - 0.5f));
    if (x0 >= x1) return 1; /* covers no column */
    float det = (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
    if (fabsf(det) < 1e-4f) return 1;
    float inv = 1 / det, w = (float)s->tex.w, h = (float)s->tex.h, high = (float)dst->h;
    Plane pu = plane(v, inv, v[0].u * w, v[1].u * w, v[2].u * w), pv = plane(v, inv, v[0].v * h, v[1].v * h, v[2].v * h);
    if (fabsf(pu.dy) * high > 1 || fabsf(pv.dy) > 64) return 0;
    Plane pd = { 0, 0, 0 }, pe = pd, pf = pd;
    if (s->fx == FX_DEPTH || s->fx == FX_TOP) pd = plane(v, inv, v[0].d, v[1].d, v[2].d);
    if (s->fx == FX_NIGHT) {
        pe = plane(v, inv, v[0].e[0], v[1].e[0], v[2].e[0]);
        pf = plane(v, inv, v[0].e[1], v[1].e[1], v[2].e[1]);
    }
    int fresh = c->x1 <= c->x0;
    if (!fresh) {
        float thin = r->x - l->x < 2 ? 4 : 1; /* the slopes of a sliver are not precise */
        if (fabsf(pv.dy - (float)c->dv / 65536.0f) * high > 1.5f * thin || fabsf(pd.dy - (float)c->dd / 65536.0f) * high > 0.05f * thin ||
            fabsf(pf.dy - c->de) * high > 0.5f * thin) return 0;
        if (x0 > c->x1 || x1 < c->x0) return 0;
    }
    int16_t tops[MAX_W], bots[MAX_W];
    float lk = (r->y - l->y) / (r->x - l->x), ak = m->x > l->x ? (m->y - l->y) / (m->x - l->x) : 0;
    float bk = r->x > m->x ? (r->y - m->y) / (r->x - m->x) : 0;
    for (int x = x0; x < x1; x++) {
        float xc = (float)x + 0.5f, a = l->y + (xc - l->x) * lk;
        float b = xc < m->x ? l->y + (xc - l->x) * ak : m->y + (xc - m->x) * bk;
        if (a > b) { float z = a; a = b; b = z; }
        tops[x - x0] = (int16_t)ceilf(fminf(fmaxf(a, 0), high) - 0.5f);
        bots[x - x0] = (int16_t)ceilf(fminf(fmaxf(b, 0), high) - 0.5f);
        if (!fresh && x >= c->x0 && x < c->x1 && c->bot[x] > c->top[x] && bots[x - x0] > tops[x - x0] &&
            (tops[x - x0] > c->bot[x] + 1 || bots[x - x0] < c->top[x] - 1)) return 0;
    }
    if (fresh) {
        c->x0 = x0;
        c->x1 = x0;
        c->dv = (int)lrintf(pv.dy * 65536.0f);
        c->dd = (int)lrintf(pd.dy * 65536.0f);
        c->de = pf.dy;
    }
    for (int x = x0; x < x1; x++) {
        int a = tops[x - x0], b = bots[x - x0], old = x >= c->x0 && x < c->x1 && c->bot[x] > c->top[x];
        if (old && a >= b) continue;
        int bigger = !old || b - a > c->bot[x] - c->top[x];
        c->top[x] = (int16_t)(old ? imin(a, c->top[x]) : a);
        c->bot[x] = (int16_t)(old ? imax(b, c->bot[x]) : b);
        if (!bigger) continue;
        float xc = (float)x + 0.5f, yc = (float)(a + b) * 0.5f; /* exact in the middle, whatever the common slope */
        c->u[x] = (int)floorf((pu.at + pu.dx * xc + pu.dy * yc) * 65536.0f) + 256;
        c->v[x] = (int)floorf((pv.at + pv.dx * xc + pv.dy * yc) * 65536.0f) + 256 - (int)((yc - 0.5f) * (float)c->dv);
        c->d[x] = (int)((pd.at + pd.dx * xc + pd.dy * yc) * 65536.0f - (yc - 0.5f) * (float)c->dd);
        c->e0[x] = pe.at + pe.dx * xc + pe.dy * yc;
        c->e1[x] = pf.at + pf.dx * xc + pf.dy * yc - (yc - 0.5f) * c->de;
    }
    c->x0 = imin(c->x0, x0);
    c->x1 = imax(c->x1, x1);
    return 1;
}

static void finish_columns(const RTex *dst, Cols *c, const RState *s) {
    int from = c->x0 & ~7, to = (c->x1 + 7) & ~7;
    for (int x = from; x < c->x0; x++) c->top[x] = 32767, c->bot[x] = 0;
    for (int x = c->x1; x < to; x++) c->top[x] = 32767, c->bot[x] = 0;
    int vlo = INT32_MAX, vhi = INT32_MIN;
    c->y0 = dst->h;
    c->y1 = 0;
    for (int x = c->x0; x < c->x1; x++) {
        if (c->top[x] >= c->bot[x]) {
            c->top[x] = 32767;
            c->bot[x] = 0;
            continue;
        }
        vlo = imin(vlo, c->v[x]);
        vhi = imax(vhi, c->v[x]);
    }
    c->flat = vhi - (int64_t)vlo < 32768;
    for (int g = from / 8; g < to / 8; g++) {
        int t0 = 32767, t1 = 0, b0 = 32767, b1 = 0;
        for (int x = g * 8; x < g * 8 + 8; x++) {
            if (c->bot[x] == 0) { /* unused: must not point outside the texture */
                c->u[x] = 0;
                c->v[x] = c->flat ? vlo : 0;
                c->d[x] = 0;
                c->e0[x] = c->e1[x] = 0;
            }
            t0 = imin(t0, c->top[x]);
            t1 = imax(t1, c->top[x]);
            b0 = imin(b0, c->bot[x]);
            b1 = imax(b1, c->bot[x]);
            if (!c->smooth) c->u[x] = wrap(c->u[x] >> 16, s->tex.w, s->repeat_s);
        }
        c->top_lo[g] = (int16_t)t0;
        c->top_hi[g] = (int16_t)t1;
        c->bot_lo[g] = (int16_t)b0;
        c->bot_hi[g] = (int16_t)b1;
        c->y0 = imin(c->y0, t0);
        c->y1 = imax(c->y1, b1);
    }
}

/* Joins as many as possible of the triangles t[0..n), all of one drawing call,
 * that follow each other; 0 if it is not worth it. */
static int join_columns(const RTex *dst, RTri *t, int n, const RState *s) {
    if (g_ncols == MAX_COLS || (dst->w & 7) || !(s->tex.rgb) || s->fx == FX_RECOLOUR) return 0;
    Cols *c = &g_cols[g_ncols];
    c->x0 = c->x1 = 0;
    int k = 0;
    while (k < n && memcmp(t[k].v[0].c, t[0].v[0].c, sizeof(t->v->c)) == 0 && memcmp(t[k].v[1].c, t[0].v[0].c, sizeof(t->v->c)) == 0 &&
           memcmp(t[k].v[2].c, t[0].v[0].c, sizeof(t->v->c)) == 0 && add_columns(dst, c, &t[k], s)) k++;
    if (k < 8) return 0;
    c->smooth = s->tex.a && !t->coarse;
    finish_columns(dst, c, s);
    return k;
}

static unsigned long draw_columns(const RTex *dst, const RState *s, const RTri *t, int y0, int y1) {
    const Cols *c = &g_cols[t->cols];
    const RTex *tx = &s->tex;
    const uint8_t *light = g_light[s->fx == FX_TOP];
    unsigned long pixels = 0;
    uint8_t k[4];
    factors(t->v[0].c, s->by_alpha, k);
    if (k[3] == 0 && s->blend != R_OPAQUE) return 0;
    int white = (k[0] & k[1] & k[2] & k[3]) == 255, pow2 = s->repeat_t && !(tx->h & (tx->h - 1));
    int alpha = tx->a && s->blend != R_OPAQUE;
    uint8x8x4_t kv = { { vdup_n_u8(k[0]), vdup_n_u8(k[1]), vdup_n_u8(k[2]), vdup_n_u8(k[3]) } };
    y0 = imax(imax(y0, s->clip[1]), c->y0);
    y1 = imin(imin(y1, s->clip[3]), c->y1);
    int g0 = c->x0 / 8, g1 = (c->x1 + 7) / 8;
    uint8_t lamp[MAX_W / 8];
    int16_t lamp_row[MAX_W / 8];
    memset(lamp_row, 0xFF, sizeof(lamp_row));
    for (int y = y0; y < y1; y++) {
        int32_t down = (int32_t)((int64_t)c->dv * y), same = 0;
        int16x8_t yy = vdupq_n_s16((int16_t)y);
        if (c->flat) same = wrap((c->v[(c->x0 + c->x1) / 2] + down) >> 16, tx->h, s->repeat_t) * tx->w;
        for (int g = g0; g < g1; g++) {
            if (y < c->top_lo[g] || y >= c->bot_hi[g]) continue;
            int x = g * 8;
            uint16_t cb[8] __attribute__((aligned(16)));
            uint8_t ab[8] __attribute__((aligned(8)));
            if (c->smooth) {
                for (int i = 0; i < 8; i++) fetch_smooth(s, c->u[x + i], c->v[x + i] + down, 0, 0, 1, cb + i, ab + i);
            } else if (c->flat) {
                const uint16_t *row = tx->rgb + same;
                for (int i = 0; i < 8; i++) cb[i] = row[c->u[x + i]];
                if (alpha) for (int i = 0; i < 8; i++) ab[i] = tx->a[same + c->u[x + i]];
            } else {
                for (int i = 0; i < 8; i++) {
                    int r = (c->v[x + i] + down) >> 16;
                    r = pow2 ? r & (tx->h - 1) : wrap(r, tx->h, s->repeat_t);
                    size_t o = (size_t)r * (size_t)tx->w + (size_t)c->u[x + i];
                    cb[i] = tx->rgb[o];
                    if (alpha) ab[i] = tx->a[o];
                }
            }
            if (s->fx != FX_NONE) {
                uint8x8_t l;
                if (s->fx == FX_NIGHT) {
                    if (!(y & 3) || lamp_row[g] != y >> 2) { /* one value for 8x4 pixels */
                        lamp[g] = (uint8_t)(night_light(c->e0[x + 4], c->e1[x + 4] + (float)((y & ~3) + 2) * c->de, s->angle) * 128.0f);
                        lamp_row[g] = (int16_t)(y >> 2);
                    }
                    l = vdup_n_u8(lamp[g]);
                } else if (c->top_hi[g] - c->top_lo[g] < 6 && c->bot_hi[g] - c->bot_lo[g] < 6) {
                    l = vdup_n_u8(light_at(light, c->d[x + 4] + c->dd * y));
                } else {
                    uint8_t each[8];
                    for (int i = 0; i < 8; i++) each[i] = light_at(light, c->d[x + i] + c->dd * y);
                    l = vld1_u8(each);
                }
                uint8x8x3_t p = unpack8(vld1q_u16(cb));
                for (int j = 0; j < 3; j++) p.val[j] = vqrshrn_n_u16(vmull_u8(p.val[j], l), 7);
                vst1q_u16(cb, pack8(p));
            }
            uint16_t *d = dst->rgb + y * dst->w + x;
            pixels += 8;
            if (y >= c->top_hi[g] && y < c->bot_lo[g]) {
                blend8(d, cb, alpha ? ab : NULL, kv, white, s->blend, s->straight);
                continue;
            }
            uint16_t tmp[8] __attribute__((aligned(16)));
            uint16x8_t was = vld1q_u16(d), in = vandq_u16(vcgeq_s16(yy, vld1q_s16(c->top + x)), vcltq_s16(yy, vld1q_s16(c->bot + x)));
            vst1q_u16(tmp, was);
            blend8(tmp, cb, alpha ? ab : NULL, kv, white, s->blend, s->straight);
            vst1q_u16(d, vbslq_u16(in, vld1q_u16(tmp), was));
        }
    }
    return pixels;
}

int raster_merge(const RTex *target, RTri *t, int n, const RState *states) {
    int out = 0;
    int run = 0, last = -1, strip = 0;
    g_ncols = 0;
    for (int i = 0; i < n;) { /* the triangles of one drawing call */
        int end = i;
        float area = 0;
        for (; end < n && t[end].state == t[i].state; end++) area += area2(t[end].v) / 2;
        for (; i < end; i++) t[i].coarse = area > SMOOTH_MAX;
    }
    for (int i = 0; i < n;) {
        const RState *s = &states[t[i].state];
        if (i == 0 || t[i].state != last) {
            last = t[i].state;
            run = 1;
            while (i + run < n && t[i + run].state == last) run++;
            strip = run >= 8;
        }
        if (strip) {
            int joined = join_columns(target, t + i, run, s);
            if (joined) {
                const Cols *c = &g_cols[g_ncols];
                RTri *q = &t[out++];
                q->v[0] = t[i].v[0]; /* its colour is used */
                q->state = last;
                q->kind = T_COLUMNS;
                q->cols = g_ncols++;
                q->top = c->y0;
                q->bot = c->y1;
                i += joined;
                run -= joined;
                strip = run >= 8;
                if (run == 0) last = -1;
                continue;
            }
        }
        int k = 1;
        RVert tl, br;
        if (s->fx == FX_NONE)
            for (k = 2; k <= 6 && i + k <= n && t[i + k - 1].state == t[i].state; k++)
                if (tiles_rect(t + i, k, s, &tl, &br)) break;
        if (s->fx != FX_NONE || k > 6 || i + k > n || t[i + k - 1].state != t[i].state) {
            if (--run == 0) last = -1;
            if (out != i) t[out] = t[i];
            t[out].kind = T_TRIANGLE;
            i++;
        } else {
            if (out != i) t[out] = t[i];
            t[out].v[0] = tl;
            t[out].v[1] = br;
            t[out].kind = T_RECT;
            i += k;
            run -= k;
            if (run <= 0) last = -1;
        }
        RTri *q = &t[out++];
        float y0 = fminf(q->v[0].y, q->v[1].y), y1 = fmaxf(q->v[0].y, q->v[1].y);
        if (q->kind == T_TRIANGLE) {
            y0 = fminf(y0, q->v[2].y);
            y1 = fmaxf(y1, q->v[2].y);
        }
        q->top = (int)fmaxf(y0 - 1, -1.0f);
        q->bot = (int)fminf(y1 + 2, 32000.0f);
    }
    return out;
}

/* Enlarging (0 < du <= 1): each group of 8 pixels comes from at most 8
 * neighbouring texels, picked by a byte table that is the same on every row. */
typedef struct { uint8x8x2_t c; uint8x8_t a; } Pick;

static void row_colour(const RVert *p, const RVert *q, int y, int by_alpha, uint8_t k[4]) {
    float f = fminf(1, fmaxf(0, ((float)y + 0.5f - p->y) / (q->y - p->y))), c[4];
    for (int j = 0; j < 4; j++) c[j] = p->c[j] + (q->c[j] - p->c[j]) * f;
    factors(c, by_alpha, k);
}

/* Does a..b stay inside a texture `size` texels long, but for rounding? */
static int just_once(float a, float b, int size) {
    float k = (float)size;
    return fminf(a, b) * k > -1.5f && fmaxf(a, b) * k < k + 1.5f;
}
static int all_equal(const uint8_t *p, int n, uint8_t v) {
    uint8x8_t want = vdup_n_u8(v), same = vdup_n_u8(255);
    int i = 0;
    for (; i + 8 <= n; i += 8) same = vand_u8(same, vceq_u8(vld1_u8(p + i), want));
    for (; i < n; i++) if (p[i] != v) return 0;
    return vget_lane_u64(vreinterpret_u64_u8(same), 0) == ~0ULL;
}

static unsigned long draw_rect(const RTex *dst, const RState *state, const RTri *t, int y0, int y1) {
    const RVert *p = &t->v[0], *q = &t->v[1];
    RState once = *state, *s = &once;
    /* a picture shown once must not show its other end at the border */
    if (just_once(p->u, q->u, s->tex.w)) once.repeat_s = 0;
    if (just_once(p->v, q->v, s->tex.h)) once.repeat_t = 0;
    y0 = imax(y0, s->clip[1]);
    y1 = imin(y1, s->clip[3]);
    int top = imax(y0, (int)ceilf(fmaxf(p->y, -1.0f) - 0.5f));
    int bot = imin(y1, (int)ceilf(fminf(q->y, 32000.0f) - 0.5f));
    if (top >= bot) return 0;
    int x0 = (int)ceilf(fminf(fmaxf(p->x, (float)s->clip[0]), (float)s->clip[2]) - 0.5f);
    int x1 = (int)ceilf(fminf(fmaxf(q->x, (float)s->clip[0]), (float)s->clip[2]) - 0.5f);
    int n = x1 - x0;
    if (n <= 0) return 0;
    unsigned long pixels = (unsigned long)n * (unsigned long)(bot - top);

    uint8_t k[4];
    int fade = memcmp(p->c, q->c, sizeof(p->c)) != 0; /* colour changes from row to row */
    factors(p->c, s->by_alpha, k);
    const RTex *tx = &s->tex;
    uint16_t cb[MAX_W + 8] __attribute__((aligned(16)));
    uint8_t ab[MAX_W + 8] __attribute__((aligned(16)));
    if (!tx->rgb && !tx->a) {
        memset(cb, 0xFF, (size_t)n * 2);
        for (int y = top; y < bot; y++) {
            if (fade) row_colour(p, q, y, s->by_alpha, k);
            blend_span(dst->rgb + y * dst->w + x0, cb, NULL, n, k, s->blend, s->straight);
        }
        return pixels;
    }
    if (k[3] == 0 && !fade && s->blend != R_OPAQUE) return pixels;

    float dudx = (q->u - p->u) * (float)tx->w / (q->x - p->x);
    float dvdy = (q->v - p->v) * (float)tx->h / (q->y - p->y);
    int du = (int)lrintf(dudx * 65536.0f);
    if (du > 65536 - 64 && du < 65536 + 64) du = 65536;
    int u = (int)floorf((p->u * (float)tx->w + ((float)x0 + 0.5f - p->x) * dudx) * 65536.0f) + 256;
    int64_t ue = (int64_t)u + (int64_t)du * (n - 1);
    int inside = u >= 0 && ue >= 0 && (u >> 16) < tx->w && (int)(ue >> 16) < tx->w;

    if (tx->rgb && tx->a && pixels <= SMOOTH_MAX && (du != 65536 || fabsf(dvdy - 1) > 0.001f)) {
        float v0 = p->v * (float)tx->h - p->y * dvdy;
        for (int y = top; y < bot; y++) {
            if (fade) row_colour(p, q, y, s->by_alpha, k);
            fetch_smooth(s, u, (int)floorf((v0 + ((float)y + 0.5f) * dvdy) * 65536.0f), du, 0, n, cb, ab);
            blend_span(dst->rgb + y * dst->w + x0, cb, ab, n, k, s->blend, s->straight);
        }
        return pixels;
    }

    enum { COPY, PICK, INDEX } how = inside && du == 65536 ? COPY : inside && du > 0 && du < 65536 ? PICK : INDEX;
    uint16_t at[MAX_W];   /* PICK: first texel of each group; INDEX: texel of each pixel */
    Pick pick[MAX_W / 8];
    int groups = (n + 7) >> 3;
    if (how == PICK) {
        for (int g = 0, x = u; g < groups; g++, x += du * 8) {
            uint8_t i8[8], i16[16];
            at[g] = (uint16_t)(x >> 16);
            for (int i = 0, f = x & 65535; i < 8; i++, f += du) {
                i8[i] = (uint8_t)(f >> 16);
                i16[i * 2] = (uint8_t)(i8[i] * 2);
                i16[i * 2 + 1] = (uint8_t)(i8[i] * 2 + 1);
            }
            pick[g].a = vld1_u8(i8);
            pick[g].c.val[0] = vld1_u8(i16);
            pick[g].c.val[1] = vld1_u8(i16 + 8);
        }
    } else if (how == INDEX) {
        for (int i = 0, x = u; i < n; i++, x += du) at[i] = (uint16_t)wrap(x >> 16, tx->w, s->repeat_s);
    }

    const uint16_t *c = NULL;
    const uint8_t *a = NULL;
    int last = -1, empty = 0;
    float v0 = p->v * (float)tx->h - p->y * dvdy;
    for (int y = top; y < bot; y++) {
        int sy = (int)floorf(v0 + ((float)y + 0.5f) * dvdy + 1.0f / 256);
        if (s->prolong && sy < 0) sy = 3; /* the very first row is a bright line */
        else if (s->prolong && sy >= tx->h) sy = 2 * tx->h - 1 - sy; /* mirrored */
        sy = wrap(sy, tx->h, s->repeat_t);
        if (sy != last) {
            last = sy;
            size_t row = (size_t)sy * (size_t)tx->w;
            const uint16_t *rc = tx->rgb ? tx->rgb + row : NULL;
            const uint8_t *ra = tx->a ? tx->a + row : NULL;
            c = rc ? cb : NULL;
            a = ra ? ab : NULL;
            if (how == COPY) {
                if (rc) c = rc + (u >> 16);
                if (ra) a = ra + (u >> 16);
            } else if (how == PICK) {
                if (ra) for (int g = 0; g < groups; g++) vst1_u8(ab + g * 8, vtbl1_u8(vld1_u8(ra + at[g]), pick[g].a));
                if (rc) for (int g = 0; g < groups; g++) {
                    uint8x16_t w = vreinterpretq_u8_u16(vld1q_u16(rc + at[g]));
                    uint8x8x2_t tb = { { vget_low_u8(w), vget_high_u8(w) } };
                    vst1q_u8((uint8_t *)(cb + g * 8), vcombine_u8(vtbl2_u8(tb, pick[g].c.val[0]),
                                                                  vtbl2_u8(tb, pick[g].c.val[1])));
                }
            } else {
                if (ra) for (int i = 0; i < n; i++) ab[i] = ra[at[i]];
                if (rc) for (int i = 0; i < n; i++) cb[i] = rc[at[i]];
            }
            empty = 0;
            if (a && s->blend != R_OPAQUE) {
                if (a[0] == 0) empty = all_equal(a, n, 0);
                else if (a[0] == 255 && c && all_equal(a, n, 255)) a = NULL;
            }
        }
        if (empty) continue;
        if (fade) row_colour(p, q, y, s->by_alpha, k);
        blend_span(dst->rgb + y * dst->w + x0, c, a, n, k, s->blend, s->straight);
    }
    return pixels;
}

/* ---- two-core driver ---- */
static struct {
    pthread_mutex_t mu;
    pthread_cond_t wake, done;
    int threaded, open, active;
    unsigned gen;
    const RTex *target;
    const RState *states;
    const RTri *tris;
    int n;
    atomic_int next;
    atomic_ulong pixels;
} J = { .mu = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER,
        .done = PTHREAD_COND_INITIALIZER };

static void run_bands(void) {
    unsigned long px = 0;
    int h = J.target->h, i;
    while ((i = atomic_fetch_add(&J.next, 1)) < BANDS) {
        int y0 = h * i / BANDS, y1 = h * (i + 1) / BANDS;
        for (int t = 0; t < J.n; t++)
            if (J.tris[t].top < y1 && J.tris[t].bot > y0)
                px += (J.tris[t].kind == T_RECT ? draw_rect : J.tris[t].kind == T_COLUMNS ? draw_columns : draw_tri)
                    (J.target, &J.states[J.tris[t].state], &J.tris[t], y0, y1);
    }
    atomic_fetch_add(&J.pixels, px);
}

static void *helper(void *arg) {
    (void)arg;
    unsigned seen = 0;
    pthread_mutex_lock(&J.mu);
    for (;;) {
        while (!J.open || J.gen == seen) pthread_cond_wait(&J.wake, &J.mu);
        seen = J.gen;
        J.active = 1;
        pthread_mutex_unlock(&J.mu);
        run_bands();
        pthread_mutex_lock(&J.mu);
        J.active = 0;
        pthread_cond_signal(&J.done);
    }
    return NULL;
}

void raster_init(void) {
    pthread_t t;
    for (int i = 0; i < LIGHTS; i++) {
        g_light[0][i] = (uint8_t)(ground_light((float)i / 128) * 128);
        g_light[1][i] = (uint8_t)(ceiling_light((float)i / 128) * 128);
    }
    J.threaded = pthread_create(&t, NULL, helper, NULL) == 0;
}

unsigned long raster_draw(const RTex *target, const RState *states, const RTri *tris, int n) {
    if (n <= 0 || !target->rgb || target->w > MAX_W) return 0;
    pthread_mutex_lock(&J.mu);
    J.target = target;
    J.states = states;
    J.tris = tris;
    J.n = n;
    atomic_store(&J.next, 0);
    atomic_store(&J.pixels, 0);
    J.gen++;
    J.open = J.threaded;
    if (J.threaded) pthread_cond_signal(&J.wake);
    pthread_mutex_unlock(&J.mu);
    run_bands();
    pthread_mutex_lock(&J.mu);
    J.open = 0;
    while (J.active) pthread_cond_wait(&J.done, &J.mu);
    pthread_mutex_unlock(&J.mu);
    return atomic_load(&J.pixels);
}
