#ifndef HCR_RASTER_H
#define HCR_RASTER_H

#include <stdint.h>

/* Software triangle rasterizer: RGB565 targets, RGB565 + A8
 * textures, nearest sampling. Work is split in horizontal bands over 2 cores. */

typedef struct {
    uint16_t *rgb; /* NULL with `a` set: all white, only the coverage is stored */
    uint8_t *a;    /* NULL when fully opaque */
    int w, h;      /* pixel data must be readable 8 texels past the end */
} RTex;

enum { R_OPAQUE, R_ALPHA, R_ADD };
/* FX_DEPTH, FX_TOP: the ground and the ceiling, darker as they get deeper.
 * FX_NIGHT: lit by the headlights only. FX_RECOLOUR: the vertex colour's g and b
 * replace the hue. */
enum { FX_NONE, FX_DEPTH, FX_TOP, FX_NIGHT, FX_RECOLOUR };

typedef struct {
    RTex tex; /* no rgb and no a: untextured */
    uint8_t blend, fx, repeat_s, repeat_t;
    uint8_t by_alpha; /* the vertex colour is to be multiplied by its alpha */
    uint8_t straight; /* the texture colour is to be multiplied by the texture's alpha */
    uint8_t prolong;  /* full-screen picture drawn beyond its top and bottom rows */
    float angle;      /* FX_NIGHT: where the headlights point */
    int clip[4];      /* x0, y0, x1, y1, inside the target */
} RState;

typedef struct {
    float x, y;   /* target pixels, y down in memory order */
    float u, v;   /* normalised */
    float d;      /* FX_DEPTH, FX_TOP: how deep below the surface */
    float e[2];   /* FX_NIGHT: distance from the headlights */
    float c[4];   /* straight rgba, 0..1 */
} RVert;

enum { T_TRIANGLE, T_RECT, T_COLUMNS };
typedef struct {
    RVert v[3];
    int state;
    int cols;     /* T_COLUMNS: which set */
    int coarse;   /* part of something big: nearest texel */
    int kind;     /* T_RECT: v[0] is its top left, v[1] its bottom right */
    int top, bot; /* rows it may touch */
} RTri;

void raster_init(void);
/* Call before drawing: joins triangles that form rectangles or strips, sets
 * kind, top and bot, and returns the new count. */
int raster_merge(const RTex *target, RTri *tris, int n, const RState *states);
/* Draws `n` triangles in order; returns the number of pixels covered. */
unsigned long raster_draw(const RTex *target, const RState *states, const RTri *tris, int n);

#endif /* HCR_RASTER_H */
