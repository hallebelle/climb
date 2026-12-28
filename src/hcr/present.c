#include "hcr/present.h"

#include <arm_neon.h>
#include <linux/fb.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <time.h>

static struct {
    pthread_mutex_t mu;
    pthread_cond_t wake;
    pthread_t thread;
    MiyooFb *fb;
    const uint16_t *px;
    int w, h, pending, showing, run;
    int shown, dropped, uneven; /* uneven: more than 25 ms after the previous one */
    double blit, pan, last;
} P = { .mu = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER };

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

/* Exact 2x enlargement to XRGB8888, rotated by 180 degrees like the panel. */
static void blit_2x(const MiyooFb *fb, const uint16_t *src, int w, int h) {
    uint8_t *page = fb->ptr + (size_t)fb->page * (size_t)fb->yres * (size_t)fb->stride_bytes;
    uint8x16_t ff = vdupq_n_u8(255);
    for (int y = 0; y < h; y++) {
        const uint16_t *s = src + (h - 1 - y) * w + w;
        uint8_t *d0 = page + (size_t)(y * 2) * (size_t)fb->stride_bytes, *d1 = d0 + fb->stride_bytes;
        for (int x = 0; x < w; x += 8, d0 += 64, d1 += 64) {
            s -= 8;
            uint16x8_t c = vrev64q_u16(vld1q_u16(s));
            c = vextq_u16(c, c, 4);
            uint8x8_t r = vshrn_n_u16(c, 8), g = vshrn_n_u16(c, 3), b = vmovn_u16(vshlq_n_u16(c, 3));
            r = vsri_n_u8(r, r, 5);
            g = vsri_n_u8(g, g, 6);
            b = vsri_n_u8(b, b, 5);
            uint8x8x2_t r2 = vzip_u8(r, r), g2 = vzip_u8(g, g), b2 = vzip_u8(b, b);
            uint8x16x4_t o = { { vcombine_u8(b2.val[0], b2.val[1]), vcombine_u8(g2.val[0], g2.val[1]),
                                 vcombine_u8(r2.val[0], r2.val[1]), ff } };
            vst4q_u8(d0, o);
            vst4q_u8(d1, o);
        }
    }
}

/* Same without enlarging. */
static void blit_1x(const MiyooFb *fb, const uint16_t *src, int w, int h) {
    uint8_t *page = fb->ptr + (size_t)fb->page * (size_t)fb->yres * (size_t)fb->stride_bytes;
    uint8x8_t ff = vdup_n_u8(255);
    for (int y = 0; y < h; y++) {
        const uint16_t *s = src + (h - 1 - y) * w + w;
        uint8_t *d = page + (size_t)y * (size_t)fb->stride_bytes;
        for (int x = 0; x < w; x += 8, d += 32) {
            s -= 8;
            __builtin_prefetch(s - 64);
            uint16x8_t c = vrev64q_u16(vld1q_u16(s));
            c = vextq_u16(c, c, 4);
            uint8x8_t r = vshrn_n_u16(c, 8), g = vshrn_n_u16(c, 3), b = vmovn_u16(vshlq_n_u16(c, 3));
            uint8x8x4_t o = { { vsri_n_u8(b, b, 5), vsri_n_u8(g, g, 6), vsri_n_u8(r, r, 5), ff } };
            vst4_u8(d, o);
        }
    }
}

static void show(MiyooFb *fb, const uint16_t *px, int w, int h) {
    int k = w > 0 ? fb->xres / w : 0;
    if (fb->bpp != 32 || (k != 1 && k != 2) || fb->xres != w * k || fb->yres != h * k || (w & 7)) {
        miyoo_fb_present_rgb565(fb, px, w, h, w, 0, 0, 0);
        return;
    }
    double t0 = now_ms();
    (k == 1 ? blit_1x : blit_2x)(fb, px, w, h);
    double t1 = now_ms();
    P.blit += t1 - t0;
    if (fb->num_pages > 1) {
        struct fb_var_screeninfo v;
        if (ioctl(fb->fd, FBIOGET_VSCREENINFO, &v) == 0) {
            v.xoffset = 0;
            v.yoffset = (uint32_t)(fb->page * fb->yres);
            ioctl(fb->fd, FBIOPAN_DISPLAY, &v);
        }
        fb->page = (fb->page + 1) % fb->num_pages;
    }
    P.pan += now_ms() - t1;
}

static void *presenter(void *arg) {
    (void)arg;
    pthread_mutex_lock(&P.mu);
    while (P.run) {
        if (P.pending < 0) {
            pthread_cond_wait(&P.wake, &P.mu);
            continue;
        }
        const uint16_t *px = P.px;
        int w = P.w, h = P.h;
        P.showing = P.pending;
        P.pending = -1;
        pthread_mutex_unlock(&P.mu);
        show(P.fb, px, w, h);
        pthread_mutex_lock(&P.mu);
        P.showing = -1;
        double t = now_ms();
        P.shown++;
        if (t - P.last > 25.0) P.uneven++;
        P.last = t;
    }
    pthread_mutex_unlock(&P.mu);
    return NULL;
}

void present_start(MiyooFb *fb) {
    P.fb = fb;
    P.pending = P.showing = -1;
    P.run = 1;
    if (pthread_create(&P.thread, NULL, presenter, NULL) != 0) P.run = 0;
}

int present_submit(const uint16_t *px, int w, int h, int idx) {
    if (!P.run) return (idx + 1) % PRESENT_BUFFERS;
    pthread_mutex_lock(&P.mu);
    if (P.pending >= 0) P.dropped++;
    P.px = px;
    P.w = w;
    P.h = h;
    P.pending = idx; /* an older frame still waiting is dropped */
    int next = 0;
    while (next == idx || next == P.showing) next++;
    pthread_cond_signal(&P.wake);
    pthread_mutex_unlock(&P.mu);
    return next;
}

void present_report(void) {
    if (!P.run) return;
    pthread_mutex_lock(&P.mu);
    int n = P.shown > 0 ? P.shown : 1;
    fprintf(stderr, "[present] on screen=%d dropped=%d uneven=%d blit=%.1f pan=%.1f ms\n", P.shown, P.dropped,
            P.uneven, P.blit / n, P.pan / n);
    P.shown = P.dropped = P.uneven = 0;
    P.blit = P.pan = 0;
    pthread_mutex_unlock(&P.mu);
}

void present_stop(void) {
    if (!P.run) return;
    pthread_mutex_lock(&P.mu);
    P.run = 0;
    pthread_cond_signal(&P.wake);
    pthread_mutex_unlock(&P.mu);
    pthread_join(P.thread, NULL);
}
