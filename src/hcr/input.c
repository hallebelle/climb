#include "hcr/input.h"

#include <fcntl.h>
#include <linux/input.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define CURSOR_FRAMES 180 /* the cursor hides after 3 idle seconds */

static InputSink g_sink;
static int g_fd = -1;
static int g_dir[4];        /* up, down, left, right */
static int g_held;          /* frames the D-pad has been held: acceleration */
/* Starts on START, which every page of the menu has in the same place. */
static float g_x = 0.89f, g_y = 0.72f;
static int g_touching;      /* A held */
static unsigned g_pedal[2]; /* masks of the buttons held for brake and gas */
static int g_show = CURSOR_FRAMES;

int input_init(const InputSink *sink) {
    const char *dev = getenv("HCR_INPUT");
    g_sink = *sink;
    g_fd = open(dev ? dev : "/dev/input/event0", O_RDONLY | O_NONBLOCK);
    if (g_fd < 0) perror("[input] event0");
    return g_fd < 0 ? -1 : 0;
}

/* The pedals are drawn in the bottom corners: hold a finger on each. */
static void pedal(int gas, int bit, int down) {
    unsigned was = g_pedal[gas];
    if (down) g_pedal[gas] |= 1U << bit;
    else g_pedal[gas] &= ~(1U << bit);
    if (!was != !g_pedal[gas]) g_sink.touch(g_pedal[gas] ? 0 : 1, 1 + gas, gas ? 0.88f : 0.12f, 0.85f);
}

static void on_key(int code, int down) {
    switch (code) {
        case KEY_UP: g_dir[0] = down; break;
        case KEY_DOWN: g_dir[1] = down; break;
        case KEY_LEFT: g_dir[2] = down; break;
        case KEY_RIGHT: g_dir[3] = down; break;
        case KEY_SPACE: /* A */
            if (down != g_touching) g_sink.touch(!down, 0, g_x, g_y);
            g_touching = down;
            break;
        case KEY_E: pedal(0, 0, down); break;         /* L1 */
        case KEY_TAB: pedal(0, 1, down); break;       /* L2 */
        case KEY_T: pedal(1, 0, down); break;         /* R1 */
        case KEY_BACKSPACE: pedal(1, 1, down); break; /* R2 */
        case KEY_LEFTCTRL:                            /* B */
        case KEY_ENTER:                               /* START */
        case KEY_RIGHTCTRL:                           /* SELECT */
            g_sink.key(AKEYCODE_BACK, down);
            break;
        case KEY_ESC: /* MENU */
        case KEY_HOME:
            if (down) g_sink.quit();
            break;
        default: break;
    }
}

void input_poll(void) {
    struct input_event ev;
    if (g_show > 0) g_show--;
    if (g_fd < 0) return;
    while (read(g_fd, &ev, sizeof(ev)) == (ssize_t)sizeof(ev))
        if (ev.type == EV_KEY && ev.value != 2) on_key(ev.code, ev.value != 0);

    int dx = g_dir[3] - g_dir[2], dy = g_dir[1] - g_dir[0];
    static int was_dx, was_dy;
    if (dx != was_dx || dy != was_dy) g_held = 0;
    was_dx = dx;
    was_dy = dy;
    if (!dx && !dy) return;
    if (g_held < 30) g_held++;
    float step = 0.0035f + 0.0005f * (float)g_held;
    g_x += (float)dx * step;
    g_y += (float)dy * step * 4.0f / 3.0f;
    g_x = g_x < 0 ? 0 : g_x > 0.998f ? 0.998f : g_x;
    g_y = g_y < 0 ? 0 : g_y > 0.998f ? 0.998f : g_y;
    g_show = CURSOR_FRAMES;
    if (g_touching) g_sink.touch(2, 0, g_x, g_y);
}

void input_draw_cursor(uint16_t *px, int w, int h) {
    static const char *const shape[] = {
        "#",          "##",        "#.#",       "#..#",      "#...#",     "#....#",
        "#.....#",    "#......#",  "#.......#", "#.....###", "#..#..#",   "#.# #..#",
        "##  #..#",   "      ##",
    };
    if (g_show <= 0) return;
    int k = w >= 640 ? 2 : 1;
    int x0 = (int)(g_x * (float)w), y0 = (int)(g_y * (float)h);
    for (int y = 0; y < (int)(sizeof(shape) / sizeof(shape[0])) * k && y0 + y < h; y++)
        for (int x = 0; shape[y / k][x / k] && x0 + x < w; x++)
            if (shape[y / k][x / k] != ' ')
                px[(y0 + y) * w + x0 + x] = shape[y / k][x / k] == '#' ? 0 : g_touching ? 0xFE60 : 0xFFFF;
}
