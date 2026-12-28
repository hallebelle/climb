#include "hcr/input.h"

#include <fcntl.h>
#include <linux/input.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define CURSOR_FRAMES 180 /* the cursor hides after 3 idle seconds */
/* The engine can miss a touch that ends as soon as it begins, which is what a tap
 * during a slow frame turns into. So a pedal stays down, and then up, this long. */
#define MIN_DOWN 3
#define MIN_UP 2

static InputSink g_sink;
static int g_fd = -1;
static int g_dir[4];        /* up, down, left, right */
static int g_held;          /* frames the D-pad has been held: acceleration */
/* Starts on START, which every page of the menu has in the same place. */
static float g_x = 0.89f, g_y = 0.72f;
static int g_touching;      /* A held */
typedef struct {
    unsigned held; /* mask of the buttons physically held */
    int tapped;    /* pressed, and the game has not been told yet */
    int sent;      /* the finger is down in the game */
    int age;       /* frames since sent last changed */
} Pedal;
static Pedal g_pedal[2] = { { .age = MIN_UP }, { .age = MIN_UP } }; /* brake, gas */
static int g_driving;
static int g_show = CURSOR_FRAMES;

int input_init(const InputSink *sink) {
    const char *dev = getenv("HCR_INPUT");
    g_sink = *sink;
    g_fd = open(dev ? dev : "/dev/input/event0", O_RDONLY | O_NONBLOCK);
    if (g_fd < 0) perror("[input] event0");
    return g_fd < 0 ? -1 : 0;
}

static void pedal(int gas, int bit, int down) {
    Pedal *p = &g_pedal[gas];
    if (down) {
        if (!p->held) p->tapped = 1;
        p->held |= 1U << bit;
    } else {
        p->held &= ~(1U << bit);
    }
}

/* The pedals are drawn in the bottom corners: hold a finger on each. */
static void pedal_touch(int gas, int down) {
    g_sink.touch(down ? 0 : 1, 1 + gas, gas ? 0.88f : 0.12f, 0.85f);
    g_pedal[gas].sent = down;
    g_pedal[gas].age = 0;
}

static void pedals_update(int driving) {
    /* A finger put down before the pedals were on screen (race start, after a
     * pause) is not seen by them: lift it, so that it is put down again. */
    int started = driving && !g_driving;
    g_driving = driving;
    for (int i = 0; i < 2; i++) {
        Pedal *p = &g_pedal[i];
        if (p->age < MIN_DOWN) p->age++;
        if (p->sent) {
            if (started || (!p->held && p->age >= MIN_DOWN)) pedal_touch(i, 0);
        } else if ((p->held || p->tapped) && p->age >= MIN_UP) {
            pedal_touch(i, 1);
            p->tapped = 0;
        }
    }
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

/* The kernel's queue overflowed during a stall and presses or releases are gone:
 * ask which buttons are down now. */
static void resync(void) {
    static const int codes[] = { KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE,
                                 KEY_E, KEY_TAB, KEY_T, KEY_BACKSPACE };
    unsigned char keys[KEY_MAX / 8 + 1] = { 0 };
    if (ioctl(g_fd, EVIOCGKEY(sizeof(keys)), keys) < 0) return;
    for (size_t i = 0; i < sizeof(codes) / sizeof(codes[0]); i++)
        on_key(codes[i], keys[codes[i] / 8] >> (codes[i] % 8) & 1);
}

void input_poll(int driving) {
    struct input_event ev;
    if (g_show > 0) g_show--;
    if (g_fd < 0) return;
    int dropped = 0;
    while (read(g_fd, &ev, sizeof(ev)) == (ssize_t)sizeof(ev)) {
        if (ev.type == EV_SYN && ev.code == SYN_DROPPED) dropped = 1;
        else if (dropped) { /* skip the incomplete packet, then read the state */
            if (ev.type == EV_SYN && ev.code == SYN_REPORT) { dropped = 0; resync(); }
        } else if (ev.type == EV_KEY && ev.value != 2) on_key(ev.code, ev.value != 0);
    }
    pedals_update(driving);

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
