#ifndef HCR_INPUT_H
#define HCR_INPUT_H

#include <stdint.h>

/* Miyoo buttons to touches and Android keys. The left shoulders hold the brake,
 * the right ones the gas; the D-pad moves a cursor and A touches there. */

#define AKEYCODE_BACK 4

typedef struct {
    /* action: 0 down, 1 up, 2 move; x, y in 0..1 */
    void (*touch)(int action, int pointer, float x, float y);
    void (*key)(int android_code, int down);
    void (*quit)(void);
} InputSink;

int input_init(const InputSink *sink);
void input_poll(int driving); /* once per frame; is the race running? */
void input_draw_cursor(uint16_t *px, int w, int h);

#endif /* HCR_INPUT_H */
