#ifndef HCR_PRESENT_H
#define HCR_PRESENT_H

#include "platform/miyoo_fb.h"

#define PRESENT_BUFFERS 3

/* Shows frames from a background thread, straight from the render buffers. */
void present_start(MiyooFb *fb);
/* Queues buffer `idx`; returns a buffer that is free to draw the next frame. */
int present_submit(const uint16_t *px, int w, int h, int idx);
/* Logs how many frames reached the screen since the last call, and their cost. */
void present_report(void);
void present_stop(void);

#endif /* HCR_PRESENT_H */
