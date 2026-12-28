#ifndef HCR_GLES2_SHIM_H
#define HCR_GLES2_SHIM_H

#include <stdint.h>

/* OpenGL ES 2 on the CPU, for the shaders of cocos2d-x and of the game. */

/* Logs every call for the first `verbose_frames` frames and for `detail_frame`. */
void gles2_init(int screen_w, int screen_h, int verbose_frames, int detail_frame, const char *cache_dir);
void *gles2_resolve_symbol(const char *name);
/* With `skip`, drawing to the screen is ignored and there is no image. */
void gles2_begin_frame(int frame, int skip);
/* Finishes the frame and returns its RGB565 image, top row first; NULL if skipped. */
uint16_t *gles2_end_frame(int frame, int print, int *w, int *h, int *index);
/* Chooses which of the 3 screen buffers the next frame is drawn to. */
void gles2_set_buffer(int index);
/* Time spent rasterizing since the last call. */
double gles2_take_raster_ms(void);
void gles2_print_summary(void);

#endif /* HCR_GLES2_SHIM_H */
