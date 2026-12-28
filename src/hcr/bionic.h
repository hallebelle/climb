#ifndef HCR_BIONIC_H
#define HCR_BIONIC_H

#include <stddef.h>
#include <stdint.h>

/* Libc/pthread/libm bridge for libgame.so (softfp, old Bionic). */
/* The game saves in `data_dir`. */
void bionic_init(const char *data_dir);
void *bionic_resolve(const char *name);

/* Publishes the module's .ARM.exidx so C++ exceptions can unwind. */
void bionic_set_exidx(uintptr_t text_start, uintptr_t text_end, const void *exidx, int count);

#endif /* HCR_BIONIC_H */
