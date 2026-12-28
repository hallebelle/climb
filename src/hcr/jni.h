#ifndef HCR_JNI_H
#define HCR_JNI_H

#include <stddef.h>
#include <stdint.h>

/* Generic fake JNI: every class and method resolves, unknown calls are logged
 * once and return a neutral value (0, "", NULL). Sound calls go to the mixer,
 * a confirmed "exit" to `quit`. */

void jni_init(void (*quit)(void));
void *jni_vm(void);
void *jni_env(void);

void *jni_class(const char *name);
void *jni_string(const char *s);
void *jni_array(char type, const void *data, int count); /* type: I, F... */

/* Drops the calling thread's local references, as returning to Java would. */
void jni_release_locals(void);

/* Is a race on? */
enum { RACE_NONE, RACE_DRIVING, RACE_PAUSED };
int jni_race(void);

#endif /* HCR_JNI_H */
