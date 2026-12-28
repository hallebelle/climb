#include "hcr/bionic.h"
#include "hcr/gles2_shim.h"
#include "loader/bionic_bridge.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <locale.h>
#include <malloc.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>
#include <zlib.h>
#include <getopt.h>

#define SF __attribute__((pcs("aapcs")))

/* Bind to the baseline versions: the toolchain's glibc is newer than what the
 * console is known to have (2.17). */
__asm__(".symver fcntl, fcntl@GLIBC_2.4");
__asm__(".symver powf, powf@GLIBC_2.4");
__asm__(".symver expf, expf@GLIBC_2.4");
__asm__(".symver exp2f, exp2f@GLIBC_2.4");
__asm__(".symver logf, logf@GLIBC_2.4");

/* ------------------------------------------------------------------ libm --
 * The game passes floating point in r0-r3; our libm expects VFP registers. */
#define D1(n) SF static double sf_##n(double a) { return n(a); }
#define D2(n) SF static double sf_##n(double a, double b) { return n(a, b); }
#define F1(n) SF static float sf_##n(float a) { return n(a); }
#define F2(n) SF static float sf_##n(float a, float b) { return n(a, b); }
D1(acos) D1(asin) D1(atan) D1(ceil) D1(cos) D1(cosh) D1(exp) D1(floor) D1(log) D1(log10)
D1(sin) D1(sinh) D1(sqrt) D1(tan) D1(tanh)
D2(atan2) D2(fmod) D2(hypot) D2(pow)
F1(acosf) F1(asinf) F1(atanf) F1(ceilf) F1(cosf) F1(expf) F1(exp2f) F1(floorf) F1(logf) F1(roundf)
F1(sinf) F1(sqrtf) F1(tanf)
F2(atan2f) F2(fmaxf) F2(fminf) F2(fmodf) F2(powf)
SF static long sf_lroundf(float a) { return lroundf(a); }
SF static double sf_scalbn(double a, int e) { return scalbn(a, e); }
SF static void sf_sincos(double a, double *s, double *c) { sincos(a, s, c); }
SF static void sf_sincosf(float a, float *s, float *c) { sincosf(a, s, c); }
SF static double sf_frexp(double a, int *e) { return frexp(a, e); }
SF static double sf_ldexp(double a, int e) { return ldexp(a, e); }
SF static double sf_modf(double a, double *i) { return modf(a, i); }
SF static float sf_modff(float a, float *i) { return modff(a, i); }
SF static double sf_strtod(const char *s, char **e) { return strtod(s, e); }
SF static double sf_difftime(time_t a, time_t b) { return difftime(a, b); }
SF static int sf_isfinite(double a) { return isfinite(a) != 0; }
SF static int sf_signbit(double a) { return signbit(a) != 0; }
SF static int sf_fpclassify(double a) {
    switch (fpclassify(a)) { /* Bionic/BSD constants */
        case FP_INFINITE: return 0x01;
        case FP_NAN: return 0x02;
        case FP_NORMAL: return 0x04;
        case FP_SUBNORMAL: return 0x08;
        default: return 0x10;
    }
}

/* ----------------------------------------------------------------- stdio --
 * Old Bionic headers inline putc/feof/ferror/fileno as direct accesses to the
 * BSD FILE layout, so the game must see that layout, not glibc's. */
typedef struct {
    unsigned char *p;
    int r;
    int w;        /* kept at 0 so inlined putc always calls __swbuf */
    short flags;  /* 0x20 = EOF, 0x40 = error */
    short file;
    void *bf_base;
    int bf_size;
    int lbfsize;
    FILE *real;
    char *final; /* the name it gets once complete */
    uint8_t pad[84 - 36];
} BFile;
_Static_assert(sizeof(BFile) == 84, "Bionic FILE must be 84 bytes");

static BFile g_sF[3];

static BFile *bf_wrap(FILE *f) {
    if (!f) return NULL;
    BFile *b = calloc(1, sizeof(*b));
    if (!b) {
        fclose(f);
        return NULL;
    }
    b->real = f;
    b->file = (short)fileno(f);
    return b;
}
static FILE *bf(BFile *b) { return b ? b->real : NULL; }
static void bf_sync(BFile *b) {
    b->w = 0;
    b->r = 0;
    b->flags = (short)((feof(b->real) ? 0x20 : 0) | (ferror(b->real) ? 0x40 : 0));
}

static int g_log_io;

/* The engine saves in /data/data/<package>/: move that to our folder. */
#define ANDROID_DATA "/data/data/"
static char g_data_dir[512] = ".";
static const char *map_path(const char *path, char *buf, size_t cap) {
    if (strncmp(path, ANDROID_DATA, sizeof(ANDROID_DATA) - 1) != 0) return path;
    const char *rest = strchr(path + sizeof(ANDROID_DATA) - 1, '/');
    snprintf(buf, cap, "%s%s", g_data_dir, rest ? rest : "");
    return buf;
}

static BFile *b_fopen(const char *path, const char *mode) {
    char buf[1024], tmp[1032];
    const char *real = map_path(path, buf, sizeof(buf));
    int save = real != path && mode[0] == 'w';
    if (save) { /* never leave a half-written save if the console is switched off */
        snprintf(tmp, sizeof(tmp), "%s.new", real);
        real = tmp;
    }
    FILE *f = fopen(real, mode);
    if (g_log_io || (!f && save))
        fprintf(stderr, "[bionic] fopen('%s','%s')%s%s\n", real, mode, f ? "" : " failed: ", f ? "" : strerror(errno));
    BFile *b = bf_wrap(f);
    if (b && save) b->final = strdup(buf);
    return b;
}
static BFile *b_fdopen(int fd, const char *mode) { return bf_wrap(fdopen(fd, mode)); }
static BFile *b_tmpfile(void) { return bf_wrap(tmpfile()); }
static int b_fclose(BFile *b) {
    if (!b) return EOF;
    int bad = ferror(b->real);
    int r = fclose(b->real);
    if (b->final) {
        char tmp[1032];
        snprintf(tmp, sizeof(tmp), "%s.new", b->final);
        if (r != 0 || bad || rename(tmp, b->final) != 0) fprintf(stderr, "[bionic] saving %s failed\n", b->final);
        free(b->final);
    }
    if (b < g_sF || b >= g_sF + 3) free(b);
    return r;
}
static int b_fflush(BFile *b) { return fflush(bf(b)); }
static size_t b_fread(void *p, size_t s, size_t n, BFile *b) {
    size_t r = fread(p, s, n, b->real);
    bf_sync(b);
    return r;
}
static size_t b_fwrite(const void *p, size_t s, size_t n, BFile *b) {
    size_t r = fwrite(p, s, n, b->real);
    bf_sync(b);
    return r;
}
static char *b_fgets(char *s, int n, BFile *b) {
    char *r = fgets(s, n, b->real);
    bf_sync(b);
    return r;
}
static int b_fputs(const char *s, BFile *b) { return fputs(s, b->real); }
static int b_fputc(int c, BFile *b) { return fputc(c, b->real); }
static int b_swbuf(int c, BFile *b) {
    int r = fputc(c, b->real);
    bf_sync(b);
    return r;
}
static int b_getc(BFile *b) {
    int r = getc(b->real);
    bf_sync(b);
    return r;
}
static int b_ungetc(int c, BFile *b) {
    int r = ungetc(c, b->real);
    bf_sync(b);
    return r;
}
static int b_fseek(BFile *b, long off, int wh) {
    int r = fseek(b->real, off, wh);
    bf_sync(b);
    return r;
}
static long b_ftell(BFile *b) { return ftell(b->real); }
static void b_rewind(BFile *b) { rewind(b->real); bf_sync(b); }
static void b_clearerr(BFile *b) { clearerr(b->real); bf_sync(b); }
static int b_setvbuf(BFile *b, char *buf, int mode, size_t n) {
    (void)buf; /* let glibc own the buffer */
    return setvbuf(b->real, NULL, mode, n);
}
static int b_fprintf(BFile *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vfprintf(b->real, fmt, ap);
    va_end(ap);
    return r;
}
static int b_vfprintf(BFile *b, const char *fmt, va_list ap) { return vfprintf(b->real, fmt, ap); }
static int b_fscanf(BFile *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vfscanf(b->real, fmt, ap);
    va_end(ap);
    bf_sync(b);
    return r;
}
static int b_feof(BFile *b) { return feof(b->real); }
static int b_ferror(BFile *b) { return ferror(b->real); }
/* Wide stdio is only referenced by libstdc++'s wide streams. */
static wint_t b_getwc(BFile *b) { int c = b_getc(b); return c == EOF ? WEOF : (wint_t)c; }
static wint_t b_putwc(wchar_t c, BFile *b) { return fputc((int)c, b->real) == EOF ? WEOF : (wint_t)c; }
static wint_t b_ungetwc(wint_t c, BFile *b) { return b_ungetc((int)c, b) == EOF ? WEOF : c; }

/* Never let the game start other programs. */
static BFile *b_popen(const char *cmd, const char *mode) {
    (void)mode;
    fprintf(stderr, "[bionic] popen blocked: %s\n", cmd);
    errno = ENOENT;
    return NULL;
}
static int b_pclose(BFile *b) { (void)b; return -1; }
static int b_system(const char *cmd) {
    fprintf(stderr, "[bionic] system blocked: %s\n", cmd ? cmd : "(null)");
    return -1;
}

/* --------------------------------------------------------- ctype / locale -- */
static char g_ctype_tab[257];
static short g_tolower_tab[257], g_toupper_tab[257];
static const char *g_ctype_ptr = g_ctype_tab;
static const short *g_tolower_ptr = g_tolower_tab, *g_toupper_ptr = g_toupper_tab;

static void init_ctype(void) {
    g_tolower_tab[0] = g_toupper_tab[0] = -1;
    for (int c = 0; c < 256; c++) {
        int a = c < 128, f = 0;
        if (a && isupper(c)) f |= 0x01;
        if (a && islower(c)) f |= 0x02;
        if (a && isdigit(c)) f |= 0x04;
        if (a && isspace(c)) f |= 0x08;
        if (a && ispunct(c)) f |= 0x10;
        if (a && iscntrl(c)) f |= 0x20;
        if (a && isxdigit(c) && !isdigit(c)) f |= 0x40;
        if (c == ' ') f |= 0x80;
        g_ctype_tab[c + 1] = (char)f;
        g_tolower_tab[c + 1] = (short)(a ? tolower(c) : c);
        g_toupper_tab[c + 1] = (short)(a ? toupper(c) : c);
    }
}

/* mbstate_t differs in size, so conversions are stateless UTF-8. */
static size_t b_mbrtowc(wchar_t *out, const char *s, size_t n, void *st) {
    (void)st;
    if (!s) return 0;
    if (!n) return (size_t)-2;
    const unsigned char *u = (const unsigned char *)s;
    unsigned c = u[0];
    size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (!len) { errno = EILSEQ; return (size_t)-1; }
    if (n < len) return (size_t)-2;
    if (len > 1) c &= 0xFFU >> (len + 1);
    for (size_t i = 1; i < len; i++) c = (c << 6) | (u[i] & 0x3FU);
    if (out) *out = (wchar_t)c;
    return c ? len : 0;
}
static size_t b_mbrlen(const char *s, size_t n, void *st) { return b_mbrtowc(NULL, s, n, st); }
static size_t b_wcrtomb(char *s, wchar_t wc, void *st) {
    (void)st;
    unsigned c = (unsigned)wc;
    if (!s || c < 0x80) { if (s) *s = (char)c; return 1; }
    size_t len = c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
    for (size_t i = len - 1; i > 0; i--) { s[i] = (char)(0x80 | (c & 0x3F)); c >>= 6; }
    s[0] = (char)((0xF00U >> len) | c);
    return len;
}

/* --------------------------------------------------------------- pthread --
 * Bionic objects are 4 bytes, glibc's are larger: keep a pointer in the slot. */
static pthread_mutex_t g_slot_lock = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t *new_mutex(int type) {
    pthread_mutexattr_t a;
    pthread_mutex_t *m = malloc(sizeof(*m));
    if (!m) return NULL;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, type == 1 ? PTHREAD_MUTEX_RECURSIVE
                                  : type == 2 ? PTHREAD_MUTEX_ERRORCHECK : PTHREAD_MUTEX_NORMAL);
    pthread_mutex_init(m, &a);
    pthread_mutexattr_destroy(&a);
    return m;
}
static pthread_mutex_t *get_mutex(uint32_t *slot) {
    uint32_t v = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (v > 0xFFFFU) return (pthread_mutex_t *)(uintptr_t)v;
    pthread_mutex_lock(&g_slot_lock);
    v = *slot;
    if (v <= 0xFFFFU) { /* static initializer: 0, 0x4000 recursive, 0x8000 errorcheck */
        v = (uint32_t)(uintptr_t)new_mutex((int)(v >> 14));
        __atomic_store_n(slot, v, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_slot_lock);
    return (pthread_mutex_t *)(uintptr_t)v;
}
static int b_mutexattr_init(int *a) { *a = 0; return 0; }
static int b_mutexattr_destroy(int *a) { (void)a; return 0; }
static int b_mutexattr_settype(int *a, int type) { *a = type; return 0; }
static int b_mutex_init(uint32_t *slot, const int *attr) {
    *slot = (uint32_t)(uintptr_t)new_mutex(attr ? *attr & 3 : 0);
    return *slot ? 0 : ENOMEM;
}
static int b_mutex_destroy(uint32_t *slot) {
    if (*slot > 0xFFFFU) {
        pthread_mutex_t *m = (pthread_mutex_t *)(uintptr_t)*slot;
        if (pthread_mutex_destroy(m) != 0) return EBUSY;
        free(m);
    }
    *slot = 0;
    return 0;
}
static int b_mutex_lock(uint32_t *slot) { return pthread_mutex_lock(get_mutex(slot)); }
static int b_mutex_unlock(uint32_t *slot) { return pthread_mutex_unlock(get_mutex(slot)); }

static int b_mutex_trylock(uint32_t *slot) { return pthread_mutex_trylock(get_mutex(slot)); }

static pthread_cond_t *get_cond(uint32_t *slot) {
    uint32_t v = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (v > 0xFFFFU) return (pthread_cond_t *)(uintptr_t)v;
    pthread_mutex_lock(&g_slot_lock);
    v = *slot;
    if (v <= 0xFFFFU) {
        pthread_cond_t *c = malloc(sizeof(*c));
        if (c) pthread_cond_init(c, NULL);
        v = (uint32_t)(uintptr_t)c;
        __atomic_store_n(slot, v, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_slot_lock);
    return (pthread_cond_t *)(uintptr_t)v;
}
static int b_cond_broadcast(uint32_t *slot) { return pthread_cond_broadcast(get_cond(slot)); }
static int b_cond_wait(uint32_t *slot, uint32_t *mutex) { return pthread_cond_wait(get_cond(slot), get_mutex(mutex)); }

static int b_cond_signal(uint32_t *slot) { return pthread_cond_signal(get_cond(slot)); }
static int b_cond_timedwait(uint32_t *slot, uint32_t *mutex, const struct timespec *t) {
    return pthread_cond_timedwait(get_cond(slot), get_mutex(mutex), t);
}
static int b_cond_destroy(uint32_t *slot) {
    if (*slot > 0xFFFFU) {
        pthread_cond_destroy((pthread_cond_t *)(uintptr_t)*slot);
        free((void *)(uintptr_t)*slot);
    }
    *slot = 0;
    return 0;
}

static int b_sem_init(uint32_t *slot, int shared, unsigned value) {
    (void)shared;
    sem_t *s = malloc(sizeof(*s));
    if (!s) { errno = ENOMEM; return -1; }
    sem_init(s, 0, value);
    *slot = (uint32_t)(uintptr_t)s;
    return 0;
}
static int b_sem_destroy(uint32_t *slot) {
    sem_t *s = (sem_t *)(uintptr_t)*slot;
    if (s) { sem_destroy(s); free(s); }
    *slot = 0;
    return 0;
}
static int b_sem_post(uint32_t *slot) { return sem_post((sem_t *)(uintptr_t)*slot); }
static int b_sem_wait(uint32_t *slot) { return sem_wait((sem_t *)(uintptr_t)*slot); }
static int b_sem_timedwait(uint32_t *slot, const struct timespec *ts) {
    return sem_timedwait((sem_t *)(uintptr_t)*slot, ts);
}

typedef struct {
    uint32_t flags; /* 1 = detached */
    void *stack_base;
    uint32_t stack_size;
    uint32_t guard_size;
    int32_t policy;
    int32_t priority;
} BAttr;

static int b_attr_init(BAttr *a) { memset(a, 0, sizeof(*a)); return 0; }
static int b_attr_destroy(BAttr *a) { (void)a; return 0; }
static int b_attr_setdetachstate(BAttr *a, int s) { a->flags = (uint32_t)(s & 1); return 0; }
static int b_attr_getschedparam(const BAttr *a, int *p) { *p = a->priority; return 0; }
static int b_attr_setschedparam(BAttr *a, const int *p) { a->priority = *p; return 0; }

typedef struct { void *(*fn)(void *); void *arg; } ThreadStart;
static void *thread_main(void *p) {
    ThreadStart s = *(ThreadStart *)p;
    free(p);
    return s.fn(s.arg);
}
static int b_pthread_create(pthread_t *out, const BAttr *a, void *(*fn)(void *), void *arg) {
    pthread_attr_t ga;
    ThreadStart *s = malloc(sizeof(*s));
    if (!s) return EAGAIN;
    s->fn = fn;
    s->arg = arg;
    pthread_attr_init(&ga);
    /* glibc reserves 8 MB by default; Bionic uses 1 MB. */
    pthread_attr_setstacksize(&ga, a && a->stack_size >= 65536 ? a->stack_size : 1024 * 1024);
    if (a && (a->flags & 1)) pthread_attr_setdetachstate(&ga, PTHREAD_CREATE_DETACHED);
    int r = pthread_create(out, &ga, thread_main, s);
    pthread_attr_destroy(&ga);
    if (r) free(s);
    fprintf(stderr, "[bionic] pthread_create(fn=%p) -> %d\n", (void *)fn, r);
    return r;
}

/* --------------------------------------------------------- setjmp/longjmp --
 * glibc's jmp_buf is larger than Bionic's, so use a private 104-byte layout. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type" /* naked: the asm returns */
__attribute__((naked, returns_twice)) static int b_setjmp(void *buf) {
    (void)buf;
    __asm__("mov r12, sp\n"
            "stmia r0!, {r4-r11, r12, lr}\n"
            "vstmia r0, {d8-d15}\n"
            "mov r0, #0\n"
            "bx lr\n");
}
#pragma GCC diagnostic pop
__attribute__((naked, noreturn)) static void b_longjmp(void *buf, int val) {
    (void)buf; (void)val;
    __asm__("ldmia r0!, {r4-r11, r12, lr}\n"
            "mov sp, r12\n"
            "vldmia r0, {d8-d15}\n"
            "movs r0, r1\n"
            "it eq\n"
            "moveq r0, #1\n"
            "bx lr\n");
}

/* ------------------------------------------------------- files and system -- */
typedef struct {
    uint64_t dev;
    uint8_t pad0[4];
    uint32_t ino32, mode, nlink, uid, gid;
    uint64_t rdev;
    uint8_t pad3[4];
    int64_t size;
    uint32_t blksize;
    uint64_t blocks;
    uint32_t atime, atime_ns, mtime, mtime_ns, ctime, ctime_ns;
    uint64_t ino;
} BStat;
_Static_assert(sizeof(BStat) == 104, "Bionic stat must be 104 bytes");

static int conv_stat(int rc, const struct stat *g, BStat *b) {
    if (rc) return rc;
    memset(b, 0, sizeof(*b));
    b->dev = g->st_dev;
    b->ino32 = (uint32_t)g->st_ino;
    b->ino = g->st_ino;
    b->mode = g->st_mode;
    b->nlink = g->st_nlink;
    b->uid = g->st_uid;
    b->gid = g->st_gid;
    b->rdev = g->st_rdev;
    b->size = g->st_size;
    b->blksize = (uint32_t)g->st_blksize;
    b->blocks = (uint64_t)g->st_blocks;
    b->atime = (uint32_t)g->st_atime;
    b->mtime = (uint32_t)g->st_mtime;
    b->ctime = (uint32_t)g->st_ctime;
    return 0;
}
static int b_stat(const char *p, BStat *b) {
    struct stat g;
    char buf[1024];
    return conv_stat(stat(map_path(p, buf, sizeof(buf)), &g), &g, b);
}
static int b_fstat(int fd, BStat *b) {
    struct stat g;
    return conv_stat(fstat(fd, &g), &g, b);
}
static int b_access(const char *p, int mode) {
    char buf[1024];
    return access(map_path(p, buf, sizeof(buf)), mode);
}
static int b_mkdir(const char *p, mode_t mode) {
    char buf[1024];
    return mkdir(map_path(p, buf, sizeof(buf)), mode);
}
static int b_remove(const char *p) {
    char buf[1024];
    return remove(map_path(p, buf, sizeof(buf)));
}
static gzFile b_gzopen(const char *p, const char *mode) {
    char buf[1024];
    return gzopen(map_path(p, buf, sizeof(buf)), mode);
}
static int b_property_get(const char *name, char *value) {
    (void)name;
    value[0] = 0;
    return 0;
}
static int b_open(const char *p, int flags, ...) {
    va_list ap;
    va_start(ap, flags);
    int mode = (flags & O_CREAT) ? va_arg(ap, int) : 0;
    va_end(ap);
    char buf[1024];
    int fd = open(map_path(p, buf, sizeof(buf)), flags, mode);
    if (fd < 0 && g_log_io) fprintf(stderr, "[bionic] open('%s') failed: %s\n", p, strerror(errno));
    return fd;
}

static void *b_mmap(void *a, size_t n, int prot, int flags, int fd, off_t off) {
    void *p = mmap(a, n, prot, flags, fd, off);
    fprintf(stderr, "[bionic] mmap(%zu KB, fd=%d) -> %p\n", n / 1024, fd, p);
    return p;
}

static long b_sysconf(int name) { /* Bionic numbers */
    switch (name) {
        case 39: case 40: return sysconf(_SC_PAGESIZE);
        case 96: return sysconf(_SC_NPROCESSORS_CONF);
        case 97: return sysconf(_SC_NPROCESSORS_ONLN);
        case 98: return sysconf(_SC_PHYS_PAGES);
        default:
            fprintf(stderr, "[bionic] sysconf(%d) unknown\n", name);
            return -1;
    }
}
static int b_strerror_r(int e, char *buf, size_t n) {
    snprintf(buf, n, "%s", strerror(e));
    return 0;
}
static int b_vsnprintf_chk(char *d, size_t n, int flags, size_t cap, const char *fmt, va_list ap) {
    (void)flags; (void)cap;
    return vsnprintf(d, n, fmt, ap);
}
static void b_memset(void *d, size_t n, int c) { memset(d, c, n); } /* __aeabi order */
static void b_memclr(void *d, size_t n) { memset(d, 0, n); }

/* Our own handlers stay in charge of crashes. */
static int b_sigaction(int sig, const void *act, void *old) {
    (void)sig; (void)act;
    if (old) memset(old, 0, 16);
    return 0;
}
static int b_setitimer(int w, const void *n, void *o) { (void)w; (void)n; (void)o; return 0; }

/* The port is offline by design: every socket call fails cleanly. */
static int b_no_net(void) { errno = ENETDOWN; return -1; }

static void *b_dlopen(const char *name, int flags) {
    (void)flags;
    fprintf(stderr, "[bionic] dlopen('%s') -> NULL\n", name ? name : "(self)");
    return NULL;
}
static void *b_dlsym(void *h, const char *name) {
    (void)h;
    void *p = gles2_resolve_symbol(name);
    fprintf(stderr, "[bionic] dlsym('%s') -> %p\n", name, p);
    return p;
}
static int b_dlclose(void *h) { (void)h; return 0; }
static const char *b_dlerror(void) { return "not available"; }

/* ------------------------------------------------------------- unwinding -- */
static uintptr_t g_text_start, g_text_end;
static const void *g_exidx;
static int g_exidx_count;
extern const void *__gnu_Unwind_Find_exidx(const void *pc, int *count);

void bionic_set_exidx(uintptr_t start, uintptr_t end, const void *exidx, int count) {
    g_text_start = start;
    g_text_end = end;
    g_exidx = exidx;
    g_exidx_count = count;
}
static const void *b_find_exidx(const void *pc, int *count) {
    uintptr_t p = (uintptr_t)pc;
    if (g_exidx && p >= g_text_start && p < g_text_end) {
        *count = g_exidx_count;
        return g_exidx;
    }
    return __gnu_Unwind_Find_exidx(pc, count);
}

/* ----------------------------------------------------------------- table -- */
#define P(n) { #n, (void *)n }
#define B(n, f) { n, (void *)f }
#define M(n) { #n, (void *)sf_##n }
static const struct { const char *name; void *addr; } g_table[] = {
    M(acos), M(acosf), M(asin), M(asinf), M(atan), M(atan2), M(atan2f), M(atanf), M(ceil), M(cos),
    M(cosf), M(cosh), M(difftime), M(exp), M(floor), M(floorf), M(fmod), M(frexp), M(hypot),
    M(ldexp), M(log), M(log10), M(modf), M(modff), M(pow), M(powf), M(sin), M(sinf), M(sinh),
    M(sqrt), M(sqrtf), M(strtod), M(tan), M(tanh),
    M(ceilf), M(expf), M(exp2f), M(logf), M(roundf), M(tanf), M(fmaxf), M(fminf), M(fmodf), M(lroundf),
    M(scalbn), M(sincos), M(sincosf),
    B("__isfinite", sf_isfinite), B("__signbit", sf_signbit), B("__fpclassifyd", sf_fpclassify),

    B("__sF", g_sF), B("__swbuf", b_swbuf), B("fopen", b_fopen), B("fdopen", b_fdopen),
    B("tmpfile", b_tmpfile), B("fclose", b_fclose), B("fflush", b_fflush), B("fread", b_fread),
    B("fwrite", b_fwrite), B("fgets", b_fgets), B("fputs", b_fputs), B("fputc", b_fputc),
    B("putc", b_fputc), B("getc", b_getc), B("ungetc", b_ungetc), B("fseek", b_fseek),
    B("fseeko", b_fseek), B("ftell", b_ftell), B("ftello", b_ftell), B("rewind", b_rewind),
    B("clearerr", b_clearerr), B("setvbuf", b_setvbuf), B("fprintf", b_fprintf), B("vfprintf", b_vfprintf),
    B("fscanf", b_fscanf), B("getwc", b_getwc), B("putwc", b_putwc), B("ungetwc", b_ungetwc),
    B("feof", b_feof), B("ferror", b_ferror), B("mbrlen", b_mbrlen),
    B("popen", b_popen), B("pclose", b_pclose), B("system", b_system),

    B("_ctype_", &g_ctype_ptr), B("_tolower_tab_", &g_tolower_ptr),
    B("_toupper_tab_", &g_toupper_ptr), B("mbrtowc", b_mbrtowc), B("wcrtomb", b_wcrtomb),

    B("pthread_mutexattr_init", b_mutexattr_init), B("pthread_mutexattr_destroy", b_mutexattr_destroy),
    B("pthread_mutexattr_settype", b_mutexattr_settype), B("pthread_mutex_init", b_mutex_init),
    B("pthread_mutex_destroy", b_mutex_destroy), B("pthread_mutex_lock", b_mutex_lock),
    B("pthread_mutex_unlock", b_mutex_unlock), B("sem_init", b_sem_init),
    B("sem_destroy", b_sem_destroy), B("sem_post", b_sem_post), B("sem_wait", b_sem_wait),
    B("sem_timedwait", b_sem_timedwait), B("pthread_attr_init", b_attr_init),
    B("pthread_attr_destroy", b_attr_destroy), B("pthread_attr_setdetachstate", b_attr_setdetachstate),
    B("pthread_attr_getschedparam", b_attr_getschedparam),
    B("pthread_attr_setschedparam", b_attr_setschedparam), B("pthread_create", b_pthread_create),
    B("pthread_cond_broadcast", b_cond_broadcast), B("pthread_cond_wait", b_cond_wait),
    B("pthread_cond_signal", b_cond_signal), B("pthread_cond_timedwait", b_cond_timedwait),
    B("pthread_cond_destroy", b_cond_destroy), B("pthread_mutex_trylock", b_mutex_trylock), P(sched_yield),
    P(pthread_detach), P(pthread_equal), P(pthread_getspecific), P(pthread_join),
    P(pthread_key_create), P(pthread_key_delete), P(pthread_once), P(pthread_self),
    P(pthread_setspecific), P(sched_get_priority_max), P(sched_get_priority_min),

    B("setjmp", b_setjmp), B("longjmp", b_longjmp), B("stat", b_stat), B("fstat", b_fstat),
    B("open", b_open), B("sigaction", b_sigaction), B("setitimer", b_setitimer),
    B("dlopen", b_dlopen), B("dlsym", b_dlsym), B("dlclose", b_dlclose), B("dlerror", b_dlerror),
    B("__gnu_Unwind_Find_exidx", b_find_exidx),

    B("socket", b_no_net), B("connect", b_no_net), B("accept", b_no_net), B("bind", b_no_net),
    B("listen", b_no_net), B("getsockopt", b_no_net), B("recv", b_no_net), B("send", b_no_net),
    P(inet_ntop), P(inet_pton), P(poll), P(select),

    P(atol), P(atoll), P(btowc), P(malloc), P(calloc), P(free), P(chmod), P(clock), P(close), P(div), P(fcntl),
    P(getenv), P(getpid), P(gettimeofday), P(gmtime_r), P(ioctl), P(iswctype), P(localtime_r),
    P(lrand48), P(srand48), B("__system_property_get", b_property_get), P(lseek), P(memchr), P(memcmp), P(memcpy), P(memmove), P(memset), B("mkdir", b_mkdir), B("access", b_access),
    P(mkstemp), P(mktime), B("mmap", b_mmap), P(mprotect), P(mremap), P(munmap), P(nanosleep), P(perror),
    P(prctl), P(putchar), P(qsort), P(read), P(realloc), B("remove", b_remove), P(setlocale), P(sleep),
    P(sscanf), P(strcasecmp), P(strcoll), P(strcspn), P(strdup), P(strerror), P(strftime),
    P(strncasecmp), P(strpbrk), P(strptime), P(strrchr), P(strtok), P(strtol), P(strtoll),
    P(strtoul), P(strtoull), P(strxfrm), P(syscall), P(tolower), P(toupper), P(towlower),
    P(towupper), P(umask), P(vsnprintf), P(wcscoll), P(wcsftime), P(wcslen), P(wcsxfrm), P(wctob),
    P(bsearch), P(getcwd), P(getopt), B("optarg", &optarg), B("optind", &optind), P(usleep),
    P(crc32), P(deflate), P(deflateEnd), P(deflateInit2_), P(deflateInit_), P(deflateParams), P(deflateReset),
    P(gzclose), B("gzopen", b_gzopen), P(gzread), P(inflate), P(inflateCopy), P(inflateEnd), P(inflateInit2_),
    P(inflateInit_), P(inflateReset), P(inflateSync), P(uncompress),
    B("__aeabi_memcpy8", memcpy), B("__aeabi_memmove4", memmove), B("__aeabi_memmove8", memmove),
    B("__aeabi_memset4", b_memset), B("__aeabi_memset8", b_memset), B("__aeabi_memclr8", b_memclr),
    B("__vsnprintf_chk", b_vsnprintf_chk), B("strerror_r", b_strerror_r), B("sysconf", b_sysconf),
    P(isalnum), P(isblank), P(islower), P(isupper), P(isxdigit), P(iswalpha), P(iswcntrl), P(iswdigit),
    P(iswlower), P(iswprint), P(iswpunct), P(iswspace), P(iswupper), P(iswxdigit), P(memalign),
    P(strtoimax), P(strtoumax), P(vasprintf), P(vsscanf),
    P(wctype), P(wmemchr), P(wmemcmp), P(wmemcpy), P(wmemmove), P(wmemset), P(write), P(writev),
};

void bionic_init(const char *data_dir) {
    snprintf(g_data_dir, sizeof(g_data_dir), "%s", data_dir);
    pthread_key_t burn;
    pthread_key_create(&burn, NULL); /* some engines treat key 0 as "unset" */
    FILE *std[3] = { stdin, stdout, stderr };
    for (int i = 0; i < 3; i++) {
        g_sF[i].real = std[i];
        g_sF[i].file = (short)i;
    }
    init_ctype();
    g_log_io = getenv("HCR_LOG_IO") != NULL;
}

void *bionic_resolve(const char *name) {
    for (size_t i = 0; i < sizeof(g_table) / sizeof(g_table[0]); i++)
        if (strcmp(g_table[i].name, name) == 0) return g_table[i].addr;
    void *p = gles2_resolve_symbol(name);
    return p ? p : bionic_resolve_symbol(name);
}
