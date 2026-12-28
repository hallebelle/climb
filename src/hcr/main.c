/* Hill Climb Racing 1.48.1: loads libgame.so (cocos2d-x 2.0), starts it like
 * Cocos2dxActivity and Cocos2dxRenderer do and draws in software. */
#include "apk/apk_reader.h"
#include "hcr/bionic.h"
#include "hcr/gles2_shim.h"
#include "hcr/input.h"
#include "hcr/jni.h"
#include "hcr/mixer.h"
#include "hcr/prefs.h"
#include "hcr/present.h"
#include "loader/so_loader.h"
#include "platform/miyoo_fb.h"

#include <elf.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <malloc.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define SF __attribute__((pcs("aapcs")))
#define LIB_PATH "lib/armeabi-v7a/libgame.so"
#define NEW_ONLY "assets/stages/bog/bogland-day-sky_HD.png" /* not in the old versions */
#define JNI_PREFIX "Java_org_cocos2dx_lib_"

static SoModule g_mod;
static volatile sig_atomic_t g_quit;
static const char *volatile g_stage = "startup";

static void term_handler(int sig) { (void)sig; g_quit = 1; }

static void print_addr(const char *name, uintptr_t v) {
    if (v >= g_mod.load_bias && v < g_mod.load_bias + g_mod.size)
        fprintf(stderr, "  %s=lib+0x%lx\n", name, (unsigned long)(v - g_mod.load_bias));
    else
        fprintf(stderr, "  %s=0x%lx\n", name, (unsigned long)v);
}

static void crash_handler(int sig, siginfo_t *info, void *uctx) {
    const mcontext_t *mc = &((ucontext_t *)uctx)->uc_mcontext;
    fprintf(stderr, "\n[CRASH] sig=%d addr=%p stage=%s\n", sig, info ? info->si_addr : NULL, g_stage);
    print_addr("pc", mc->arm_pc);
    print_addr("lr", mc->arm_lr);
    print_addr("r0", mc->arm_r0);
    print_addr("r1", mc->arm_r1);
    print_addr("r2", mc->arm_r2);
    print_addr("r3", mc->arm_r3);
    fprintf(stderr, "  stack:");
    const uintptr_t *sp = (const uintptr_t *)(uintptr_t)mc->arm_sp;
    for (int i = 0; i < 160; i++)
        if (sp[i] >= g_mod.load_bias && sp[i] < g_mod.load_bias + g_mod.size)
            fprintf(stderr, " 0x%lx", (unsigned long)(sp[i] - g_mod.load_bias));
    fprintf(stderr, "\n");
    _exit(128 + sig);
}

static void install_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = crash_handler;
    sa.sa_flags = SA_SIGINFO;
    int sigs[] = { SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE };
    for (size_t i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) sigaction(sigs[i], &sa, NULL);
    signal(SIGINT, term_handler);
    signal(SIGTERM, term_handler);
    signal(SIGPIPE, SIG_IGN);
}

static void *entry(const char *name) {
    char full[160];
    snprintf(full, sizeof(full), JNI_PREFIX "%s", name);
    void *p = so_find_symbol(&g_mod, full);
    if (!p) {
        fprintf(stderr, "[main] missing entry point %s\n", full);
        exit(1);
    }
    return p;
}

static void stage(const char *s) {
    g_stage = s;
    fprintf(stderr, "[main] ---- %s\n", s);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

/* Memory the game itself holds. RSS would also count the emulator under qemu. */
static double heap_mb(void) {
    struct mallinfo mi = mallinfo();
    return ((double)(unsigned)mi.uordblks + (double)(unsigned)mi.hblkhd) / 1048576.0;
}
/* What the allocator took from the system, including fragmentation. */
static double footprint_mb(void) {
    struct mallinfo mi = mallinfo();
    return ((double)(unsigned)mi.arena + (double)(unsigned)mi.hblkhd) / 1048576.0;
}

/* Reads a "Key:   123 kB" line; -1 if the kernel does not report it. */
static long proc_kb(const char *file, const char *key) {
    char line[160];
    long v = -1;
    FILE *f = fopen(file, "r");
    if (!f) return -1;
    size_t n = strlen(key);
    while (v < 0 && fgets(line, sizeof(line), f))
        if (strncmp(line, key, n) == 0 && line[n] == ':') v = atol(line + n + 1);
    fclose(f);
    return v;
}

/* CPU time used by all threads of this process. */
static double cpu_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

/* Last resort if the engine hangs: say where, so the log is still useful. */
static void alarm_handler(int sig) {
    (void)sig;
    static const char msg[] = "\n[main] TIMEOUT, stage: ";
    const char *s = g_stage;
    if (write(2, msg, sizeof(msg) - 1) < 0 || write(2, s, strlen(s)) < 0 || write(2, "\n", 1) < 0) {}
    _exit(3);
}

static void save_ppm(const char *dir, int frame, const uint16_t *px, int w, int h) {
    char path[PATH_MAX + 32];
    snprintf(path, sizeof(path), "%s/shot_%05d.ppm", dir, frame);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; i++) {
        unsigned r = px[i] >> 11, g = px[i] >> 5 & 63, b = px[i] & 31;
        fputc((int)(r << 3 | r >> 2), f);
        fputc((int)(g << 2 | g >> 4), f);
        fputc((int)(b << 3 | b >> 2), f);
    }
    fclose(f);
}

typedef void (*fn_v)(void *, void *);
typedef void (*fn_str)(void *, void *, void *);
typedef void (*fn_size)(void *, void *, int, int);
typedef uint8_t (*fn_key)(void *, void *, int);
typedef SF void (*fn_touch)(void *, void *, int, float, float); /* pointer, x, y in pixels */
typedef void (*fn_move)(void *, void *, void *, void *, void *); /* the same, as arrays */

static void *g_env, *g_cls;
static fn_touch g_touch_begin, g_touch_end;
static fn_move g_touch_move;
static fn_key g_key;
static int g_w = 640, g_h = 480;

static void on_touch(int action, int pointer, float x, float y) {
    int32_t id = pointer;
    x *= (float)g_w;
    y *= (float)g_h;
    if (action == 0) g_touch_begin(g_env, g_cls, id, x, y);
    else if (action == 1) g_touch_end(g_env, g_cls, id, x, y);
    else g_touch_move(g_env, g_cls, jni_array('I', &id, 1), jni_array('F', &x, 1), jni_array('F', &y, 1));
}
static void on_key(int code, int down) { if (down) g_key(g_env, g_cls, code); }
static void on_exit_menu(void) { g_quit = 1; }

/* The game keeps the coins of a race only if it is left through the pause menu.
 * MENU does that for the player: pause, EXIT, OK. Pressed again it quits at once. */
static int g_leaving;
static void on_quit(void) {
    if (g_leaving || !jni_race()) g_quit = 1;
    g_leaving = 1;
}
static void leave_race(void) {
    static int out;
    int t = g_leaving++ % 30;
    if (!jni_race() ? ++out > 20 : g_leaving > 300) g_quit = 1;
    else if (jni_race() == RACE_DRIVING && t == 1) on_key(AKEYCODE_BACK, 1);
    else if (jni_race() == RACE_PAUSED && (t == 25 || t == 29)) /* on EXIT and on OK, which overlap */
        on_touch(t == 29, 0, 0.5f, 343.0f / 480.0f);
}

/* The console's timer ticks every 10 ms, so sleeps end late, by up to two ticks.
 * Learn by how much, sleep only what is safe and give the core away for the rest. */
static double g_oversleep = 10.0;
static void wait_until(double t) {
    double a = now_ms(), ask = t - a - g_oversleep;
    if (ask > 0.5) {
        usleep((useconds_t)(ask * 1000.0));
        double over = now_ms() - a - ask;
        g_oversleep = over > g_oversleep * 0.99 ? over : g_oversleep * 0.99;
        if (g_oversleep < 0.5) g_oversleep = 0.5;
        if (g_oversleep > 20.0) g_oversleep = 20.0;
    }
    while (now_ms() < t) sched_yield();
}

/* Looks for the game in a folder, whatever the file is called. */
static size_t find_apk(const char *dir, char *out, size_t cap) {
    DIR *d = opendir(dir);
    struct dirent64 *e;
    size_t best = 0;
    while (d && (e = readdir64(d))) {
        size_t n = strlen(e->d_name);
        char path[PATH_MAX];
        ApkArchive apk;
        if (n < 5 || strcasecmp(e->d_name + n - 4, ".apk") != 0 || e->d_name[0] == '.') continue;
        if (snprintf(path, sizeof(path), "%s/%s", dir, e->d_name) >= (int)sizeof(path)) continue;
        if (apk_open(&apk, path) != 0) continue;
        size_t lib = apk_file_size(&apk, NEW_ONLY) ? apk_file_size(&apk, LIB_PATH) : 0;
        apk_close(&apk);
        fprintf(stderr, "[main] %s: %s\n", e->d_name, lib ? "usable" : "not this game, or an old version");
        if (lib && (!best || lib < best) && strlen(path) < cap) {
            best = lib;
            strcpy(out, path);
        }
    }
    if (d) closedir(d);
    return best;
}

int main(int argc, char **argv) {
    const char *apk_path = ".", *data = "userdata";
    int frames = 0, verbose = 0, detail = -1, seconds = 0, shot_every = 0;
    struct { int frame, x, y, hold; } taps[32];
    struct { int frame, code, hold; } keys[32];
    int ntaps = 0, nkeys = 0, stats = 60, can_skip = 1;
    for (int i = 1; i < argc; i++) {
        int more = i + 1 < argc;
        if (!strcmp(argv[i], "--frames") && more) frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gl-verbose") && more) verbose = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gl-frame") && more) detail = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && more) seconds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shot-every") && more) shot_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tap") && more && ntaps < 32) { /* frame,x,y,hold */
            if (sscanf(argv[++i], "%d,%d,%d,%d", &taps[ntaps].frame, &taps[ntaps].x,
                       &taps[ntaps].y, &taps[ntaps].hold) != 4) return 2;
            ntaps++;
        }
        else if (!strcmp(argv[i], "--key") && more && nkeys < 32) { /* frame,Android keycode or -1 for MENU,hold */
            if (sscanf(argv[++i], "%d,%d,%d", &keys[nkeys].frame, &keys[nkeys].code,
                       &keys[nkeys].hold) != 3) return 2;
            nkeys++;
        }
        else if (!strcmp(argv[i], "--stats") && more) stats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-skip")) can_skip = 0; /* draw every frame */
        else if (!strcmp(argv[i], "--data") && more) data = argv[++i];
        else if (!strcmp(argv[i], "--size") && more) {
            if (sscanf(argv[++i], "%dx%d", &g_w, &g_h) != 2 || g_w <= 0 || g_h <= 0) return 2;
        } else apk_path = argv[i];
    }
    setvbuf(stderr, NULL, _IOLBF, 0);
    install_handlers();
    if (seconds > 0) {
        signal(SIGALRM, alarm_handler);
        alarm((unsigned)seconds + 60);
    }
    double t_start = now_ms();
    char found[PATH_MAX];
    struct stat sb;
    if (stat(apk_path, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        size_t lib = find_apk(apk_path, found, sizeof(found));
        if (!lib) {
            fprintf(stderr, "[main] no usable APK in %s\n", apk_path);
            return 1;
        }
        apk_path = found;
        fprintf(stderr, "[main] using %s\n", found);
    }
    char apk_abs[PATH_MAX], data_abs[PATH_MAX - 16];
    mkdir(data, 0755);
    if (!realpath(apk_path, apk_abs) || !realpath(data, data_abs)) {
        perror("[main] APK or data directory");
        return 1;
    }
    bionic_init(data_abs);
    prefs_init(data_abs);
    char cache[PATH_MAX];
    snprintf(cache, sizeof(cache), "%s/cache", data_abs);
    gles2_init(g_w, g_h, verbose, detail, cache);
    jni_init(on_exit_menu);

    MiyooFb fb;
    int fb_ok = miyoo_fb_init(&fb) == 0;
    if (fb_ok) { /* it pins this thread to a core, and the engine's threads would inherit that */
        cpu_set_t all;
        CPU_ZERO(&all);
        CPU_SET(0, &all);
        CPU_SET(1, &all);
        sched_setaffinity(0, sizeof(all), &all);
        present_start(&fb);
    }

    mixer_init(apk_abs);

    stage("load library");
    ApkArchive apk;
    void *so = NULL;
    size_t so_size = 0;
    if (apk_open(&apk, apk_abs) != 0 || apk_read_file(&apk, LIB_PATH, &so, &so_size) != 0) {
        fprintf(stderr, "[main] cannot read %s from %s\n", LIB_PATH, apk_abs);
        return 1;
    }
    apk_close(&apk); /* the engine opens the APK itself */
    Elf32_Phdr exidx;
    memset(&exidx, 0, sizeof(exidx));
    const Elf32_Ehdr *eh = so;
    const Elf32_Phdr *ph = (const Elf32_Phdr *)((const char *)so + eh->e_phoff);
    for (int i = 0; i < eh->e_phnum; i++) if (ph[i].p_type == PT_ARM_EXIDX) exidx = ph[i];
    if (so_load_from_memory(&g_mod, so, so_size, bionic_resolve) != 0) return 1;
    free(so);
    bionic_set_exidx(g_mod.load_bias, g_mod.load_bias + g_mod.size,
                        (const void *)(g_mod.load_bias + exidx.p_vaddr), (int)(exidx.p_memsz / 8));

    void *env = g_env = jni_env();
    void *cls = g_cls = jni_class("org/cocos2dx/lib/Cocos2dxRenderer");
    int (*onload)(void *, void *) = (int (*)(void *, void *))so_find_symbol(&g_mod, "JNI_OnLoad");
    stage("JNI_OnLoad");
    if (onload) fprintf(stderr, "[main] JNI version 0x%x\n", onload(jni_vm(), NULL));
    stage("nativeSetPaths");
    ((fn_str)entry("Cocos2dxActivity_nativeSetPaths"))(env, cls, jni_string(apk_abs));
    stage("nativeInit");
    ((fn_size)entry("Cocos2dxRenderer_nativeInit"))(env, cls, g_w, g_h);
    stage("nativeResize");
    ((fn_size)entry("Cocos2dxRenderer_nativeResize"))(env, cls, g_w, g_h);
    jni_release_locals();

    fn_v render = (fn_v)entry("Cocos2dxRenderer_nativeRender");
    g_touch_begin = (fn_touch)entry("Cocos2dxRenderer_nativeTouchesBegin");
    g_touch_end = (fn_touch)entry("Cocos2dxRenderer_nativeTouchesEnd");
    g_touch_move = (fn_move)entry("Cocos2dxRenderer_nativeTouchesMove");
    g_key = (fn_key)entry("Cocos2dxRenderer_nativeKeyDown");
    input_init(&(InputSink){ on_touch, on_key, on_quit });
    stage("main loop");
    double t0 = now_ms(), next = t0, sum = 0, worst = 0, rsum = 0, rworst = 0, win_t = t0, win_cpu = cpu_ms();
    int win_n = 0, nslow = 0, nskip = 0, skipped = 0;
    fprintf(stderr, "[main] startup took %.1fs\n", (t0 - t_start) / 1000.0);
    int f = 0;
    for (; !g_quit && (frames <= 0 || f < frames) &&
           (seconds <= 0 || now_ms() - t_start < seconds * 1000.0); f++) {
        for (int i = 0; i < ntaps; i++) {
            int down = f == taps[i].frame, up = f == taps[i].frame + taps[i].hold;
            if (down || up) /* the pointer number is the option's position: several fingers */
                on_touch(up, i, (float)taps[i].x / (float)g_w, (float)taps[i].y / (float)g_h);
        }
        for (int i = 0; i < nkeys; i++) {
            int down = f == keys[i].frame;
            if (!down && f != keys[i].frame + keys[i].hold) continue;
            if (keys[i].code >= 0) on_key(keys[i].code, down);
            else if (down) on_quit();
        }
        input_poll(jni_race() == RACE_DRIVING);
        if (g_leaving) leave_race();
        /* A whole frame behind: advance the game without drawing, but show at least every third. */
        int skip = can_skip && nskip < 2 && now_ms() - next > 1000.0 / 60.0 && !(shot_every > 0 && f % shot_every == 0);
        nskip = skip ? nskip + 1 : 0;
        skipped += skip;
        gles2_begin_frame(f, skip);
        struct rusage ru0;
        getrusage(RUSAGE_SELF, &ru0);
        long flt0 = ru0.ru_majflt;
        double c0 = cpu_ms();
        double a = now_ms();
        render(env, cls);
        double b = now_ms();
        jni_release_locals();
        sum += b - a;
        if (b - a > 40.0 && nslow++ < 200) { /* CPU work, or waiting for the card? */
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
            fprintf(stderr, "[main] slow frame %d: %.0f ms, cpu %.0f ms, page reads %ld\n", f, b - a,
                    cpu_ms() - c0, ru.ru_majflt - flt0);
        }
        if (b - a > worst) worst = b - a;
        win_n++;
        int print = stats > 0 && (f < 5 || f % stats == 0);
        int sw, sh, buf;
        uint16_t *image = gles2_end_frame(f, print, &sw, &sh, &buf);
        double raster = gles2_take_raster_ms();
        rsum += raster;
        if (raster > rworst) rworst = raster;
        if (image) {
            input_draw_cursor(image, sw, sh);
            if (shot_every > 0 && f % shot_every == 0) save_ppm(data_abs, f, image, sw, sh);
            gles2_set_buffer(present_submit(image, sw, sh, buf));
        }
        if (print) {
            double t = now_ms(), c = cpu_ms();
            fprintf(stderr, "[main] frame %d t=%.0fs step avg=%.1f max=%.1f raster avg=%.1f max=%.1f ms cpu=%.1f ms/frame fps=%.1f shown=%.1f\n",
                    f, (t - t_start) / 1000.0, sum / win_n, worst, rsum / win_n, rworst, (c - win_cpu) / win_n,
                    win_n * 1000.0 / (t - win_t), (win_n - skipped) * 1000.0 / (t - win_t));
            fprintf(stderr, "[main]   heap=%.1fMB footprint=%.1fMB rss=%ldKB anon=%ldKB swap=%ldKB | "
                    "system available=%ldKB free=%ldKB\n", heap_mb(), footprint_mb(),
                    proc_kb("/proc/self/status", "VmRSS"), proc_kb("/proc/self/status", "RssAnon"),
                    proc_kb("/proc/self/status", "VmSwap"), proc_kb("/proc/meminfo", "MemAvailable"),
                    proc_kb("/proc/meminfo", "MemFree"));
            present_report();
            mixer_report();
            sum = worst = rsum = rworst = 0;
            win_n = skipped = 0;
            win_t = now_ms();
            win_cpu = cpu_ms();
        }
        next += 1000.0 / 60.0;
        double left = next - now_ms();
        if (left > 0) wait_until(next);
        else if (left < -50.0) next = now_ms(); /* catch up small delays, forget big ones */
    }
    fprintf(stderr, "[main] %d frames in %.1fs\n", f, (now_ms() - t0) / 1000.0);
    gles2_print_summary();
    stage("save");
    ((fn_v)entry("Cocos2dxRenderer_nativeOnPause"))(env, cls);
    prefs_flush(); /* launch.sh runs sync afterwards */
    mixer_shutdown();
    present_stop();
    if (fb_ok) miyoo_fb_shutdown(&fb);
    /* Engine threads are still running: skip destructors. */
    fflush(NULL);
    _exit(0);
}
