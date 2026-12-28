#include "hcr/mixer.h"

#include "apk/apk_reader.h"

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STB_VORBIS_HEADER_ONLY
#include "hcr/stb_vorbis.c"

#define RATE 44100
#define MAX_SOUNDS 32
#define MAX_VOICES 10 /* as many as the game asks SoundPool for */
#define BLOCK 256

/* SDL is loaded by hand, so that the port still runs where it is missing. */
typedef struct {
    int freq;
    uint16_t format;
    uint8_t channels, silence;
    uint16_t samples, padding;
    uint32_t size;
    void (*callback)(void *, uint8_t *, int);
    void *userdata;
} SdlAudioSpec;

typedef struct {
    char path[96];
    int16_t *pcm; /* interleaved, one frame more than `frames` */
    int frames, channels, rate;
} Sound;

typedef struct {
    const Sound *sound; /* NULL: free */
    int id, loop, paused;
    float volume, rate;
    uint64_t at; /* 32.32 frames */
} Voice;

static struct {
    pthread_mutex_t mu;
    char apk[512];
    Sound sounds[MAX_SOUNDS];
    int nsounds, next_id;
    Voice voices[MAX_VOICES];
    float effects_volume;
    void (*close)(void);
    int calls;
    double worst;
    struct {
        char path[96];
        void *file; /* the whole OGG */
        stb_vorbis *dec;
        int channels, rate, loop, playing;
        float volume;
        int16_t buf[1024][2]; /* decoded, still at the file's rate */
        int have;
        uint64_t at; /* 32.32 frames in buf */
    } music;
} M = { .mu = PTHREAD_MUTEX_INITIALIZER, .effects_volume = 0.5f, .music = { .volume = 0.5f } };

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
static float clampf(float v, float lo, float hi) { return !(v > lo) ? lo : v > hi ? hi : v; }

static void *read_asset(const char *path, size_t *size) {
    char name[160];
    void *data = NULL;
    ApkArchive apk;
    if (strncmp(path, "assets/", 7) == 0) path += 7;
    snprintf(name, sizeof(name), "assets/%s", path);
    if (apk_open(&apk, M.apk) != 0) return NULL;
    if (apk_read_file(&apk, name, &data, size) != 0) data = NULL;
    apk_close(&apk);
    if (!data) fprintf(stderr, "[mixer] %s not found\n", name);
    return data;
}

/* ---- the speaker's thread ---- */
static void add_voice(Voice *v, int32_t *out, int frames) {
    const Sound *s = v->sound;
    uint64_t step = (uint64_t)((double)s->rate / RATE * (double)v->rate * 4294967296.0);
    uint64_t end = (uint64_t)s->frames << 32;
    int gain = (int)(v->volume * 256.0f), right = s->channels - 1;
    for (int i = 0; i < frames; i++, out += 2) {
        if (v->at >= end) {
            if (!v->loop) {
                v->sound = NULL;
                return;
            }
            v->at %= end;
        }
        const int16_t *p = s->pcm + (size_t)(v->at >> 32) * (size_t)s->channels, *q = p + s->channels;
        int f = (int)((uint32_t)v->at >> 17);
        out[0] += (p[0] + ((q[0] - p[0]) * f >> 15)) * gain >> 8;
        out[1] += (p[right] + ((q[right] - p[right]) * f >> 15)) * gain >> 8;
        v->at += step;
    }
}

static int music_refill(void) { /* keeps the last frame, to interpolate from it */
    if (M.music.have > 0) memcpy(M.music.buf[0], M.music.buf[M.music.have - 1], 4);
    int keep = M.music.have > 0, room = 1024 - keep, got = 0;
    for (int tries = 0; tries < 2 && got == 0; tries++) {
        got = stb_vorbis_get_samples_short_interleaved(M.music.dec, 2, M.music.buf[keep], room * 2);
        if (got == 0 && (!M.music.loop || !stb_vorbis_seek_start(M.music.dec))) break;
    }
    if (M.music.have > 0) M.music.at -= (uint64_t)(M.music.have - 1) << 32;
    M.music.have = keep + got;
    return got > 0;
}
static void add_music(int32_t *out, int frames) {
    uint64_t step = (uint64_t)((double)M.music.rate / RATE * 4294967296.0);
    int gain = (int)(M.music.volume * 256.0f);
    for (int i = 0; i < frames; i++, out += 2) {
        while ((int)(M.music.at >> 32) + 1 >= M.music.have)
            if (!music_refill()) {
                M.music.playing = 0;
                return;
            }
        const int16_t *p = M.music.buf[M.music.at >> 32], *q = p + 2;
        int f = (int)((uint32_t)M.music.at >> 17);
        for (int c = 0; c < 2; c++) out[c] += (p[c] + ((q[c] - p[c]) * f >> 15)) * gain >> 8;
        M.music.at += step;
    }
}

static void fill(void *user, uint8_t *bytes, int len) {
    (void)user;
    int16_t *o = (int16_t *)(void *)bytes;
    int32_t mix[BLOCK * 2];
    double t = now_ms();
    pthread_mutex_lock(&M.mu);
    for (int left = len / 4; left > 0;) {
        int n = left < BLOCK ? left : BLOCK;
        memset(mix, 0, sizeof(mix));
        if (M.music.playing) add_music(mix, n);
        for (int i = 0; i < MAX_VOICES; i++)
            if (M.voices[i].sound && !M.voices[i].paused) add_voice(&M.voices[i], mix, n);
        for (int i = 0; i < n * 2; i++) *o++ = (int16_t)(mix[i] > 32767 ? 32767 : mix[i] < -32768 ? -32768 : mix[i]);
        left -= n;
    }
    t = now_ms() - t;
    M.calls++;
    if (t > M.worst) M.worst = t;
    pthread_mutex_unlock(&M.mu);
}

int mixer_init(const char *apk_path) {
    snprintf(M.apk, sizeof(M.apk), "%s", apk_path);
    void *h = dlopen("libSDL-1.2.so.0", RTLD_NOW);
    if (!h) {
        fprintf(stderr, "[mixer] %s\n", dlerror());
        return -1;
    }
    int (*init)(uint32_t) = (int (*)(uint32_t))dlsym(h, "SDL_Init");
    int (*open_audio)(SdlAudioSpec *, SdlAudioSpec *) =
        (int (*)(SdlAudioSpec *, SdlAudioSpec *))dlsym(h, "SDL_OpenAudio");
    void (*pause)(int) = (void (*)(int))dlsym(h, "SDL_PauseAudio");
    char *(*error)(void) = (char *(*)(void))dlsym(h, "SDL_GetError");
    void (*close_audio)(void) = (void (*)(void))dlsym(h, "SDL_CloseAudio");
    if (!init || !open_audio || !pause || !error || !close_audio) return -1;
    SdlAudioSpec want;
    memset(&want, 0, sizeof(want));
    want.freq = RATE;
    want.format = 0x8010; /* signed 16-bit little endian */
    want.channels = 2;
    want.samples = 1024;
    want.callback = fill;
    if (init(0x10 | 0x100000) != 0 || open_audio(&want, NULL) != 0) {
        fprintf(stderr, "[mixer] SDL: %s\n", error());
        return -1;
    }
    M.close = close_audio;
    pause(0);
    fprintf(stderr, "[mixer] SDL output at %d Hz\n", want.freq);
    return 0;
}

void mixer_shutdown(void) {
    if (M.close) M.close(); /* joins the thread that runs fill() */
    M.close = NULL;
}

void mixer_report(void) {
    pthread_mutex_lock(&M.mu);
    int voices = 0;
    for (int i = 0; i < MAX_VOICES; i++) voices += M.voices[i].sound != NULL;
    fprintf(stderr, "[mixer] blocks=%d longest=%.1f ms sounds=%d music=%d\n", M.calls, M.worst, voices,
            M.music.playing);
    M.calls = 0;
    M.worst = 0;
    pthread_mutex_unlock(&M.mu);
}

/* ---- effects ---- */
static const Sound *get_sound(const char *path) {
    for (int i = 0; i < M.nsounds; i++)
        if (strcmp(M.sounds[i].path, path) == 0) return M.sounds[i].pcm ? &M.sounds[i] : NULL;
    if (M.nsounds == MAX_SOUNDS) return NULL;
    Sound s;
    memset(&s, 0, sizeof(s));
    snprintf(s.path, sizeof(s.path), "%s", path);
    size_t size = 0;
    void *file = read_asset(path, &size);
    short *pcm = NULL;
    if (file) s.frames = stb_vorbis_decode_memory(file, (int)size, &s.channels, &s.rate, &pcm);
    free(file);
    if (s.frames > 0 && s.channels >= 1 && s.channels <= 2) {
        size_t frame = (size_t)s.channels * 2;
        s.pcm = malloc((size_t)(s.frames + 1) * frame);
        if (s.pcm) {
            memcpy(s.pcm, pcm, (size_t)s.frames * frame);
            memcpy((char *)s.pcm + (size_t)s.frames * frame, pcm, frame); /* loops join up */
        }
    }
    free(pcm);
    pthread_mutex_lock(&M.mu);
    M.sounds[M.nsounds] = s; /* failures too, so as not to try again each time */
    const Sound *r = s.pcm ? &M.sounds[M.nsounds] : NULL;
    M.nsounds++;
    pthread_mutex_unlock(&M.mu);
    return r;
}
void mixer_preload(const char *path) { get_sound(path); }

int mixer_play(const char *path, int loop, float volume, float rate) {
    const Sound *s = get_sound(path);
    if (!s) return -1;
    pthread_mutex_lock(&M.mu);
    Voice *v = NULL;
    for (int i = 0; i < MAX_VOICES; i++) { /* a free one, or else the oldest that does not loop */
        Voice *c = &M.voices[i];
        if (!c->sound) {
            v = c;
            break;
        }
        if (!c->loop && (!v || c->id < v->id)) v = c;
    }
    int id = -1;
    if (v) {
        id = ++M.next_id;
        *v = (Voice){ s, id, loop, 0, clampf(volume, 0, 1), clampf(rate, 0.5f, 2), 0 };
    }
    pthread_mutex_unlock(&M.mu);
    return id;
}

static Voice *voice(int id) {
    for (int i = 0; i < MAX_VOICES; i++)
        if (M.voices[i].sound && M.voices[i].id == id) return &M.voices[i];
    return NULL;
}
void mixer_set_rate(int id, float rate) {
    pthread_mutex_lock(&M.mu);
    Voice *v = voice(id);
    if (v) v->rate = clampf(rate, 0.5f, 2);
    pthread_mutex_unlock(&M.mu);
}
void mixer_set_volume(int id, float volume) {
    pthread_mutex_lock(&M.mu);
    Voice *v = voice(id);
    if (v) v->volume = clampf(volume, 0, 1);
    pthread_mutex_unlock(&M.mu);
}
void mixer_control(int id, int what) {
    pthread_mutex_lock(&M.mu);
    for (int i = 0; i < MAX_VOICES; i++) {
        Voice *v = &M.voices[i];
        if (!v->sound || (id != -1 && v->id != id)) continue;
        if (what == MIX_STOP) v->sound = NULL;
        else v->paused = what == MIX_PAUSE;
    }
    pthread_mutex_unlock(&M.mu);
}
float mixer_effects_volume(void) { return M.effects_volume; }
void mixer_set_effects_volume(float volume) {
    pthread_mutex_lock(&M.mu);
    M.effects_volume = clampf(volume, 0, 1);
    for (int i = 0; i < MAX_VOICES; i++) M.voices[i].volume = M.effects_volume;
    pthread_mutex_unlock(&M.mu);
}

/* ---- music ---- */
void mixer_music_play(const char *path, int loop) {
    if (!M.music.dec || strcmp(M.music.path, path) != 0) {
        size_t size = 0;
        int err = 0;
        void *file = read_asset(path, &size);
        stb_vorbis *dec = file ? stb_vorbis_open_memory(file, (int)size, &err, NULL) : NULL;
        if (!dec) {
            fprintf(stderr, "[mixer] cannot play %s (%d)\n", path, err);
            free(file);
            return;
        }
        stb_vorbis_info info = stb_vorbis_get_info(dec);
        pthread_mutex_lock(&M.mu);
        stb_vorbis *old = M.music.dec;
        void *old_file = M.music.file;
        snprintf(M.music.path, sizeof(M.music.path), "%s", path);
        M.music.file = file;
        M.music.dec = dec;
        M.music.rate = (int)info.sample_rate;
        M.music.channels = info.channels;
        M.music.have = 0;
        M.music.at = 0;
        pthread_mutex_unlock(&M.mu);
        if (old) stb_vorbis_close(old);
        free(old_file);
    } else {
        mixer_music_rewind();
    }
    pthread_mutex_lock(&M.mu);
    M.music.loop = loop;
    M.music.playing = 1;
    pthread_mutex_unlock(&M.mu);
}
void mixer_music_rewind(void) {
    pthread_mutex_lock(&M.mu);
    if (M.music.dec) stb_vorbis_seek_start(M.music.dec);
    M.music.have = 0;
    M.music.at = 0;
    pthread_mutex_unlock(&M.mu);
}
void mixer_music_control(int what) {
    if (what == MIX_STOP) mixer_music_rewind();
    pthread_mutex_lock(&M.mu);
    M.music.playing = what == MIX_RESUME && M.music.dec;
    pthread_mutex_unlock(&M.mu);
}
int mixer_music_playing(void) { return M.music.playing; }
float mixer_music_volume(void) { return M.music.volume; }
void mixer_set_music_volume(float volume) { M.music.volume = clampf(volume, 0, 1); }
