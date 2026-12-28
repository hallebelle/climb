#include "hcr/prefs.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { char *key, *value; } Entry;
static Entry *g_all;
static int g_n, g_cap, g_dirty;
static char g_path[1024];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static Entry *find(const char *key) {
    for (int i = 0; i < g_n; i++) if (strcmp(g_all[i].key, key) == 0) return &g_all[i];
    return NULL;
}
static void put(const char *key, const char *value) {
    Entry *e = find(key);
    if (e && strcmp(e->value, value) == 0) return;
    char *v = strdup(value);
    if (!v) return;
    if (!e) {
        if (g_n == g_cap) {
            int cap = g_cap ? g_cap * 2 : 256;
            Entry *p = realloc(g_all, sizeof(*p) * (size_t)cap);
            if (!p) { free(v); return; }
            g_all = p;
            g_cap = cap;
        }
        char *k = strdup(key);
        if (!k) { free(v); return; }
        e = &g_all[g_n++];
        e->key = k;
        e->value = NULL;
    }
    free(e->value);
    e->value = v;
    g_dirty = 1;
}

/* '\\', '\n', '\r' and, in keys, '=' are written as a backslash and a letter. */
static void write_escaped(FILE *f, const char *s, int key) {
    for (; *s; s++) {
        if (*s == '\\') fputs("\\\\", f);
        else if (*s == '\n') fputs("\\n", f);
        else if (*s == '\r') fputs("\\r", f);
        else if (*s == '=' && key) fputs("\\e", f);
        else fputc(*s, f);
    }
}
static void unescape(char *s) {
    char *w = s;
    for (; *s; s++) {
        if (*s != '\\' || !s[1]) { *w++ = *s; continue; }
        s++;
        *w++ = *s == 'n' ? '\n' : *s == 'r' ? '\r' : *s == 'e' ? '=' : *s;
    }
    *w = 0;
}

void prefs_init(const char *dir) {
    snprintf(g_path, sizeof(g_path), "%s/preferences.txt", dir);
    FILE *f = fopen(g_path, "r");
    if (!f) return;
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&line, &cap, f)) > 0) {
        if (line[n - 1] == '\n') line[n - 1] = 0;
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        unescape(line);
        unescape(eq + 1);
        put(line, eq + 1);
    }
    free(line);
    fclose(f);
    g_dirty = 0;
}

char *prefs_get(const char *key) {
    pthread_mutex_lock(&g_lock);
    Entry *e = find(key);
    char *v = e ? strdup(e->value) : NULL;
    pthread_mutex_unlock(&g_lock);
    return v;
}
void prefs_set(const char *key, const char *value) {
    pthread_mutex_lock(&g_lock);
    put(key, value);
    pthread_mutex_unlock(&g_lock);
}
void prefs_flush(void) {
    pthread_mutex_lock(&g_lock);
    if (g_dirty) { /* never leave a half-written file if the console is switched off */
        char tmp[1040];
        snprintf(tmp, sizeof(tmp), "%s.new", g_path);
        FILE *f = fopen(tmp, "w");
        int ok = f != NULL;
        for (int i = 0; f && i < g_n; i++) {
            write_escaped(f, g_all[i].key, 1);
            fputc('=', f);
            write_escaped(f, g_all[i].value, 0);
            fputc('\n', f);
        }
        if (f) {
            ok = fflush(f) == 0 && fsync(fileno(f)) == 0 && !ferror(f);
            ok = fclose(f) == 0 && ok;
        }
        if (ok && rename(tmp, g_path) == 0) g_dirty = 0;
        else fprintf(stderr, "[prefs] saving %s failed\n", g_path);
    }
    pthread_mutex_unlock(&g_lock);
}
