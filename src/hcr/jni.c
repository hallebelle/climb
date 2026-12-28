#include "hcr/jni.h"

#include "hcr/mixer.h"
#include "hcr/prefs.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SF __attribute__((pcs("aapcs")))

typedef union {
    uint8_t z; int8_t b; uint16_t c; int16_t s;
    int32_t i; int64_t j; float f; double d; void *l;
} JValue;

typedef enum { K_CLASS = 1, K_OBJECT, K_STRING, K_ARRAY } Kind;

#define OBJ_MAGIC 0x4A4A4F42U
typedef struct Obj {
    uint32_t magic;
    int refs; /* < 0: permanent */
    Kind kind;
    const char *cls;
    char *str;       /* K_STRING / K_CLASS name */
    uint16_t *utf16; /* lazily built */
    char elem;       /* K_ARRAY element type: Z B C S I J F D L */
    int len;
    void *data;
} Obj;

typedef struct Method {
    struct Method *next;
    char *cls, *name, *sig;
    char ret;
    int seen;
} Method;

static void (*g_quit)(void);
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static Method *g_methods;
static Obj *g_classes[256];
static int g_nclasses;

/* ---- objects and references ---- */
static __thread Obj **t_locals;
static __thread int t_nlocals, t_cap;

static void obj_unref(Obj *o) {
    if (!o || o->magic != OBJ_MAGIC || o->refs < 0) return;
    if (__atomic_sub_fetch(&o->refs, 1, __ATOMIC_ACQ_REL) > 0) return;
    if (o->kind == K_ARRAY && o->elem == 'L')
        for (int i = 0; i < o->len; i++) obj_unref(((Obj **)o->data)[i]);
    o->magic = 0;
    free(o->str);
    free(o->utf16);
    free(o->data);
    free(o);
}
static void obj_ref(Obj *o) {
    if (o && o->magic == OBJ_MAGIC && o->refs >= 0) __atomic_add_fetch(&o->refs, 1, __ATOMIC_ACQ_REL);
}
/* Records a reference the current native frame owns. */
static Obj *local(Obj *o) {
    if (!o || o->refs < 0) return o;
    if (t_nlocals == t_cap) {
        int cap = t_cap ? t_cap * 2 : 64;
        Obj **p = realloc(t_locals, sizeof(*p) * (size_t)cap);
        if (!p) return o;
        t_locals = p;
        t_cap = cap;
    }
    t_locals[t_nlocals++] = o;
    return o;
}
void jni_release_locals(void) {
    while (t_nlocals > 0) obj_unref(t_locals[--t_nlocals]);
}

static Obj *new_obj(Kind kind, const char *cls) {
    Obj *o = calloc(1, sizeof(*o));
    if (!o) abort();
    o->magic = OBJ_MAGIC;
    o->refs = 1;
    o->kind = kind;
    o->cls = cls;
    return o;
}
static Obj *new_string(const char *s) {
    Obj *o = new_obj(K_STRING, "java/lang/String");
    o->str = strdup(s ? s : "");
    return local(o);
}
static size_t elem_size(char e) {
    switch (e) {
        case 'Z': case 'B': return 1;
        case 'C': case 'S': return 2;
        case 'J': case 'D': return 8;
        case 'L': return sizeof(void *);
        default: return 4;
    }
}
static Obj *new_array(char elem, int len) {
    Obj *o = new_obj(K_ARRAY, "[");
    o->elem = elem;
    o->len = len < 0 ? 0 : len;
    o->data = calloc((size_t)o->len + 1, elem_size(elem));
    if (!o->data) abort();
    return local(o);
}
static Obj *as(void *p, Kind k) {
    Obj *o = p;
    return o && o->magic == OBJ_MAGIC && o->kind == k ? o : NULL;
}

void *jni_class(const char *name) {
    char norm[256];
    snprintf(norm, sizeof(norm), "%s", name ? name : "java/lang/Object");
    for (char *p = norm; *p; p++) if (*p == '.') *p = '/';
    pthread_mutex_lock(&g_lock);
    Obj *found = NULL;
    for (int i = 0; i < g_nclasses && !found; i++)
        if (strcmp(g_classes[i]->str, norm) == 0) found = g_classes[i];
    if (!found) {
        found = new_obj(K_CLASS, "java/lang/Class");
        found->str = strdup(norm);
        found->refs = -1;
        if (g_nclasses < 256) g_classes[g_nclasses++] = found;
        fprintf(stderr, "[jni] class %s\n", norm);
    }
    pthread_mutex_unlock(&g_lock);
    return found;
}
void *jni_string(const char *s) { return new_string(s); }
void *jni_array(char type, const void *data, int count) {
    Obj *o = new_array(type, count);
    memcpy(o->data, data, (size_t)o->len * elem_size(type));
    return o;
}

/* ---- methods ---- */
static const char *class_of(void *c) {
    Obj *o = c;
    if (!o || o->magic != OBJ_MAGIC) return "?";
    return o->kind == K_CLASS ? o->str : o->cls;
}
static void *j_NewLocalRef(void *e, void *o);
static void *get_method(void *env, void *cls, const char *name, const char *sig) {
    (void)env;
    const char *cn = class_of(cls);
    pthread_mutex_lock(&g_lock);
    Method *m = g_methods;
    while (m && (strcmp(m->name, name) || strcmp(m->sig, sig) || strcmp(m->cls, cn))) m = m->next;
    if (!m) {
        m = calloc(1, sizeof(*m));
        if (!m) abort();
        m->cls = strdup(cn);
        m->name = strdup(name);
        m->sig = strdup(sig);
        const char *r = strchr(sig, ')');
        m->ret = r ? r[1] : sig[0]; /* fields use the bare type */
        m->next = g_methods;
        g_methods = m;
    }
    pthread_mutex_unlock(&g_lock);
    return m;
}

#define MAX_ARGS 16
static const char *next_type(const char *p, char *out) {
    *out = *p;
    if (*p == '[') {
        while (*p == '[') p++;
        *out = 'L';
    }
    if (*p == 'L') {
        while (*p && *p != ';') p++;
        *out = 'L';
    }
    return *p ? p + 1 : p;
}
static void collect(const Method *m, va_list ap, JValue *v) {
    const char *p = strchr(m->sig, '(');
    if (!p) return;
    p++;
    for (int n = 0; *p && *p != ')' && n < MAX_ARGS; n++) {
        char t;
        p = next_type(p, &t);
        switch (t) {
            case 'J': v[n].j = va_arg(ap, int64_t); break;
            case 'D': v[n].d = va_arg(ap, double); break;
            case 'F': v[n].f = (float)va_arg(ap, double); break;
            case 'L': v[n].l = va_arg(ap, void *); break;
            default: v[n].i = va_arg(ap, int); break;
        }
    }
}

static void log_first(Method *m, const JValue *v) {
    if (__atomic_exchange_n(&m->seen, 1, __ATOMIC_RELAXED)) return;
    fprintf(stderr, "[jni] call %s.%s%s", m->cls, m->name, m->sig);
    const char *p = strchr(m->sig, '(');
    if (p) p++;
    for (int n = 0; p && *p && *p != ')' && n < MAX_ARGS; n++) {
        char t;
        p = next_type(p, &t);
        Obj *s = t == 'L' ? as(v[n].l, K_STRING) : NULL;
        if (s) fprintf(stderr, " \"%.100s\"", s->str);
        else if (t == 'F') fprintf(stderr, " %f", (double)v[n].f);
        else if (t == 'L') fprintf(stderr, " <obj>");
        else fprintf(stderr, " %d", v[n].i);
    }
    fprintf(stderr, "\n");
}

/* Cocos2dxUserDefault: get*ForKey(key, fallback) and set*ForKey(key, value). */
static int user_default(const Method *m, const JValue *v, JValue *r) {
    Obj *key = as(v[0].l, K_STRING);
    if (strcmp(m->name, "flush") == 0) {
        prefs_flush();
        return 1;
    }
    if (!key) return 0;
    char num[64], *old;
    if (strncmp(m->name, "set", 3) == 0) {
        char t = strchr(m->sig, ';')[1];
        Obj *s = t == 'L' ? as(v[1].l, K_STRING) : NULL;
        if (t == 'F') snprintf(num, sizeof(num), "%.9g", (double)v[1].f);
        else if (t == 'D') snprintf(num, sizeof(num), "%.17g", v[1].d);
        else if (t == 'Z') snprintf(num, sizeof(num), "%d", v[1].i & 1);
        else snprintf(num, sizeof(num), "%d", v[1].i);
        prefs_set(key->str, t == 'L' ? s ? s->str : "" : num);
        return 1;
    }
    old = prefs_get(key->str);
    if (strcmp(m->name, "hasValue") == 0) r->z = old != NULL;
    else if (strncmp(m->name, "get", 3) != 0) { free(old); return 0; }
    else if (m->ret == 'L') r->l = old ? new_string(old) : v[1].l ? j_NewLocalRef(NULL, v[1].l) : NULL;
    else if (!old) *r = v[1];
    else if (m->ret == 'F') r->f = (float)atof(old);
    else if (m->ret == 'D') r->d = atof(old);
    else r->i = atoi(old);
    free(old);
    return 1;
}

/* The game tells Java when driving starts and stops; it stops for a pause too. */
static int g_race;
int jni_race(void) { return g_race; }

static JValue dispatch(void *self, Method *m, const JValue *v) {
    JValue r;
    memset(&r, 0, sizeof(r));
    log_first(m, v);
#define IS(n) (strcmp(m->name, n) == 0)
    if (strcmp(m->cls, "org/cocos2dx/lib/Cocos2dxActivity") == 0) {
        Obj *path = m->sig[1] == 'L' ? as(v[0].l, K_STRING) : NULL;
        if (IS("playEffect") && path) { r.i = mixer_play(path->str, v[1].i & 1, v[2].f, v[3].f); return r; }
        if (IS("preloadEffect") && path) { mixer_preload(path->str); return r; }
        if (IS("setEffectRate")) { mixer_set_rate(v[0].i, v[1].f); return r; }
        if (IS("setEffectVolume")) { mixer_set_volume(v[0].i, v[1].f); return r; }
        if (IS("stopEffect")) { mixer_control(v[0].i, MIX_STOP); return r; }
        if (IS("pauseEffect")) { mixer_control(v[0].i, MIX_PAUSE); return r; }
        if (IS("resumeEffect")) { mixer_control(v[0].i, MIX_RESUME); return r; }
        if (IS("stopAllEffects")) { /* also the first thing it does out of a race */
            if (g_race == RACE_PAUSED) g_race = RACE_NONE;
            mixer_control(-1, MIX_STOP);
            return r;
        }
        if (IS("enterInGame")) { g_race = RACE_DRIVING; return r; }
        if (IS("leaveInGame")) { g_race = g_race ? RACE_PAUSED : RACE_NONE; return r; }
        if (IS("pauseAllEffects")) { mixer_control(-1, MIX_PAUSE); return r; }
        if (IS("resumeAllEffects")) { mixer_control(-1, MIX_RESUME); return r; }
        if (IS("getEffectsVolume")) { r.f = mixer_effects_volume(); return r; }
        if (IS("setEffectsVolume")) { mixer_set_effects_volume(v[0].f); return r; }
        if (IS("playBackgroundMusic") && path) { mixer_music_play(path->str, v[1].i & 1); return r; }
        if (IS("stopBackgroundMusic")) { mixer_music_control(MIX_STOP); return r; }
        if (IS("pauseBackgroundMusic")) { mixer_music_control(MIX_PAUSE); return r; }
        if (IS("resumeBackgroundMusic")) { mixer_music_control(MIX_RESUME); return r; }
        if (IS("rewindBackgroundMusic")) { mixer_music_rewind(); return r; }
        if (IS("isBackgroundMusicPlaying")) { r.z = (uint8_t)mixer_music_playing(); return r; }
        if (IS("getBackgroundMusicVolume")) { r.f = mixer_music_volume(); return r; }
        if (IS("setBackgroundMusicVolume")) { mixer_set_music_volume(v[0].f); return r; }
        if (IS("terminateProcess")) { g_quit(); return r; } /* "exit" confirmed */
        if (IS("getFilesDirectory")) { /* the game adds file names right after it */
            r.l = new_string("/data/data/com.fingersoft.hillclimb/");
            return r;
        }
        if (IS("getAndroidVersion")) { r.l = new_string("4.4"); return r; }
        if (IS("getCurrentLanguage")) { r.l = new_string("en"); return r; }
        if (IS("getCocos2dxPackageName")) { r.l = new_string("com.fingersoft.hillclimb"); return r; }
    }
    if (strcmp(m->cls, "org/cocos2dx/lib/Cocos2dxUserDefault") == 0 && user_default(m, v, &r)) return r;
    if (strcmp(m->cls, "com/fingersoft/game/MainActivity") == 0) {
        /* settings that the makers can change over the network: always the default */
        if (strncmp(m->name, "get", 3) == 0 && strstr(m->name, "Setting") && m->ret == 'I') return v[1];
        if (strncmp(m->name, "getFirebase", 11) == 0 && m->ret != 'L') return v[1];
        if ((strncmp(m->name, "getFirebase", 11) == 0 || IS("getSettingString")) && v[1].l) {
            r.l = j_NewLocalRef(NULL, v[1].l);
            return r;
        }
        if (IS("getDeviceLanguage")) { r.l = new_string("en"); return r; }
        if (IS("aesEncrypt") || IS("aesDecrypt")) { r.l = v[0].l ? j_NewLocalRef(NULL, v[0].l) : NULL; return r; }
        if (IS("hasEulaBeenAccepted")) { r.z = 1; return r; }
        if (IS("KillGame")) { g_quit(); return r; }
    }
    if (IS("getClass")) { r.l = jni_class(class_of(self)); return r; }
    if (IS("loadClass") || IS("findClass") || IS("forName")) {
        Obj *s = as(v[0].l, K_STRING);
        r.l = jni_class(s ? s->str : NULL);
        return r;
    }
#undef IS
    const char *ret = strchr(m->sig, ')');
    if (ret && m->ret == 'L') {
        ret++;
        if (strcmp(ret, "Ljava/lang/String;") == 0) {
            r.l = new_string("");
        } else {
            char cls[256];
            snprintf(cls, sizeof(cls), "%s", ret + 1);
            char *semi = strchr(cls, ';');
            if (semi) *semi = 0;
            Obj *c = jni_class(cls);
            r.l = local(new_obj(K_OBJECT, c->str));
        }
    }
    return r;
}

/* Call<Type>Method in its "...", va_list and jvalue* forms, for the virtual and
 * static variants (same shape: env, receiver, method). The nonvirtual family
 * takes an extra class argument. */
#define CALLS(T, Name, field)                                                        \
    SF static T call_##Name(void *e, void *o, Method *m, ...) {                      \
        (void)e; JValue v[MAX_ARGS]; memset(v, 0, sizeof(v));                        \
        va_list ap; va_start(ap, m); collect(m, ap, v); va_end(ap);                  \
        return dispatch(o, m, v).field; }                                            \
    SF static T call_##Name##V(void *e, void *o, Method *m, va_list ap) {            \
        (void)e; JValue v[MAX_ARGS]; memset(v, 0, sizeof(v)); collect(m, ap, v);     \
        return dispatch(o, m, v).field; }                                            \
    SF static T call_##Name##A(void *e, void *o, Method *m, const JValue *v) {       \
        (void)e; return dispatch(o, m, v).field; }                                   \
    SF static T nv_##Name(void *e, void *o, void *c, Method *m, ...) {               \
        (void)e; (void)c; JValue v[MAX_ARGS]; memset(v, 0, sizeof(v));               \
        va_list ap; va_start(ap, m); collect(m, ap, v); va_end(ap);                  \
        return dispatch(o, m, v).field; }                                            \
    SF static T nv_##Name##V(void *e, void *o, void *c, Method *m, va_list ap) {     \
        (void)c; return call_##Name##V(e, o, m, ap); }                               \
    SF static T nv_##Name##A(void *e, void *o, void *c, Method *m, const JValue *v) {\
        (void)c; return call_##Name##A(e, o, m, v); }                                \
    SF static T get_##Name(void *e, void *o, Method *f) {                            \
        (void)e; (void)o; (void)f; JValue r; memset(&r, 0, sizeof(r));               \
        return r.field; }                                                            \
    SF static void set_##Name(void *e, void *o, Method *f, T val) {                  \
        (void)e; (void)o; (void)f; (void)val; }

CALLS(void *, Object, l)
CALLS(uint8_t, Boolean, z)
CALLS(int8_t, Byte, b)
CALLS(uint16_t, Char, c)
CALLS(int16_t, Short, s)
CALLS(int32_t, Int, i)
CALLS(int64_t, Long, j)
CALLS(float, Float, f)
CALLS(double, Double, d)

static void *get_ObjectField(void *e, void *o, Method *f) {
    (void)e; (void)o;
    if (!__atomic_exchange_n(&f->seen, 1, __ATOMIC_RELAXED))
        fprintf(stderr, "[jni] field %s.%s %s\n", f->cls, f->name, f->sig);
    if (strcmp(f->sig, "Ljava/lang/String;") == 0) return new_string("");
    return NULL;
}

static void *new_object(void *cls, Method *m, const JValue *v) {
    log_first(m, v);
    return local(new_obj(K_OBJECT, class_of(cls)));
}
static void *j_NewObject(void *e, void *cls, Method *m, ...) {
    (void)e;
    JValue v[MAX_ARGS];
    memset(v, 0, sizeof(v));
    va_list ap;
    va_start(ap, m);
    collect(m, ap, v);
    va_end(ap);
    return new_object(cls, m, v);
}
static void *j_NewObjectV(void *e, void *cls, Method *m, va_list ap) {
    (void)e;
    JValue v[MAX_ARGS];
    memset(v, 0, sizeof(v));
    collect(m, ap, v);
    return new_object(cls, m, v);
}
static void *j_NewObjectA(void *e, void *cls, Method *m, const JValue *v) {
    (void)e;
    return new_object(cls, m, v);
}

/* ---- remaining JNIEnv entries ---- */
static int j_GetVersion(void *e) { (void)e; return 0x00010006; }
static void *j_FindClass(void *e, const char *n) { (void)e; return jni_class(n); }
static void *j_GetSuperclass(void *e, void *c) { (void)e; (void)c; return jni_class("java/lang/Object"); }
static uint8_t j_true(void) { return 1; }
static int j_zero(void) { return 0; }
static void *j_GetObjectClass(void *e, void *o) { (void)e; return jni_class(class_of(o)); }
static uint8_t j_IsSameObject(void *e, void *a, void *b) { (void)e; return a == b; }
static uint8_t j_IsInstanceOf(void *e, void *o, void *c) {
    (void)e;
    return !o || strcmp(class_of(o), class_of(c)) == 0;
}
static void *j_NewGlobalRef(void *e, void *o) { (void)e; obj_ref(o); return o; }
static void j_DeleteGlobalRef(void *e, void *o) { (void)e; obj_unref(o); }
static void *j_NewLocalRef(void *e, void *o) { (void)e; obj_ref(o); return local(o); }
static void j_DeleteLocalRef(void *e, void *o) {
    (void)e;
    for (int i = t_nlocals - 1; i >= 0; i--) {
        if (t_locals[i] != o) continue;
        memmove(t_locals + i, t_locals + i + 1, sizeof(*t_locals) * (size_t)(t_nlocals - i - 1));
        t_nlocals--;
        obj_unref(o);
        return;
    }
}
static void *j_PopLocalFrame(void *e, void *res) { (void)e; return res; }
static void j_FatalError(void *e, const char *msg) {
    (void)e;
    fprintf(stderr, "[jni] FatalError: %s\n", msg);
    abort();
}

/* strings (data is ASCII/UTF-8; UTF-16 views cover the BMP) */
static const char *cstr(void *s) { Obj *o = as(s, K_STRING); return o ? o->str : ""; }
static int utf16_len(const char *s) {
    int n = 0;
    for (; *s; s++) if (((unsigned char)*s & 0xC0) != 0x80) n++;
    return n;
}
static uint16_t *to_utf16(const char *s) {
    uint16_t *out = calloc((size_t)utf16_len(s) + 1, 2), *w = out;
    if (!out) abort();
    const unsigned char *u = (const unsigned char *)s;
    while (*u) {
        unsigned c = *u++;
        int extra = c < 0x80 ? 0 : c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
        if (extra) c &= 0x3FU >> extra;
        while (extra-- && *u) c = (c << 6) | (*u++ & 0x3FU);
        *w++ = (uint16_t)c;
    }
    return out;
}
static void *j_NewStringUTF(void *e, const char *s) { (void)e; return s ? new_string(s) : NULL; }
static void *j_NewString(void *e, const uint16_t *s, int n) {
    (void)e;
    char *buf = malloc((size_t)n * 3 + 1), *w = buf;
    if (!buf) abort();
    for (int i = 0; i < n; i++) {
        unsigned c = s[i];
        if (c < 0x80) *w++ = (char)c;
        else if (c < 0x800) { *w++ = (char)(0xC0 | (c >> 6)); *w++ = (char)(0x80 | (c & 63)); }
        else {
            *w++ = (char)(0xE0 | (c >> 12));
            *w++ = (char)(0x80 | ((c >> 6) & 63));
            *w++ = (char)(0x80 | (c & 63));
        }
    }
    *w = 0;
    Obj *o = new_string(buf);
    free(buf);
    return o;
}
static int j_GetStringLength(void *e, void *s) { (void)e; return utf16_len(cstr(s)); }
static const uint16_t *j_GetStringChars(void *e, void *s, uint8_t *copy) {
    (void)e;
    Obj *o = as(s, K_STRING);
    if (copy) *copy = 0;
    if (!o) return NULL;
    if (!o->utf16) o->utf16 = to_utf16(o->str);
    return o->utf16;
}
static int j_GetStringUTFLength(void *e, void *s) { (void)e; return (int)strlen(cstr(s)); }
static const char *j_GetStringUTFChars(void *e, void *s, uint8_t *copy) {
    (void)e;
    if (copy) *copy = 0;
    return cstr(s);
}
static void j_GetStringUTFRegion(void *e, void *s, int start, int len, char *buf) {
    (void)e;
    const char *c = cstr(s);
    int n = (int)strlen(c);
    if (start < 0 || start > n) return;
    if (len > n - start) len = n - start;
    memcpy(buf, c + start, (size_t)len);
    buf[len] = 0;
}
static void j_GetStringRegion(void *e, void *s, int start, int len, uint16_t *buf) {
    const uint16_t *c = j_GetStringChars(e, s, NULL);
    if (c && start >= 0 && start + len <= utf16_len(cstr(s))) memcpy(buf, c + start, (size_t)len * 2);
}

/* arrays */
static int j_GetArrayLength(void *e, void *a) { (void)e; Obj *o = as(a, K_ARRAY); return o ? o->len : 0; }
static void *j_NewObjectArray(void *e, int n, void *c, void *init) {
    (void)e; (void)c;
    Obj *o = new_array('L', n);
    for (int i = 0; i < o->len; i++) { obj_ref(init); ((void **)o->data)[i] = init; }
    return o;
}
static void *j_GetObjectArrayElement(void *e, void *a, int i) {
    (void)e;
    Obj *o = as(a, K_ARRAY);
    if (!o || o->elem != 'L' || i < 0 || i >= o->len) return NULL;
    Obj *v = ((Obj **)o->data)[i];
    obj_ref(v);
    return local(v);
}
static void j_SetObjectArrayElement(void *e, void *a, int i, void *v) {
    (void)e;
    Obj *o = as(a, K_ARRAY);
    if (!o || o->elem != 'L' || i < 0 || i >= o->len) return;
    obj_ref(v);
    obj_unref(((Obj **)o->data)[i]);
    ((void **)o->data)[i] = v;
}
#define NEWARR(T, ch) static void *j_New##T##Array(void *e, int n) { (void)e; return new_array(ch, n); }
NEWARR(Boolean, 'Z') NEWARR(Byte, 'B') NEWARR(Char, 'C') NEWARR(Short, 'S')
NEWARR(Int, 'I') NEWARR(Long, 'J') NEWARR(Float, 'F') NEWARR(Double, 'D')
static void *j_GetElements(void *e, void *a, uint8_t *copy) {
    (void)e;
    Obj *o = as(a, K_ARRAY);
    if (copy) *copy = 0;
    return o ? o->data : NULL;
}
static void j_GetRegion(void *e, void *a, int start, int len, void *buf) {
    (void)e;
    Obj *o = as(a, K_ARRAY);
    if (!o || start < 0 || len < 0 || start + len > o->len) return;
    size_t s = elem_size(o->elem);
    memcpy(buf, (char *)o->data + (size_t)start * s, (size_t)len * s);
}
static void j_SetRegion(void *e, void *a, int start, int len, const void *buf) {
    (void)e;
    Obj *o = as(a, K_ARRAY);
    if (!o || start < 0 || len < 0 || start + len > o->len) return;
    size_t s = elem_size(o->elem);
    memcpy((char *)o->data + (size_t)start * s, buf, (size_t)len * s);
}

static int j_GetJavaVM(void *e, void **vm) { (void)e; *vm = jni_vm(); return 0; }

static void *g_env_table[233];
static void *g_env = g_env_table;
static void *g_vm_table[8];
static void *g_vm = g_vm_table;

static int vm_Attach(void *vm, void **penv, void *args) {
    (void)vm; (void)args;
    if (penv) *penv = &g_env;
    return 0;
}
static int vm_Detach(void *vm) { (void)vm; jni_release_locals(); return 0; }
static int vm_GetEnv(void *vm, void **penv, int ver) {
    (void)vm; (void)ver;
    if (penv) *penv = &g_env;
    return 0;
}

static void *j_missing(void) {
    fprintf(stderr, "[jni] ERROR: unimplemented JNIEnv entry called from %p\n",
            __builtin_return_address(0));
    return NULL;
}

void jni_init(void (*quit)(void)) {
    g_quit = quit;
    void **t = g_env_table;
    for (int i = 0; i < 233; i++) t[i] = (void *)j_missing;

    t[4] = (void *)j_GetVersion;
    t[6] = (void *)j_FindClass;
    t[10] = (void *)j_GetSuperclass;
    t[11] = (void *)j_true;
    for (int i = 13; i <= 17; i++) t[i] = (void *)j_zero; /* exceptions never happen */
    t[18] = (void *)j_FatalError;
    t[19] = (void *)j_zero;
    t[20] = (void *)j_PopLocalFrame;
    t[21] = t[226] = (void *)j_NewGlobalRef;
    t[22] = t[227] = (void *)j_DeleteGlobalRef;
    t[23] = (void *)j_DeleteLocalRef;
    t[24] = (void *)j_IsSameObject;
    t[25] = (void *)j_NewLocalRef;
    t[26] = (void *)j_zero;
    t[28] = (void *)j_NewObject;
    t[29] = (void *)j_NewObjectV;
    t[30] = (void *)j_NewObjectA;
    t[31] = (void *)j_GetObjectClass;
    t[32] = (void *)j_IsInstanceOf;
    t[33] = t[94] = t[113] = t[144] = (void *)get_method;

    /* order of types within each JNI block */
#define TYPE(k, Name)                                                         \
    t[34 + 3 * k] = t[114 + 3 * k] = (void *)call_##Name;                     \
    t[35 + 3 * k] = t[115 + 3 * k] = (void *)call_##Name##V;                  \
    t[36 + 3 * k] = t[116 + 3 * k] = (void *)call_##Name##A;                  \
    t[64 + 3 * k] = (void *)nv_##Name;                                        \
    t[65 + 3 * k] = (void *)nv_##Name##V;                                     \
    t[66 + 3 * k] = (void *)nv_##Name##A;                                     \
    t[95 + k] = t[145 + k] = (void *)get_##Name;                              \
    t[104 + k] = t[154 + k] = (void *)set_##Name;
    TYPE(0, Object) TYPE(1, Boolean) TYPE(2, Byte) TYPE(3, Char) TYPE(4, Short)
    TYPE(5, Int) TYPE(6, Long) TYPE(7, Float) TYPE(8, Double)
    t[95] = t[145] = (void *)get_ObjectField;
    /* void calls share the int path: the result is ignored */
    t[61] = t[141] = (void *)call_Int;
    t[62] = t[142] = (void *)call_IntV;
    t[63] = t[143] = (void *)call_IntA;
    t[91] = (void *)nv_Int;
    t[92] = (void *)nv_IntV;
    t[93] = (void *)nv_IntA;

    t[163] = (void *)j_NewString;
    t[164] = (void *)j_GetStringLength;
    t[165] = t[224] = (void *)j_GetStringChars;
    t[166] = t[225] = (void *)j_zero;
    t[167] = (void *)j_NewStringUTF;
    t[168] = (void *)j_GetStringUTFLength;
    t[169] = (void *)j_GetStringUTFChars;
    t[170] = (void *)j_zero;
    t[171] = (void *)j_GetArrayLength;
    t[172] = (void *)j_NewObjectArray;
    t[173] = (void *)j_GetObjectArrayElement;
    t[174] = (void *)j_SetObjectArrayElement;
    t[175] = (void *)j_NewBooleanArray;
    t[176] = (void *)j_NewByteArray;
    t[177] = (void *)j_NewCharArray;
    t[178] = (void *)j_NewShortArray;
    t[179] = (void *)j_NewIntArray;
    t[180] = (void *)j_NewLongArray;
    t[181] = (void *)j_NewFloatArray;
    t[182] = (void *)j_NewDoubleArray;
    for (int i = 0; i < 8; i++) {
        t[183 + i] = (void *)j_GetElements;
        t[191 + i] = (void *)j_zero;
        t[199 + i] = (void *)j_GetRegion;
        t[207 + i] = (void *)j_SetRegion;
    }
    t[215] = (void *)j_zero;
    t[216] = t[217] = t[218] = (void *)j_zero;
    t[219] = (void *)j_GetJavaVM;
    t[220] = (void *)j_GetStringRegion;
    t[221] = (void *)j_GetStringUTFRegion;
    t[222] = (void *)j_GetElements;
    t[223] = (void *)j_zero;
    t[228] = (void *)j_zero;

    g_vm_table[3] = (void *)j_zero;
    g_vm_table[4] = g_vm_table[7] = (void *)vm_Attach;
    g_vm_table[5] = (void *)vm_Detach;
    g_vm_table[6] = (void *)vm_GetEnv;
}

void *jni_vm(void) { return &g_vm; }
void *jni_env(void) { return &g_env; }
