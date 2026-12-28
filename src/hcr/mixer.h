#ifndef HCR_MIXER_H
#define HCR_MIXER_H

/* The sounds Android would play for the game (SoundPool and MediaPlayer): short
 * effects with their own volume and speed, plus one music track. */

/* Opens the speaker through SDL; without it everything still works, silently. */
int mixer_init(const char *apk_path);
void mixer_shutdown(void);

void mixer_preload(const char *path); /* "audio/coin.ogg" */
/* Returns the id of the sound, or -1. Speeds go from 0.5 to 2. */
int mixer_play(const char *path, int loop, float volume, float rate);
void mixer_set_rate(int id, float rate);
void mixer_set_volume(int id, float volume);
enum { MIX_STOP, MIX_PAUSE, MIX_RESUME };
void mixer_control(int id, int what); /* id -1: all of them */
float mixer_effects_volume(void);
void mixer_set_effects_volume(float volume);

void mixer_music_play(const char *path, int loop);
void mixer_music_control(int what);
void mixer_music_rewind(void);
int mixer_music_playing(void);
float mixer_music_volume(void);
void mixer_set_music_volume(float volume);

/* How often the speaker asked for sound, and the longest it took, in ms. */
void mixer_report(void);

#endif /* HCR_MIXER_H */
