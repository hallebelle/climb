#ifndef HCR_PREFS_H
#define HCR_PREFS_H

/* The game's settings and progress, which Android keeps for it as
 * SharedPreferences: a text file with one "key=value" per line. */

void prefs_init(const char *dir);
/* NULL if absent. The answer is a copy to be freed. */
char *prefs_get(const char *key);
void prefs_set(const char *key, const char *value);
void prefs_flush(void); /* writes the file if something changed */

#endif /* HCR_PREFS_H */
