/* qwen36_vis_cache.h — the vision tower's rows for the pictures read lately, kept by content.
 *
 * A chat client sends the whole conversation every turn, a pasted screenshot in it every time, and
 * the rows the tower makes from a picture are a function of its patches alone. Running the tower on
 * the same picture again each turn cost 611-689 s on the CPU for a 72 x 120 patch screenshot (the
 * whole turn took 15 minutes, 29 of 30 turns of one chat). The rows are kept by the picture's
 * content hash (kv_image_key.h), a few pictures at a time, the least recently used going first.
 *
 * Pure: no engine types, so the test links it alone. */
#ifndef QWEN36_VIS_CACHE_H
#define QWEN36_VIS_CACHE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VISC_MAX 8

typedef struct { uint64_t hash; int tokens, hidden; float *rows; unsigned long used; } VisCacheEntry;
typedef struct { VisCacheEntry e[VISC_MAX]; unsigned long tick; } VisCache;

/* How many pictures to keep from an environment value: unset or empty gives `dflt`, a negative
 * number 0, more than VISC_MAX VISC_MAX. */
static inline int viscache_slots(const char *env, int dflt) {
    int n = env && *env ? atoi(env) : dflt;
    return n < 0 ? 0 : n > VISC_MAX ? VISC_MAX : n;
}

/* 1 and the rows copied to `out` when this picture (at this size) is held among the first `slots`
 * entries. A held picture counts as used. */
static inline int viscache_get(VisCache *c, int slots, uint64_t hash, int tokens, int hidden, float *out) {
    if (!c || !out || tokens <= 0 || hidden <= 0) return 0;
    for (int i = 0; i < slots && i < VISC_MAX; i++) {
        VisCacheEntry *e = &c->e[i];
        if (e->rows && e->hash == hash && e->tokens == tokens && e->hidden == hidden) {
            memcpy(out, e->rows, (size_t)tokens * (size_t)hidden * sizeof(float));
            e->used = ++c->tick;
            return 1;
        }
    }
    return 0;
}

/* Keep a picture's rows, in a free entry or in place of the one used least recently. A picture
 * already held is refreshed. An allocation that fails keeps nothing: this is an optimisation and
 * never the reason a turn fails. */
static inline void viscache_put(VisCache *c, int slots, uint64_t hash, int tokens, int hidden, const float *rows) {
    if (!c || !rows || slots <= 0 || tokens <= 0 || hidden <= 0) return;
    if (slots > VISC_MAX) slots = VISC_MAX;
    int pick = -1;
    for (int i = 0; i < slots; i++)
        if (c->e[i].rows && c->e[i].hash == hash && c->e[i].tokens == tokens && c->e[i].hidden == hidden) { pick = i; break; }
    if (pick < 0) {
        pick = 0;
        for (int i = 0; i < slots; i++) {
            if (!c->e[i].rows) { pick = i; break; }
            if (c->e[i].used < c->e[pick].used) pick = i;
        }
    }
    VisCacheEntry *e = &c->e[pick];
    const size_t bytes = (size_t)tokens * (size_t)hidden * sizeof(float);
    float *copy = (float *)malloc(bytes);
    if (!copy) return;
    memcpy(copy, rows, bytes);
    free(e->rows);
    e->rows = copy; e->hash = hash; e->tokens = tokens; e->hidden = hidden; e->used = ++c->tick;
}

static inline void viscache_free(VisCache *c) {
    if (!c) return;
    for (int i = 0; i < VISC_MAX; i++) { free(c->e[i].rows); c->e[i].rows = NULL; }
}

#endif
