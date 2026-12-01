/* test_qwen36_vis_cache — the tower's rows kept by the picture's hash.
 *
 * What must hold: a picture read before comes back byte for byte, another picture (or the same
 * bytes at another size) never gets its rows, the least recently used picture is the one that
 * goes, and the cache owns its copies (a caller's buffer written later changes nothing).
 * A wrong hit does not crash: the model answers about the wrong picture.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../qwen36_vis_cache.h"

static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); failures++; } } while (0)

#define T 3          /* rows */
#define H 4          /* hidden */

static void fill(float *rows, float base) { for (int i = 0; i < T * H; i++) rows[i] = base + (float)i; }
static int same(const float *a, const float *b) { return memcmp(a, b, sizeof(float) * T * H) == 0; }

int main(void) {
    float a[T * H], b[T * H], c[T * H], out[T * H];
    fill(a, 100); fill(b, 200); fill(c, 300);

    /* the environment value */
    CHECK(viscache_slots(NULL, 4) == 4, "unset gives the default");
    CHECK(viscache_slots("", 4) == 4, "empty gives the default");
    CHECK(viscache_slots("0", 4) == 0, "0 turns it off");
    CHECK(viscache_slots("-3", 4) == 0, "negative is off, not a huge count");
    CHECK(viscache_slots("2", 4) == 2, "2");
    CHECK(viscache_slots("99", 4) == VISC_MAX, "capped at the table's size");

    /* a picture read before comes back; one never read does not */
    VisCache vc; memset(&vc, 0, sizeof vc);
    CHECK(!viscache_get(&vc, 4, 1, T, H, out), "an empty cache hits nothing");
    viscache_put(&vc, 4, 1, T, H, a);
    memset(out, 0, sizeof out);
    CHECK(viscache_get(&vc, 4, 1, T, H, out) && same(out, a), "the picture comes back as it went in");
    CHECK(!viscache_get(&vc, 4, 2, T, H, out), "another picture's hash misses");
    CHECK(!viscache_get(&vc, 4, 1, T + 1, H, out), "the same hash at another number of rows misses");
    CHECK(!viscache_get(&vc, 4, 1, T, H + 1, out), "the same hash at another width misses");
    CHECK(!viscache_get(&vc, 0, 1, T, H, out), "no slots: nothing is held");

    /* the cache owns its copy, both ways */
    float src[T * H]; fill(src, 100);
    VisCache own; memset(&own, 0, sizeof own);
    viscache_put(&own, 4, 7, T, H, src);
    src[0] = -1.0f;                                       /* the caller reuses its buffer */
    CHECK(viscache_get(&own, 4, 7, T, H, out) && out[0] == 100.0f, "a later write to the source leaves the cache alone");
    out[1] = -2.0f;                                       /* the caller edits what it was given */
    float again[T * H];
    CHECK(viscache_get(&own, 4, 7, T, H, again) && again[1] == 101.0f, "a write to what a hit returned leaves the cache alone");
    viscache_free(&own);

    /* the same picture twice takes one entry, and the newer rows win */
    VisCache two; memset(&two, 0, sizeof two);
    viscache_put(&two, 2, 5, T, H, a);
    viscache_put(&two, 2, 5, T, H, b);
    viscache_put(&two, 2, 6, T, H, c);
    CHECK(viscache_get(&two, 2, 5, T, H, out) && same(out, b), "refreshing a picture replaces its rows");
    CHECK(viscache_get(&two, 2, 6, T, H, out) && same(out, c), "and did not push the other picture out");

    /* the least recently used goes first */
    VisCache lru; memset(&lru, 0, sizeof lru);
    viscache_put(&lru, 2, 10, T, H, a);
    viscache_put(&lru, 2, 11, T, H, b);
    CHECK(viscache_get(&lru, 2, 10, T, H, out), "10 is held");            /* 10 is now the more recent */
    viscache_put(&lru, 2, 12, T, H, c);                                    /* full: 11 goes */
    CHECK(!viscache_get(&lru, 2, 11, T, H, out), "the one not used lately is gone");
    CHECK(viscache_get(&lru, 2, 10, T, H, out) && same(out, a), "the one used lately stays");
    CHECK(viscache_get(&lru, 2, 12, T, H, out) && same(out, c), "and the new one is held");

    /* a put with no room (0 slots) keeps nothing and does not crash */
    VisCache none; memset(&none, 0, sizeof none);
    viscache_put(&none, 0, 1, T, H, a);
    CHECK(!viscache_get(&none, 4, 1, T, H, out), "0 slots: a put holds nothing");

    viscache_free(&vc); viscache_free(&two); viscache_free(&lru); viscache_free(&none);
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    puts("test_qwen36_vis_cache: ok");
    return 0;
}
