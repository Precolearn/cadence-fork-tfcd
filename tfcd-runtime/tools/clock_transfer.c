/* SPDX-License-Identifier: GPL-3.0-only
 * Necessary conditions on an event-triggered query stream. No TFCD state,
 * controller or policy calls. Integer vote intervals are supplied by the caller.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PRE = 62, END = 62, LAST = 56, CAP = 12, VOTES = 24, WIDTH = PRE + LAST + 1 };
#define BIT(t) (UINT64_C(1) << (t))
#define LOW(n) (BIT(n) - 1)
typedef uint64_t Mask;

typedef struct {
    int32_t weight[END][WIDTH];
    Mask grid;
    /* bit 0 in past is s-1, not s. */
    Mask past;
    int hidden;
    uint64_t calls;
} Instance;

static int count(Mask x) { return __builtin_popcountll(x); }

static void insert(int w, int best[3]) {
    /* Stronger absolute weight first. In an exact tie, prefer the current rule. */
    for (int j = 0; j < 3; ++j) {
        if (abs(w) > abs(best[j]) || (abs(w) == abs(best[j]) && w > best[j])) {
            int old = best[j];
            best[j] = w;
            w = old;
        }
    }
}

/* A negative total certifies a wrong fallback. Keep only guaranteed previous-rule
 * samples, and give every usable current-rule sample its most favorable weight. */
static bool wrong(const Instance *s, int t, Mask paid) {
    const int32_t *w = s->weight[t] + PRE;
    Mask cur = t < 5 ? 0 : paid & LOW(t - 4);
    Mask prev = t < 4 ? s->past & ~LOW(4 - t) : s->past;
    int best[3] = {0};
    int left = VOTES;
    while (cur && left > 0) {
        int key = 63 - __builtin_clzll(cur);
        insert(w[key], best);
        cur ^= BIT(key);
        --left;
    }
    left -= s->hidden;
    while (prev && left-- > 0) {
        int distance = __builtin_ctzll(prev) + 1;
        insert(-w[-distance], best);
        prev &= prev - 1;
    }
    return best[0] + best[1] + best[2] < 0;
}

static bool known(const Instance *s, Mask paid, int j) {
    if (j >= 0)
        return (paid & BIT(j)) != 0;
    return s->hidden > 0 || (s->past & BIT(-1 - j)) != 0;
}

/* Allow one mistake in any twenty from offsets 22 through 61. Before that,
 * unqueried errors cannot affect which query arrives next in this relaxation.
 * due contains the as-yet unpaid extra requests triggered by past failures. */
static bool feasible(Instance *s, int start, int remaining, Mask due, Mask paid, int last) {
    ++s->calls;
    for (int t = start; t < END; ++t) {
        bool base = (s->grid & BIT(t)) != 0;
        bool ask = base || (remaining && (due & BIT(t)));
        if (t <= LAST && ask) {
            paid |= BIT(t);
            remaining -= !base;
        }
        bool free_answer = known(s, paid, t - 6) || known(s, paid, t - 7);
        bool forced = !free_answer && (t >= 22 || (ask && remaining)) && wrong(s, t, paid);
        bool fault_allowed = t < 22 || t - last >= 20;
        if (forced && !fault_allowed)
            return false;
        Mask extra = 0;
        if (ask && remaining && t <= LAST - 5)
            extra = (BIT(t + 5) | BIT(t + 6)) & LOW(LAST + 1) & ~s->grid & ~due;
        if (forced) {
            if (t >= 22)
                last = t;
            due |= extra;
        } else if (extra && fault_allowed) {
            /* Try success first. An error that triggers no new checks is
             * dominated: it can only reduce the future error allowance. */
            if (feasible(s, t + 1, remaining, due, paid, last))
                return true;
            if (t >= 22)
                last = t;
            due |= extra;
        }
    }
    return true;
}

static int lower(Instance *s, int phase) {
    Mask old_grid = 0;
    s->grid = 0;
    for (int t = phase; t < END; t += 4)
        s->grid |= BIT(t);
    for (int d = 4 - phase; d <= PRE; d += 4)
        old_grid |= BIT(d - 1);
    /* Any pattern of paid errors at s-6 through s-1 can seed the next six
     * requests. All other old non-grid checks are hidden. Granting their
     * freshness independently and dropping uncertain old votes favors success. */
    for (int cost = 0; cost <= CAP; ++cost) {
        for (int prior = 0; prior <= cost; ++prior) {
            for (Mask errors = 0; errors < BIT(6); ++errors) {
                s->past = old_grid | errors;
                s->hidden = prior - count(errors & ~old_grid);
                if (s->hidden < 0)
                    continue;
                Mask pending = 0;
                for (int d = 1; d <= 6; ++d)
                    if ((errors & BIT(d - 1)) != 0)
                        pending |= (d <= 5 ? BIT(5 - d) : 0) | BIT(6 - d);
                if (feasible(s, 0, cost - prior, pending, 0, -20))
                    return cost;
            }
        }
    }
    return CAP + 1;
}

int main(void) {
    Instance s;
    unsigned item = 0;
    while (fread(s.weight, 1, 1, stdin) == 1) {
        if (fread((unsigned char *)s.weight + 1, 1, sizeof s.weight - 1, stdin) != sizeof s.weight - 1)
            return 2;
        for (int t = 0; t < END; ++t)
            for (int j = 0; j < WIDTH; ++j)
                if (s.weight[t][j] < 0 || s.weight[t][j] > 1000100)
                    return 3;
        printf("%u", item++);
        s.calls = 0;
        for (int phase = 0; phase < 4; ++phase)
            printf(" %d", lower(&s, phase));
        printf(" %llu\n", (unsigned long long)s.calls);
    }
    return ferror(stdin) || fflush(stdout) || !item;
}
