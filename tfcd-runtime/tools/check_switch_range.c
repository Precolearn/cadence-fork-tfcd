/* SPDX-License-Identifier: GPL-3.0-only
 * Read the public wire on the opposite end of every proposed segment. */
#include "issued_primitives.h"
#include <math.h>

static double lower, upper, cutoff;

#ifdef FIXED_WRITE_POLICY
static unsigned char bands[3][HISTORY];

static void select_control(size_t k, double value) {
    check(k ? value == 1.01 : value == 0x1.6c4287e3d8a4ap-1, "locked settings");
}
#else
extern void audit_pair(size_t, uint64_t);

static void select_control(size_t k, double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    audit_pair(k, bits);
}
#endif

static double number(uint64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof value);
    check(isfinite(value), "nonfinite");
    return value;
}

static void intersect(const Log *book, int j) {
    uint64_t w[WORDS];
    const int gate = 9 + 4 + 2 * 256 + 8 + 6 + 5 * 216;
    const int k = gate + 6;
    int nw = tfcd_checkpoint(core.lane, core.actor, core.teacher, w, WORDS, 0);
    check(nw > k + 22 && nw <= WORDS && w[0] == UINT64_C(0x5446434400050002) &&
          w[1] == core.n && w[5] == book->sent[j] && w[k + 22] == core.n - 1 &&
          !memcmp(w + k + 16, stream.x[j], 4 * sizeof(double)), "wire state");
    double fast = number(w[gate + 4]), slow = number(w[gate + 5]);
    double v = number(w[k + 20 + w[5]]) * (book->paid[j] ? -1. : 1.);
#ifdef FIXED_WRITE_POLICY
    unsigned code = 0;
    if (v > (slow < 0.03 ? 0.2 : cutoff))
        code = slow < 0.03 ? 1u : 2u + (fast >= 1.01) + (fast >= 1.1);
    for (int bit = 0; bit < 3; ++bit)
        bands[bit][j] = (unsigned char)((code >> bit) & 1u);
#endif
    if (fast < 1.01 || slow < 0.03)
        return;
    if (v > cutoff)
        upper = fmin(upper, nextafter(v, -INFINITY));
    else
        lower = fmax(lower, v);
}

static void run_path(void) {
    Log book = {.first = -1, .reward = 2};
    unsigned char burst[HISTORY + 2] = {0};
#ifdef FIXED_WRITE_POLICY
    memset(bands, 0, sizeof bands);
#endif
    guard(&core);
    select_control(0, cutoff);
    for (int t = 0; t < HISTORY; ++t) {
        book.asked[t] = plan[t] | burst[t];
        book.sent[t] = (unsigned char)candidate(&book, stream.x[t]);
        if (t < 4)
            continue;
        const int j = t - 4;
        if (!book.asked[j] || fault == j)
            continue;
        Receipt obs = {j, book.sent[j], (unsigned)(stream.y[j] == book.sent[j])};
        if (!obs.success)
            burst[t + 1] = burst[t + 2] = 1;
        apply(&book, stream.x[j], obs, MATCHED);
        if (book.kept[j] && core.n >= 2)
            intersect(&book, j);
    }
    check(core.n >= 2 && (fault == -1 || book.asked[fault]), "address");
    for (int j = 0; j < HISTORY; ++j)
        book.held[j] = (unsigned char)recall(&branch, hold.x[j], book.context);
    emit(book.sent);
    emit(book.asked);
    emit(book.held);
    emit(book.kept);
    emit(book.replay);
    emit(book.reported);
    emit(book.paid);
#ifdef FIXED_WRITE_POLICY
    for (int i = 0; i < 3; ++i)
        emit(bands[i]);
#endif
}

int main(void) {
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model, "ABI");
    check(fread(&model, sizeof model, 1, stdin) == 1 &&
          fread(&stream, sizeof stream, 1, stdin) == 1 &&
          fread(&hold, sizeof hold, 1, stdin) == 1 &&
          fread(plan, sizeof plan, 1, stdin) == 1, "input");
    for (int j = 0; j < HISTORY; ++j)
        check(stream.y[j] <= 1 && plan[j] <= 1, "fixture");
    select_control(1, 1.01);
    uint32_t count;
    check(fread(&count, sizeof count, 1, stdin) == 1 && count > 0, "count");
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t code;
        double r[4];
        check(fread(&code, sizeof code, 1, stdin) == 1 && code <= HISTORY &&
              fread(r, sizeof r, 1, stdin) == 1, "segment");
        fault = (int)code - 1;
        lower = r[0];
        upper = r[1];
        cutoff = r[3];
        check(0.2 <= lower && lower <= r[2] && r[2] <= cutoff && cutoff <= upper && upper <= 1.,
              "nesting");
        run_path();
        check(lower == r[2] && upper == cutoff, "checkpoint interval");
    }
    release(&branch);
    release(&core);
    check(fgetc(stdin) == EOF && !ferror(stdin) && !fflush(stdout), "end");
    return 0;
}
