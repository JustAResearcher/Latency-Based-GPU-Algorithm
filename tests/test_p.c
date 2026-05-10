/* Test that my argon2 P permutation matches phc's BLAKE2_ROUND_NOMSG. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ---- My implementation (copy from argon2.c) ---- */
static inline uint64_t my_rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64 - n));
}
static inline uint64_t my_fBlaMka(uint64_t x, uint64_t y) {
    uint64_t lo_x = x & 0xFFFFFFFFu;
    uint64_t lo_y = y & 0xFFFFFFFFu;
    return x + y + 2u * lo_x * lo_y;
}
#define MY_G(a, b, c, d) do { \
    a = my_fBlaMka(a, b); d = my_rotr64(d ^ a, 32); \
    c = my_fBlaMka(c, d); b = my_rotr64(b ^ c, 24); \
    a = my_fBlaMka(a, b); d = my_rotr64(d ^ a, 16); \
    c = my_fBlaMka(c, d); b = my_rotr64(b ^ c, 63); \
} while (0)

static void my_P(uint64_t v[16]) {
    MY_G(v[ 0], v[ 4], v[ 8], v[12]);
    MY_G(v[ 1], v[ 5], v[ 9], v[13]);
    MY_G(v[ 2], v[ 6], v[10], v[14]);
    MY_G(v[ 3], v[ 7], v[11], v[15]);
    MY_G(v[ 0], v[ 5], v[10], v[15]);
    MY_G(v[ 1], v[ 6], v[11], v[12]);
    MY_G(v[ 2], v[ 7], v[ 8], v[13]);
    MY_G(v[ 3], v[ 4], v[ 9], v[14]);
}

/* ---- phc reference implementation (verbatim copy) ---- */
static uint64_t phc_rotr64(uint64_t w, unsigned c) {
    return (w >> c) | (w << (64 - c));
}
static uint64_t phc_fBlaMka(uint64_t x, uint64_t y) {
    const uint64_t m = (uint64_t)0xFFFFFFFFu;
    const uint64_t xy = (x & m) * (y & m);
    return x + y + 2 * xy;
}
#define PHC_G(a, b, c, d) do { \
    a = phc_fBlaMka(a, b); d = phc_rotr64(d ^ a, 32); \
    c = phc_fBlaMka(c, d); b = phc_rotr64(b ^ c, 24); \
    a = phc_fBlaMka(a, b); d = phc_rotr64(d ^ a, 16); \
    c = phc_fBlaMka(c, d); b = phc_rotr64(b ^ c, 63); \
} while (0)

#define PHC_BLAKE2_ROUND_NOMSG(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, \
                               v10, v11, v12, v13, v14, v15) do { \
    PHC_G(v0, v4, v8, v12); \
    PHC_G(v1, v5, v9, v13); \
    PHC_G(v2, v6, v10, v14); \
    PHC_G(v3, v7, v11, v15); \
    PHC_G(v0, v5, v10, v15); \
    PHC_G(v1, v6, v11, v12); \
    PHC_G(v2, v7, v8, v13); \
    PHC_G(v3, v4, v9, v14); \
} while (0)

static void phc_P(uint64_t v[16]) {
    PHC_BLAKE2_ROUND_NOMSG(
        v[ 0], v[ 1], v[ 2], v[ 3],
        v[ 4], v[ 5], v[ 6], v[ 7],
        v[ 8], v[ 9], v[10], v[11],
        v[12], v[13], v[14], v[15]);
}

int main(void) {
    /* Same input to both */
    uint64_t my_v[16], phc_v[16];
    for (int i = 0; i < 16; i++) {
        my_v[i] = phc_v[i] = (uint64_t)i * 0x0123456789abcdefULL ^ 0xdeadbeefcafebabeULL;
    }
    my_P(my_v);
    phc_P(phc_v);

    int diffs = 0;
    for (int i = 0; i < 16; i++) {
        if (my_v[i] != phc_v[i]) {
            printf("v[%2d] mine = %016lx  phc = %016lx  DIFF\n",
                   i, (unsigned long)my_v[i], (unsigned long)phc_v[i]);
            diffs++;
        }
    }
    if (!diffs) printf("argon2 P permutation: MINE == PHC for sample input\n");
    return diffs ? 1 : 0;
}
