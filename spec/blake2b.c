/* BLAKE2b reference (RFC 7693). Public domain. */
#include "blake2b.h"
#include <string.h>

static const uint64_t IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

static const uint8_t SIGMA[12][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3},
    {11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4},
    { 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8},
    { 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13},
    { 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9},
    {12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11},
    {13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10},
    { 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5},
    {10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0},
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3},
};

static inline uint64_t load64(const void* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline uint64_t rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64 - n));
}

#define G(a, b, c, d, x, y) do { \
    a = a + b + x; d = rotr64(d ^ a, 32); \
    c = c + d;     b = rotr64(b ^ c, 24); \
    a = a + b + y; d = rotr64(d ^ a, 16); \
    c = c + d;     b = rotr64(b ^ c, 63); \
} while (0)

typedef struct {
    uint64_t h[8];
    uint64_t t[2];
    uint8_t  buf[128];
    size_t   buflen;
    uint8_t  out_len;
} blake2b_state;

static void blake2b_compress(blake2b_state* s, const uint8_t block[128], int last) {
    uint64_t v[16], m[16];
    for (int i = 0; i < 16; i++) m[i] = load64(block + i * 8);
    for (int i = 0; i < 8;  i++) v[i] = s->h[i];
    for (int i = 0; i < 8;  i++) v[8 + i] = IV[i];
    v[12] ^= s->t[0];
    v[13] ^= s->t[1];
    if (last) v[14] = ~v[14];

    for (int r = 0; r < 12; r++) {
        const uint8_t* sg = SIGMA[r];
        G(v[ 0], v[ 4], v[ 8], v[12], m[sg[ 0]], m[sg[ 1]]);
        G(v[ 1], v[ 5], v[ 9], v[13], m[sg[ 2]], m[sg[ 3]]);
        G(v[ 2], v[ 6], v[10], v[14], m[sg[ 4]], m[sg[ 5]]);
        G(v[ 3], v[ 7], v[11], v[15], m[sg[ 6]], m[sg[ 7]]);
        G(v[ 0], v[ 5], v[10], v[15], m[sg[ 8]], m[sg[ 9]]);
        G(v[ 1], v[ 6], v[11], v[12], m[sg[10]], m[sg[11]]);
        G(v[ 2], v[ 7], v[ 8], v[13], m[sg[12]], m[sg[13]]);
        G(v[ 3], v[ 4], v[ 9], v[14], m[sg[14]], m[sg[15]]);
    }
    for (int i = 0; i < 8; i++) s->h[i] ^= v[i] ^ v[8 + i];
}

static void blake2b_init(blake2b_state* s, size_t out_len, const void* key, size_t key_len) {
    memset(s, 0, sizeof(*s));
    for (int i = 0; i < 8; i++) s->h[i] = IV[i];
    s->h[0] ^= 0x01010000ULL ^ ((uint64_t)key_len << 8) ^ (uint64_t)out_len;
    s->out_len = (uint8_t)out_len;
    if (key_len > 0) {
        uint8_t block[128] = {0};
        memcpy(block, key, key_len);
        s->t[0] = 128;
        blake2b_compress(s, block, 0);
    }
}

static void blake2b_update(blake2b_state* s, const void* in, size_t len) {
    const uint8_t* p = (const uint8_t*)in;
    while (len > 0) {
        if (s->buflen == 128) {
            s->t[0] += 128;
            if (s->t[0] < 128) s->t[1]++;
            blake2b_compress(s, s->buf, 0);
            s->buflen = 0;
        }
        size_t take = 128 - s->buflen;
        if (take > len) take = len;
        memcpy(s->buf + s->buflen, p, take);
        s->buflen += take;
        p += take;
        len -= take;
    }
}

static void blake2b_final(blake2b_state* s, uint8_t* out) {
    s->t[0] += s->buflen;
    if (s->t[0] < s->buflen) s->t[1]++;
    memset(s->buf + s->buflen, 0, 128 - s->buflen);
    blake2b_compress(s, s->buf, 1);
    uint8_t tmp[64];
    for (int i = 0; i < 8; i++) {
        uint64_t v = s->h[i];
        for (int j = 0; j < 8; j++) tmp[i*8 + j] = (uint8_t)(v >> (j * 8));
    }
    memcpy(out, tmp, s->out_len);
}

void blake2b(uint8_t* out, size_t out_len,
             const void* in, size_t in_len,
             const void* key, size_t key_len) {
    blake2b_state s;
    blake2b_init(&s, out_len, key, key_len);
    blake2b_update(&s, in, in_len);
    blake2b_final(&s, out);
}
