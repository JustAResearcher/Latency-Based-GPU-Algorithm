/* ChaCha20 keystream (RFC 8439). Public domain. */
#include "chacha20.h"
#include <string.h>

static inline uint32_t rotl32(uint32_t v, unsigned n) {
    return (v << n) | (v >> (32 - n));
}

static inline uint32_t load32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void store32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

#define QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);  \
} while (0)

void chacha20_block(uint8_t out[64],
                    const uint8_t key[32],
                    const uint8_t nonce[12],
                    uint32_t counter) {
    uint32_t s[16];
    s[0] = 0x61707865; s[1] = 0x3320646e;
    s[2] = 0x79622d32; s[3] = 0x6b206574;
    for (int i = 0; i < 8; i++) s[4 + i] = load32_le(key + i * 4);
    s[12] = counter;
    s[13] = load32_le(nonce + 0);
    s[14] = load32_le(nonce + 4);
    s[15] = load32_le(nonce + 8);

    uint32_t w[16];
    memcpy(w, s, sizeof(w));

    for (int i = 0; i < 10; i++) {
        QR(w[0], w[4], w[8],  w[12]);
        QR(w[1], w[5], w[9],  w[13]);
        QR(w[2], w[6], w[10], w[14]);
        QR(w[3], w[7], w[11], w[15]);
        QR(w[0], w[5], w[10], w[15]);
        QR(w[1], w[6], w[11], w[12]);
        QR(w[2], w[7], w[8],  w[13]);
        QR(w[3], w[4], w[9],  w[14]);
    }
    for (int i = 0; i < 16; i++) w[i] += s[i];
    for (int i = 0; i < 16; i++) store32_le(out + i * 4, w[i]);
}

void chacha20_stream_init(chacha20_stream* s,
                          const uint8_t key[32],
                          const uint8_t nonce[12],
                          uint32_t counter) {
    memcpy(s->key, key, 32);
    memcpy(s->nonce, nonce, 12);
    s->counter = counter;
    s->pos = 64;  /* force regen on first read */
}

static void refill(chacha20_stream* s) {
    chacha20_block(s->buf, s->key, s->nonce, s->counter);
    s->counter++;
    s->pos = 0;
}

void chacha20_stream_bytes(chacha20_stream* s, uint8_t* out, size_t n) {
    while (n > 0) {
        if (s->pos == 64) refill(s);
        size_t take = 64 - s->pos;
        if (take > n) take = n;
        memcpy(out, s->buf + s->pos, take);
        s->pos += take;
        out    += take;
        n      -= take;
    }
}

uint32_t chacha20_stream_u32(chacha20_stream* s) {
    uint8_t b[4];
    chacha20_stream_bytes(s, b, 4);
    return load32_le(b);
}
