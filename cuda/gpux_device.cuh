/* Device-side primitives for GPUx CUDA kernel.
 * Header-only: BLAKE2b, ChaCha20, AES round.
 *
 * Correctness goal: bit-identical to spec/blake2b.c, spec/chacha20.c,
 * spec/aes_round.c. Tested by tests/test_gpu_match. */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace gpux {

/* =========================================================================
 *  BLAKE2b (RFC 7693), out_len <= 64
 * ========================================================================= */

__device__ __constant__ uint64_t BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

__device__ __constant__ uint8_t BLAKE2B_SIGMA[12][16] = {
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

__device__ __forceinline__ uint64_t rotr64_d(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64 - n));
}

#define BLAKE2B_G(a, b, c, d, x, y) do { \
    a = a + b + x; d = rotr64_d(d ^ a, 32); \
    c = c + d;     b = rotr64_d(b ^ c, 24); \
    a = a + b + y; d = rotr64_d(d ^ a, 16); \
    c = c + d;     b = rotr64_d(b ^ c, 63); \
} while (0)

/* One-shot BLAKE2b for inputs <= 128 bytes (single block).
 * out_len in {1..64}, key not supported.
 * This covers GPUx's two BLAKE2b call sites:
 *   - state_seed = BLAKE2b(header || nonce)         [40 bytes]
 *   - block_hash = BLAKE2b(state_le || fold_le)     [512 bytes — needs multi-block]
 * For the 512-byte case, see blake2b_512() below. */
__device__ __forceinline__
void blake2b_short(uint8_t* out, unsigned out_len,
                   const uint8_t* in, unsigned in_len) {
    uint64_t h[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] = BLAKE2B_IV[i];
    h[0] ^= 0x01010000ULL ^ (uint64_t)out_len;

    /* Single block, last */
    uint8_t buf[128] = {0};
    for (unsigned i = 0; i < in_len; i++) buf[i] = in[i];

    uint64_t m[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        m[i] = (uint64_t)buf[i*8 + 0]
             | ((uint64_t)buf[i*8 + 1] << 8)
             | ((uint64_t)buf[i*8 + 2] << 16)
             | ((uint64_t)buf[i*8 + 3] << 24)
             | ((uint64_t)buf[i*8 + 4] << 32)
             | ((uint64_t)buf[i*8 + 5] << 40)
             | ((uint64_t)buf[i*8 + 6] << 48)
             | ((uint64_t)buf[i*8 + 7] << 56);
    }

    uint64_t v[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = h[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[8 + i] = BLAKE2B_IV[i];
    v[12] ^= (uint64_t)in_len;
    v[14] = ~v[14];

    #pragma unroll
    for (int r = 0; r < 12; r++) {
        const uint8_t* sg = BLAKE2B_SIGMA[r];
        BLAKE2B_G(v[ 0], v[ 4], v[ 8], v[12], m[sg[ 0]], m[sg[ 1]]);
        BLAKE2B_G(v[ 1], v[ 5], v[ 9], v[13], m[sg[ 2]], m[sg[ 3]]);
        BLAKE2B_G(v[ 2], v[ 6], v[10], v[14], m[sg[ 4]], m[sg[ 5]]);
        BLAKE2B_G(v[ 3], v[ 7], v[11], v[15], m[sg[ 6]], m[sg[ 7]]);
        BLAKE2B_G(v[ 0], v[ 5], v[10], v[15], m[sg[ 8]], m[sg[ 9]]);
        BLAKE2B_G(v[ 1], v[ 6], v[11], v[12], m[sg[10]], m[sg[11]]);
        BLAKE2B_G(v[ 2], v[ 7], v[ 8], v[13], m[sg[12]], m[sg[13]]);
        BLAKE2B_G(v[ 3], v[ 4], v[ 9], v[14], m[sg[14]], m[sg[15]]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];

    for (unsigned i = 0; i < out_len; i++) {
        out[i] = (uint8_t)(h[i / 8] >> ((i % 8) * 8));
    }
}

/* BLAKE2b for inputs that fit in `n_blocks * 128` bytes; finishes with last bit set.
 * Used for the 512-byte final hash. */
__device__ __forceinline__
void blake2b_multiblock(uint8_t out[32],
                        const uint8_t* in,
                        unsigned in_len) {
    uint64_t h[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] = BLAKE2B_IV[i];
    h[0] ^= 0x01010000ULL ^ 32ULL;

    uint64_t t = 0;
    unsigned remaining = in_len;
    const uint8_t* p = in;

    while (remaining > 128) {
        t += 128;
        uint64_t m[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            m[i] = (uint64_t)p[i*8 + 0]
                 | ((uint64_t)p[i*8 + 1] << 8)
                 | ((uint64_t)p[i*8 + 2] << 16)
                 | ((uint64_t)p[i*8 + 3] << 24)
                 | ((uint64_t)p[i*8 + 4] << 32)
                 | ((uint64_t)p[i*8 + 5] << 40)
                 | ((uint64_t)p[i*8 + 6] << 48)
                 | ((uint64_t)p[i*8 + 7] << 56);
        }
        uint64_t v[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] = h[i];
        #pragma unroll
        for (int i = 0; i < 8; i++) v[8 + i] = BLAKE2B_IV[i];
        v[12] ^= t;
        for (int r = 0; r < 12; r++) {
            const uint8_t* sg = BLAKE2B_SIGMA[r];
            BLAKE2B_G(v[ 0], v[ 4], v[ 8], v[12], m[sg[ 0]], m[sg[ 1]]);
            BLAKE2B_G(v[ 1], v[ 5], v[ 9], v[13], m[sg[ 2]], m[sg[ 3]]);
            BLAKE2B_G(v[ 2], v[ 6], v[10], v[14], m[sg[ 4]], m[sg[ 5]]);
            BLAKE2B_G(v[ 3], v[ 7], v[11], v[15], m[sg[ 6]], m[sg[ 7]]);
            BLAKE2B_G(v[ 0], v[ 5], v[10], v[15], m[sg[ 8]], m[sg[ 9]]);
            BLAKE2B_G(v[ 1], v[ 6], v[11], v[12], m[sg[10]], m[sg[11]]);
            BLAKE2B_G(v[ 2], v[ 7], v[ 8], v[13], m[sg[12]], m[sg[13]]);
            BLAKE2B_G(v[ 3], v[ 4], v[ 9], v[14], m[sg[14]], m[sg[15]]);
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];

        p += 128;
        remaining -= 128;
    }

    /* Last block (zero-padded, last flag set) */
    t += remaining;
    uint8_t buf[128] = {0};
    for (unsigned i = 0; i < remaining; i++) buf[i] = p[i];

    uint64_t m[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        m[i] = (uint64_t)buf[i*8 + 0]
             | ((uint64_t)buf[i*8 + 1] << 8)
             | ((uint64_t)buf[i*8 + 2] << 16)
             | ((uint64_t)buf[i*8 + 3] << 24)
             | ((uint64_t)buf[i*8 + 4] << 32)
             | ((uint64_t)buf[i*8 + 5] << 40)
             | ((uint64_t)buf[i*8 + 6] << 48)
             | ((uint64_t)buf[i*8 + 7] << 56);
    }
    uint64_t v[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = h[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[8 + i] = BLAKE2B_IV[i];
    v[12] ^= t;
    v[14] = ~v[14];
    for (int r = 0; r < 12; r++) {
        const uint8_t* sg = BLAKE2B_SIGMA[r];
        BLAKE2B_G(v[ 0], v[ 4], v[ 8], v[12], m[sg[ 0]], m[sg[ 1]]);
        BLAKE2B_G(v[ 1], v[ 5], v[ 9], v[13], m[sg[ 2]], m[sg[ 3]]);
        BLAKE2B_G(v[ 2], v[ 6], v[10], v[14], m[sg[ 4]], m[sg[ 5]]);
        BLAKE2B_G(v[ 3], v[ 7], v[11], v[15], m[sg[ 6]], m[sg[ 7]]);
        BLAKE2B_G(v[ 0], v[ 5], v[10], v[15], m[sg[ 8]], m[sg[ 9]]);
        BLAKE2B_G(v[ 1], v[ 6], v[11], v[12], m[sg[10]], m[sg[11]]);
        BLAKE2B_G(v[ 2], v[ 7], v[ 8], v[13], m[sg[12]], m[sg[13]]);
        BLAKE2B_G(v[ 3], v[ 4], v[ 9], v[14], m[sg[14]], m[sg[15]]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];

    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(h[i / 8] >> ((i % 8) * 8));
}

/* =========================================================================
 *  ChaCha20 (RFC 8439)
 * ========================================================================= */

__device__ __forceinline__ uint32_t rotl32_d(uint32_t v, unsigned n) {
    return (v << n) | (v >> (32 - n));
}

#define CHA_QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32_d(d, 16); \
    c += d; b ^= c; b = rotl32_d(b, 12); \
    a += b; d ^= a; d = rotl32_d(d, 8);  \
    c += d; b ^= c; b = rotl32_d(b, 7);  \
} while (0)

__device__ __forceinline__
void chacha20_block_d(uint8_t out[64],
                      const uint8_t key[32],
                      const uint8_t nonce[12],
                      uint32_t counter) {
    uint32_t s[16];
    s[0] = 0x61707865; s[1] = 0x3320646e;
    s[2] = 0x79622d32; s[3] = 0x6b206574;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        s[4 + i] = (uint32_t)key[i*4]
                 | ((uint32_t)key[i*4 + 1] << 8)
                 | ((uint32_t)key[i*4 + 2] << 16)
                 | ((uint32_t)key[i*4 + 3] << 24);
    }
    s[12] = counter;
    s[13] = (uint32_t)nonce[0]  | ((uint32_t)nonce[1] << 8)  | ((uint32_t)nonce[2] << 16)  | ((uint32_t)nonce[3] << 24);
    s[14] = (uint32_t)nonce[4]  | ((uint32_t)nonce[5] << 8)  | ((uint32_t)nonce[6] << 16)  | ((uint32_t)nonce[7] << 24);
    s[15] = (uint32_t)nonce[8]  | ((uint32_t)nonce[9] << 8)  | ((uint32_t)nonce[10] << 16) | ((uint32_t)nonce[11] << 24);

    uint32_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = s[i];

    #pragma unroll
    for (int i = 0; i < 10; i++) {
        CHA_QR(w[0], w[4], w[8],  w[12]);
        CHA_QR(w[1], w[5], w[9],  w[13]);
        CHA_QR(w[2], w[6], w[10], w[14]);
        CHA_QR(w[3], w[7], w[11], w[15]);
        CHA_QR(w[0], w[5], w[10], w[15]);
        CHA_QR(w[1], w[6], w[11], w[12]);
        CHA_QR(w[2], w[7], w[8],  w[13]);
        CHA_QR(w[3], w[4], w[9],  w[14]);
    }
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint32_t v = w[i] + s[i];
        out[i*4 + 0] = (uint8_t)v;
        out[i*4 + 1] = (uint8_t)(v >> 8);
        out[i*4 + 2] = (uint8_t)(v >> 16);
        out[i*4 + 3] = (uint8_t)(v >> 24);
    }
}

/* =========================================================================
 *  AES single round (FIPS-197)
 * ========================================================================= */

__device__ __constant__ uint8_t AES_SBOX[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5, 0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0, 0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc, 0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a, 0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0, 0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b, 0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85, 0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5, 0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17, 0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88, 0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c, 0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9, 0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6, 0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e, 0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94, 0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68, 0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
};

__device__ __forceinline__ uint8_t xtime_d(uint8_t x) {
    return (uint8_t)((x << 1) ^ ((x & 0x80) ? 0x1b : 0));
}

__device__ __forceinline__
void aes_round_d(uint8_t state[16], const uint8_t key[16]) {
    uint8_t s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) s[i] = AES_SBOX[state[i]];

    uint8_t t[16];
    t[ 0] = s[ 0]; t[ 4] = s[ 4]; t[ 8] = s[ 8]; t[12] = s[12];
    t[ 1] = s[ 5]; t[ 5] = s[ 9]; t[ 9] = s[13]; t[13] = s[ 1];
    t[ 2] = s[10]; t[ 6] = s[14]; t[10] = s[ 2]; t[14] = s[ 6];
    t[ 3] = s[15]; t[ 7] = s[ 3]; t[11] = s[ 7]; t[15] = s[11];

    uint8_t m[16];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        uint8_t a0 = t[c*4 + 0], a1 = t[c*4 + 1], a2 = t[c*4 + 2], a3 = t[c*4 + 3];
        m[c*4 + 0] = (uint8_t)(xtime_d(a0) ^ (xtime_d(a1) ^ a1) ^ a2 ^ a3);
        m[c*4 + 1] = (uint8_t)(a0 ^ xtime_d(a1) ^ (xtime_d(a2) ^ a2) ^ a3);
        m[c*4 + 2] = (uint8_t)(a0 ^ a1 ^ xtime_d(a2) ^ (xtime_d(a3) ^ a3));
        m[c*4 + 3] = (uint8_t)((xtime_d(a0) ^ a0) ^ a1 ^ a2 ^ xtime_d(a3));
    }
    #pragma unroll
    for (int i = 0; i < 16; i++) state[i] = (uint8_t)(m[i] ^ key[i]);
}

} /* namespace gpux */
