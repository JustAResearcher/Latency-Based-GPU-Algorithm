/* GPU port of Argon2id (RFC 9106) for GPUx DAG generation.
 *
 * Specialized for GPUx parameters:
 *   parallelism = 1, m_kib = 8, t_cost = 1, output = 8 bytes, version = 0x13
 *   password = epoch_seed (32 bytes)
 *   salt     = LE64(dag_index) (8 bytes)
 *
 * Per-thread footprint:
 *   - 8 KiB working memory in GLOBAL memory  (= 8 × 1024-byte blocks)
 *   - ~3 KiB transient stack (G compression buffers)
 *
 * Verified bit-exact against the CPU reference in spec/argon2.c.
 */
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#define A2_BLOCK_BYTES   1024u
#define A2_BLOCK_QWORDS  128u
#define A2_M_KIB         8u
#define A2_M_BLOCKS      A2_M_KIB
#define A2_SEG_LEN       (A2_M_BLOCKS / 4u)        /* = 2 */
#define A2_SYNC_POINTS   4u
#define A2_VERSION       0x13u
#define A2_TYPE_ID       2u

/* ---- BLAKE2b constants (host-initialized __constant__) ---- */

static __constant__ uint64_t A2_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

static __constant__ uint8_t A2_SIGMA[12][16] = {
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

/* ---- Bit helpers ---- */

__device__ __forceinline__ uint64_t a2_rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64u - n));
}

__device__ __forceinline__ uint64_t a2_load64_le(const uint8_t* p) {
    return ((uint64_t)p[0])       | ((uint64_t)p[1] << 8 ) |
           ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

__device__ __forceinline__ void a2_store64_le(uint8_t* p, uint64_t v) {
    p[0] = (uint8_t)(v      ); p[1] = (uint8_t)(v >> 8 );
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32); p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48); p[7] = (uint8_t)(v >> 56);
}

__device__ __forceinline__ void a2_store32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v      ); p[1] = (uint8_t)(v >> 8 );
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

/* ---- BLAKE2b single-block (inputs ≤ 128 bytes) ----
 * All inputs in our Argon2id path are ≤ 80 bytes so this single-block
 * variant is sufficient. */

#define A2_BLAKE_G(a, b, c, d, x, y) do { \
    a = a + b + x; d = a2_rotr64(d ^ a, 32); \
    c = c + d;     b = a2_rotr64(b ^ c, 24); \
    a = a + b + y; d = a2_rotr64(d ^ a, 16); \
    c = c + d;     b = a2_rotr64(b ^ c, 63); \
} while (0)

__device__ void a2_blake2b_short(uint8_t* out, uint32_t out_len,
                                 const uint8_t* in, uint32_t in_len) {
    /* in_len is assumed ≤ 128. */
    uint64_t h[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] = A2_IV[i];
    h[0] ^= 0x01010000ULL ^ (uint64_t)out_len;

    /* Pad input to 128 bytes (last-block compress). */
    uint8_t buf[128];
    #pragma unroll 1
    for (uint32_t i = 0; i < 128; i++) buf[i] = (i < in_len) ? in[i] : 0;

    uint64_t m[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) m[i] = a2_load64_le(buf + i * 8);

    uint64_t v[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = h[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[8 + i] = A2_IV[i];
    v[12] ^= (uint64_t)in_len;
    /* t[1] = 0; nothing to xor */
    v[14] = ~v[14];   /* last block flag */

    #pragma unroll 1
    for (int r = 0; r < 12; r++) {
        const uint8_t* sg = A2_SIGMA[r];
        A2_BLAKE_G(v[ 0], v[ 4], v[ 8], v[12], m[sg[ 0]], m[sg[ 1]]);
        A2_BLAKE_G(v[ 1], v[ 5], v[ 9], v[13], m[sg[ 2]], m[sg[ 3]]);
        A2_BLAKE_G(v[ 2], v[ 6], v[10], v[14], m[sg[ 4]], m[sg[ 5]]);
        A2_BLAKE_G(v[ 3], v[ 7], v[11], v[15], m[sg[ 6]], m[sg[ 7]]);
        A2_BLAKE_G(v[ 0], v[ 5], v[10], v[15], m[sg[ 8]], m[sg[ 9]]);
        A2_BLAKE_G(v[ 1], v[ 6], v[11], v[12], m[sg[10]], m[sg[11]]);
        A2_BLAKE_G(v[ 2], v[ 7], v[ 8], v[13], m[sg[12]], m[sg[13]]);
        A2_BLAKE_G(v[ 3], v[ 4], v[ 9], v[14], m[sg[14]], m[sg[15]]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];

    /* Output bytes (LE) */
    uint8_t tmp[64];
    #pragma unroll
    for (int i = 0; i < 8; i++) a2_store64_le(tmp + i * 8, h[i]);
    #pragma unroll 1
    for (uint32_t i = 0; i < out_len; i++) out[i] = tmp[i];
}

/* ---- Argon2 fBlaMka and P permutation ---- */

__device__ __forceinline__ uint64_t a2_fBlaMka(uint64_t x, uint64_t y) {
    uint64_t lo_x = x & 0xFFFFFFFFu;
    uint64_t lo_y = y & 0xFFFFFFFFu;
    return x + y + 2ULL * lo_x * lo_y;
}

#define A2_P_G(a, b, c, d) do { \
    a = a2_fBlaMka(a, b); d = a2_rotr64(d ^ a, 32); \
    c = a2_fBlaMka(c, d); b = a2_rotr64(b ^ c, 24); \
    a = a2_fBlaMka(a, b); d = a2_rotr64(d ^ a, 16); \
    c = a2_fBlaMka(c, d); b = a2_rotr64(b ^ c, 63); \
} while (0)

__device__ __forceinline__ void a2_P_perm(uint64_t v[16]) {
    A2_P_G(v[ 0], v[ 4], v[ 8], v[12]);
    A2_P_G(v[ 1], v[ 5], v[ 9], v[13]);
    A2_P_G(v[ 2], v[ 6], v[10], v[14]);
    A2_P_G(v[ 3], v[ 7], v[11], v[15]);
    A2_P_G(v[ 0], v[ 5], v[10], v[15]);
    A2_P_G(v[ 1], v[ 6], v[11], v[12]);
    A2_P_G(v[ 2], v[ 7], v[ 8], v[13]);
    A2_P_G(v[ 3], v[ 4], v[ 9], v[14]);
}

/* ---- Argon2 G compression: 1024-byte blocks ---- */

/* Input/output blocks are u64[128]. The function computes
 *   R = X XOR Y
 *   Z = R; apply P to each row (8 rows × 16 u64s); apply P to each column
 *   (8 columns × 16 u64s gathered from row pairs)
 *   out = R XOR Z. */
__device__ void a2_G_compress(uint64_t out[128],
                              const uint64_t X[128],
                              const uint64_t Y[128]) {
    uint64_t R[128];
    uint64_t Z[128];
    #pragma unroll 1
    for (int i = 0; i < 128; i++) {
        R[i] = X[i] ^ Y[i];
        Z[i] = R[i];
    }
    /* Rows */
    #pragma unroll
    for (int r = 0; r < 8; r++) a2_P_perm(Z + r * 16);
    /* Columns */
    uint64_t col[16];
    #pragma unroll 1
    for (int c = 0; c < 8; c++) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            col[2 * r + 0] = Z[r * 16 + 2 * c + 0];
            col[2 * r + 1] = Z[r * 16 + 2 * c + 1];
        }
        a2_P_perm(col);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            Z[r * 16 + 2 * c + 0] = col[2 * r + 0];
            Z[r * 16 + 2 * c + 1] = col[2 * r + 1];
        }
    }
    #pragma unroll 1
    for (int i = 0; i < 128; i++) out[i] = R[i] ^ Z[i];
}

/* ---- Variable-length BLAKE2b producing 1024 bytes ----
 * Mirrors spec/argon2.c blake2b_long for output > 64. */
__device__ void a2_blake2b_long_1024(uint8_t out[1024],
                                     const uint8_t* in, uint32_t in_len) {
    uint8_t prefix_in[4 + 80];        /* 4-byte LE32(out_len) || in (up to 80 bytes) */
    a2_store32_le(prefix_in, 1024u);
    #pragma unroll 1
    for (uint32_t i = 0; i < in_len; i++) prefix_in[4 + i] = in[i];

    uint8_t v[64];
    a2_blake2b_short(v, 64, prefix_in, 4 + in_len);

    /* First 32 bytes of V_1 → out[0..32] */
    #pragma unroll 1
    for (int i = 0; i < 32; i++) out[i] = v[i];

    /* Loop: while remaining > 64, V_{i+1} = BLAKE2b-64(V_i), copy first 32. */
    uint32_t toproduce = 1024 - 32;
    int out_off = 32;
    while (toproduce > 64) {
        a2_blake2b_short(v, 64, v, 64);
        #pragma unroll 1
        for (int i = 0; i < 32; i++) out[out_off + i] = v[i];
        out_off += 32;
        toproduce -= 32;
    }
    /* Final: BLAKE2b-toproduce (= 64 for outlen=1024) */
    a2_blake2b_short(out + out_off, toproduce, v, 64);
}

/* ---- Index function (RFC 9106 §3.4, single-lane case) ---- */

__device__ __forceinline__ uint32_t a2_index_alpha(uint32_t pass, uint32_t segment,
                                                   uint32_t index_in_seg, uint32_t J1,
                                                   uint32_t total_blocks,
                                                   uint32_t segment_length) {
    uint32_t reference_area_size;
    if (pass == 0) {
        if (segment == 0) {
            reference_area_size = index_in_seg - 1;
        } else {
            reference_area_size = segment * segment_length + index_in_seg - 1;
        }
    } else {
        reference_area_size = total_blocks - segment_length + index_in_seg - 1;
    }
    uint64_t rel = J1;
    rel = (rel * rel) >> 32;
    rel = ((uint64_t)reference_area_size * rel) >> 32;
    rel = reference_area_size - 1 - rel;

    uint32_t start_pos = 0;
    if (pass != 0) {
        start_pos = (segment + 1) * segment_length;
        if (start_pos == total_blocks) start_pos = 0;
    }
    return (uint32_t)((start_pos + rel) % total_blocks);
}

/* ---- One Argon2id call, returns 8-byte tag. ----
 * Specialized for our params: p=1, m=8, t=1, T=8, type=Argon2id.
 * Working memory `B` is global, 8 KiB (8 blocks of 128 u64s) per thread. */
__device__ void gpux_argon2id_dag_one(uint8_t out8[8],
                                      const uint8_t epoch_seed[32],
                                      uint64_t idx,
                                      uint64_t* B_global) {
    /* ----- 1. H0 ----- */
    /* Layout: LE32(p=1) LE32(T=8) LE32(m=8) LE32(t=1) LE32(v=0x13) LE32(y=2)
     *         LE32(|pwd|=32) || pwd[32]
     *         LE32(|salt|=8) || salt[8]
     *         LE32(|K|=0) LE32(|X|=0)
     * = 6*4 + 4 + 32 + 4 + 8 + 4 + 4 = 80 bytes. */
    uint8_t H0_in[80];
    a2_store32_le(H0_in +  0, 1);            /* p */
    a2_store32_le(H0_in +  4, 8);            /* T */
    a2_store32_le(H0_in +  8, A2_M_KIB);     /* m_kib */
    a2_store32_le(H0_in + 12, 1);            /* t_cost */
    a2_store32_le(H0_in + 16, A2_VERSION);
    a2_store32_le(H0_in + 20, A2_TYPE_ID);
    a2_store32_le(H0_in + 24, 32);           /* |pwd| */
    #pragma unroll
    for (int i = 0; i < 32; i++) H0_in[28 + i] = epoch_seed[i];
    a2_store32_le(H0_in + 60, 8);            /* |salt| */
    a2_store64_le(H0_in + 64, idx);          /* salt = LE64(idx) */
    a2_store32_le(H0_in + 72, 0);            /* |K| */
    a2_store32_le(H0_in + 76, 0);            /* |X| */

    uint8_t H0[64];
    a2_blake2b_short(H0, 64, H0_in, 80);

    /* ----- 2. Initial blocks B[0], B[1] via blake2b_long ----- */
    uint8_t buf72[72];                /* H0 || LE32(j) || LE32(lane) */
    #pragma unroll
    for (int i = 0; i < 64; i++) buf72[i] = H0[i];
    a2_store32_le(buf72 + 64, 0);     /* j = 0 */
    a2_store32_le(buf72 + 68, 0);     /* lane = 0 */

    uint8_t blk_bytes[1024];
    a2_blake2b_long_1024(blk_bytes, buf72, 72);
    /* Store as u64s in B[0] */
    #pragma unroll 1
    for (int i = 0; i < 128; i++) B_global[0 * 128 + i] = a2_load64_le(blk_bytes + i * 8);

    a2_store32_le(buf72 + 64, 1);     /* j = 1 */
    a2_blake2b_long_1024(blk_bytes, buf72, 72);
    #pragma unroll 1
    for (int i = 0; i < 128; i++) B_global[1 * 128 + i] = a2_load64_le(blk_bytes + i * 8);

    /* ----- 3. Fill remaining blocks (single pass, our params) ----- */
    /* Pass 0:
     *   Segment 0 (cols 0,1): pre-init, no work
     *   Segment 1 (cols 2,3): Argon2i (data-indep)
     *   Segment 2 (cols 4,5): Argon2d (data-dep)
     *   Segment 3 (cols 6,7): Argon2d (data-dep) */

    /* For Argon2i mode in segment 1, generate one address block (covers up
     * to 128 indices; segment_length = 2 here so one block is plenty). */
    uint64_t zero_block[128];
    uint64_t input_block[128];
    uint64_t address_block[128];

    /* Fill local R, Z buffers for G are inside a2_G_compress. */

    for (uint32_t segment = 1; segment < A2_SYNC_POINTS; segment++) {
        bool data_indep = (segment < A2_SYNC_POINTS / 2);

        if (data_indep) {
            /* Build input block: v[0..6] = pass, lane, segment, m', t, type, counter=1 */
            #pragma unroll 1
            for (int i = 0; i < 128; i++) {
                input_block[i] = 0;
                zero_block[i]  = 0;
            }
            input_block[0] = 0;            /* pass */
            input_block[1] = 0;            /* lane */
            input_block[2] = (uint64_t)segment;
            input_block[3] = A2_M_BLOCKS;  /* m_prime */
            input_block[4] = 1;            /* t_cost */
            input_block[5] = A2_TYPE_ID;
            input_block[6] = 1;            /* counter */

            /* address_block = G(0, G(0, input_block)) */
            uint64_t tmp_block[128];
            a2_G_compress(tmp_block, zero_block, input_block);
            a2_G_compress(address_block, zero_block, tmp_block);
        }

        for (uint32_t i = 0; i < A2_SEG_LEN; i++) {
            uint32_t curr_off = segment * A2_SEG_LEN + i;
            uint32_t prev_off = (curr_off == 0) ? (A2_M_BLOCKS - 1) : (curr_off - 1);

            uint32_t J1;
            if (data_indep) {
                uint64_t entry = address_block[i];
                J1 = (uint32_t)(entry & 0xFFFFFFFFu);
            } else {
                uint64_t entry = B_global[prev_off * 128 + 0];
                J1 = (uint32_t)(entry & 0xFFFFFFFFu);
            }
            uint32_t ref_idx = a2_index_alpha(0, segment, i, J1, A2_M_BLOCKS, A2_SEG_LEN);

            /* B[curr] = G(B[prev], B[ref]) (no XOR for pass 0) */
            uint64_t new_block[128];
            a2_G_compress(new_block,
                          B_global + prev_off * 128,
                          B_global + ref_idx  * 128);
            #pragma unroll 1
            for (int k = 0; k < 128; k++) B_global[curr_off * 128 + k] = new_block[k];
        }
    }

    /* ----- 4. Final tag: H'(B[last], 8) — fits short branch ----- */
    /* Convert last block to bytes, blake2b-8 with LE32(8) prefix. */
    uint8_t last_block_bytes[1024];
    #pragma unroll 1
    for (int i = 0; i < 128; i++) {
        a2_store64_le(last_block_bytes + i * 8, B_global[(A2_M_BLOCKS - 1) * 128 + i]);
    }
    /* For T=8 ≤ 64: H'(X, T) = BLAKE2b-T(LE32(T) || X). Input is 4 + 1024 = 1028
     * bytes — exceeds our single-block BLAKE2b. We chunk via streaming over
     * two compresses below. */

    /* ---- Streaming BLAKE2b for output 8 of input (4 + 1024) ---- */
    {
        uint64_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) h[i] = A2_IV[i];
        h[0] ^= 0x01010000ULL ^ (uint64_t)8u;       /* outlen = 8 */

        /* Total input bytes = 4 + 1024 = 1028. Process as 8 full 128-byte
         * blocks (= 1024) plus a final block with the 4-byte prefix at the end. */
        uint8_t cur_block[128];
        uint64_t t = 0;

        /* Build first 128 bytes: 4-byte LE32(8) prefix + first 124 bytes of input */
        a2_store32_le(cur_block + 0, 8u);
        #pragma unroll 1
        for (int i = 0; i < 124; i++) cur_block[4 + i] = last_block_bytes[i];
        t = 128;

        auto compress = [&](uint8_t* blk, uint64_t cur_t, int last) {
            uint64_t m[16];
            #pragma unroll
            for (int i = 0; i < 16; i++) m[i] = a2_load64_le(blk + i * 8);
            uint64_t v[16];
            #pragma unroll
            for (int i = 0; i < 8; i++) v[i] = h[i];
            #pragma unroll
            for (int i = 0; i < 8; i++) v[8 + i] = A2_IV[i];
            v[12] ^= cur_t;
            if (last) v[14] = ~v[14];
            #pragma unroll 1
            for (int r = 0; r < 12; r++) {
                const uint8_t* sg = A2_SIGMA[r];
                A2_BLAKE_G(v[ 0], v[ 4], v[ 8], v[12], m[sg[ 0]], m[sg[ 1]]);
                A2_BLAKE_G(v[ 1], v[ 5], v[ 9], v[13], m[sg[ 2]], m[sg[ 3]]);
                A2_BLAKE_G(v[ 2], v[ 6], v[10], v[14], m[sg[ 4]], m[sg[ 5]]);
                A2_BLAKE_G(v[ 3], v[ 7], v[11], v[15], m[sg[ 6]], m[sg[ 7]]);
                A2_BLAKE_G(v[ 0], v[ 5], v[10], v[15], m[sg[ 8]], m[sg[ 9]]);
                A2_BLAKE_G(v[ 1], v[ 6], v[11], v[12], m[sg[10]], m[sg[11]]);
                A2_BLAKE_G(v[ 2], v[ 7], v[ 8], v[13], m[sg[12]], m[sg[13]]);
                A2_BLAKE_G(v[ 3], v[ 4], v[ 9], v[14], m[sg[14]], m[sg[15]]);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];
        };
        compress(cur_block, t, 0);

        /* Then 7 more full 128-byte blocks consuming 7*128 = 896 bytes of input.
         * After block 1 we've used 124 input bytes. Remaining input: 1024-124 = 900.
         * Process 7 blocks of 128 = 896 bytes; remaining = 900 - 896 = 4 bytes. */
        for (int b = 0; b < 7; b++) {
            int src_off = 124 + b * 128;
            #pragma unroll 1
            for (int i = 0; i < 128; i++) cur_block[i] = last_block_bytes[src_off + i];
            t += 128;
            compress(cur_block, t, 0);
        }
        /* Final block: 4 remaining input bytes, padded to 128. */
        int src_off = 124 + 7 * 128;       /* = 1020 */
        #pragma unroll 1
        for (int i = 0; i < 128; i++) {
            cur_block[i] = (i < 4) ? last_block_bytes[src_off + i] : 0;
        }
        t += 4;     /* total bytes consumed = 1028 */
        compress(cur_block, t, 1);

        /* Output 8 bytes = first 8 of h[0]. */
        a2_store64_le(out8, h[0]);
    }
}

/* ---- DAG generation kernel ---- */

__global__ void gpux_dag_argon2_kernel(const uint8_t* d_seed,
                                       uint64_t* d_dag,
                                       uint8_t* d_workmem,
                                       uint64_t base_idx,
                                       uint32_t n) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    uint64_t idx = base_idx + (uint64_t)tid;

    /* Per-thread 8 KiB working memory in global. */
    uint64_t* B = (uint64_t*)(d_workmem + (size_t)tid * (size_t)A2_M_BLOCKS * A2_BLOCK_BYTES);

    uint8_t out8[8];
    uint8_t seed_local[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) seed_local[i] = d_seed[i];

    gpux_argon2id_dag_one(out8, seed_local, idx, B);

    d_dag[idx] = a2_load64_le(out8);
}
