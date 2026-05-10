/* Argon2id (RFC 9106) — single-lane reference for GPUx DAG generation.
 *
 * This implementation supports parallelism = 1 only (which is what GPUx uses).
 * Algorithm follows RFC 9106 verbatim. Validated against the argon2 CLI:
 *
 *   echo -n password | argon2 somesalt -id -m 3 -t 1 -p 1 -l 8 -v 13
 *      Hash: e755ed69be270f28
 *
 *   echo -n password | argon2 somesalt -id -m 3 -t 1 -p 1 -l 32 -v 13
 *      Hash: f137f8e186a403a679ccd0606e5ab5dcdafe43c1640855ac8c6e33e9bd63eeb3
 *
 * Public domain. */

#include "argon2.h"
#include "blake2b.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Set ARGON2_DEBUG=1 to dump H0 and first/last memory blocks. */
#ifndef ARGON2_DEBUG
#define ARGON2_DEBUG 0
#endif

#define ARGON2_VERSION  0x13
#define ARGON2_TYPE_D   0x00
#define ARGON2_TYPE_I   0x01
#define ARGON2_TYPE_ID  0x02

#define ARGON2_BLOCK_SIZE        1024            /* bytes */
#define ARGON2_QWORDS_IN_BLOCK   (ARGON2_BLOCK_SIZE / 8)  /* 128 */
#define ARGON2_SYNC_POINTS       4                /* 4 segments per pass */

static inline uint64_t rotr64_a(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64 - n));
}

static inline uint64_t load64_le(const uint8_t* p) {
    return ((uint64_t)p[0])       | ((uint64_t)p[1] << 8)  |
           ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static inline void store64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (i * 8));
}

static inline void store32_le(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (i * 8));
}

/* ----- BLAKE2b round / Argon2 P permutation -----
 * fBlaMka(x, y) = x + y + 2 * trunc32(x) * trunc32(y), all mod 2^64. */
static inline uint64_t fBlaMka(uint64_t x, uint64_t y) {
    uint64_t lo_x = x & 0xFFFFFFFFu;
    uint64_t lo_y = y & 0xFFFFFFFFu;
    return x + y + 2u * lo_x * lo_y;
}

#define BLAKE_G(a, b, c, d) do { \
    a = fBlaMka(a, b); d = rotr64_a(d ^ a, 32); \
    c = fBlaMka(c, d); b = rotr64_a(b ^ c, 24); \
    a = fBlaMka(a, b); d = rotr64_a(d ^ a, 16); \
    c = fBlaMka(c, d); b = rotr64_a(b ^ c, 63); \
} while (0)

/* Argon2 permutation P operates on 16 u64s (= 128 bytes), treated as a 4x4 matrix
 * of 128-bit words (each consisting of two adjacent u64s). The permutation uses
 * the BLAKE2b G function with the Argon2 modification (adds 2 * lo32(a) * lo32(b)). */
static void argon2_P(uint64_t v[16]) {
    BLAKE_G(v[ 0], v[ 4], v[ 8], v[12]);
    BLAKE_G(v[ 1], v[ 5], v[ 9], v[13]);
    BLAKE_G(v[ 2], v[ 6], v[10], v[14]);
    BLAKE_G(v[ 3], v[ 7], v[11], v[15]);
    BLAKE_G(v[ 0], v[ 5], v[10], v[15]);
    BLAKE_G(v[ 1], v[ 6], v[11], v[12]);
    BLAKE_G(v[ 2], v[ 7], v[ 8], v[13]);
    BLAKE_G(v[ 3], v[ 4], v[ 9], v[14]);
}

/* Compression function G(X, Y) where X, Y, output are 1024-byte blocks.
 * R = X XOR Y; apply P to each row of 16 u64s (8 rows), then to each column
 * of 16 u64s (8 columns); output = R XOR transformed_R. */
static void argon2_G(uint8_t out[ARGON2_BLOCK_SIZE],
                     const uint8_t X[ARGON2_BLOCK_SIZE],
                     const uint8_t Y[ARGON2_BLOCK_SIZE]) {
    uint64_t R[ARGON2_QWORDS_IN_BLOCK];   /* 128 u64s */
    uint64_t Z[ARGON2_QWORDS_IN_BLOCK];

    for (int i = 0; i < ARGON2_QWORDS_IN_BLOCK; i++) {
        R[i] = load64_le(X + i * 8) ^ load64_le(Y + i * 8);
        Z[i] = R[i];
    }

    /* Apply P to each row (8 rows × 16 u64s). */
    for (int r = 0; r < 8; r++) {
        argon2_P(Z + r * 16);
    }
    /* Apply P to each column (8 columns × 16 u64s, where each column is the
     * collected pair (lo, hi) of one 128-bit word from each row). */
    uint64_t col[16];
    for (int c = 0; c < 8; c++) {
        for (int r = 0; r < 8; r++) {
            col[2 * r + 0] = Z[r * 16 + 2 * c + 0];
            col[2 * r + 1] = Z[r * 16 + 2 * c + 1];
        }
        argon2_P(col);
        for (int r = 0; r < 8; r++) {
            Z[r * 16 + 2 * c + 0] = col[2 * r + 0];
            Z[r * 16 + 2 * c + 1] = col[2 * r + 1];
        }
    }
    /* output = R XOR Z */
    for (int i = 0; i < ARGON2_QWORDS_IN_BLOCK; i++) {
        store64_le(out + i * 8, R[i] ^ Z[i]);
    }
}

/* ----- Variable-length BLAKE2b ("H'") (RFC 9106 §3.2) ----- */

static void blake2b_long(uint8_t* out, uint32_t out_len,
                         const uint8_t* in, size_t in_len) {
    uint8_t prefix[4];
    store32_le(prefix, out_len);

    if (out_len <= 64) {
        /* H'(X, T) = BLAKE2b-T(LE32(T) || X) */
        size_t buf_len = 4 + in_len;
        uint8_t* buf = (uint8_t*)malloc(buf_len);
        memcpy(buf, prefix, 4);
        memcpy(buf + 4, in, in_len);
        blake2b(out, out_len, buf, buf_len, NULL, 0);
        free(buf);
        return;
    }

    /* Chained variant per RFC 9106 §3.2 / phc-winner-argon2 reference:
     *   V_1 = BLAKE2b-64(LE32(T) || X), output its first 32 bytes.
     *   While more than 64 bytes remain to produce:
     *     V_{i+1} = BLAKE2b-64(V_i), output its first 32 bytes; remaining -= 32.
     *   Final: V_last = BLAKE2b-(remaining)(V_prev), output all `remaining` bytes.
     * The final BLAKE2b call always has output size in [33, 64], NOT a small
     * "leftover" of [1, 32]. This is the easy-to-miss detail. */
    uint8_t v[64];
    {
        size_t buf_len = 4 + in_len;
        uint8_t* buf = (uint8_t*)malloc(buf_len);
        memcpy(buf, prefix, 4);
        memcpy(buf + 4, in, in_len);
        blake2b(v, 64, buf, buf_len, NULL, 0);
        free(buf);
    }
    memcpy(out, v, 32);
    out += 32;
    uint32_t toproduce = out_len - 32;
    while (toproduce > 64) {
        blake2b(v, 64, v, 64, NULL, 0);
        memcpy(out, v, 32);
        out += 32;
        toproduce -= 32;
    }
    /* Final: produce all remaining `toproduce` bytes (1..64) */
    blake2b(out, toproduce, v, 64, NULL, 0);
}

/* ----- Indexing function (RFC 9106 §3.4) ----- */

/* For p=1, ref_lane is always 0. We compute (J1) → reference index in the
 * single lane.
 *
 * pass:           current pass (0..t-1)
 * segment:        current segment (0..3)
 * index_in_seg:   position within the segment being filled (0..segment_length-1)
 * J1:             pseudorandom 32-bit value
 * total_blocks:   q (= m_kib for p=1)
 * segment_length: q / 4
 *
 * Returns absolute reference index (0..total_blocks-1). */
static uint32_t index_alpha(uint32_t pass,
                            uint32_t segment,
                            uint32_t index_in_seg,
                            uint32_t J1,
                            uint32_t total_blocks,
                            uint32_t segment_length) {
    /* Reference area size W (RFC 9106 §3.4 single-lane case) */
    uint32_t reference_area_size;
    if (pass == 0) {
        if (segment == 0) {
            reference_area_size = index_in_seg - 1;        /* j-1 in same lane */
        } else {
            reference_area_size = segment * segment_length + index_in_seg - 1;
        }
    } else {
        /* r > 0: skip current segment (already being overwritten) */
        reference_area_size = total_blocks - segment_length + index_in_seg - 1;
    }

    /* relative_position = W - 1 - W * (J1^2 / 2^32) / 2^32 */
    uint64_t rel = J1;
    rel = (rel * rel) >> 32;
    rel = ((uint64_t)reference_area_size * rel) >> 32;
    rel = reference_area_size - 1 - rel;

    /* start_position */
    uint32_t start_pos;
    if (pass == 0) {
        start_pos = 0;
    } else {
        start_pos = (segment + 1) * segment_length;
        if (start_pos == total_blocks) start_pos = 0;
    }

    return (uint32_t)((start_pos + rel) % total_blocks);
}

/* ----- Argon2id main ----- */

int argon2id(uint8_t* out, size_t out_len,
             const void* pwd, size_t pwd_len,
             const void* salt, size_t salt_len,
             uint32_t m_kib, uint32_t t_cost, uint32_t parallelism) {
    if (parallelism != 1)        return -1;
    if (m_kib < 8)               return -2;
    if (t_cost < 1)              return -3;
    if (out_len < 4 || out_len > 0xFFFFFFFFu) return -4;
    if (salt_len < 8)            return -5;

    const uint32_t y    = ARGON2_TYPE_ID;
    const uint32_t v    = ARGON2_VERSION;
    const uint32_t T    = (uint32_t)out_len;
    const uint32_t p    = parallelism;
    /* m' = 4*p*floor(m / 4p) */
    const uint32_t m_prime = (m_kib / (4 * p)) * (4 * p);
    if (m_prime < 8) return -6;
    const uint32_t q    = m_prime / p;                 /* lane length */
    const uint32_t segment_length = q / ARGON2_SYNC_POINTS;

    /* ----- 1. H0 = BLAKE2b-64( params || password || salt || K || X ) -----
     * Layout (10 u32s plus pwd + salt bytes):
     *   LE32(p) LE32(T) LE32(m) LE32(t) LE32(v) LE32(y)          — 6 u32s
     *   LE32(|pwd|)  || pwd                                       — 1 u32 + pwd_len
     *   LE32(|salt|) || salt                                      — 1 u32 + salt_len
     *   LE32(|K|=0)                                               — 1 u32
     *   LE32(|X|=0)                                               — 1 u32
     * Total = 10*4 + pwd_len + salt_len. */
    size_t H0_in_len = 10 * 4 + pwd_len + salt_len;
    uint8_t* H0_in = (uint8_t*)malloc(H0_in_len);
    if (!H0_in) return -8;
    {
        uint8_t* p_in = H0_in;
        store32_le(p_in, p);                  p_in += 4;
        store32_le(p_in, T);                  p_in += 4;
        store32_le(p_in, m_kib);              p_in += 4;
        store32_le(p_in, t_cost);             p_in += 4;
        store32_le(p_in, v);                  p_in += 4;
        store32_le(p_in, y);                  p_in += 4;
        store32_le(p_in, (uint32_t)pwd_len);  p_in += 4;
        memcpy(p_in, pwd, pwd_len);           p_in += pwd_len;
        store32_le(p_in, (uint32_t)salt_len); p_in += 4;
        memcpy(p_in, salt, salt_len);         p_in += salt_len;
        store32_le(p_in, 0);                  p_in += 4;
        store32_le(p_in, 0);                  p_in += 4;
        (void)p_in;
    }

    uint8_t H0[64];
    blake2b(H0, 64, H0_in, H0_in_len, NULL, 0);
    free(H0_in);

#if ARGON2_DEBUG
    fprintf(stderr, "[a2] H0_in_len=%zu\n", H0_in_len);
    fprintf(stderr, "[a2] H0 = ");
    for (int i = 0; i < 64; i++) fprintf(stderr, "%02x", H0[i]);
    fprintf(stderr, "\n");
#endif

    /* ----- 2. Allocate memory: m_prime blocks of 1024 bytes ----- */
    uint8_t* B = (uint8_t*)calloc((size_t)m_prime, ARGON2_BLOCK_SIZE);
    if (!B) return -7;

    /* ----- 3. Initialize first two blocks of each lane (here just lane 0) ----- */
    /* B[i][0] = H'(H0 || LE32(0) || LE32(i), 1024)  with i = 0 (lane) */
    {
        uint8_t buf[64 + 4 + 4];
        memcpy(buf, H0, 64);
        store32_le(buf + 64, 0);  /* j = 0 */
        store32_le(buf + 68, 0);  /* lane = 0 */
        blake2b_long(B + 0 * ARGON2_BLOCK_SIZE, ARGON2_BLOCK_SIZE, buf, sizeof(buf));
        store32_le(buf + 64, 1);  /* j = 1 */
        blake2b_long(B + 1 * ARGON2_BLOCK_SIZE, ARGON2_BLOCK_SIZE, buf, sizeof(buf));
    }
#if ARGON2_DEBUG
    fprintf(stderr, "[a2] B[0][0..32] = ");
    for (int i = 0; i < 32; i++) fprintf(stderr, "%02x", B[i]);
    fprintf(stderr, "\n");
    fprintf(stderr, "[a2] B[1][0..32] = ");
    for (int i = 0; i < 32; i++) fprintf(stderr, "%02x", B[ARGON2_BLOCK_SIZE + i]);
    fprintf(stderr, "\n");
#endif

    /* ----- 4. Fill memory ----- */
    for (uint32_t pass = 0; pass < t_cost; pass++) {
        for (uint32_t segment = 0; segment < ARGON2_SYNC_POINTS; segment++) {
            /* Decide indexing mode for this (pass, segment). For Argon2id:
             *   pass == 0 && segment < ARGON2_SYNC_POINTS/2 → data-indep (Argon2i)
             *   else                                       → data-dep (Argon2d) */
            int data_indep = (pass == 0) && (segment < ARGON2_SYNC_POINTS / 2);

            /* For Argon2i mode we precompute "address blocks" containing 128 (J1, J2) pairs.
             * Each address block covers 128 indices. For our segment_length values (e.g. 2),
             * one address block is enough; for larger segments multiple are needed. */
            uint8_t input_block[ARGON2_BLOCK_SIZE];     /* zeroed per RFC §3.4.1.1 */
            uint8_t address_block[ARGON2_BLOCK_SIZE];
            uint8_t zero_block[ARGON2_BLOCK_SIZE];
            memset(zero_block, 0, ARGON2_BLOCK_SIZE);
            if (data_indep) {
                memset(input_block, 0, ARGON2_BLOCK_SIZE);
                store64_le(input_block + 0,  pass);
                store64_le(input_block + 8,  0);          /* lane index */
                store64_le(input_block + 16, segment);
                store64_le(input_block + 24, m_prime);
                store64_le(input_block + 32, t_cost);
                store64_le(input_block + 40, y);
                /* counter at offset 48: incremented per address block */
                store64_le(input_block + 48, 1);          /* first address block counter = 1 */
                uint8_t tmp[ARGON2_BLOCK_SIZE];
                argon2_G(tmp, zero_block, input_block);            /* tmp = G(0, input) */
                argon2_G(address_block, zero_block, tmp);          /* addr = G(0, tmp) */
            }

            /* Iterate blocks within this segment */
            uint32_t starting_index = 0;
            if (pass == 0 && segment == 0) starting_index = 2;   /* skip pre-init */

            for (uint32_t i = starting_index; i < segment_length; i++) {
                uint32_t curr_offset = segment * segment_length + i;
                uint32_t prev_offset = (curr_offset == 0) ? (q - 1) : (curr_offset - 1);

                /* Get pseudo-random J1 value */
                uint32_t J1, J2;
                if (data_indep) {
                    /* Refresh address block every 128 indices */
                    if (i != starting_index && (i % ARGON2_QWORDS_IN_BLOCK) == 0) {
                        uint64_t counter = load64_le(input_block + 48) + 1;
                        store64_le(input_block + 48, counter);
                        uint8_t tmp[ARGON2_BLOCK_SIZE];
                        argon2_G(tmp, zero_block, input_block);
                        argon2_G(address_block, zero_block, tmp);
                    }
                    uint64_t entry = load64_le(address_block + (i % ARGON2_QWORDS_IN_BLOCK) * 8);
                    J1 = (uint32_t)(entry & 0xFFFFFFFFu);
                    J2 = (uint32_t)(entry >> 32);
                } else {
                    uint64_t entry = load64_le(B + prev_offset * ARGON2_BLOCK_SIZE);
                    J1 = (uint32_t)(entry & 0xFFFFFFFFu);
                    J2 = (uint32_t)(entry >> 32);
                }
                (void)J2; /* p=1: ref_lane is always 0 */

                uint32_t ref_index = index_alpha(pass, segment, i, J1, q, segment_length);

                /* Compute new block.
                 * For pass r=0: B[curr] = G(B[prev], B[ref])
                 * For pass r>0: B[curr] = G(B[prev], B[ref]) XOR B[curr] */
                uint8_t new_block[ARGON2_BLOCK_SIZE];
                argon2_G(new_block,
                         B + prev_offset * ARGON2_BLOCK_SIZE,
                         B + ref_index   * ARGON2_BLOCK_SIZE);
                if (pass > 0) {
                    for (int k = 0; k < ARGON2_BLOCK_SIZE; k++) {
                        new_block[k] ^= B[curr_offset * ARGON2_BLOCK_SIZE + k];
                    }
                }
                memcpy(B + curr_offset * ARGON2_BLOCK_SIZE, new_block, ARGON2_BLOCK_SIZE);
            }
        }
    }

#if ARGON2_DEBUG
    for (uint32_t blk = 2; blk < q; blk++) {
        fprintf(stderr, "[a2] B[%u][0..32] = ", blk);
        for (int i = 0; i < 32; i++) fprintf(stderr, "%02x", B[blk * ARGON2_BLOCK_SIZE + i]);
        fprintf(stderr, "\n");
    }
#endif

    /* ----- 5. Output: H'(B[last], T) ----- */
    blake2b_long(out, T, B + (q - 1) * ARGON2_BLOCK_SIZE, ARGON2_BLOCK_SIZE);

    free(B);
    return 0;
}
