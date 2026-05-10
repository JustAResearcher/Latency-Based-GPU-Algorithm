/* GPUx v0.1 reference implementation.
 *
 * This file is the authoritative algorithm definition. Any GPU implementation
 * must produce bit-identical block_hash outputs for the same inputs. See
 * tests/test_gpu_match for the cross-implementation verifier.
 *
 * Optimization is intentionally avoided: this code prioritizes legibility and
 * 1:1 mapping to ALGORITHM_SPEC.md.
 */
#include "gpux.h"
#include "blake2b.h"
#include "chacha20.h"
#include "aes_round.h"
#include "argon2.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- Opcode weight table (spec §6) ----
 * Each opcode appears `weight[op]` times in a 256-entry table, in numeric
 * order (ADD first, then SUB, ...). Weights MUST sum to 256. */
static const uint8_t OP_WEIGHTS[GPUX_NUM_OPS] = {
    /* ADD     */ 30,
    /* SUB     */ 20,
    /* MUL     */ 25,
    /* UMULHI  */ 10,
    /* XOR     */ 30,
    /* ROL     */ 25,
    /* BSWAP   */  8,
    /* POPCNT  */  8,
    /* DAGLOAD */ 50,
    /* SCRATCH */ 30,
    /* AES     */ 12,
    /* FFMA    */  8,
};

static uint8_t OPCODE_TABLE[256];
static int     OPCODE_TABLE_INITIALIZED = 0;

static void init_opcode_table(void) {
    int idx = 0;
    for (int op = 0; op < GPUX_NUM_OPS; op++) {
        for (int n = 0; n < OP_WEIGHTS[op]; n++) {
            OPCODE_TABLE[idx++] = (uint8_t)op;
        }
    }
    /* sanity */
    if (idx != 256) {
        /* compile-time-ish failure: weights don't sum to 256 */
        OPCODE_TABLE[0] = 0xFF;
    }
    OPCODE_TABLE_INITIALIZED = 1;
}

/* ---- Bit helpers ---- */

static inline uint64_t rotl64(uint64_t x, unsigned n) {
    n &= 63;
    if (n == 0) return x;
    return (x << n) | (x >> (64 - n));
}

static inline uint64_t bswap64(uint64_t x) {
    return ((x & 0x00000000000000FFULL) << 56) |
           ((x & 0x000000000000FF00ULL) << 40) |
           ((x & 0x0000000000FF0000ULL) << 24) |
           ((x & 0x00000000FF000000ULL) <<  8) |
           ((x & 0x000000FF00000000ULL) >>  8) |
           ((x & 0x0000FF0000000000ULL) >> 24) |
           ((x & 0x00FF000000000000ULL) >> 40) |
           ((x & 0xFF00000000000000ULL) >> 56);
}

static inline int popcount64(uint64_t x) {
    /* SWAR popcount; bit-exact across compilers */
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
}

static inline uint64_t mulhi64(uint64_t a, uint64_t b) {
    /* 64x64 -> 128 high. Pure C, bit-exact. */
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) >> 64);
#else
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t lolo = a_lo * b_lo;
    uint64_t lohi = a_lo * b_hi;
    uint64_t hilo = a_hi * b_lo;
    uint64_t hihi = a_hi * b_hi;
    uint64_t mid  = (lolo >> 32) + (uint32_t)lohi + (uint32_t)hilo;
    return hihi + (lohi >> 32) + (hilo >> 32) + (mid >> 32);
#endif
}

static inline uint64_t store64_le_to_qword(const uint8_t* p) {
    return (uint64_t)p[0]        | ((uint64_t)p[1] <<  8) |
           ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static inline void qword_to_le_bytes(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (i * 8));
}

/* ---- AES op (spec §7) ---- */

static uint64_t aes_round_pair(uint64_t a, uint64_t b) {
    uint8_t v_in[16], key[16], v_out[16];
    qword_to_le_bytes(v_in + 0, a);
    qword_to_le_bytes(v_in + 8, b);
    qword_to_le_bytes(key + 0, b);
    qword_to_le_bytes(key + 8, a);
    memcpy(v_out, v_in, 16);
    aes_round(v_out, key);
    return store64_le_to_qword(v_out);
}

/* ---- FFMA op (spec §8) ---- */

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static inline uint32_t canonicalize_nan_u32(uint32_t u) {
    /* binary32 NaN: exp == 0xFF, mantissa != 0. Force to 0x7FC00000. */
    if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0U) {
        return 0x7FC00000U;
    }
    return u;
}

static uint64_t ffma_op(uint64_t a, uint64_t b) {
    uint32_t a_bits = (uint32_t)(a & 0xFFFFFFFFU);
    uint32_t b_bits = (uint32_t)(b & 0xFFFFFFFFU);
    uint32_t c_bits = (uint32_t)(b >> 32);

    float fa = u32_to_f32(a_bits);
    float fb = u32_to_f32(b_bits);
    float fc = u32_to_f32(c_bits);

    /* C99 fmaf: IEEE-754 fused multiply-add, round-to-nearest-even.
     * Requires FMA hardware; on x86 builds use -mfma. */
    float fr = fmaf(fa, fb, fc);

    uint32_t r_bits = canonicalize_nan_u32(f32_to_u32(fr));
    uint64_t hi = a >> 32;
    return ((uint64_t)r_bits) | (hi << 32);
}

/* ---- Single op execution ---- */

static void execute_op(gpux_op op,
                       uint64_t* S,
                       uint64_t* M,
                       const uint64_t* DAG) {
    uint64_t a = S[op.srcA];
    uint64_t b = S[op.srcB];
    uint64_t r = 0;

    switch (op.opcode) {
        case GPUX_OP_ADD:     r = a + b; break;
        case GPUX_OP_SUB:     r = a - b; break;
        case GPUX_OP_MUL:     r = a * b; break;
        case GPUX_OP_UMULHI:  r = mulhi64(a, b); break;
        case GPUX_OP_XOR:     r = a ^ b; break;
        case GPUX_OP_ROL:     r = rotl64(a, (unsigned)(b & 63)); break;
        case GPUX_OP_BSWAP:   r = bswap64(a); break;
        case GPUX_OP_POPCNT:  r = (uint64_t)popcount64(a); break;
        case GPUX_OP_DAGLOAD: r = DAG[a & GPUX_DAG_INDEX_MASK]; break;
        case GPUX_OP_SCRATCH: {
            uint64_t mixed = a ^ (a >> 17) ^ (a >> 31);
            uint64_t addr  = mixed & GPUX_SCRATCH_MASK;
            uint64_t tmp   = M[addr];
            M[addr] = tmp ^ b;
            r = tmp;
            break;
        }
        case GPUX_OP_AES:  r = aes_round_pair(a, b); break;
        case GPUX_OP_FFMA: r = ffma_op(a, b); break;
        default: r = 0; break;
    }
    S[op.dst] = r;
}

/* ---- Program generation (spec §5) ---- */

void gpux_generate_program(gpux_program* out, const uint8_t epoch_seed[32]) {
    if (!OPCODE_TABLE_INITIALIZED) init_opcode_table();

    /* program_seed = BLAKE2b(epoch_seed || "GPUX_PROGRAM_v0_1") */
    uint8_t program_seed[32];
    {
        uint8_t in[32 + 17];
        memcpy(in, epoch_seed, 32);
        memcpy(in + 32, "GPUX_PROGRAM_v0_1", 17);
        blake2b(program_seed, 32, in, sizeof(in), NULL, 0);
    }

    /* ChaCha20(key=program_seed, nonce=1, counter=0) */
    uint8_t nonce[12] = {0};
    nonce[0] = 1;
    chacha20_stream cs;
    chacha20_stream_init(&cs, program_seed, nonce, 0);

    for (int i = 0; i < GPUX_PROGRAM_OPS; i++) {
        uint32_t u = chacha20_stream_u32(&cs);
        uint8_t op_idx = (uint8_t)(u & 0xFF);
        uint8_t dst    = (uint8_t)((u >>  8) & 0x1F);
        uint8_t srcA   = (uint8_t)((u >> 13) & 0x1F);
        uint8_t srcB   = (uint8_t)((u >> 18) & 0x1F);
        out->op[i].opcode = OPCODE_TABLE[op_idx];
        out->op[i].dst    = dst;
        out->op[i].srcA   = srcA;
        out->op[i].srcB   = srcB;
    }
}

/* ---- DAG generation (spec §4, v0.2 with Argon2id) ----
 * DAG[i] = first 8 bytes of Argon2id(password=epoch_seed, salt=LE64(i),
 *                                    m_kib=8, t=1, p=1, T=8, version=0x13)
 *
 * Each DAG entry is independent — generation parallelizes across i.
 * On a single CPU core: ~5 µs / qword (≈ 22 minutes for 2 GiB).
 * On GPU: parallelizable, expected ~10 sec for 2 GiB.
 *
 * Recompute resistance: an ASIC trying to skip storing the 2 GiB DAG
 * would need to run Argon2id on demand, at cost ≥100x reading from
 * DRAM. See docs/DESIGN_RATIONALE.md §3.3. */

#define GPUX_DAG_ARGON2_M_KIB    8
#define GPUX_DAG_ARGON2_T_COST   1
#define GPUX_DAG_ARGON2_P        1

void gpux_generate_dag_slice(uint64_t* dag_out,
                             const uint8_t epoch_seed[32],
                             uint64_t start_qword,
                             uint64_t num_qwords) {
    uint8_t salt[8];
    uint8_t out8[8];
    for (uint64_t k = 0; k < num_qwords; k++) {
        uint64_t i = start_qword + k;
        qword_to_le_bytes(salt, i);
        int rc = argon2id(out8, 8,
                          epoch_seed, 32,
                          salt, 8,
                          GPUX_DAG_ARGON2_M_KIB,
                          GPUX_DAG_ARGON2_T_COST,
                          GPUX_DAG_ARGON2_P);
        (void)rc;  /* parameters are constant; rc==0 always */
        dag_out[k] = store64_le_to_qword(out8);
    }
}

void gpux_generate_dag(uint64_t* dag_out, const uint8_t epoch_seed[32]) {
#ifdef _OPENMP
    /* DAG entries are independent; parallelize across cores.
     * MSVC OpenMP requires `int` loop counter; we chunk into 1M passes. */
    const uint64_t total = GPUX_DAG_QWORDS;
    const uint64_t pass_size = 1ULL << 20;   /* 1 Mi qwords per pass */
    for (uint64_t base = 0; base < total; base += pass_size) {
        uint64_t end = base + pass_size;
        if (end > total) end = total;
        int n = (int)(end - base);
        int k;
        /* MSVC OpenMP 2.0 requires C89-style: counter declared outside `for`. */
        #pragma omp parallel for schedule(static, 1024)
        for (k = 0; k < n; k++) {
            uint64_t i = base + (uint64_t)k;
            uint8_t salt[8];
            uint8_t out8[8];
            qword_to_le_bytes(salt, i);
            argon2id(out8, 8, epoch_seed, 32, salt, 8,
                     GPUX_DAG_ARGON2_M_KIB, GPUX_DAG_ARGON2_T_COST, GPUX_DAG_ARGON2_P);
            dag_out[i] = store64_le_to_qword(out8);
        }
    }
#else
    gpux_generate_dag_slice(dag_out, epoch_seed, 0, GPUX_DAG_QWORDS);
#endif
}

/* ---- Per-nonce hash (spec §9) ---- */

void gpux_hash(uint8_t       block_hash_out[GPUX_HASH_BYTES],
               const uint8_t header[32],
               uint64_t      nonce,
               const gpux_program* program,
               const uint64_t* dag) {
    /* 1. state_seed = BLAKE2b(header || nonce_le) */
    uint8_t nonce_le[8];
    qword_to_le_bytes(nonce_le, nonce);

    uint8_t state_seed[32];
    {
        uint8_t in[32 + 8];
        memcpy(in, header, 32);
        memcpy(in + 32, nonce_le, 8);
        blake2b(state_seed, 32, in, sizeof(in), NULL, 0);
    }

    /* 2. ChaCha20(key=state_seed, nonce=2, counter=0) for state + scratchpad */
    uint8_t cha_nonce[12] = {0};
    cha_nonce[0] = 2;
    chacha20_stream cs;
    chacha20_stream_init(&cs, state_seed, cha_nonce, 0);

    uint64_t S[GPUX_STATE_LANES];
    {
        uint8_t buf[GPUX_STATE_LANES * 8];
        chacha20_stream_bytes(&cs, buf, sizeof(buf));
        for (int i = 0; i < GPUX_STATE_LANES; i++) {
            S[i] = store64_le_to_qword(buf + i * 8);
        }
    }

    /* 16 KiB on the stack is portable and safe (Windows default 1 MiB stack,
     * Linux default 8 MiB). Avoiding __thread / _Thread_local for MSVC compat. */
    uint64_t M[GPUX_SCRATCH_QWORDS];
    {
        uint8_t buf[GPUX_SCRATCH_QWORDS * 8];
        chacha20_stream_bytes(&cs, buf, sizeof(buf));
        for (size_t i = 0; i < GPUX_SCRATCH_QWORDS; i++) {
            M[i] = store64_le_to_qword(buf + i * 8);
        }
    }

    /* 3. Run program ITERATIONS times */
    for (int iter = 0; iter < GPUX_ITERATIONS; iter++) {
        for (int j = 0; j < GPUX_PROGRAM_OPS; j++) {
            execute_op(program->op[j], S, M, dag);
        }
    }

    /* 4. Scratchpad fold (XOR collapse to 32 lanes) */
    uint64_t fold[GPUX_STATE_LANES];
    memset(fold, 0, sizeof(fold));
    for (size_t i = 0; i < GPUX_SCRATCH_QWORDS; i++) {
        fold[i & (GPUX_STATE_LANES - 1)] ^= M[i];
    }

    /* 5. Final hash = BLAKE2b(S || fold) */
    uint8_t final_in[GPUX_STATE_LANES * 16];
    for (int i = 0; i < GPUX_STATE_LANES; i++) {
        qword_to_le_bytes(final_in + i * 8, S[i]);
    }
    for (int i = 0; i < GPUX_STATE_LANES; i++) {
        qword_to_le_bytes(final_in + GPUX_STATE_LANES * 8 + i * 8, fold[i]);
    }
    blake2b(block_hash_out, GPUX_HASH_BYTES, final_in, sizeof(final_in), NULL, 0);
}

/* ---- Helpers ---- */

int gpux_meets_target(const uint8_t block_hash[32], const uint8_t target[32]) {
    /* Big-endian compare: block_hash <= target */
    for (int i = 0; i < 32; i++) {
        if (block_hash[i] < target[i]) return 1;
        if (block_hash[i] > target[i]) return 0;
    }
    return 1; /* equal */
}

static const char* OP_NAMES[GPUX_NUM_OPS] = {
    "ADD", "SUB", "MUL", "UMULHI", "XOR", "ROL",
    "BSWAP", "POPCNT", "DAGLOAD", "SCRATCH", "AES", "FFMA"
};

void gpux_op_format(char* buf, gpux_op op) {
    const char* name = (op.opcode < GPUX_NUM_OPS) ? OP_NAMES[op.opcode] : "BAD";
    snprintf(buf, 32, "%-7s r%-2u r%-2u r%-2u",
             name, (unsigned)op.dst, (unsigned)op.srcA, (unsigned)op.srcB);
}
