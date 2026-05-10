/* GPUx v0.1 CUDA kernel.
 *
 * Per-thread workload: one nonce.
 *   - 32 u64 state lanes in registers
 *   - 16 KiB scratchpad per nonce in global memory (cached in L1)
 *   - 2 GiB DAG in global memory (cached in L1/L2)
 *
 * This v0.1 prioritizes correctness over throughput. Optimizations
 * (warp-cooperative DAG load, shared-memory scratchpad, dual-issue, etc.)
 * are out of scope for the initial community benchmark. */

#include "gpux_device.cuh"
#include <cstdint>
#include <cstdio>

/* Match spec/gpux.h constants here so the kernel is standalone. */
#define K_STATE_LANES     32
#define K_DAG_QWORDS      (268435456ULL)   /* 2 GiB / 8 */
#define K_DAG_INDEX_MASK  (K_DAG_QWORDS - 1)
#define K_SCRATCH_QWORDS  2048
#define K_SCRATCH_MASK    (K_SCRATCH_QWORDS - 1)
#define K_PROGRAM_OPS     256
#define K_ITERATIONS      64

/* Opcodes (must match gpux_opcode in spec/gpux.h) */
enum {
    KOP_ADD = 0, KOP_SUB, KOP_MUL, KOP_UMULHI, KOP_XOR, KOP_ROL,
    KOP_BSWAP, KOP_POPCNT, KOP_DAGLOAD, KOP_SCRATCH, KOP_AES, KOP_FFMA
};

struct DeviceOp {
    uint8_t opcode;
    uint8_t dst;
    uint8_t srcA;
    uint8_t srcB;
};

__device__ __forceinline__ uint64_t rotl64_d(uint64_t x, unsigned n) {
    n &= 63;
    return (n == 0) ? x : ((x << n) | (x >> (64 - n)));
}

__device__ __forceinline__ uint64_t bswap64_d(uint64_t x) {
    /* Byte-swap; CUDA has __byte_perm but only 32-bit. Compose. */
    uint32_t lo = (uint32_t)(x & 0xFFFFFFFFu);
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t lo_swap = __byte_perm(lo, 0, 0x0123);
    uint32_t hi_swap = __byte_perm(hi, 0, 0x0123);
    return ((uint64_t)lo_swap << 32) | (uint64_t)hi_swap;
}

__device__ __forceinline__ int popcount64_d(uint64_t x) {
    return __popcll((unsigned long long)x);
}

__device__ __forceinline__ uint64_t mulhi64_d(uint64_t a, uint64_t b) {
    return __umul64hi((unsigned long long)a, (unsigned long long)b);
}

__device__ __forceinline__ uint64_t aes_round_pair_d(uint64_t a, uint64_t b) {
    uint8_t v_in[16], key[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        v_in[i]     = (uint8_t)(a >> (i * 8));
        v_in[8 + i] = (uint8_t)(b >> (i * 8));
        key[i]      = (uint8_t)(b >> (i * 8));
        key[8 + i]  = (uint8_t)(a >> (i * 8));
    }
    gpux::aes_round_d(v_in, key);
    uint64_t r = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) r |= ((uint64_t)v_in[i]) << (i * 8);
    return r;
}

/* IEEE-754 binary32 FMA on GPU.
 * __fmaf_rn() is round-to-nearest-even fused, matching C99 fmaf.
 * For determinism we canonicalize NaN payloads to 0x7FC00000. */
__device__ __forceinline__ uint64_t ffma_op_d(uint64_t a, uint64_t b) {
    uint32_t a_bits = (uint32_t)(a & 0xFFFFFFFFu);
    uint32_t b_bits = (uint32_t)(b & 0xFFFFFFFFu);
    uint32_t c_bits = (uint32_t)(b >> 32);
    float fa = __int_as_float((int)a_bits);
    float fb = __int_as_float((int)b_bits);
    float fc = __int_as_float((int)c_bits);
    float fr = __fmaf_rn(fa, fb, fc);
    uint32_t r_bits = (uint32_t)__float_as_int(fr);
    if ((r_bits & 0x7F800000u) == 0x7F800000u && (r_bits & 0x007FFFFFu) != 0u) {
        r_bits = 0x7FC00000u;
    }
    uint64_t hi = a >> 32;
    return ((uint64_t)r_bits) | (hi << 32);
}

/* The kernel.
 * Each thread handles one nonce in [base_nonce, base_nonce + num_nonces).
 * Writes 32-byte block_hash to result_hashes[tid * 32 .. tid*32+32]. */
extern "C"
__global__ __launch_bounds__(64, 4)
void gpux_hash_kernel(
    const uint8_t* __restrict__ header,             /* 32 bytes */
    uint64_t                    base_nonce,
    uint32_t                    num_nonces,
    const DeviceOp* __restrict__ program,           /* 256 ops */
    const uint64_t* __restrict__ dag,               /* 2 GiB */
    uint64_t* __restrict__       scratchpad_pool,   /* num_nonces * 2048 u64 */
    uint8_t*  __restrict__       result_hashes      /* num_nonces * 32 bytes */
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nonces) return;

    const uint64_t nonce = base_nonce + (uint64_t)tid;

    /* ---- 1. state_seed = BLAKE2b(header || nonce_le)  (40 bytes in) ---- */
    uint8_t in40[40];
    #pragma unroll
    for (int i = 0; i < 32; i++) in40[i] = header[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) in40[32 + i] = (uint8_t)(nonce >> (i * 8));

    uint8_t state_seed[32];
    gpux::blake2b_short(state_seed, 32, in40, 40);

    /* ---- 2. ChaCha20 stream → state + scratchpad ---- */
    /* Per spec §9: nonce_chacha = 2, counter = 0 */
    uint8_t cha_nonce[12] = {0};
    cha_nonce[0] = 2;

    /* State (32 lanes = 256 bytes = 4 ChaCha blocks) */
    uint64_t S[K_STATE_LANES];
    uint8_t  block[64];
    #pragma unroll
    for (int blk = 0; blk < 4; blk++) {
        gpux::chacha20_block_d(block, state_seed, cha_nonce, (uint32_t)blk);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint64_t v = 0;
            #pragma unroll
            for (int k = 0; k < 8; k++) v |= ((uint64_t)block[j * 8 + k]) << (k * 8);
            S[blk * 8 + j] = v;
        }
    }

    /* Scratchpad (2048 lanes = 16384 bytes = 256 ChaCha blocks; counters 4..259) */
    uint64_t* M = scratchpad_pool + (uint64_t)tid * K_SCRATCH_QWORDS;
    for (int blk = 0; blk < 256; blk++) {
        gpux::chacha20_block_d(block, state_seed, cha_nonce, (uint32_t)(4 + blk));
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint64_t v = 0;
            #pragma unroll
            for (int k = 0; k < 8; k++) v |= ((uint64_t)block[j * 8 + k]) << (k * 8);
            M[blk * 8 + j] = v;
        }
    }

    /* ---- 3. Run program K_ITERATIONS times ---- */
    for (int iter = 0; iter < K_ITERATIONS; iter++) {
        for (int j = 0; j < K_PROGRAM_OPS; j++) {
            DeviceOp op = program[j];
            uint64_t a = S[op.srcA];
            uint64_t b = S[op.srcB];
            uint64_t r;
            switch (op.opcode) {
                case KOP_ADD:     r = a + b; break;
                case KOP_SUB:     r = a - b; break;
                case KOP_MUL:     r = a * b; break;
                case KOP_UMULHI:  r = mulhi64_d(a, b); break;
                case KOP_XOR:     r = a ^ b; break;
                case KOP_ROL:     r = rotl64_d(a, (unsigned)(b & 63)); break;
                case KOP_BSWAP:   r = bswap64_d(a); break;
                case KOP_POPCNT:  r = (uint64_t)popcount64_d(a); break;
                case KOP_DAGLOAD: r = dag[a & K_DAG_INDEX_MASK]; break;
                case KOP_SCRATCH: {
                    uint64_t mixed = a ^ (a >> 17) ^ (a >> 31);
                    uint64_t addr  = mixed & K_SCRATCH_MASK;
                    uint64_t tmp   = M[addr];
                    M[addr] = tmp ^ b;
                    r = tmp;
                } break;
                case KOP_AES:     r = aes_round_pair_d(a, b); break;
                case KOP_FFMA:    r = ffma_op_d(a, b); break;
                default:          r = 0;
            }
            S[op.dst] = r;
        }
    }

    /* ---- 4. Scratchpad fold ---- */
    uint64_t fold[K_STATE_LANES];
    #pragma unroll
    for (int i = 0; i < K_STATE_LANES; i++) fold[i] = 0;
    for (int i = 0; i < K_SCRATCH_QWORDS; i++) {
        fold[i & (K_STATE_LANES - 1)] ^= M[i];
    }

    /* ---- 5. Final hash = BLAKE2b(S || fold), 64 lanes total = 512 bytes ---- */
    uint8_t buf[K_STATE_LANES * 16];  /* 32 + 32 lanes * 8 bytes = 512 */
    #pragma unroll
    for (int i = 0; i < K_STATE_LANES; i++) {
        #pragma unroll
        for (int k = 0; k < 8; k++) buf[i * 8 + k] = (uint8_t)(S[i] >> (k * 8));
    }
    #pragma unroll
    for (int i = 0; i < K_STATE_LANES; i++) {
        #pragma unroll
        for (int k = 0; k < 8; k++) buf[K_STATE_LANES * 8 + i * 8 + k] = (uint8_t)(fold[i] >> (k * 8));
    }
    uint8_t out[32];
    gpux::blake2b_multiblock(out, buf, K_STATE_LANES * 16);

    uint8_t* dst = result_hashes + (uint64_t)tid * 32;
    #pragma unroll
    for (int i = 0; i < 32; i++) dst[i] = out[i];
}

/* DAG generation kernel. One thread per 64-byte ChaCha block (= 8 qwords).
 * dag_qwords = 268435456 → 33554432 ChaCha blocks → ~33M threads. */
extern "C"
__global__ void gpux_dag_kernel(
    const uint8_t* __restrict__ epoch_seed,    /* 32 bytes */
    uint64_t*       __restrict__ dag_out,
    uint64_t                     start_block,  /* in 64-byte ChaCha blocks */
    uint32_t                     num_blocks
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_blocks) return;
    uint32_t counter = (uint32_t)(start_block + tid);

    uint8_t nonce[12] = {0};
    uint8_t block[64];
    gpux::chacha20_block_d(block, epoch_seed, nonce, counter);

    uint64_t* dst = dag_out + (uint64_t)(start_block + tid) * 8;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        uint64_t v = 0;
        #pragma unroll
        for (int k = 0; k < 8; k++) v |= ((uint64_t)block[j * 8 + k]) << (k * 8);
        dst[j] = v;
    }
}
