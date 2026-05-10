/* GPUx v0.1 reference API.
 * See ALGORITHM_SPEC.md for the authoritative algorithm definition. */
#ifndef GPUX_H
#define GPUX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Constants (must match spec §1) ---- */
#define GPUX_STATE_LANES     32
#define GPUX_DAG_BYTES       (2ULL * 1024 * 1024 * 1024)        /* 2 GiB */
#define GPUX_DAG_QWORDS      (GPUX_DAG_BYTES / 8)               /* 268435456 */
#define GPUX_DAG_INDEX_MASK  (GPUX_DAG_QWORDS - 1)
#define GPUX_SCRATCH_BYTES   (16ULL * 1024)                     /* 16 KiB */
#define GPUX_SCRATCH_QWORDS  (GPUX_SCRATCH_BYTES / 8)           /* 2048 */
#define GPUX_SCRATCH_MASK    (GPUX_SCRATCH_QWORDS - 1)
#define GPUX_PROGRAM_OPS     256
#define GPUX_ITERATIONS      64
#define GPUX_HASH_BYTES      32

/* ---- Opcodes (must match spec §6) ---- */
typedef enum {
    GPUX_OP_ADD     = 0,
    GPUX_OP_SUB     = 1,
    GPUX_OP_MUL     = 2,
    GPUX_OP_UMULHI  = 3,
    GPUX_OP_XOR     = 4,
    GPUX_OP_ROL     = 5,
    GPUX_OP_BSWAP   = 6,
    GPUX_OP_POPCNT  = 7,
    GPUX_OP_DAGLOAD = 8,
    GPUX_OP_SCRATCH = 9,
    GPUX_OP_AES     = 10,
    GPUX_OP_FFMA    = 11,
    GPUX_NUM_OPS    = 12
} gpux_opcode;

typedef struct {
    uint8_t opcode;
    uint8_t dst;
    uint8_t srcA;
    uint8_t srcB;
} gpux_op;

typedef struct {
    gpux_op op[GPUX_PROGRAM_OPS];
} gpux_program;

/* ---- Per-epoch artifacts ---- */

/* Generate program from epoch_seed. Output: 256 ops (~1 KB). */
void gpux_generate_program(gpux_program* out, const uint8_t epoch_seed[32]);

/* Generate DAG from epoch_seed.
 * dag_out must have GPUX_DAG_BYTES (2 GiB) of allocated memory.
 * Generation is deterministic and parallelizable. */
void gpux_generate_dag(uint64_t* dag_out, const uint8_t epoch_seed[32]);

/* Generate a partial DAG slice [start_qword, start_qword + num_qwords) for testing. */
void gpux_generate_dag_slice(uint64_t* dag_out,
                             const uint8_t epoch_seed[32],
                             uint64_t start_qword,
                             uint64_t num_qwords);

/* ---- Per-nonce hash ---- */

/* Compute GPUx block hash.
 * - header:    32-byte block-header digest (BLAKE2b of serialized header)
 * - nonce:     8-byte little-endian nonce
 * - program:   pre-generated for current epoch
 * - dag:       full DAG, GPUX_DAG_QWORDS u64s
 * - block_hash_out: 32-byte output
 */
void gpux_hash(uint8_t       block_hash_out[GPUX_HASH_BYTES],
               const uint8_t header[32],
               uint64_t      nonce,
               const gpux_program* program,
               const uint64_t* dag);

/* ---- Helpers ---- */

/* Compare block_hash <= target as big-endian 256-bit integers. */
int gpux_meets_target(const uint8_t block_hash[32], const uint8_t target[32]);

/* Pretty-print an op (for debugging / test vectors). buf >= 32 bytes. */
void gpux_op_format(char* buf, gpux_op op);

#ifdef __cplusplus
}
#endif
#endif
