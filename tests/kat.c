/* Run the canonical known-answer test against the reference impl.
 * Allocates a 2 GiB DAG. Returns 0 on success, 1 on mismatch. */

#define _POSIX_C_SOURCE 200809L
#include "../spec/gpux.h"
#include "../spec/test_vectors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int fails = 0;
#define ASSERT_BYTES(name, got, want, n) do { \
    if (memcmp((got), (want), (n)) == 0) printf("  PASS: %s\n", name); \
    else { \
        fails++; printf("  FAIL: %s\n", name); \
        printf("    got:  "); for (size_t _i=0; _i<(n); _i++) printf("%02x", ((const uint8_t*)(got))[_i]); printf("\n"); \
        printf("    want: "); for (size_t _i=0; _i<(n); _i++) printf("%02x", ((const uint8_t*)(want))[_i]); printf("\n"); \
    } \
} while (0)

int main(void) {
    printf("==== GPUx v0.1 KAT (reference) ====\n\n");

    /* 1. Program head */
    printf("Program generation:\n");
    gpux_program prog;
    gpux_generate_program(&prog, KAT_EPOCH_SEED);
    int prog_ok = 1;
    for (int i = 0; i < 16; i++) {
        if (prog.op[i].opcode != KAT_PROGRAM_HEAD[i][0] ||
            prog.op[i].dst    != KAT_PROGRAM_HEAD[i][1] ||
            prog.op[i].srcA   != KAT_PROGRAM_HEAD[i][2] ||
            prog.op[i].srcB   != KAT_PROGRAM_HEAD[i][3]) {
            printf("  FAIL: op[%d] mismatch\n", i);
            prog_ok = 0;
            break;
        }
    }
    if (prog_ok) printf("  PASS: program[0..16] matches KAT\n");
    else fails++;

    /* 2. DAG head */
    printf("DAG slice [0..32]:\n");
    uint64_t dag_head[32];
    gpux_generate_dag_slice(dag_head, KAT_EPOCH_SEED, 0, 32);
    ASSERT_BYTES("DAG_HEAD", dag_head, KAT_DAG_HEAD, sizeof(dag_head));

    /* 3. Allocate full DAG */
    printf("Allocating 2 GiB DAG...\n");
    uint64_t* dag = (uint64_t*)malloc(GPUX_DAG_BYTES);
    if (!dag) { fprintf(stderr, "OOM 2 GiB DAG\n"); return 2; }

    double t0 = now_sec();
    gpux_generate_dag(dag, KAT_EPOCH_SEED);
    double t1 = now_sec();
    printf("  generated in %.2f s (%.2f GB/s)\n", t1 - t0, 2.0 / (t1 - t0));

    /* 4. Block hashes */
    printf("Block hashes (5 nonces):\n");
    t0 = now_sec();
    for (int i = 0; i < 5; i++) {
        uint8_t out[32];
        gpux_hash(out, KAT_HEADER, KAT_NONCE + i, &prog, dag);
        char name[32];
        snprintf(name, sizeof(name), "hash[nonce+%d]", i);
        ASSERT_BYTES(name, out, KAT_BLOCK_HASHES[i], 32);
    }
    t1 = now_sec();
    printf("  5 nonces in %.2f ms (%.3f ms/nonce)\n",
           (t1 - t0) * 1000.0, (t1 - t0) * 200.0);

    free(dag);
    printf("\n%s -- %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
