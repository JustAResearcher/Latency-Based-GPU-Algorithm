/* Generate canonical test vectors by running the reference impl.
 * Output is a C header committed as spec/test_vectors.h.
 *
 * Allocates the full 2 GiB DAG. Requires ~2.5 GiB free RAM.
 *
 * Usage:  ./build/gen_kat > spec/test_vectors.h
 */

#define _POSIX_C_SOURCE 200809L
#include "../spec/gpux.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void hex_print(FILE* f, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        fprintf(f, "0x%02x", p[i]);
        if (i + 1 < n) fprintf(f, ",");
        if ((i & 7) == 7 && i + 1 < n) fprintf(f, " ");
        if ((i & 15) == 15 && i + 1 < n) fprintf(f, "\n    ");
    }
}

int main(void) {
    /* Canonical inputs (frozen in spec) ---------------------------------- */

    /* Epoch seed: ASCII "GPUX-v0.1-canonical-epoch-seed00" padded to 32 bytes. */
    uint8_t epoch_seed[32];
    memset(epoch_seed, 0, 32);
    memcpy(epoch_seed, "GPUX-v0.1-canonical-epoch-seed", 30);

    /* Header: BLAKE2b-256 output of "GPUX-v0.1-canonical-header" */
    uint8_t header[32] = {
        /* Computed from blake2b("GPUX-v0.1-canonical-header"); placeholder, will fill. */
        0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    };
    /* Compute it inline rather than hard-code. */
    extern void blake2b(uint8_t*, size_t, const void*, size_t, const void*, size_t);
    const char header_seed[] = "GPUX-v0.1-canonical-header";
    blake2b(header, 32, header_seed, sizeof(header_seed) - 1, NULL, 0);

    uint64_t nonce = 0x123456789abcdef0ULL;

    /* Generate program ---------------------------------------------------- */
    fprintf(stderr, "[gen_kat] generating program...\n");
    gpux_program prog;
    gpux_generate_program(&prog, epoch_seed);

    /* Generate DAG slice (first 32 entries) for vector ------------------- */
    uint64_t dag_head[32];
    gpux_generate_dag_slice(dag_head, epoch_seed, 0, 32);

    /* Allocate full DAG --------------------------------------------------- */
    fprintf(stderr, "[gen_kat] allocating 2 GiB DAG...\n");
    uint64_t* dag = (uint64_t*)malloc(GPUX_DAG_BYTES);
    if (!dag) { fprintf(stderr, "OOM allocating 2 GiB DAG\n"); return 2; }

    fprintf(stderr, "[gen_kat] generating full DAG (2 GiB ChaCha20 stream)...\n");
    double t0 = now_sec();
    gpux_generate_dag(dag, epoch_seed);
    double t1 = now_sec();
    fprintf(stderr, "[gen_kat]   DAG generated in %.2f s (%.2f GB/s)\n",
            t1 - t0, 2.0 / (t1 - t0));

    /* Compute KAT hash --------------------------------------------------- */
    fprintf(stderr, "[gen_kat] computing reference hash...\n");
    t0 = now_sec();
    uint8_t block_hash[32];
    gpux_hash(block_hash, header, nonce, &prog, dag);
    t1 = now_sec();
    fprintf(stderr, "[gen_kat]   one nonce hashed in %.3f ms\n", (t1 - t0) * 1000.0);

    /* Sample 4 additional nonces for a distribution sanity check --------- */
    uint8_t hashes[5][32];
    memcpy(hashes[0], block_hash, 32);
    for (int i = 1; i < 5; i++) {
        gpux_hash(hashes[i], header, nonce + i, &prog, dag);
    }

    /* Emit header --------------------------------------------------------- */
    FILE* f = stdout;
    fprintf(f, "/* GENERATED — do not edit. Run `make gen-kat` to regenerate. */\n");
    fprintf(f, "/* GPUx v0.1 canonical test vectors */\n");
    fprintf(f, "#ifndef GPUX_TEST_VECTORS_H\n");
    fprintf(f, "#define GPUX_TEST_VECTORS_H\n\n");
    fprintf(f, "#include <stdint.h>\n\n");

    fprintf(f, "/* Inputs */\n");
    fprintf(f, "static const uint8_t KAT_EPOCH_SEED[32] = {\n    ");
    hex_print(f, epoch_seed, 32);
    fprintf(f, "\n};\n\n");

    fprintf(f, "static const uint8_t KAT_HEADER[32] = {\n    ");
    hex_print(f, header, 32);
    fprintf(f, "\n};\n\n");

    fprintf(f, "static const uint64_t KAT_NONCE = 0x%016llxULL;\n\n",
            (unsigned long long)nonce);

    fprintf(f, "/* DAG[0..32] from KAT_EPOCH_SEED */\n");
    fprintf(f, "static const uint64_t KAT_DAG_HEAD[32] = {\n");
    for (int i = 0; i < 32; i++) {
        fprintf(f, "    0x%016llxULL,\n", (unsigned long long)dag_head[i]);
    }
    fprintf(f, "};\n\n");

    fprintf(f, "/* First 16 program ops (opcode, dst, srcA, srcB) */\n");
    fprintf(f, "static const uint8_t KAT_PROGRAM_HEAD[16][4] = {\n");
    for (int i = 0; i < 16; i++) {
        fprintf(f, "    {%2u,%2u,%2u,%2u},   /* op[%2d] */\n",
                prog.op[i].opcode, prog.op[i].dst, prog.op[i].srcA, prog.op[i].srcB, i);
    }
    fprintf(f, "};\n\n");

    fprintf(f, "/* Block hashes for KAT_NONCE + {0,1,2,3,4} */\n");
    fprintf(f, "static const uint8_t KAT_BLOCK_HASHES[5][32] = {\n");
    for (int i = 0; i < 5; i++) {
        fprintf(f, "    { ");
        hex_print(f, hashes[i], 32);
        fprintf(f, " },\n");
    }
    fprintf(f, "};\n\n");

    fprintf(f, "#endif /* GPUX_TEST_VECTORS_H */\n");

    free(dag);
    fprintf(stderr, "[gen_kat] done.\n");
    return 0;
}
