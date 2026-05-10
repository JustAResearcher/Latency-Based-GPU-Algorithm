/* Test that my argon2_G compression matches phc's fill_block. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BLOCK_QWORDS 128

static inline uint64_t rotr64_x(uint64_t x, unsigned n) { return (x>>n)|(x<<(64-n)); }
static inline uint64_t fBlaMka_x(uint64_t x, uint64_t y) {
    uint64_t m = 0xFFFFFFFFu;
    uint64_t xy = (x & m) * (y & m);
    return x + y + 2 * xy;
}
#define G_X(a,b,c,d) do { \
    a = fBlaMka_x(a,b); d = rotr64_x(d^a,32); \
    c = fBlaMka_x(c,d); b = rotr64_x(b^c,24); \
    a = fBlaMka_x(a,b); d = rotr64_x(d^a,16); \
    c = fBlaMka_x(c,d); b = rotr64_x(b^c,63); \
} while (0)

#define BLAKE2_ROUND_NOMSG(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, \
                           v10, v11, v12, v13, v14, v15) do { \
    G_X(v0, v4, v8, v12); \
    G_X(v1, v5, v9, v13); \
    G_X(v2, v6, v10, v14); \
    G_X(v3, v7, v11, v15); \
    G_X(v0, v5, v10, v15); \
    G_X(v1, v6, v11, v12); \
    G_X(v2, v7, v8, v13); \
    G_X(v3, v4, v9, v14); \
} while (0)

/* phc fill_block reproduced verbatim, operating on uint64_t arrays */
static void phc_fill_block(const uint64_t prev[BLOCK_QWORDS],
                           const uint64_t ref[BLOCK_QWORDS],
                           uint64_t       next[BLOCK_QWORDS]) {
    uint64_t blockR[BLOCK_QWORDS];
    uint64_t block_tmp[BLOCK_QWORDS];
    /* blockR = ref XOR prev */
    for (int i = 0; i < BLOCK_QWORDS; i++) blockR[i] = ref[i] ^ prev[i];
    /* block_tmp = blockR */
    memcpy(block_tmp, blockR, sizeof(blockR));
    /* Apply P to "rows" (each 16 u64s) */
    for (int i = 0; i < 8; i++) {
        BLAKE2_ROUND_NOMSG(
            blockR[16 * i +  0], blockR[16 * i +  1], blockR[16 * i +  2], blockR[16 * i +  3],
            blockR[16 * i +  4], blockR[16 * i +  5], blockR[16 * i +  6], blockR[16 * i +  7],
            blockR[16 * i +  8], blockR[16 * i +  9], blockR[16 * i + 10], blockR[16 * i + 11],
            blockR[16 * i + 12], blockR[16 * i + 13], blockR[16 * i + 14], blockR[16 * i + 15]);
    }
    /* Apply P to "columns" (gathered pairs) */
    for (int i = 0; i < 8; i++) {
        BLAKE2_ROUND_NOMSG(
            blockR[2 * i +  0], blockR[2 * i +  1],
            blockR[2 * i + 16], blockR[2 * i + 17],
            blockR[2 * i + 32], blockR[2 * i + 33],
            blockR[2 * i + 48], blockR[2 * i + 49],
            blockR[2 * i + 64], blockR[2 * i + 65],
            blockR[2 * i + 80], blockR[2 * i + 81],
            blockR[2 * i + 96], blockR[2 * i + 97],
            blockR[2 * i + 112], blockR[2 * i + 113]);
    }
    /* next = block_tmp XOR blockR */
    for (int i = 0; i < BLOCK_QWORDS; i++) next[i] = block_tmp[i] ^ blockR[i];
}

/* My argon2_G — copy of the structure in argon2.c, but on u64 arrays */
static void my_P(uint64_t v[16]) {
    G_X(v[ 0], v[ 4], v[ 8], v[12]);
    G_X(v[ 1], v[ 5], v[ 9], v[13]);
    G_X(v[ 2], v[ 6], v[10], v[14]);
    G_X(v[ 3], v[ 7], v[11], v[15]);
    G_X(v[ 0], v[ 5], v[10], v[15]);
    G_X(v[ 1], v[ 6], v[11], v[12]);
    G_X(v[ 2], v[ 7], v[ 8], v[13]);
    G_X(v[ 3], v[ 4], v[ 9], v[14]);
}

static void my_fill_block(const uint64_t X[BLOCK_QWORDS],
                          const uint64_t Y[BLOCK_QWORDS],
                          uint64_t       out[BLOCK_QWORDS]) {
    uint64_t R[BLOCK_QWORDS], Z[BLOCK_QWORDS];
    for (int i = 0; i < BLOCK_QWORDS; i++) { R[i] = X[i] ^ Y[i]; Z[i] = R[i]; }
    /* Rows */
    for (int r = 0; r < 8; r++) my_P(Z + r * 16);
    /* Columns — gather pairs from each of 8 rows */
    uint64_t col[16];
    for (int c = 0; c < 8; c++) {
        for (int r = 0; r < 8; r++) {
            col[2 * r + 0] = Z[r * 16 + 2 * c + 0];
            col[2 * r + 1] = Z[r * 16 + 2 * c + 1];
        }
        my_P(col);
        for (int r = 0; r < 8; r++) {
            Z[r * 16 + 2 * c + 0] = col[2 * r + 0];
            Z[r * 16 + 2 * c + 1] = col[2 * r + 1];
        }
    }
    for (int i = 0; i < BLOCK_QWORDS; i++) out[i] = R[i] ^ Z[i];
}

int main(void) {
    uint64_t prev[BLOCK_QWORDS], ref[BLOCK_QWORDS];
    uint64_t my_out[BLOCK_QWORDS], phc_out[BLOCK_QWORDS];
    for (int i = 0; i < BLOCK_QWORDS; i++) {
        prev[i] = (uint64_t)i * 0xc6bc279692b5c323ULL ^ 0x6a09e667f3bcc908ULL;
        ref[i]  = (uint64_t)(i + 100) * 0x9e3779b97f4a7c15ULL ^ 0xbb67ae8584caa73bULL;
    }
    my_fill_block(prev, ref, my_out);
    phc_fill_block(prev, ref, phc_out);

    int diffs = 0;
    for (int i = 0; i < BLOCK_QWORDS; i++) {
        if (my_out[i] != phc_out[i]) {
            if (diffs < 8) {
                printf("[%3d] mine=%016lx phc=%016lx\n",
                       i, (unsigned long)my_out[i], (unsigned long)phc_out[i]);
            }
            diffs++;
        }
    }
    if (!diffs) printf("argon2 G compression: MINE == PHC for 128-qword block\n");
    else        printf("argon2 G compression: %d differences\n", diffs);
    return diffs ? 1 : 0;
}
