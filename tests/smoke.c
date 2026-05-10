/* Smoke test: validate primitives + reference impl basic operation.
 * Does NOT allocate the 2 GiB DAG — uses slice generation. */

#include "../spec/gpux.h"
#include "../spec/blake2b.h"
#include "../spec/chacha20.h"
#include "../spec/aes_round.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
static int passes = 0;

static void hex(char* out, const uint8_t* in, size_t n) {
    static const char* h = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[i*2 + 0] = h[in[i] >> 4];
        out[i*2 + 1] = h[in[i] & 0xF];
    }
    out[n*2] = 0;
}

#define CHECK(name, cond) do { \
    if (cond) { passes++; printf("  PASS: %s\n", name); } \
    else { fails++; printf("  FAIL: %s\n", name); } \
} while (0)

#define CHECK_BYTES(name, got, want, n) do { \
    if (memcmp((got), (want), (n)) == 0) { passes++; printf("  PASS: %s\n", name); } \
    else { \
        fails++; \
        char gh[129], wh[129]; \
        hex(gh, (uint8_t*)(got),  (n) > 64 ? 64 : (n)); \
        hex(wh, (uint8_t*)(want), (n) > 64 ? 64 : (n)); \
        printf("  FAIL: %s\n    got:  %s\n    want: %s\n", name, gh, wh); \
    } \
} while (0)

/* RFC 7693 test vector: BLAKE2b("abc") = 32-byte */
static void test_blake2b_rfc(void) {
    printf("BLAKE2b RFC 7693 test vectors:\n");
    /* From RFC 7693 Appendix A: BLAKE2b-512 of "abc" */
    /* But our impl supports variable output. Test with 32 bytes (BLAKE2b-256). */
    const uint8_t want_512[64] = {
        0xBA,0x80,0xA5,0x3F,0x98,0x1C,0x4D,0x0D, 0x6A,0x27,0x97,0xB6,0x9F,0x12,0xF6,0xE9,
        0x4C,0x21,0x2F,0x14,0x68,0x5A,0xC4,0xB7, 0x4B,0x12,0xBB,0x6F,0xDB,0xFF,0xA2,0xD1,
        0x7D,0x87,0xC5,0x39,0x2A,0xAB,0x79,0x2D, 0xC2,0x52,0xD5,0xDE,0x45,0x33,0xCC,0x95,
        0x18,0xD3,0x8A,0xA8,0xDB,0xF1,0x92,0x5A, 0xB9,0x23,0x86,0xED,0xD4,0x00,0x99,0x23,
    };
    uint8_t got[64];
    blake2b(got, 64, "abc", 3, NULL, 0);
    CHECK_BYTES("BLAKE2b-512('abc')", got, want_512, 64);
}

/* RFC 8439 §2.3.2 test vector: ChaCha20 block */
static void test_chacha20_rfc(void) {
    printf("ChaCha20 RFC 8439 test vectors:\n");
    const uint8_t key[32] = {
        0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07, 0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f,
        0x10,0x11,0x12,0x13,0x14,0x15,0x16,0x17, 0x18,0x19,0x1a,0x1b,0x1c,0x1d,0x1e,0x1f,
    };
    const uint8_t nonce[12] = {0,0,0,9,0,0,0,0x4a,0,0,0,0};
    const uint32_t counter = 1;
    const uint8_t want[64] = {
        0x10,0xf1,0xe7,0xe4,0xd1,0x3b,0x59,0x15, 0x50,0x0f,0xdd,0x1f,0xa3,0x20,0x71,0xc4,
        0xc7,0xd1,0xf4,0xc7,0x33,0xc0,0x68,0x03, 0x04,0x22,0xaa,0x9a,0xc3,0xd4,0x6c,0x4e,
        0xd2,0x82,0x64,0x46,0x07,0x9f,0xaa,0x09, 0x14,0xc2,0xd7,0x05,0xd9,0x8b,0x02,0xa2,
        0xb5,0x12,0x9c,0xd1,0xde,0x16,0x4e,0xb9, 0xcb,0xd0,0x83,0xe8,0xa2,0x50,0x3c,0x4e,
    };
    uint8_t got[64];
    chacha20_block(got, key, nonce, counter);
    CHECK_BYTES("ChaCha20 block (RFC 8439)", got, want, 64);
}

/* FIPS-197 Appendix B test: AES-128 first round.
 * State stored column-major: linear bytes are columns then rows.
 * Round 0 output (= AddRoundKey^0) → apply round 1 → expected. */
static void test_aes_round_fips(void) {
    printf("AES round FIPS-197 test vectors:\n");
    /* FIPS-197 App. B "Start of Round 1" (column-major). */
    uint8_t state[16] = {
        0x19,0x3d,0xe3,0xbe, 0xa0,0xf4,0xe2,0x2b, 0x9a,0xc6,0x8d,0x2a, 0xe9,0xf8,0x48,0x08,
    };
    /* Round 1 key (column-major) */
    uint8_t round_key1[16] = {
        0xa0,0xfa,0xfe,0x17, 0x88,0x54,0x2c,0xb1, 0x23,0xa3,0x39,0x39, 0x2a,0x6c,0x76,0x05,
    };
    /* "End of Round 1" (column-major). FIPS matrix is:
     *   a4 68 6b 02
     *   9c 9f 5b 6a
     *   7f 35 ea 50
     *   f2 2b 43 49
     * Linearized col-by-col (col 0 first, top-to-bottom): */
    uint8_t want[16] = {
        0xa4,0x9c,0x7f,0xf2, 0x68,0x9f,0x35,0x2b, 0x6b,0x5b,0xea,0x43, 0x02,0x6a,0x50,0x49,
    };
    aes_round(state, round_key1);
    CHECK_BYTES("AES round 1 (FIPS-197 App. B)", state, want, 16);
}

/* GPUx-specific: program generation determinism */
static void test_program_determinism(void) {
    printf("GPUx program generation:\n");
    uint8_t seed[32];
    for (int i = 0; i < 32; i++) seed[i] = (uint8_t)i;

    gpux_program p1, p2;
    gpux_generate_program(&p1, seed);
    gpux_generate_program(&p2, seed);
    CHECK("program is deterministic",
          memcmp(&p1, &p2, sizeof(p1)) == 0);

    /* Show first 8 ops */
    printf("  First 8 ops (epoch_seed = 0x00..1F):\n");
    char buf[32];
    for (int i = 0; i < 8; i++) {
        gpux_op_format(buf, p1.op[i]);
        printf("    [%02d] %s\n", i, buf);
    }
}

/* GPUx-specific: DAG slice determinism */
static void test_dag_slice(void) {
    printf("GPUx DAG slice generation:\n");
    uint8_t seed[32];
    for (int i = 0; i < 32; i++) seed[i] = (uint8_t)i;

    uint64_t slice1[16], slice2[16];
    gpux_generate_dag_slice(slice1, seed, 0, 16);
    gpux_generate_dag_slice(slice2, seed, 0, 16);
    CHECK("DAG[0..16] deterministic",
          memcmp(slice1, slice2, sizeof(slice1)) == 0);

    /* Boundary: a slice starting mid-block must match the equivalent run from 0 */
    uint64_t whole[24], part[8];
    gpux_generate_dag_slice(whole, seed, 0, 24);
    gpux_generate_dag_slice(part,  seed, 16, 8);
    CHECK("DAG[16..24] matches whole[16..24]",
          memcmp(whole + 16, part, 8 * 8) == 0);

    /* Also test cross-block boundary at index 8 (each ChaCha20 block holds 8 qwords) */
    gpux_generate_dag_slice(part, seed, 5, 8);  /* spans counter=0 lanes 5-7 + counter=1 lanes 0-4 */
    CHECK("DAG[5..13] matches whole[5..13]",
          memcmp(whole + 5, part, 8 * 8) == 0);

    printf("  First 4 DAG qwords (epoch_seed = 0x00..1F):\n");
    for (int i = 0; i < 4; i++) {
        printf("    DAG[%d] = 0x%016llx\n", i, (unsigned long long)slice1[i]);
    }
}

/* GPUx-specific: opcode weight table sanity */
static void test_opcode_weights(void) {
    printf("GPUx opcode-weight distribution:\n");
    uint8_t seed[32];
    for (int i = 0; i < 32; i++) seed[i] = (uint8_t)i;

    gpux_program p;
    gpux_generate_program(&p, seed);

    int counts[GPUX_NUM_OPS] = {0};
    for (int i = 0; i < GPUX_PROGRAM_OPS; i++) counts[p.op[i].opcode]++;

    /* Expected per-256 weights from spec §6 */
    const int expected[GPUX_NUM_OPS] = {30,20,25,10,30,25,8,8,50,30,12,8};
    /* For one program of 256 ops, observed counts will vary. Just print. */
    const char* names[] = {"ADD","SUB","MUL","UMULHI","XOR","ROL","BSWAP","POPCNT",
                           "DAGLOAD","SCRATCH","AES","FFMA"};
    for (int i = 0; i < GPUX_NUM_OPS; i++) {
        printf("    %-8s expected ~%2d  observed %2d\n", names[i], expected[i], counts[i]);
    }
    /* Smoke check: every op must appear at least once over 1000 programs. */
    int observed_at_least_once[GPUX_NUM_OPS] = {0};
    for (int p_idx = 0; p_idx < 1000; p_idx++) {
        uint8_t s2[32];
        memcpy(s2, seed, 32);
        s2[0] = (uint8_t)p_idx;
        s2[1] = (uint8_t)(p_idx >> 8);
        gpux_program pp;
        gpux_generate_program(&pp, s2);
        for (int i = 0; i < GPUX_PROGRAM_OPS; i++) observed_at_least_once[pp.op[i].opcode] = 1;
    }
    int missing = 0;
    for (int i = 0; i < GPUX_NUM_OPS; i++) {
        if (!observed_at_least_once[i]) {
            missing++;
            printf("    UNREACHABLE: %s never appeared in 1000 programs\n", names[i]);
        }
    }
    CHECK("all opcodes reachable across 1000 programs", missing == 0);
}

int main(void) {
    printf("==== GPUx v0.1 reference smoke test ====\n\n");

    test_blake2b_rfc();
    test_chacha20_rfc();
    test_aes_round_fips();
    test_program_determinism();
    test_dag_slice();
    test_opcode_weights();

    printf("\nResults: %d passed, %d failed\n", passes, fails);
    return fails == 0 ? 0 : 1;
}
