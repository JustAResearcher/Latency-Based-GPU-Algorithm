/* Compute B[2] = G(B[1], B[0]) using the verified-correct fill_block from test_g.
 * Compare against my argon2.c result for the same inputs. */

#include "../spec/blake2b.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BLOCK_QWORDS 128

/* Copy of the verified fill_block from test_g.c */
static inline uint64_t rotr64_x(uint64_t x, unsigned n) { return (x>>n)|(x<<(64-n)); }
static inline uint64_t fBlaMka_x(uint64_t x, uint64_t y) {
    uint64_t m=0xFFFFFFFFu;
    uint64_t xy=(x&m)*(y&m);
    return x+y+2*xy;
}
#define G_X(a,b,c,d) do { \
    a=fBlaMka_x(a,b); d=rotr64_x(d^a,32); \
    c=fBlaMka_x(c,d); b=rotr64_x(b^c,24); \
    a=fBlaMka_x(a,b); d=rotr64_x(d^a,16); \
    c=fBlaMka_x(c,d); b=rotr64_x(b^c,63); \
} while (0)
static void my_P(uint64_t v[16]) {
    G_X(v[0],v[4],v[8],v[12]); G_X(v[1],v[5],v[9],v[13]);
    G_X(v[2],v[6],v[10],v[14]); G_X(v[3],v[7],v[11],v[15]);
    G_X(v[0],v[5],v[10],v[15]); G_X(v[1],v[6],v[11],v[12]);
    G_X(v[2],v[7],v[8],v[13]); G_X(v[3],v[4],v[9],v[14]);
}
static void my_fill(const uint64_t X[BLOCK_QWORDS], const uint64_t Y[BLOCK_QWORDS],
                    uint64_t out[BLOCK_QWORDS]) {
    uint64_t R[BLOCK_QWORDS], Z[BLOCK_QWORDS];
    for (int i=0;i<BLOCK_QWORDS;i++){R[i]=X[i]^Y[i]; Z[i]=R[i];}
    for (int r=0;r<8;r++) my_P(Z+r*16);
    uint64_t col[16];
    for (int c=0;c<8;c++) {
        for (int r=0;r<8;r++) { col[2*r]=Z[r*16+2*c]; col[2*r+1]=Z[r*16+2*c+1]; }
        my_P(col);
        for (int r=0;r<8;r++) { Z[r*16+2*c]=col[2*r]; Z[r*16+2*c+1]=col[2*r+1]; }
    }
    for (int i=0;i<BLOCK_QWORDS;i++) out[i]=R[i]^Z[i];
}

/* Reproduce the H' (variable-length BLAKE2b) so we can compute B[0], B[1]. */
static void blake2b_long(uint8_t* out, uint32_t out_len, const uint8_t* in, size_t in_len) {
    uint8_t prefix[4] = { (uint8_t)out_len, (uint8_t)(out_len>>8), (uint8_t)(out_len>>16), (uint8_t)(out_len>>24) };
    if (out_len <= 64) {
        size_t buflen = 4 + in_len;
        uint8_t* buf = (uint8_t*)malloc(buflen);
        memcpy(buf, prefix, 4); memcpy(buf+4, in, in_len);
        blake2b(out, out_len, buf, buflen, NULL, 0);
        free(buf);
        return;
    }
    uint32_t r = (out_len + 31)/32 - 1;
    uint32_t final_len = out_len - 32*r;
    uint8_t v[64];
    {
        size_t buflen = 4 + in_len;
        uint8_t* buf = (uint8_t*)malloc(buflen);
        memcpy(buf, prefix, 4); memcpy(buf+4, in, in_len);
        blake2b(v, 64, buf, buflen, NULL, 0);
        free(buf);
    }
    memcpy(out, v, 32); out += 32;
    for (uint32_t i=2;i<=r;i++) {
        blake2b(v, 64, v, 64, NULL, 0);
        memcpy(out, v, 32); out += 32;
    }
    blake2b(out, final_len, v, 64, NULL, 0);
}

int main(void) {
    /* H0 from official genkat */
    uint8_t H0[64] = {
        0x29,0x5e,0x5a,0x86,0x6c,0xbe,0xf1,0xa0, 0x7f,0x47,0x3c,0x20,0xe7,0x88,0x70,0x76,
        0xec,0x27,0xeb,0x58,0x15,0xdb,0x48,0x6c, 0x10,0x3a,0x46,0x13,0x76,0xa2,0x4a,0x6c,
        0x6e,0x63,0xdb,0xcb,0x33,0x4e,0xe1,0x13, 0x75,0x8b,0x73,0xbb,0xd5,0xf7,0x36,0x85,
        0x42,0xca,0xe5,0xa8,0xc4,0x97,0x47,0xc1, 0x9e,0xda,0x20,0x6a,0x5d,0xc1,0x5f,0x04,
    };
    /* Build B[0] = H'(H0 || LE32(0) || LE32(0), 1024) */
    uint8_t buf[64+4+4];
    memcpy(buf, H0, 64);
    memset(buf+64, 0, 4);
    memset(buf+68, 0, 4);
    uint8_t B0_bytes[1024], B1_bytes[1024];
    blake2b_long(B0_bytes, 1024, buf, sizeof(buf));
    buf[64] = 1;   /* j=1 */
    blake2b_long(B1_bytes, 1024, buf, sizeof(buf));

    /* Convert to u64 arrays */
    uint64_t B0[BLOCK_QWORDS], B1[BLOCK_QWORDS];
    for (int i=0;i<BLOCK_QWORDS;i++) {
        B0[i] = (uint64_t)B0_bytes[i*8] | ((uint64_t)B0_bytes[i*8+1]<<8) | ((uint64_t)B0_bytes[i*8+2]<<16) | ((uint64_t)B0_bytes[i*8+3]<<24)
              | ((uint64_t)B0_bytes[i*8+4]<<32) | ((uint64_t)B0_bytes[i*8+5]<<40) | ((uint64_t)B0_bytes[i*8+6]<<48) | ((uint64_t)B0_bytes[i*8+7]<<56);
        B1[i] = (uint64_t)B1_bytes[i*8] | ((uint64_t)B1_bytes[i*8+1]<<8) | ((uint64_t)B1_bytes[i*8+2]<<16) | ((uint64_t)B1_bytes[i*8+3]<<24)
              | ((uint64_t)B1_bytes[i*8+4]<<32) | ((uint64_t)B1_bytes[i*8+5]<<40) | ((uint64_t)B1_bytes[i*8+6]<<48) | ((uint64_t)B1_bytes[i*8+7]<<56);
    }

    /* Compute B[2] = G(B[1], B[0]) using verified fill */
    uint64_t B2[BLOCK_QWORDS];
    my_fill(B1, B0, B2);

    printf("B[0][0] = %016llx (want a72d88d812c055ef)\n", (unsigned long long)B0[0]);
    printf("B[1][0] = %016llx (want f9030c25c42494ee)\n", (unsigned long long)B1[0]);
    printf("B[2][0] = %016llx (want b5fbdbe24e2eba12)\n", (unsigned long long)B2[0]);
    return 0;
}
