/* Verify our Argon2id reference against the argon2 CLI output. */
#include "../spec/argon2.h"
#include <stdio.h>
#include <string.h>

static int passes = 0, fails = 0;

static void check_hex(const char* name, const uint8_t* got, const char* want_hex, size_t n) {
    char hex[129];
    static const char* h = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        hex[i*2 + 0] = h[got[i] >> 4];
        hex[i*2 + 1] = h[got[i] & 0xF];
    }
    hex[n*2] = 0;
    if (strcmp(hex, want_hex) == 0) {
        printf("  PASS: %s\n", name);
        passes++;
    } else {
        printf("  FAIL: %s\n", name);
        printf("    got:  %s\n", hex);
        printf("    want: %s\n", want_hex);
        fails++;
    }
}

int main(void) {
    printf("==== Argon2id reference KAT ====\n\n");

    /* Vector 1: argon2 CLI
     *   echo -n password | argon2 somesalt -id -m 3 -t 1 -p 1 -l 8 -v 13
     *   Hash: e755ed69be270f28
     *   (m=3 in CLI means 2^3 = 8 KiB)
     */
    {
        uint8_t out[8];
        int rc = argon2id(out, 8, "password", 8, "somesalt", 8, 8, 1, 1);
        if (rc != 0) printf("  argon2id rc=%d\n", rc);
        check_hex("v1: pwd=password salt=somesalt m=8 t=1 p=1 T=8",
                  out, "e755ed69be270f28", 8);
    }

    /* Vector 2: same but T=32 */
    {
        uint8_t out[32];
        int rc = argon2id(out, 32, "password", 8, "somesalt", 8, 8, 1, 1);
        if (rc != 0) printf("  argon2id rc=%d\n", rc);
        check_hex("v2: pwd=password salt=somesalt m=8 t=1 p=1 T=32",
                  out,
                  "f137f8e186a403a679ccd0606e5ab5dcdafe43c1640855ac8c6e33e9bd63eeb3",
                  32);
    }

    /* Vector 3: pwd=gpux salt=testsalt m=8 t=1 p=1 T=8
     *   echo -n gpux | argon2 testsalt -id -m 3 -t 1 -p 1 -l 8 -v 13
     *   Hash: 38ad5404aa218cf9 */
    {
        uint8_t out[8];
        int rc = argon2id(out, 8, "gpux", 4, "testsalt", 8, 8, 1, 1);
        if (rc != 0) printf("  argon2id rc=%d\n", rc);
        check_hex("v3: pwd=gpux salt=testsalt m=8 t=1 p=1 T=8",
                  out, "38ad5404aa218cf9", 8);
    }

    printf("\nResults: %d passed, %d failed\n", passes, fails);
    return fails ? 1 : 0;
}
