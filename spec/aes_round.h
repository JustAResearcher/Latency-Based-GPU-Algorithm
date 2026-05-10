/* AES single round (FIPS-197). Public domain. */
#ifndef GPUX_AES_ROUND_H
#define GPUX_AES_ROUND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Single AES round: SubBytes → ShiftRows → MixColumns → AddRoundKey */
void aes_round(uint8_t state[16], const uint8_t key[16]);

#ifdef __cplusplus
}
#endif
#endif
