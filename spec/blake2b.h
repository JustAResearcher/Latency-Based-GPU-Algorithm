/* BLAKE2b reference (RFC 7693).
 * Minimal API used by GPUx reference implementation.
 * Public domain. */
#ifndef GPUX_BLAKE2B_H
#define GPUX_BLAKE2B_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One-shot BLAKE2b. out_len in {1..64}. key may be NULL/0. */
void blake2b(uint8_t* out, size_t out_len,
             const void* in, size_t in_len,
             const void* key, size_t key_len);

#ifdef __cplusplus
}
#endif
#endif
