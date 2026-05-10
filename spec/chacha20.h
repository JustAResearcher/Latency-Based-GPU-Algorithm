/* ChaCha20 keystream generator (RFC 8439).
 * Generates 64-byte blocks given key, nonce, and counter.
 * Public domain. */
#ifndef GPUX_CHACHA20_H
#define GPUX_CHACHA20_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Generate one 64-byte ChaCha20 block from key (32B), nonce (12B), counter. */
void chacha20_block(uint8_t out[64],
                    const uint8_t key[32],
                    const uint8_t nonce[12],
                    uint32_t counter);

/* Stateful keystream generator. */
typedef struct {
    uint8_t  key[32];
    uint8_t  nonce[12];
    uint32_t counter;
    uint8_t  buf[64];
    size_t   pos;
} chacha20_stream;

void chacha20_stream_init(chacha20_stream* s,
                          const uint8_t key[32],
                          const uint8_t nonce[12],
                          uint32_t counter);

void chacha20_stream_bytes(chacha20_stream* s, uint8_t* out, size_t n);

/* Convenience: read u32 (little-endian) from stream. */
uint32_t chacha20_stream_u32(chacha20_stream* s);

#ifdef __cplusplus
}
#endif
#endif
