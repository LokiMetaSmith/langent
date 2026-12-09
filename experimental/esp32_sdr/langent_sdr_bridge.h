/*
 * langent_sdr_bridge.h - Experimental ESP32-S3 SDR Bridge for Langent
 *
 * UNOFFICIAL / BENCHTOP EXPERIMENTAL INTEGRATION ONLY.
 * Not certified LoRaWAN firmware; not intended for productive or unlicensed RF use.
 * Designed to pair Langent <= 53 B US915 DR1 sharded frames with an SDR modem/PHY
 * task (e.g., esp-sdr-zephyr 0.4.0 or an ESP-IDF DMA baseband driver).
 */

#ifndef LANGENT_SDR_BRIDGE_H
#define LANGENT_SDR_BRIDGE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LANGENT_DR1_MAX_FRAME_BYTES 53u
#define LANGENT_SDR_RING_CAPACITY 16u

#define LANGENT_SDR_PREAMBLE_BYTE 0xAAu
#define LANGENT_SDR_PREAMBLE_LEN 4u
#define LANGENT_SDR_SYNC_BYTE_0 0xD3u
#define LANGENT_SDR_SYNC_BYTE_1 0x91u
#define LANGENT_SDR_SYNC_WORD_U16 \
    ((uint16_t)(((uint16_t)LANGENT_SDR_SYNC_BYTE_0 << 8) | (uint16_t)LANGENT_SDR_SYNC_BYTE_1))

typedef struct {
    uint8_t wire_len;   /* 1..LANGENT_DR1_MAX_FRAME_BYTES */
    uint8_t fec_nsym;   /* Reed-Solomon parity symbols (e.g. 4) */
    int16_t rssi_dbm;   /* Optional link metadata (0 if unknown) */
} langent_frame_meta_t;

typedef struct {
    langent_frame_meta_t meta;
    uint8_t data[LANGENT_DR1_MAX_FRAME_BYTES];
} langent_frame_slot_t;

/*
 * Lock-free Single-Producer / Single-Consumer (SPSC) frame ring buffer.
 * Uses C11 <stdatomic.h> acquire/release ordering for dual-core ESP32-S3 safety.
 */
typedef struct {
    langent_frame_slot_t slots[LANGENT_SDR_RING_CAPACITY];
    atomic_size_t head;
    atomic_size_t tail;
    atomic_uint_fast32_t dropped_count;
} langent_frame_ring_t;

typedef enum {
    LANGENT_RX_WAIT_SYNC = 0,
    LANGENT_RX_READ_LEN = 1,
    LANGENT_RX_READ_PAYLOAD = 2
} langent_rx_state_t;

typedef struct {
    langent_rx_state_t state;
    uint16_t sync_shift;
    uint8_t expected_len;
    uint8_t payload_pos;
    uint8_t scratch[LANGENT_DR1_MAX_FRAME_BYTES];
    uint32_t invalid_len_count;
} langent_sdr_rx_ctx_t;

/* External PHY/modem hooks provided by Zephyr (esp-sdr-zephyr), ESP-IDF, or test harness. */
extern bool sdr_phy_tx_bytes(const uint8_t *buf, size_t len);
extern bool sdr_phy_rx_next_byte(uint8_t *out_byte);

static inline void langent_ring_init(langent_frame_ring_t *ring) {
    atomic_init(&ring->head, 0u);
    atomic_init(&ring->tail, 0u);
    atomic_init(&ring->dropped_count, 0u);
}

static inline bool langent_ring_push(
    langent_frame_ring_t *ring,
    const uint8_t *frame,
    uint8_t wire_len,
    uint8_t fec_nsym,
    int16_t rssi_dbm
) {
    if (frame == NULL || wire_len == 0u || wire_len > LANGENT_DR1_MAX_FRAME_BYTES) {
        atomic_fetch_add_explicit(&ring->dropped_count, 1u, memory_order_relaxed);
        return false;
    }

    size_t head = atomic_load_explicit(&ring->head, memory_order_relaxed);
    size_t next_head = (head + 1u) % LANGENT_SDR_RING_CAPACITY;
    size_t tail = atomic_load_explicit(&ring->tail, memory_order_acquire);

    if (next_head == tail) {
        atomic_fetch_add_explicit(&ring->dropped_count, 1u, memory_order_relaxed);
        return false;
    }

    ring->slots[head].meta.wire_len = wire_len;
    ring->slots[head].meta.fec_nsym = fec_nsym;
    ring->slots[head].meta.rssi_dbm = rssi_dbm;
    memcpy(ring->slots[head].data, frame, wire_len);

    atomic_store_explicit(&ring->head, next_head, memory_order_release);
    return true;
}

static inline bool langent_ring_pop(
    langent_frame_ring_t *ring,
    langent_frame_slot_t *out_slot
) {
    if (out_slot == NULL) {
        return false;
    }

    size_t tail = atomic_load_explicit(&ring->tail, memory_order_relaxed);
    size_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    if (tail == head) {
        return false;
    }

    *out_slot = ring->slots[tail];
    size_t next_tail = (tail + 1u) % LANGENT_SDR_RING_CAPACITY;
    atomic_store_explicit(&ring->tail, next_tail, memory_order_release);
    return true;
}

/*
 * Pop one Langent frame from `tx_ring`, wrap it in:
 *   [PREAMBLE x4] [SYNC_WORD 0xD3, 0x91] [wire_len (1 B)] [frame (wire_len B)]
 * and hand it to `sdr_phy_tx_bytes`.
 */
static inline bool langent_sdr_tx_step(langent_frame_ring_t *tx_ring) {
    langent_frame_slot_t slot;
    if (!langent_ring_pop(tx_ring, &slot)) {
        return false;
    }

    uint8_t burst[LANGENT_SDR_PREAMBLE_LEN + 2u + 1u + LANGENT_DR1_MAX_FRAME_BYTES];
    size_t pos = 0u;
    for (size_t i = 0u; i < LANGENT_SDR_PREAMBLE_LEN; ++i) {
        burst[pos++] = LANGENT_SDR_PREAMBLE_BYTE;
    }
    burst[pos++] = LANGENT_SDR_SYNC_BYTE_0;
    burst[pos++] = LANGENT_SDR_SYNC_BYTE_1;
    burst[pos++] = slot.meta.wire_len;
    memcpy(&burst[pos], slot.data, slot.meta.wire_len);
    pos += slot.meta.wire_len;

    return sdr_phy_tx_bytes(burst, pos);
}

static inline void langent_sdr_rx_init(langent_sdr_rx_ctx_t *ctx) {
    ctx->state = LANGENT_RX_WAIT_SYNC;
    ctx->sync_shift = 0u;
    ctx->expected_len = 0u;
    ctx->payload_pos = 0u;
    ctx->invalid_len_count = 0u;
}

/*
 * Poll bytes from `sdr_phy_rx_next_byte` through WAIT_SYNC -> READ_LEN -> READ_PAYLOAD.
 * Completed <= 53 B frames are pushed into `rx_ring`. Returns number of frames completed.
 */
static inline size_t langent_sdr_rx_poll(
    langent_sdr_rx_ctx_t *ctx,
    langent_frame_ring_t *rx_ring,
    uint8_t default_fec_nsym,
    size_t max_bytes_per_poll
) {
    size_t completed = 0u;
    uint8_t b = 0u;

    for (size_t i = 0u; i < max_bytes_per_poll; ++i) {
        if (!sdr_phy_rx_next_byte(&b)) {
            break;
        }

        switch (ctx->state) {
            case LANGENT_RX_WAIT_SYNC:
                ctx->sync_shift = (uint16_t)((ctx->sync_shift << 8) | b);
                if (ctx->sync_shift == LANGENT_SDR_SYNC_WORD_U16) {
                    ctx->state = LANGENT_RX_READ_LEN;
                    ctx->sync_shift = 0u;
                }
                break;

            case LANGENT_RX_READ_LEN:
                if (b == 0u || b > LANGENT_DR1_MAX_FRAME_BYTES) {
                    ctx->invalid_len_count += 1u;
                    ctx->state = LANGENT_RX_WAIT_SYNC;
                    ctx->sync_shift = (uint16_t)b;
                } else {
                    ctx->expected_len = b;
                    ctx->payload_pos = 0u;
                    ctx->state = LANGENT_RX_READ_PAYLOAD;
                }
                break;

            case LANGENT_RX_READ_PAYLOAD:
                ctx->scratch[ctx->payload_pos++] = b;
                if (ctx->payload_pos >= ctx->expected_len) {
                    if (langent_ring_push(rx_ring, ctx->scratch, ctx->expected_len, default_fec_nsym, 0)) {
                        completed += 1u;
                    }
                    ctx->state = LANGENT_RX_WAIT_SYNC;
                    ctx->sync_shift = 0u;
                }
                break;
        }
    }

    return completed;
}

#ifdef __cplusplus
}
#endif

#endif /* LANGENT_SDR_BRIDGE_H */
