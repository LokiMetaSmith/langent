# Experimental ESP32-S3 SDR Bridge for Langent

> [!WARNING]
> **Unofficial / Benchtop Experimental Integration Only.**
> This module is **not** certified LoRaWAN firmware and is **not** intended for production or unshielded/unlicensed RF transmission. Reference integrations such as [`esp-sdr-zephyr` (`0.4.0`)](https://software.defined.rodeo/) explicitly note that repurposing ESP32 Wi-Fi radio sample streams as an SDR is experimental and not for productive or regulatory-certified RF use. Use a coaxial attenuator, RF shield box, or software loopback during benchtop testing.

---

## Overview

This directory isolates an experimental C11 bridge (`langent_sdr_bridge.h`) connecting **Langent's** `<= 53 B` LoRaWAN US915 DR1 sharded frames (`protocol.py`, `fec.py`, `shard_sync.py`) to an **ESP32-S3** host MCU driving an SDR baseband/modem task (such as `esp-sdr-zephyr` under Zephyr RTOS or an ESP-IDF DMA/modem task).

### Architecture & Data Flow

```text
  [ Langent Sharded Frame (<= 53 B) ]
    (7/9 B Sharded Header + rANS (state_reset=True, uint8 DecodedLen) + RS FEC)
                     |                                  ^
                     v                                  |
         langent_frame_ring_t               langent_frame_ring_t
        (C11 SPSC TX Ring, N<=53B)         (C11 SPSC RX Ring, N<=53B)
                     |                                  ^
                     v                                  |
          langent_sdr_tx_step()              langent_sdr_rx_poll()
     (PREAMBLE + SYNC_WORD + wire_len)    (WAIT_SYNC -> READ_LEN -> READ_PAYLOAD)
                     |                                  ^
                     v                                  |
            sdr_phy_tx_bytes()                sdr_phy_rx_next_byte()
         (External Zephyr / ESP-IDF / Loopback SDR Modem Hooks)
```

### Design Choices
1. **Strict 53-Byte DR1 Slot Budget (`LANGENT_DR1_MAX_FRAME_BYTES = 53`):**
   Every ring slot holds at most one `53 B` frame (`langent_frame_meta_t` + `data[53]`), matching Langent's `protocol.py` (`shard_chain=True`) + `fec.py` (`fec_nsym=4`) US915 DR1 budget.
2. **Lock-Free C11 SPSC Rings (`<stdatomic.h>`):**
   Dual-core ESP32-S3 (Xtensa LX7) tasks/ISRs require acquire/release memory ordering rather than plain `volatile` indices. `langent_frame_ring_t` uses `atomic_size_t` `head` and `tail` with `memory_order_release` / `memory_order_acquire` and tracks `dropped_count` on overflow.
3. **Sliding-Window Sync & Length Guard:**
   `langent_sdr_rx_poll()` uses a sliding shift-register for `SYNC_WORD` detection (`0xD3, 0x91`) so overlapping preamble/sync bytes never cause missed frames, and rejects `wire_len == 0` or `wire_len > 53` immediately back to `WAIT_SYNC`.
4. **Decoupled PHY Hooks:**
   `sdr_phy_tx_bytes` and `sdr_phy_rx_next_byte` are `extern` hooks so `langent_sdr_bridge.h` compiles standalone under `-std=c11 -Wall -Wextra -Werror` without guessing unverified internal Zephyr or `esp-sdr-zephyr` symbols.
