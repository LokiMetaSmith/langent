# Langent Project Roadmap & TODO

## Completed Tasks
- [x] Rename `test file similarity2.py` to `test_file_similarity.py` (adheres to PEP 8 snake_case conventions).
- [x] Modernize code to Python 3 with strict binary mode (`bytes`) support.
- [x] Replace hardcoded paths (`C:\Users\Owner\...`) with flexible `argparse` CLI subcommands (`downloads`, `file`, `rabin`).
- [x] Harden Rabin-Karp pattern matcher for arbitrary binary streams and handle edge cases (empty strings/patterns, pattern > text).
- [x] Implement comprehensive unit and integration test suite using `pytest` across all core modules (`tests/`).
- [x] Implement legacy Entropy Transmission Simulation (`simulation.py`) with `simulate` CLI command to empirically benchmark (and falsify) uniform-entropy pointer compression.
- [x] Implement constant-memory streaming Rabin-Karp search (`stream_rabin_karp_matcher` and `--stream` flag) for large captures.
- [x] Implement standard packaging with `pyproject.toml` providing the `langent` console executable.
- [x] Add speed and collision benchmark CLI subcommand (`benchmark`).
- [x] Implement XOR Stream Cipher and Environmental Noise Divergence Simulator (`xor_stream.py` and `xor` CLI subcommand) demonstrating physical RF noise divergence vs. predictive residual entropy collapse (`--predictive`).
- [x] Upgrade `protocol.py` (v2) with a finite-precision 32-bit integer `ArithmeticEncoder`/`ArithmeticDecoder` (Rissanen–Pasco renormalization), pluggable `PredictiveModel` interface, `AdaptiveByteModel`, and per-packet `state_reset` isolation over lossy wireless links.
- [x] Upgrade `cdc.py` with `SharedContextCache` and `encode_cdc_packets` to align arithmetic coder resets along shift-resilient content-defined boundaries and deduplicate shared structured history.
- [x] Add `OnlineContextModel` (deterministic Order-1 Markov predictor with zero-weight-transfer online adaptation) and `NGramContextModel` (sparse Order-4 variable-order predictor with corpus pre-warming and frequency pruning), `run_predictive_simulation`, `compare_transmission_strategies`, and the `predict` CLI subcommand.
- [x] **rANS (Range Asymmetric Numeral Systems) Backend:** Implement integer-state `RANSEncoder` and `RANSDecoder` with deterministic CDF quantization (`quantize_cdf`) in `protocol.py` (`--coder rans`).
- [x] **Sliding-Window Cross-Packet Context Synchronization:** Support multi-packet model state carryover (`state_reset=False`) paired with periodic keyframe resets (`--keyframe-interval`) in `protocol.py` and `channel` CLI subcommand.
- [x] **Forward Error Correction (FEC):** Implement Reed-Solomon block coding (`fec.py`) integrated into `Packet` framing and `LossyWirelessChannel` (`--fec-nsym`), including automatic MTU parity reservation (`_max_frame_bytes_for_fec`) so post-FEC wire frames never exceed `--max-packet-size`.
- [x] **Hutter-Style Total Footprint Accounting:** Implement `benchmark_hutter_amortization` and `benchmark_short_telemetry_frames` in `simulation.py` plus the `amortize` CLI subcommand tracking `model_footprint_bytes + cumulative_wire_bytes` and break-even transmission counts.
- [x] **Network-Port LLM Predictor & Subword Token Streams (`llm_predictor.py`):** Implement `LLMPredictiveModel` (byte-level) and `LLMTokenPredictiveModel` (subword BPE with `FLAG_TOKEN_STREAM`), supporting `/completion` (`llama.cpp`) and `/v1/completions` endpoints plus zero-wire out-of-band schema priming (`--llm-system-prompt` / `--llm-system-prompt-file`).
- [x] **2-Byte Compact LoRaWAN Framing (`--compact-lorawan`):** Implement `FLAG_COMPACT_HEADER` (`[flags, seq]`) and stream-level compress-before-fragment MTU slicing (`FLAG_STREAM_FRAGMENT`), achieving **37.9 B/frame** (**1.1844 bits/byte**, single-packet US915 DR1 delivery within the 53-byte MTU) with `Qwen3.5-9B-Q4_K_M`.
- [x] Revise `README.md` with the information-theoretic critique, predictive coding architecture, LoRaWAN US915 DR1 benchmark results, and CLI quickstart examples.

---

## Future Roadmap & Architectural Enhancements

- [ ] **`llama.cpp` KV-Cache Prefix Reuse (`cache_prompt: true`):** Pass `"cache_prompt": true` (and optional slot pinning) in `LLMPredictiveModel` / `LLMTokenPredictiveModel` requests so the static `--llm-system-prompt` schema prefix is evaluated once and reused across every subsequent step.
- [ ] **Cross-Packet $K$-of-$N$ Erasure Coding (`fec.py` + `protocol.py`):** Add systematic $\text{GF}(2^8)$ erasure coding across `FLAG_STREAM_FRAGMENT` multi-packet bursts so a multi-fragment transfer (e.g., US915 DR0 `11 B` MTU) recovers from dropped packets without LoRaWAN uplink ARQ retries.
- [ ] **Embedded C99 / `no_std` Rust Static N-Gram Codec:** Export a pruned `NGramContextModel` (`~5.2 KB`) to a zero-allocation C99 `const` table and integer-only `rANS` encoder/decoder for STM32 / ESP32-S3 + SX1262 end nodes, verified bit-exact against `protocol.py`.
- [ ] **ACK-Synchronized Rolling Context Window:** Key the shared predictor's context prefix off the last confirmed LoRaWAN `FCnt` ACK (or a 1-byte context epoch ID) to carry state across consecutive telemetry frames while safely falling back to the static schema prior on missed ACKs.
- [ ] **LoRaWAN Regional ADR & Time-on-Air / Energy Profiler (`simulation.py`):** Add regional presets (`--lora-region US915 --dr 1`, `EU868`, etc.) that enforce regional MTU limits, compute exact LoRa symbol Time-on-Air (ms) and SX1262 transmit energy ($\text{mJ}$), flag FCC 400 ms dwell-time violations, and adapt `fec_nsym` to channel PER.
- [ ] **Live Radio / Mesh Transport Adapter (`transport.py`):** Bridge serialized `Packet` frames over USB serial KISS framing or Reticulum/LXMF packets for benchtop RF testing between physical sub-GHz LoRa transceivers.
The next high-leverage additions fall into four categories that turn Langent from a working simulation into a realistic wireless protocol prototype:

### 1. Real Predictive Power (Pushing Under 1–2 Bits/Byte)

Right now `NGramContextModel` looks back 4 bytes, which gets structured text down to ~2.5–3.5 bits/byte. To reach the sub-1-bit/byte regime demonstrated in the 3Blue1Brown video:

* **Local Neural / LLM Predictor Plugin (`llm_predictor.py`):** Implement a `PredictiveModel` wrapper around a local `llama.cpp` server (or quantized PyTorch/ONNX byte/subword model) that fetches raw next-token logits, converts them via deterministic softmax + fixed-point integer quantization (`16-bit` CDF), and feeds `ArithmeticEncoder`.
* **Token-Level Vocabulary Support:** `FLAG_TOKEN_STREAM` is already defined in `protocol.py`'s header flags, so wiring BPE/subword token IDs (e.g., 32k–128k vocabulary) instead of raw `0..255` bytes lets a small local model compress whole words and phrases in a single arithmetic step.

### 2. True Wireless Link Resilience (Beyond Drop Detection)

Currently, `LossyWirelessChannel` drops a frame on any single flipped bit because CRC32 rejects the whole packet:

* **Reed-Solomon Forward Error Correction (FEC):** Add an optional parity trailer (e.g., `reedsolo` or a pure-Python GF(256) RS block) to `Packet.serialize()` / `deserialize()` so random RF bit errors (`corruption_rate > 0`) are repaired *before* CRC32 validation and arithmetic decoding.
* **Sliding-Window State Carryover with ACK/NACK:** Add a stateful session mode (`state_reset=False`) where `NGramContextModel` or `OnlineContextModel` keeps adapting across packets, falling back to a `state_reset=True` keyframe packet whenever the receiver signals a dropped sequence number.

### 3. Honest Total-Cost Accounting (The Hutter Prize Metric)

As highlighted in the video, compressing a 10 KB file down to 1 KB using a 500 MB model only wins if the model is amortized across many transmissions:

* **Session Amortization Benchmark in `simulation.py`:** Add a multi-packet streaming benchmark that tracks cumulative wire bytes + `model_footprint_bytes()` over $N$ messages (e.g., 10, 100, 10,000 telemetry frames), calculating the exact **break-even transmission count** where the predictive model beats `zlib`/`zstd` and raw transmission.

### 4. Faster Entropy Coding (`rANS`)

* **Range Asymmetric Numeral Systems (`RANSEncoder` / `RANSDecoder`):** Implement Duda's single-integer-state rANS coder in `protocol.py` alongside `ArithmeticEncoder`, and benchmark throughput (MB/s) against the 32-bit interval coder.

---

**Recommended Next Step:** Build **`llm_predictor.py`** (connecting a local quantized model's deterministic integer-quantized logits into `ArithmeticEncoder` + `FLAG_TOKEN_STREAM`) or add **Reed-Solomon FEC + multi-message Hutter amortization** to `protocol.py` and `simulation.py`. Which direction do you want to tackle next?
High-leverage features to consider next, ordered by impact on real LoRaWAN and embedded deployments:

### 1. Cross-Packet Erasure Coding for Multi-Fragment Streams (`fec.py` + `protocol.py`)

* **Problem:** Intra-packet Reed-Solomon (`fec_nsym`) repairs flipped bytes *inside* a delivered frame, but if a multi-packet `FLAG_STREAM_FRAGMENT` transfer (e.g., a 256-byte message split across 4 packets at US915 DR0 `11 B` MTU) loses even 1 packet, `reassemble_packets` cannot decode the bitstream.
* **Feature:** Add $K$-of-$N$ systematic erasure coding over $\text{GF}(2^8)$ across fragments (emitting $K$ data packets + $M$ parity packets). Bob reconstructs the full compressed stream from any $K$ surviving packets without uplink ARQ retries or extra LoRaWAN Class A RX windows.

### 2. Static N-Gram Table Compiler & C99 / `no_std` Rust Codec

* **Problem:** End nodes (STM32 / ESP32-S3 + SX1262) cannot run Python or multi-gigabyte LLMs, yet they generate the majority of uplink telemetry.
* **Feature:** Add an exporter that compiles a pruned `NGramContextModel` (`~5.2 KB`) into a flat, zero-allocation C99 `const` array (and matching `no_std` Rust crate) alongside a ~150-line integer-only `rANS` encoder/decoder and 2-byte compact header parser, verified bit-exact against `protocol.py` test vectors.

### 3. `llama.cpp` KV-Cache Prefix Reuse (`cache_prompt: true`)

* **Problem:** Re-sending a long `--llm-system-prompt` schema prefix on every token step re-evaluates prompt tokens over HTTP if slot caching is disabled.
* **Feature:** Pass `"cache_prompt": true` (and optional `"id_slot"`) in `LLMPredictiveModel` / `LLMTokenPredictiveModel` payloads so `llama-server` pins the static schema prefix in KV cache and only evaluates the 1–2 newly observed bytes/tokens per step—cutting encode/decode latency on local GPUs/APUs by an order of magnitude.

### 4. ACK-Synchronized Rolling Context Window (Delta Frame Priming)

* **Problem:** Resetting to a static schema prefix at every packet boundary discards temporal continuity across sequential telemetry frames (`alt_m`, `temp_c`, `batt_v`, GPS coordinates).
* **Feature:** Allow sender and receiver to key the model's context prefix off the last confirmed LoRaWAN `FCnt` ACK (or explicit 1-byte `ctx_id` in the compact header). When frame $N-1$ was ACKed, both endpoints prime frame $N$ with frame $N-1$ + static schema; if an ACK is missed, both automatically fall back to the static schema prior without desynchronizing.

### 5. LoRaWAN ADR Profile & SX1262 Time-on-Air / Energy Model (`simulation.py`)

* **Problem:** Wire byte count alone does not capture spreading-factor airtime jumps, FCC 400 ms dwell-time violations, or transmit energy budgets.
* **Feature:** Add regional data-rate presets (`--lora-region US915 --dr 1`, `EU868`, etc.) that automatically configure `max_packet_size`, compute exact LoRa symbol Time-on-Air (ms) and SX1262 energy ($\text{mJ}$ at $+14/+22\text{ dBm}$), flag dwell-time violations, and dynamically step `fec_nsym` up or down based on simulated SNR/PER.

### 6. Live Radio / Mesh Transport Adapter (Serial KISS / Reticulum LXMF)

* **Problem:** Testing stops at `LossyWirelessChannel` simulation rather than pushing compact frames over physical sub-GHz hardware.
* **Feature:** Add a thin framing bridge (`transport.py`) that wraps serialized `Packet` bytes into KISS serial frames or Reticulum/LXMF `Packet` payloads for benchtop RF testing between two USB-connected LoRa transceivers.
