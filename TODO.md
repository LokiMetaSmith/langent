# Langent Project Roadmap & TODO

The consolidated roadmap at the bottom cleanly deduplicates the earlier drafts, and the **Explicit Disposition Log** is a strong addition—it keeps falsified paths (RF noise sync, uniform-entropy pointer indexing, float CDFs) from creeping back into future iterations.

## Task Triage & Dependency Order

| Task | Core Deliverable | Primary Payoff | Dependencies / Notes |
| --- | --- | --- | --- |
| **Task 4 (Part 2)** | `cache_prompt: true` + `id_slot` in `llm_predictor.py` | Immediate 5–10× latency drop on local `llama-server` runs | Zero architectural risk; quickest standalone win |
| **Task 5** | LoRaWAN / `RNode` ADR, ToA (ms), SX1262 energy ($\text{mJ}$) | Grounds all future benchmarks in real airtime & FCC 400 ms dwell limits | Pure math in `simulation.py`; informs Task 1 & Task 2 trade-offs |
| **Task 2** | $\text{GF}(2^8)$ $K$-of-$N$ erasure coding (`fec.py` + `protocol.py`) | Eliminates ARQ retries on multi-fragment US915 DR0 (`11 B` MTU) bursts | Reuses existing $\text{GF}(2^8)$ arithmetic in `fec.py` |
| **Task 1** | Native Reticulum (`RNS`) & `LXMF` transport (`reticulum_transport.py`) | Real benchtop RF testing over SX1262 `RNode` / `AutoInterface` | Pairs naturally with Task 4's `PacketReceipt` proof-keyed context |
| **Task 3** | C99 / `no_std` Rust static n-gram + rANS (`export_embedded.py`) | Runs **35.5 B/frame** telemetry directly on STM32 / ESP32-S3 + SX1262 | Highest long-term hardware leverage; requires strict bit-exact test vectors |

---

## Two Spec Details Worth Locking Early

* **Split Task 4 into two commits:** Wiring `"cache_prompt": True` and `"id_slot"` into `llm_predictor.py` takes minutes and immediately speeds up every benchmark you run from here on. The ACK/proof-synchronized rolling context window (`ctx_id` epoch tracking + fallback to static schema) is a state-machine change that belongs in its own PR alongside `RNS.PacketReceipt` hooks.
* **Lock `quantize_cdf` tie-breaking before Task 3:** For the C99 and `no_std` Rust encoders to stay bit-exact with `protocol.py`, any deterministic tie-breaking in frequency rounding or largest-remainder allocation inside `quantize_cdf` should be frozen and exported as a canonical JSON/binary test vector suite first.

---

## Suggested Execution Sequence

1. **Quick win:** Land `cache_prompt` + `id_slot` pinning in `llm_predictor.py` and the SX1262 Time-on-Air / FCC dwell-time profiler (**Task 5**) so every subsequent change is measured in milliseconds of airtime and millijoules.
2. **Link resilience:** Implement $\text{GF}(2^8)$ $K$-of-$N$ erasure coding (**Task 2**) so multi-fragment streams survive packet drops without ARQ.
3. **Hardware & mesh:** Build either the Reticulum/LXMF transport (**Task 1**) or the C99/`no_std` Rust static n-gram + rANS exporter (**Task 3**), depending on whether you want live `RNode` mesh packets or ESP32-S3/STM32 firmware running first.

   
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

* # Langent Project Roadmap & TODO

**Core Principle:** Every architectural hypothesis, feature, and protocol change in Langent is tracked to resolution. No feature or line of inquiry is silently dropped—ideas falsified by information theory or superseded by superior designs are explicitly documented with the empirical and theoretical rationale behind their disposition.

---

## 1. Completed Tasks

### A. Core Tooling, CLI & Packaging
- [x] **Codebase Standardization (`test_file_similarity.py`):** Renamed `test file similarity2.py` to `test_file_similarity.py` to adhere to PEP 8 module naming conventions.
- [x] **Python 3 Binary Modernization:** Migrated all pattern-matching, chunking, and framing routines to strict Python 3 `bytes` / `bytearray` operations.
- [x] **Flexible `argparse` CLI (`test_file_similarity.py`):** Replaced hardcoded Windows paths (`C:\Users\Owner\...`) with modular subcommands (`downloads`, `file`, `rabin`, `simulate`, `predict`, `xor`, `channel`, `cdc`, `benchmark`, `amortize`) and shared framing/LLM option groups (`_add_framing_args`, `_add_llm_args`).
- [x] **Standard Packaging (`pyproject.toml`):** Configured standard Python packaging exposing the `langent` console entry point.
- [x] **Automated Test Suite (`tests/`):** Built a comprehensive `pytest` suite (`test_cdc.py`, `test_llm_predictor.py`, `test_protocol.py`, `test_similarity.py`, `test_simulation.py`, `test_xor_stream.py`) covering edge cases, bit-exact round-trip invariants, CLI invocations, and channel fault recovery.
- [x] **End-to-End Verification Script (`run_sim`):** Maintained an automated end-to-end validation runner executing `pytest -v`, built-in strategy comparisons, offline n-gram/FEC simulations, and live local LLM endpoint checks.

### B. Pattern Matching, CDC & Legacy Baseline Falsification
- [x] **Hardened Rabin-Karp Matcher (`rabin_karp_matcher` & `stream_rabin_karp_matcher`):** Implemented in-memory and constant-memory chunked streaming Rabin-Karp search with rolling polynomial hashes, boundary checks for empty inputs or `len(pattern) > len(text)`, and a throughput benchmark (`benchmark`).
- [x] **Legacy Entropy-Pointer Baseline (`simulation.py` / `simulate`):** Implemented the Alice/Bob uniform-entropy pointer simulator (`EntropyStream`, `encode_transmission`, `decode_transmission`) to empirically benchmark and falsify dictionary indexing against uniform random streams.
- [x] **XOR Stream & Predictive Residual Simulator (`xor_stream.py` / `xor`):** Implemented One-Time Pad XOR simulation alongside physical RF noise divergence modeling (`--ber`) and predictive residual entropy collapse (`R = M ^ M_hat`, `--predictive`).
- [x] **Content-Defined Chunking & Shared Context Cache (`cdc.py` / `cdc`):** Implemented rolling-hash CDC (`chunk_data`, `evaluate_chunk_overlap`, `SharedContextCache`, `encode_cdc_packets`) to align entropy coder resets along shift-resilient boundaries and deduplicate shared reference blocks at zero wire cost.

### C. Entropy Coders & Predictive Models
- [x] **32-Bit Integer Arithmetic Coder (`protocol.py`):** Implemented finite-precision `ArithmeticEncoder` and `ArithmeticDecoder` using Rissanen–Pasco integer renormalization (`16-bit` quantized CDF precision) to eliminate floating-point drift across heterogeneous CPUs.
- [x] **Integer-State rANS Backend (`protocol.py` / `--coder rans`):** Implemented Duda's single-integer-state `RANSEncoder` and `RANSDecoder` with deterministic CDF rescaling (`quantize_cdf`) for fast byte-aligned renormalization.
- [x] **Local Deterministic Predictors (`protocol.py` & `simulation.py`):**
  - `AdaptiveByteModel`: Zero-footprint unigram Laplace predictor with periodic integer halving.
  - `OnlineContextModel`: Order-1 Markov predictor (`256 x 256` context table) with online adaptation.
  - `NGramContextModel`: Sparse variable-order (up to Order-4) context predictor supporting corpus pre-warming (`from_corpus`) and frequency pruning (`min_count`, reducing table footprint to `5,184 B`).
- [x] **Network-Port LLM Predictor & Subword BPE Token Streams (`llm_predictor.py`):**
  - Implemented `LLMPredictiveModel` (byte-level) and `LLMTokenPredictiveModel` (`FLAG_TOKEN_STREAM`, greedy longest-prefix subword matching with 1 predictor step per multi-byte token).
  - Supported both `llama.cpp` native `/completion` (`completion_probabilities`) and OpenAI-compatible `/v1/completions` (`logprobs`) endpoints with deterministic top-$K$ sorting and integer CDF quantization.
  - Added out-of-band static schema priming (`--llm-system-prompt` / `--llm-system-prompt-file`) to eliminate cold-start entropy on short packets at zero wire cost.

### D. Framing, Wireless Resilience, LoRaWAN Optimization & Hutter Accounting
- [x] **Framed Binary Protocol v2 (`protocol.py`):** Implemented `Packet` serialization/deserialization with magic bytes (`LN`), protocol version, flags, sequence numbers, exact `decoded_length` termination, and CRC32 integrity checks.
- [x] **Packet-Isolated & Sliding-Window Context Carryover (`protocol.py` / `channel`):** Supported per-packet coder/model resets (`state_reset=True`) for drop isolation as well as multi-packet model carryover (`state_reset=False`) bounded by periodic keyframes (`--keyframe-interval`).
- [x] **Reed-Solomon Forward Error Correction (`fec.py` / `--fec-nsym`):** Implemented pure-Python $\text{GF}(2^8)$ Reed-Solomon block coding integrated into `Packet` framing and `LossyWirelessChannel`, including automatic MTU parity reservation (`_max_frame_bytes_for_fec`) so post-FEC wire frames never exceed `--max-packet-size`.
- [x] **2-Byte Compact LoRaWAN Framing (`--compact-lorawan`):** Implemented `FLAG_COMPACT_HEADER` (`[flags, seq]`, eliding redundant sequence and CRC fields already guaranteed by LoRaWAN MAC `FCnt` and `MIC`) paired with stream-level compress-before-fragment MTU slicing (`FLAG_STREAM_FRAGMENT`). Achieved **37.9 B/frame** (**1.1844 bits/byte**, single-packet US915 DR1 delivery within the `53 B` MTU) using `Qwen3.5-9B-Q4_K_M`.
- [x] **Hutter Total-Cost Amortization (`simulation.py` / `amortize`):** Implemented `benchmark_hutter_amortization` and `benchmark_short_telemetry_frames` to measure total system cost (`model_footprint_bytes + cumulative_wire_bytes`) and exact break-even message counts against raw transmission and `zlib_per_message`.
- [x] **Documentation (`README.md`):** Documented the information-theoretic critique, predictive coding architecture, LoRaWAN US915 DR1 benchmark results, and CLI quickstart workflows.

---

## 2. Explicit Disposition Log (Dropped or Superseded Approaches)

The following concepts from the original hypothesis were investigated, simulated, and **explicitly retired** for the documented reasons below:

- [x] ~~**Physical RF Noise Synchronization as a Shared Entropy Source**~~ *(Dropped — Physical Layer Divergence)*
  - **Original Idea:** Have Alice and Bob capture ambient wireless RF noise simultaneously and use the raw waveform as a shared dictionary or XOR pad.
  - **Why Dropped:** Thermal noise ($k_B T B$), independent receiver front-end tolerances, spatial multipath phase shifts, and quantum shot noise ensure two physical receivers never capture bit-identical streams. Verified in `xor_stream.py` (`introduce_environmental_noise`): even minuscule bit divergence destroys stream alignment without an error-correcting backchannel larger than the message itself.
- [x] ~~**Uniform Random Stream Offset Indexing (`simulate` Pointer Compression)**~~ *(Dropped — Information-Theoretic Limit)*
  - **Original Idea:** Search a shared PRNG or true-RNG stream $E$ for matching byte substrings and transmit `(offset, length)` pointers instead of literal bytes.
  - **Why Dropped:** Uniform random data has maximum Shannon entropy ($H = 1\text{ bit/bit}$). Finding an $N$-bit match requires searching $\mathcal{O}(2^N)$ symbols on average; encoding the address into that search space requires $\ge N$ bits, resulting in guaranteed net expansion rather than compression (empirically confirmed via `simulation.py`).
- [x] ~~**Raw XOR One-Time Pad Coding (`C = M ^ E`) for Bandwidth Compression**~~ *(Dropped — Zero Compression Gain)*
  - **Original Idea:** XOR the plaintext message against a shared random stream $E$ to save bandwidth.
  - **Why Dropped:** Bitwise XOR with uniform noise provides information-theoretic secrecy, not source compression. The pre-shared pad $E$ must be at least as long as $M$ ($1:1$ ratio) and cannot be compressed. Superseded by **predictive residual coding** (`R = M ^ M_hat`) fed into finite-precision arithmetic/rANS entropy coders.
- [x] ~~**Floating-Point Neural Logit / Softmax CDF Quantization**~~ *(Dropped — Cross-Platform Determinism Hazard)*
  - **Original Idea:** Compute softmax probabilities and cumulative intervals using IEEE-754 `float32`/`float64` arithmetic on sender and receiver.
  - **Why Dropped:** Minor differences in SIMD reduction order, fused multiply-add (FMA), or CPU/GPU math libraries cause 1-ULP rounding differences in CDF boundaries, which desynchronizes arithmetic/rANS decoders mid-stream. Replaced with deterministic integer CDF scaling (`quantize_cdf` and `16-bit` integer frequency tables).

---

## 3. Active & Upcoming Roadmap (Full Specifications)

### Task 1: Native Reticulum (`RNS`) & LXMF Mesh Transport (`reticulum_transport.py`)
- **Objective:** Integrate Langent as a payload compression and framing layer over the **Reticulum Network Stack (`RNS`)** and **LXMF**, enabling encrypted, delay-tolerant predictive messaging over SX1262 `RNode` LoRa radios, packet radio, and `AutoInterface` local meshes.
- **Scope & Deliverables:**
  1. **`RNS.Packet` Single-Hop Compact Adapter:** Map Langent's 2-byte compact frame (`FLAG_COMPACT_HEADER`) onto `RNS.Packet` payloads (`465 B` encrypted MDU), delegating destination addressing, Ed25519/X25519 encryption, and IFAC/HMAC integrity to Reticulum while fitting ~2–3 KB of structured JSON/logs into a single mesh packet.
  2. **`RNS.Link` Stateful Sliding-Window Channel:** Leverage `RNS.Link` ordered delivery and cryptographic `PacketReceipt` proofs to run Langent with `state_reset=False` across multi-packet sessions, compounding predictor adaptation without risking silent CDF drift.
  3. **`LXMF` Store-and-Forward Payload Wrapper:** Embed self-contained predictive frames (`state_reset=True`) inside `LXMF.LXMessage` fields for intermittent multi-hop LoRa/satellite relays where both endpoints hold shared model weights or pruned n-gram tables.
  4. **Offline Loopback & Mock `RNS` Test Suite (`tests/test_reticulum_transport.py`):** Verify end-to-end framing, MTU enforcement, proof-triggered context updates, and packet-loss fallback without requiring physical radio hardware in CI.

### Task 2: Cross-Packet $K$-of-$N$ Systematic Erasure Coding (`fec.py` & `protocol.py`)
- **Objective:** Protect multi-fragment compressed streams (`FLAG_STREAM_FRAGMENT`) against whole-packet drops—critical for ultra-low-MTU links such as LoRaWAN US915 DR0 (`11 B` MTU, where a 37.9 B stream spans 4 packets) or lossy multi-hop `RNode` mesh links.
- **Scope & Deliverables:**
  1. **$\text{GF}(2^8)$ Systematic Erasure Encoder/Decoder (`fec.py`):** Encode $K$ equal-length compressed fragments into $N = K + M$ packets ($K$ original data fragments + $M$ parity fragments) using Cauchy or Vandermonde matrices over $\text{GF}(2^8)$.
  2. **Protocol & CLI Integration (`protocol.py` & `test_file_similarity.py`):** Add `--erasure-parity` (`fec_packets`) to `fragment_payload`, `simulate_packet_transfer`, and the `channel` CLI subcommand so the receiver reconstructs the full compressed bitstream from any $K$ surviving packets without uplink ARQ retries.
  3. **Verification (`tests/test_fec_erasure.py`):** Validate recovery across arbitrary $M$-packet drop patterns at 11-byte and 53-byte MTUs.

### Task 3: Embedded C99 & `no_std` Rust Static N-Gram + rANS Codec (`export_embedded.py`)
- **Objective:** Enable constrained end nodes (STM32 / ESP32-S3 + SX1262) that cannot run Python or multi-billion-parameter LLMs to compress uplink telemetry at **35.5 B/frame** using pre-warmed, pruned n-gram tables (`ngram_pruned_m2`, `5,184 B` Flash footprint).
- **Scope & Deliverables:**
  1. **Static Table Compiler (`export_embedded.py`):** Serialize a pruned `NGramContextModel` into flat, zero-allocation C99 `const` lookup arrays (and an equivalent `no_std` Rust module) with deterministic binary-search context lookup.
  2. **Standalone Integer-Only rANS & Compact Framer (`embedded/langent_rans.h`, `embedded/langent_rans.c`):** Implement `quantize_cdf`, `RANSEncoder`, `RANSDecoder`, and the 2-byte compact LoRaWAN header (`[flags, seq]`) in pure C99 using only `uint32_t`/`uint16_t`/`uint8_t` arithmetic (`malloc`-free).
  3. **Bit-Exact Cross-Language Test Harness (`tests/test_embedded_parity.py`):** Compile the C99 reference via `gcc`/`clang` (when available in CI) and assert byte-for-byte identical compressed output against `protocol.py` across 100 telemetry test vectors.

### Task 4: Proof/ACK-Synchronized Rolling Context Window & `llama.cpp` Slot Pinning (`llm_predictor.py` & `protocol.py`)
- **Objective:** Exploit frame-to-frame temporal correlation across sequential telemetry readings (`alt_m`, `temp_c`, `batt_v`, coordinates) without risking desynchronization when an uplink packet is lost.
- **Scope & Deliverables:**
  1. **Confirmed-History Context Keying:** Key the shared predictor's dynamic context prefix off the last confirmed LoRaWAN `FCnt` ACK or Reticulum `RNS.PacketReceipt` proof (tracked via a 1-byte context epoch ID). When frame $N - 1$ is confirmed delivered, both endpoints prepend frame $N - 1$ to the static schema prefix when coding frame $N$; on a missed ACK/proof, both fall back deterministically to the static schema prefix alone.
  2. **Explicit KV-Cache Slot Pinning (`llm_predictor.py`):** Add `--llm-slot` and pass `"cache_prompt": True` / `"id_slot"` in `llama.cpp` `/completion` payloads so concurrent telemetry streams never evict each other's cached schema prefix.
  3. **Benchmark & Verification:** Measure bits/byte reduction on time-series telemetry trajectories with simulated 10–20% packet loss.

### Task 5: LoRaWAN & `RNode` Regional ADR / Time-on-Air / Energy Profiler (`simulation.py`)
- **Objective:** Ground wireless benchmarks in physical radio constraints (symbol airtime, FCC dwell time, and SX1262 battery energy) rather than raw byte counts alone.
- **Scope & Deliverables:**
  1. **Regional & Modulation Presets:** Add `--lora-region` (`US915`, `EU868`), `--dr` (`DR0`–`DR4`), and Reticulum `RNode` (`SF`, `BW`, `CR`) profiles that automatically configure `max_packet_size`.
  2. **Semtech SX1262 Airtime & Energy Calculator:** Compute exact LoRa packet Time-on-Air (ms, accounting for preamble, explicit/implicit header, low-data-rate optimization, and coding rate), transmit energy ($\text{mJ}$ at $+14/+22\text{ dBm}$), and FCC 400 ms US915 dwell-time compliance flags.
  3. **Adaptive FEC Stepping:** Automatically select the maximum `fec_nsym` that fits within the remaining MTU headroom after compression.
