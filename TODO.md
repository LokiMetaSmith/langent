# Langent Project Roadmap & TODO

**Core Principle:** Every architectural hypothesis, feature, and protocol change in Langent is tracked to resolution. No feature or line of inquiry is silently dropped—ideas falsified by information theory or superseded by superior designs are explicitly documented with the empirical and theoretical rationale behind their disposition.

---

## 1. Completed Tasks

### A. Core Tooling, CLI & Packaging
- [x] **Codebase Standardization (`test_file_similarity.py`):** Renamed `test file similarity2.py` to `test_file_similarity.py` to adhere to PEP 8 module naming conventions.
- [x] **Python 3 Binary Modernization:** Migrated all pattern-matching, chunking, and framing routines to strict Python 3 `bytes` / `bytearray` operations.
- [x] **Flexible `argparse` CLI (`test_file_similarity.py`):** Replaced hardcoded Windows paths (`C:\Users\Owner\...`) with modular subcommands (`downloads`, `file`, `rabin`, `simulate`, `predict`, `xor`, `channel`, `cdc`, `benchmark`, `amortize`) and shared framing/LLM option groups (`_add_framing_args`, `_add_llm_args`).
- [x] **Standard Packaging (`pyproject.toml`):** Configured standard Python packaging exposing the `langent` console entry point and `[tool.pytest.ini_options]` `pythonpath = ["."]`.
- [x] **Automated Test Suite (`tests/`):** Built a comprehensive `pytest` suite (`test_cdc.py`, `test_embedded_parity.py`, `test_fec.py`, `test_fec_erasure.py`, `test_llm_predictor.py`, `test_protocol.py`, `test_reticulum_transport.py`, `test_similarity.py`, `test_simulation.py`, `test_xor_stream.py`) covering edge cases, bit-exact round-trip invariants, CLI invocations, and channel fault recovery.
- [x] **End-to-End Verification Script (`run_sim.sh`):** Maintained an automated end-to-end validation runner executing `pytest -v`, built-in strategy comparisons, offline n-gram/FEC simulations, and live local LLM endpoint checks.

### B. Pattern Matching, CDC & Legacy Baseline Falsification
- [x] **Hardened Rabin-Karp Matcher (`rabin_karp_matcher` & `stream_rabin_karp_matcher`):** Implemented in-memory and constant-memory chunked streaming Rabin-Karp search with rolling polynomial hashes, boundary checks for empty inputs or `len(pattern) > len(text)`, and a throughput benchmark (`benchmark`).
- [x] **Legacy Entropy-Pointer Baseline (`simulation.py` / `simulate`):** Implemented the Alice/Bob uniform-entropy pointer simulator (`EntropyStream`, `encode_transmission`, `decode_transmission`) to empirically benchmark and falsify dictionary indexing against uniform random streams.
- [x] **XOR Stream & Predictive Residual Simulator (`xor_stream.py` / `xor`):** Implemented One-Time Pad XOR simulation alongside physical RF noise divergence modeling (`--ber`) and predictive residual entropy collapse (`R = M ^ M_hat`, `--predictive`).
- [x] **Content-Defined Chunking & Shared Context Cache (`cdc.py` / `cdc`):** Implemented rolling-hash CDC (`chunk_data`, `evaluate_chunk_overlap`, `SharedContextCache`, `encode_cdc_packets`) to align entropy coder resets along shift-resilient boundaries and deduplicate shared reference blocks at zero wire cost.

### C. Entropy Coders, Predictive Models & Embedded C99 Export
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
- [x] **`llama.cpp` KV-Cache Prefix Reuse & Slot Pinning (`llm_predictor.py`):** Implemented `LlamaCppSlotConfig` (`cache_prompt: true`, `id_slot`), `KVCacheSlotManager` (slot parameter injection and HTTP slot erase on hard resets), and cache clearing in `LLMPredictiveModel.reset()` / `LLMTokenPredictiveModel.reset()`.
- [x] **Embedded C99 Static N-Gram + rANS Codec (`export_embedded.py` & `tests/test_embedded_parity.py`):** Implemented static C99 `const` lookup table compilation (`compile_ngram_c99`, `export_embedded_bundle`) with binary-search context lookup alongside a standalone, zero-allocation integer-only C99 rANS encoder/decoder (`render_rans_c99`), verified with `gcc -std=c99` parity checks.

### D. Framing, Wireless Resilience, Reticulum Transport, LoRaWAN ADR & Hutter Accounting
- [x] **Framed Binary Protocol v2 (`protocol.py`):** Implemented `Packet` serialization/deserialization with magic bytes (`LN`), protocol version, flags, sequence numbers, exact `decoded_length` termination, and CRC32 integrity checks.
- [x] **Packet-Isolated & Sliding-Window Context Carryover (`protocol.py` / `channel`):** Supported per-packet coder/model resets (`state_reset=True`) for drop isolation as well as multi-packet model carryover (`state_reset=False`) bounded by periodic keyframes (`--keyframe-interval`).
- [x] **ACK-Synchronized Rolling Context Window (`protocol.py`, `llm_predictor.py` & `tests/test_llm_predictor.py`):** Implemented `ContextCarryoverSession` (with `strict_inorder: bool = False` out-of-order ACK buffering and ordered drain on earlier commit/rollback) and `AckSynchronizedContextModel` to carry confirmed context across frames and safely roll back on missed ACKs.
- [x] **Reed-Solomon Forward Error Correction (`fec.py` / `--fec-nsym`):** Implemented pure-Python $\text{GF}(2^8)$ Reed-Solomon block coding integrated into `Packet` framing and `LossyWirelessChannel`, including automatic MTU parity reservation (`_max_frame_bytes_for_fec`) so post-FEC wire frames never exceed `--max-packet-size`.
- [x] **Cross-Packet $K$-of-$N$ Systematic Erasure Coding (`fec.py`, `protocol.py`, `test_file_similarity.py` & `tests/test_fec_erasure.py`):** Implemented Cauchy $\text{GF}(2^8)$ shard encoding/decoding (`erasure_encode_shards`, `erasure_decode_shards`, `encode_erasure_burst`, `decode_erasure_burst`) wired into `simulate_packet_transfer` and `--erasure-parity` CLI flag.
- [x] **Native Reticulum (`RNS`) Single-Hop & Proof-Synced Link Transport (`reticulum_transport.py` & `tests/test_reticulum_transport.py`):** Implemented `RNS.Packet` compact framing (`build_single_hop_frames`, `decode_single_hop_frames`, `send_reticulum_single_packet`) and `ProofSyncedLinkChannel` (`PacketReceipt` proof-triggered context synchronization with rollback on failed proofs), verified with offline loopback/mock `RNS` tests.
- [x] **2-Byte Compact LoRaWAN Framing (`--compact-lorawan`):** Implemented `FLAG_COMPACT_HEADER` (`[flags, seq]`, eliding redundant sequence and CRC fields already guaranteed by LoRaWAN MAC `FCnt` and `MIC`) paired with stream-level compress-before-fragment MTU slicing (`FLAG_STREAM_FRAGMENT`). Achieved **37.9 B/frame** (**1.1844 bits/byte**, single-packet US915 DR1 delivery within the `53 B` MTU) using `Qwen3.5-9B-Q4_K_M`.
- [x] **LoRaWAN Regional ADR Presets & SX1262 Time-on-Air / Energy Profiler (`simulation.py` & `tests/test_simulation.py`):** Implemented `US915` and `EU868` regional data-rate profiles (`LoRaWANDataRateProfile`, `get_lorawan_profile`, `--lora-region`, `--dr`), Semtech SX1262 transmit current estimation (`sx1262_tx_current_ma`), LoRa Time-on-Air calculation with automatic Low Data Rate Optimization (`compute_lora_time_on_air_ms`), and end-to-end uplink profiling (`profile_lorawan_transmission`) tracking MTU limits, FCC 400 ms dwell-time limits, and energy ($\text{mJ}$).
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

## 3. Active & Upcoming Roadmap

### Task 1: LXMF Store-and-Forward & Serial KISS Radio Adapter (`reticulum_transport.py`)
- [ ] **`LXMF.LXMessage` Payload Wrapper:** Embed self-contained predictive frames (`state_reset=True`) inside `LXMF.LXMessage` fields for intermittent multi-hop LoRa/satellite relays where both endpoints hold shared model weights or pruned n-gram tables.
- [ ] **USB Serial KISS Framing Adapter:** Bridge serialized `Packet` frames over USB serial KISS framing for benchtop RF testing between physical sub-GHz LoRa transceivers without a full Reticulum stack.

### Task 2: CLI Slot Pinning & Time-Series Telemetry Carryover Benchmark (`test_file_similarity.py`, `protocol.py`)
- [ ] **`--llm-slot` CLI Flag:** Expose `LlamaCppSlotConfig` (`id_slot` and `cache_prompt`) via `test_file_similarity.py` so concurrent telemetry streams on a shared `llama-server` never evict each other's cached schema prefix.
- [ ] **1-Byte `ctx_id` Epoch Header & Lossy Trajectory Benchmark:** Optionally track context epoch IDs in the compact header and benchmark bits/byte reduction on time-series telemetry trajectories (`alt_m`, `temp_c`, `batt_v`, GPS) under 10–20% simulated packet loss.

### Task 3: `RNode` Modulation Profiles & Adaptive FEC Stepping (`simulation.py`)
- [ ] **Reticulum `RNode` Profiles:** Add `RNode` (`SF`, `BW`, `CR`) modulation presets alongside `US915`/`EU868` LoRaWAN presets to compute airtime and energy for raw LoRa mesh links.
- [ ] **Adaptive FEC Stepping:** Automatically select the maximum `fec_nsym` that fits within the remaining MTU headroom after compression, or step `fec_nsym` up/down based on simulated SNR/PER.

### Task 4: `no_std` Rust Static N-Gram + rANS Crate & Canonical Test Vectors (`export_embedded.py`)
- [ ] **Canonical `quantize_cdf` Test Vector Suite:** Freeze deterministic tie-breaking in `quantize_cdf` and export a canonical JSON/binary test vector suite.
- [ ] **`no_std` Rust Embedded Exporter:** Complement the C99 exporter (`compile_ngram_c99` / `render_rans_c99`) with a zero-allocation `no_std` Rust crate target for STM32 / ESP32-S3 + SX1262 firmware.
