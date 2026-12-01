# Langent Project Roadmap & TODO

## Completed Tasks
- [x] Rename `test file similarity2.py` to `test_file_similarity.py` (adheres to PEP 8 snake_case conventions).
- [x] Modernize code to Python 3 with strict binary mode (`bytes`) support.
- [x] Replace hardcoded paths (`C:\Users\Owner\...`) with flexible `argparse` CLI subcommands (`downloads`, `file`, `rabin`).
- [x] Harden Rabin-Karp pattern matcher for arbitrary binary streams and handle edge cases (empty strings/patterns, pattern > text).
- [x] Implement comprehensive unit and integration test suite using `pytest` across all core modules.
- [x] Implement legacy Entropy Transmission Simulation (`simulation.py`) with `simulate` CLI command to empirically benchmark (and falsify) uniform-entropy pointer compression.
- [x] Implement constant-memory streaming Rabin-Karp search (`stream_rabin_karp_matcher` and `--stream` flag) for large captures.
- [x] Implement standard packaging with `pyproject.toml` providing the `langent` console executable.
- [x] Add speed and collision benchmark CLI subcommand (`benchmark`).
- [x] Implement XOR Stream Cipher and Environmental Noise Divergence Simulator (`xor_stream.py` and `xor` CLI subcommand) demonstrating physical RF noise divergence vs. predictive residual entropy collapse (`--predictive`).
- [x] Upgrade `protocol.py` (v2) with a finite-precision 32-bit integer `ArithmeticEncoder`/`ArithmeticDecoder` (Rissanen–Pasco renormalization), pluggable `PredictiveModel` interface, `AdaptiveByteModel`, and per-packet `state_reset` isolation over lossy wireless links.
- [x] Upgrade `cdc.py` with `SharedContextCache` and `encode_cdc_packets` to align arithmetic coder resets along shift-resilient content-defined boundaries and deduplicate shared structured history.
- [x] Add `OnlineContextModel` (deterministic Order-1 Markov predictor with zero-weight-transfer online adaptation), `run_predictive_simulation`, `compare_transmission_strategies`, and the `predict` CLI subcommand.
- [x] Revise `README.md` to document the information-theoretic critique of uniform-entropy indexing and specify the predictive arithmetic coding architecture.

## Future Roadmap & Architectural Enhancements
- [ ] **rANS (Range Asymmetric Numeral Systems) Backend:** Add an integer-state rANS coder alongside `ArithmeticEncoder`/`ArithmeticDecoder` in `protocol.py` for higher-throughput encoding/decoding on constrained hardware.
- [ ] **Quantized Neural / Small LM Predictor Plugin:** Implement a deterministic, fixed-point quantized neural predictor (e.g., byte-level RNN or compact transformer) conforming to `PredictiveModel` with bit-exact integer CDF output across CPU/GPU architectures.
- [ ] **Forward Error Correction (FEC):** Add Reed-Solomon or LDPC block coding to `protocol.py` / `LossyWirelessChannel` so minor RF bit corruptions are repaired before CRC32 validation rather than dropping the entire packet.
- [ ] **Hutter-Style Total Footprint Accounting:** Extend `compare_transmission_strategies` in `simulation.py` to report total amortized system cost (`compressed_wire_bytes + serialized_model_bytes`) across multi-message sessions.
- [ ] **Sliding-Window Cross-Packet Context Synchronization:** Support optional multi-packet model state carryover (`state_reset=False`) paired with ACK/NACK retransmission framing when operating over semi-reliable links.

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
