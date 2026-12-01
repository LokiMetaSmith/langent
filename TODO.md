Here is the updated `TODO.md`, recording the architectural pivot to predictive arithmetic coding and shared context caching under **Completed Tasks**, retiring the refuted uniform-entropy dictionary and raw RF noise items, and aligning the **Future Roadmap** with finite-precision predictive wireless transport:

```markdown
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

## Deprecated / Refuted Approaches
- ~~GPU/C-extension acceleration for multi-gigabyte uniform-entropy dictionary indexing~~ (Refuted by Shannon's source coding theorem: uniform random pools yield $\mathcal{O}(2^N)$ search complexity and negative compression).
- ~~Direct SDR (Software Defined Radio) raw I/Q environmental noise capture as a shared pad~~ (Refuted by physical receiver thermal/quantum divergence; RF hardware is used solely as the transport medium for compressed residual packets).

```
