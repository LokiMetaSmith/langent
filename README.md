# Langent

**Wireless language out of entropy — trading compute time for transmission bandwidth.**

---

## Overview

**Langent** explores a fundamental question in communication systems: *Can two nodes—Alice and Bob—trade local compute time for extreme bandwidth compression by sharing an algorithmic source of state rather than transmitting redundant data across the wire?*

Originally conceived as a way to map files onto a shared stream of environmental wireless entropy, the project has evolved through theoretical critique and information-theoretic refinement into a **predictive coding protocol** powered by shared deterministic models and finite-precision entropy coding.

---

## 1. The Original Concept & Hypothesis

### Initial Premise
If Alice and Bob both have access to a shared, synchronized source of entropy $E$ (such as a shared network RNG or environmental RF noise captured via a wireless broadband receiver), Alice could theoretically avoid sending raw file payloads:

1. **Dictionary / Hash Mapping:** Alice searches the shared entropy stream $E$ for overlapping chunks of her file $F$ and transmits only compact location pointers and encoding metadata to Bob.
2. **Neural Net / XOR Stream:** Alice uses a neural network to learn an encoding stream that maps onto the shared noise via bitwise $\oplus$ (XOR) operations, allowing Bob to recover the message using his identical copy of $E$.

### Core Hypothesis
> *This is a viable transmission strategy that allows a sender and receiver to systematically trade local compute time for transmission space (bandwidth).*

---

## 2. Theoretical Critique & Why Raw Entropy Fails

Testing this hypothesis against Shannon's source coding theorem and physical layer constraints exposes three fundamental bottlenecks in the original design:

### A. The "Perfect Copy" & Synchronization Problem
* **Physical RF Noise:** Two wireless receivers—even placed side-by-side—will never capture bit-identical environmental noise due to thermal noise, microscopic hardware tolerances, spatial phase differences, and quantum effects. Their streams diverge immediately.
* **Shared True RNG:** Securely distributing a truly random stream $E$ from a central RNG to both Alice and Bob requires a channel already capable of delivering an error-free payload equal in size to the message itself (the classic **One-Time Pad** key distribution problem).

### B. The Information-Theoretic Limit of Uniform Noise
* **Incompressibility:** Truly random data has maximum Shannon entropy ($H = 1\text{ bit/bit}$) and contains zero predictable structure.
* **Negative Compression:** Searching a uniform random stream for a specific $N$-bit sequence requires an expected search space of $\mathcal{O}(2^N)$. Specifying an address inside a multi-terabyte entropy stream requires pointers larger than the matched data chunks themselves, yielding net expansion rather than compression.

### C. The XOR / One-Time Pad Equivalence
* Computing $C = M \oplus E_{\text{segment}}$ provides information-theoretic secrecy, not compression. Because $E$ cannot be compressed or predicted, the pre-shared pad must be at least as large as the total data transmitted, offering a $1:1$ size ratio with no bandwidth savings.

---

## 3. The Practical Pivot: Shared Models & Predictive Coding

The core intuition behind Langent—**trading compute time for bandwidth**—*is* physically and mathematically viable when we invert what Alice and Bob share:

> **Instead of sharing incompressible random noise and hunting for accidental matches, Alice and Bob share a deterministic predictive model (or synchronized PRNG seed + online learner) and transmit only the residual surprise.**

This reframes Langent around modern neural compression (inspired by Shannon's guessing game, arithmetic coding, and Asymmetric Numeral Systems):

| Dimension | Original Premise (Raw Entropy) | Practical Architecture (Predictive Coding) |
| :--- | :--- | :--- |
| **Shared State** | Environmental RF noise or true RNG stream. | Synchronized neural predictor / deterministic PRNG seed. |
| **Target Data** | Arbitrary bytes indexed via hash collisions. | Structured data (code, text, telemetry, protocol packets). |
| **Coding Mechanism** | Dictionary offset pointers or raw $\oplus$ stream. | **Renormalized Arithmetic Coding** or **rANS** over $[0, 1]$. |
| **Transmitted Payload** | Memory offsets or full-width ciphertext. | Only the precision bits needed to resolve prediction error ($-\log_2 P_{\text{model}}$). |
| **Wireless Resilience** | Single bit mismatch corrupts stream alignment. | Content-defined chunks (`cdc.py`) + framing + FEC. |

### How the Revised Protocol Works

1. **Synchronized Initialization:** Alice and Bob initialize identical instances of a compact, quantized predictive model (using pre-shared weights or a shared deterministic PRNG seed) using fixed-point integer arithmetic so hardware rounding never causes state drift.
2. **Probability Interval Mapping:** For each symbol or token, both models output an identical probability distribution over the unit interval $[0, 1]$.
3. **Finite-Precision Entropy Coding:** Instead of raw XOR or infinite-precision floats, the encoder uses **renormalized arithmetic coding** or **range Asymmetric Numeral Systems (rANS)** to emit only the minimum bits required to pinpoint the true symbol inside the model's predicted distribution.
4. **Deterministic Online Adaptation (Optional):** After encoding/decoding each token, both Alice and Bob execute an identical deterministic weight update step, allowing the shared model to adapt to domain-specific streams mid-transmission without sending model updates over the air.
5. **Chunk Framing (`cdc.py`):** Content-defined chunking segments payloads into independent blocks with explicit length/EOF headers and error correction, preventing wireless packet loss from desynchronizing the entire session.

---

## 4. Repository Structure

* `protocol.py` — Core framing, interval/rANS coding, and encoder-decoder state synchronization.
* `cdc.py` — Content-defined chunking for independent block framing and packet-loss isolation.
* `xor_stream.py` — Baseline residual/XOR stream primitives and experimental bitwise comparison utilities.
* `simulation.py` — End-to-end simulation harness measuring bits-per-byte compression, compute latency, and total system footprint (compressed payload + model size).
* `test_file_similarity.py` / `test file similarity2.py` — Experiments measuring structural overlap and delta predictability across files.
* `tests/` — Unit and integration test suite (`test_cdc.py`, `test_protocol.py`, `test_similarity.py`, `test_simulation.py`, `test_xor_stream.py`).

---

## 5. Evaluation Metrics

To rigorously test the revised **time-for-bandwidth** hypothesis, benchmarks in `simulation.py` track:

1. **Effective Bits Per Byte (BPB):** Compressed payload size relative to raw input size on structured corpora.
2. **Total System Cost (Hutter Metric):** $\text{Size}(\text{Compressed Payload}) + \text{Size}(\text{Decoder + Model Weights})$ to ensure model overhead does not outweigh transmission savings.
3. **Compute-to-Bandwidth Ratio:** CPU/GPU cycles spent per kilobyte saved over constrained wireless links.
4. **State Determinism:** Zero bit-drift verification across separate encoder and decoder processes over multi-megabyte streams.

---

## License

See [LICENSE](LICENSE) for details.
