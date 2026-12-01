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
- **Physical RF Noise:** Two wireless receivers—even placed side-by-side—will never capture bit-identical environmental noise due to thermal noise, microscopic hardware tolerances, spatial phase differences, and quantum effects. Their streams diverge immediately.
- **Shared True RNG:** Securely distributing a truly random stream $E$ from a central RNG to both Alice and Bob requires a channel already capable of delivering an error-free payload equal in size to the message itself (the classic **One-Time Pad** key distribution problem).

### B. The Information-Theoretic Limit of Uniform Noise
- **Incompressibility:** Truly random data has maximum Shannon entropy ($H = 1\text{ bit/bit}$) and contains zero predictable structure.
- **Negative Compression:** Searching a uniform random stream for a specific $N$-bit sequence requires an expected search space of $\mathcal{O}(2^N)$. Specifying an address inside a multi-terabyte entropy stream requires pointers larger than the matched data chunks themselves, yielding net expansion rather than compression.

### C. The XOR / One-Time Pad Equivalence
- Computing $C = M \oplus E_{\text{segment}}$ provides information-theoretic secrecy, not compression. Because $E$ cannot be compressed or predicted, the pre-shared pad must be at least as large as the total data transmitted, offering a $1:1$ size ratio with no bandwidth savings.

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

## 4. Impact on Constrained Wireless Links (LoRaWAN)

In low-power wide-area networks such as **LoRaWAN**, bottlenecks are governed by **11 to 242 byte MAC payload limits**, **400 ms FCC dwell-time caps (US915)** or **1% duty-cycle limits (EU868)**, and **milliwatt battery budgets**. Compressing a 256-byte structured telemetry payload down to ~52–86 bytes alters link performance across four dimensions:

### A. Eliminating Multi-Packet Fragmentation
At slower spreading factors, a 256-byte frame cannot travel in a single LoRaWAN MAC payload (`FRMPayload` max after the 13-byte header):

| US915 Data Rate | Spreading Factor | Max Payload | Raw (256 B) | `zlib` (~155 B) | `llm_subword` (~86 B) | `llm_subword` + Schema (~52 B) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DR0** | SF10 / 125 kHz | 11 B | 24 packets | 15 packets | 8 packets | 5 packets |
| **DR1** | SF9 / 125 kHz | 53 B | 5 packets | 3 packets | **2 packets** | **1 packet** |
| **DR2** | SF8 / 125 kHz | 125 B | 3 packets | 2 packets | **1 packet** | **1 packet** |
| **DR3** | SF7 / 125 kHz | 242 B | 2 packets | **1 packet** | **1 packet** | **1 packet** |

Collapsing a multi-packet transfer into **1 packet** provides an exponential reliability gain: on a link with a 10% packet error rate, a 5-packet raw burst succeeds $0.9^5 = 59\%$ of the time, whereas a single compressed packet succeeds **90%** of the time with zero reassembly state.

### B. Time-on-Air (ToA), Dwell Time, and Battery Life
- **FCC US915 400 ms Dwell-Time Limit:** On US915 SF9/SF10, packets exceeding ~53 bytes violate the 400 ms single-channel dwell limit at low data rates, forcing either a faster spreading factor (sacrificing link margin and range) or multi-packet fragmentation. Keeping the wire payload near ~50 bytes allows staying at **SF9** in a single transmission.
- **Radio Energy Budget:** Transmit current (~120 mA at +20 dBm on an SX1262) dominates node power draw. Reducing airtime from ~1.4 s down to ~0.45 s cuts RF energy per message by **~3×**.

### C. Hardware Asymmetry & Deterministic Parity
Because encoder and decoder must compute **bit-exact identical CDFs**, model footprint dictates deployment tier:
- **Constrained End Nodes (STM32 / ESP32-S3):** Microcontrollers cannot run a multi-billion parameter LLM locally, but easily store a pruned n-gram model (`ngram_pruned_m2`, ~5.2 KB in Flash/SRAM) and execute rANS/arithmetic coding in microseconds.
- **Gateway-to-Cloud / Backhaul / Base-Station Links:** Where both endpoints have local compute (e.g., LoRa gateways relaying over satellite/cellular backhaul, or base stations running identical quantized weights), `LLMTokenPredictiveModel` achieves immediate first-packet break-even (`BE = 1`) without pre-transferring a corpus.
- **Strict Determinism:** Both endpoints must share identical model weights, quantization, context window, and `temperature=0` logprob extraction; any divergence in candidate ordering shifts the integer CDF and corrupts subsequent symbols.

### D. Packet Loss Isolation & Schema Priming
- **Per-Packet Reset (`state_reset=True`):** Langent resets model history at packet boundaries and validates CRC32 before decoding so dropping one packet never desynchronizes downstream packets.
- **Zero-Wire Schema Priming (`--llm-system-prompt`):** Resetting on a ~50-byte LoRaWAN packet normally incurs cold-start entropy on the opening bytes of every packet. Provisioning a static schema prefix out-of-band eliminates that cold-start overhead without spending air time.

---

## 5. Repository Structure

- `protocol.py` — Core framing, interval/rANS coding, subword token stream support (`FLAG_TOKEN_STREAM`), and encoder-decoder state synchronization.
- `cdc.py` — Content-defined chunking for independent block framing and packet-loss isolation.
- `llm_predictor.py` — Deterministic network-port LLM adapter (`LLMPredictiveModel` and `LLMTokenPredictiveModel`) converting next-token logprobs into fixed-point integer CDFs.
- `xor_stream.py` — Baseline residual/XOR stream primitives and experimental bitwise comparison utilities.
- `simulation.py` — End-to-end simulation harness measuring bits-per-byte compression, compute latency, and total system footprint (compressed payload + model size).
- `test_file_similarity.py` / `test file similarity2.py` — CLI toolkit and experiments measuring structural overlap, channel resilience, and Hutter amortization.
- `tests/` — Unit and integration test suite (`test_cdc.py`, `test_llm_predictor.py`, `test_protocol.py`, `test_similarity.py`, `test_simulation.py`, `test_xor_stream.py`).

---

## 6. Quickstart CLI Usage

Run the automated test suite:
```bash
pytest -v
```

### Predictive CDC Transmission (`predict`)
Compress a file across content-defined chunks using an Order-4 sparse n-gram model and compare against the legacy uniform-entropy pointer baseline:
```bash
python3 test_file_similarity.py predict -t README.md --model ngram --coder rans --compare-legacy
```

Use a local LLM server (`llama.cpp` `/completion` or OpenAI-compatible `/v1/completions`) with subword BPE token streaming (`FLAG_TOKEN_STREAM`):
```bash
python3 test_file_similarity.py predict -t README.md --model llm --token-stream \
  --llm-host 127.0.0.1 --llm-port 8080 --llm-endpoint /completion --coder rans
```

### Lossy Wireless Channel Simulation (`channel`)
Simulate fixed-MTU packet framing with packet drops, byte corruption, Reed-Solomon FEC (`--fec-nsym`), and out-of-band schema priming (`--llm-system-prompt`):
```bash
python3 test_file_similarity.py channel -t telemetry.json --model llm --token-stream \
  --llm-host 127.0.0.1 --llm-port 8080 --llm-endpoint /completion --coder rans \
  --max-packet-size 53 --drop-rate 0.05 --corruption-rate 0.01 --fec-nsym 8 \
  --llm-system-prompt '{"node":"strat-00","seq":1000,"alt_m":24100.0,"status":"NOMINAL"}'
```

### Hutter Total-Cost Amortization (`amortize`)
Measure total system cost ($\text{Model Footprint} + \text{Cumulative Wire Bytes}$) and break-even packet counts across repeated 256-byte telemetry frames, comparing `zlib_per_message`, pruned n-grams (`ngram_pruned_m2`), and subword LLM prediction (`llm_subword`):
```bash
python3 test_file_similarity.py amortize --telemetry-frames --repeats 60 --min-count 2 \
  --include-llm --llm-host 127.0.0.1 --llm-port 8080 --llm-endpoint /completion --coder rans
```

---

## 7. Evaluation Metrics

To rigorously test the revised **time-for-bandwidth** hypothesis, benchmarks in `simulation.py` track:

1. **Effective Bits Per Byte (BPB):** Compressed payload size relative to raw input size on structured corpora.
2. **Total System Cost (Hutter Metric):** $\text{Size}(\text{Compressed Payload}) + \text{Size}(\text{Decoder + Model Weights})$ to ensure model overhead does not outweigh transmission savings.
3. **Compute-to-Bandwidth Ratio:** CPU/GPU cycles spent per kilobyte saved over constrained wireless links.
4. **State Determinism:** Zero bit-drift verification across separate encoder and decoder processes over multi-megabyte streams.

---

## License

See [LICENSE](LICENSE) for details.
