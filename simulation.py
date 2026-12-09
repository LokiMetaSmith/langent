"""
simulation.py - Transmission Strategy Benchmark & Simulation Suite for Langent.

Provides side-by-side empirical evaluation of:
1. Legacy Entropy-Pointer Encoding: Alice and Bob share a uniform PRNG/noise pool
   and attempt offset/length dictionary matching (demonstrating negative compression).
2. Predictive Arithmetic Coding (CDC + 32-bit Integer Arithmetic / rANS Coder): Alice
   and Bob share a deterministic predictive model (with optional pruned base-prior
   pre-warming and on-the-fly online adaptation) and transmit only residual surprise
   bits over a framed wireless link.
3. Hutter Total-Cost Amortization Benchmark: Tracks upfront model parameter footprint
   plus cumulative framed wire bytes across multi-message sessions.
"""

import os
import random
import struct
import time
import zlib
import math
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

from cdc import SharedContextCache, encode_cdc_packets
from protocol import (
    AdaptiveByteModel,
    BasePredictiveModel,
    CODER_ARITHMETIC,
    CODERS,
    DEFAULT_MAX_PACKET_SIZE,
    DEFAULT_MAX_TOTAL,
    DEFAULT_STEP_WEIGHT,
    DEFAULT_VOCAB_SIZE,
    LossyWirelessChannel,
    Packet,
    PredictiveModel,
    TokenPredictiveModel,
    decode_packet_payload,
    fragment_payload,
)


# ---------------------------------------------------------------------------
# 1. Legacy Uniform-Entropy Pointer Baseline (Preserved for Empirical Contrast)
# ---------------------------------------------------------------------------


def generate_prng_entropy(seed: int, size: int) -> bytes:
    """
    Generate deterministic pseudo-random entropy bytes from an integer seed.
    Compatible with Python 3.8+ via getrandbits fallback if randbytes is absent.
    """
    rng = random.Random(seed)
    if hasattr(rng, "randbytes"):
        return rng.randbytes(size)
    return rng.getrandbits(size * 8).to_bytes(size, "big")


class EntropyStream:
    """
    Provides random access over an entropy buffer or binary stream.
    """

    def __init__(self, data: bytes):
        self.data = data
        self.size = len(data)

    @classmethod
    def from_seed(cls, seed: int, size: int) -> "EntropyStream":
        return cls(generate_prng_entropy(seed, size))

    @classmethod
    def from_file(cls, path: str, max_bytes: Optional[int] = None) -> "EntropyStream":
        with open(path, "rb") as f:
            if max_bytes is not None:
                content = f.read(max_bytes)
            else:
                content = f.read()
        return cls(content)

    def slice(self, offset: int, length: int) -> bytes:
        if offset < 0 or offset + length > self.size:
            raise IndexError("Entropy slice out of bounds")
        return self.data[offset : offset + length]


class Token:
    """
    Transmission token sent across the wire in the legacy pointer scheme.
    Can either be an entropy reference (offset, length) or a literal byte sequence.
    """

    TAG_POINTER = 0
    TAG_LITERAL = 1

    def __init__(
        self,
        tag: int,
        offset: int = 0,
        length: int = 0,
        literal_bytes: bytes = b"",
    ):
        self.tag = tag
        self.offset = offset
        self.length = length
        self.literal_bytes = literal_bytes

    def wire_size(self) -> int:
        """
        Calculates the wire size in bytes.
        Pointer format:
          1 byte tag (0) + 4 bytes offset (uint32) + 2 bytes length (uint16) = 7 bytes.
        Literal format:
          1 byte tag (1) + 2 bytes length (uint16) + N literal payload bytes = 3 + N bytes.
        """
        if self.tag == self.TAG_POINTER:
            return 7
        return 3 + len(self.literal_bytes)

    def pack(self) -> bytes:
        """Serialize token into binary format for transmission."""
        if self.tag == self.TAG_POINTER:
            return struct.pack(">B I H", self.TAG_POINTER, self.offset, self.length)
        lit_len = len(self.literal_bytes)
        return struct.pack(f">B H {lit_len}s", self.TAG_LITERAL, lit_len, self.literal_bytes)

    @classmethod
    def unpack_from(cls, stream: BinaryIO) -> Optional["Token"]:
        """Deserialize token from a binary stream."""
        tag_bytes = stream.read(1)
        if not tag_bytes:
            return None
        tag = tag_bytes[0]
        if tag == cls.TAG_POINTER:
            buf = stream.read(6)
            if len(buf) < 6:
                raise ValueError("Corrupt pointer token in stream")
            offset, length = struct.unpack(">I H", buf)
            return cls(cls.TAG_POINTER, offset=offset, length=length)
        elif tag == cls.TAG_LITERAL:
            buf = stream.read(2)
            if len(buf) < 2:
                raise ValueError("Corrupt literal token header in stream")
            (lit_len,) = struct.unpack(">H", buf)
            lit_data = stream.read(lit_len)
            if len(lit_data) < lit_len:
                raise ValueError("Corrupt literal token body in stream")
            return cls(cls.TAG_LITERAL, literal_bytes=lit_data)
        raise ValueError(f"Unknown token tag: {tag}")

    def __repr__(self) -> str:
        if self.tag == self.TAG_POINTER:
            return f"Pointer(offset={self.offset}, len={self.length})"
        return f"Literal(len={len(self.literal_bytes)})"


def build_entropy_index(
    entropy: bytes, chunk_len: int = 4, step: int = 1
) -> Dict[bytes, List[int]]:
    """
    Builds a quick lookup index mapping k-byte substrings to their starting offsets in entropy.
    """
    index: Dict[bytes, List[int]] = {}
    n = len(entropy)
    for i in range(0, n - chunk_len + 1, step):
        key = entropy[i : i + chunk_len]
        if key not in index:
            index[key] = []
        index[key].append(i)
    return index


def encode_transmission(
    data: bytes,
    entropy: EntropyStream,
    min_match_len: int = 8,
    max_match_len: int = 65535,
    entropy_index: Optional[Dict[bytes, List[int]]] = None,
    index_prefix_len: int = 4,
) -> List[Token]:
    """
    Alice encodes data against shared entropy into a list of Tokens.
    Uses index-assisted greedy longest match search.
    """
    if entropy_index is None and len(entropy.data) > 0 and index_prefix_len <= len(entropy.data):
        entropy_index = build_entropy_index(entropy.data, chunk_len=index_prefix_len)

    tokens: List[Token] = []
    i = 0
    data_len = len(data)
    pending_literals = bytearray()

    def flush_literals() -> None:
        nonlocal pending_literals
        if pending_literals:
            max_lit_len = 65535
            for start in range(0, len(pending_literals), max_lit_len):
                chunk = bytes(pending_literals[start : start + max_lit_len])
                tokens.append(Token(Token.TAG_LITERAL, literal_bytes=chunk))
            pending_literals = bytearray()

    while i < data_len:
        best_offset = -1
        best_len = 0

        if entropy_index and (i + index_prefix_len <= data_len):
            prefix = data[i : i + index_prefix_len]
            candidate_offsets = entropy_index.get(prefix, [])

            for off in candidate_offsets:
                max_possible = min(data_len - i, entropy.size - off, max_match_len)
                match_len = 0
                while (
                    match_len < max_possible
                    and data[i + match_len] == entropy.data[off + match_len]
                ):
                    match_len += 1

                if match_len > best_len:
                    best_len = match_len
                    best_offset = off
                    if best_len >= max_match_len:
                        break

        if best_len >= min_match_len:
            flush_literals()
            tokens.append(Token(Token.TAG_POINTER, offset=best_offset, length=best_len))
            i += best_len
        else:
            pending_literals.append(data[i])
            i += 1

    flush_literals()
    return tokens


def decode_transmission(tokens: List[Token], entropy: EntropyStream) -> bytes:
    """
    Bob decodes tokens back into original data using shared entropy.
    """
    out = bytearray()
    for token in tokens:
        if token.tag == Token.TAG_POINTER:
            out.extend(entropy.slice(token.offset, token.length))
        elif token.tag == Token.TAG_LITERAL:
            out.extend(token.literal_bytes)
        else:
            raise ValueError(f"Unknown token tag {token.tag}")
    return bytes(out)


def run_simulation(
    payload: bytes,
    entropy: EntropyStream,
    min_match_len: int = 8,
) -> Dict[str, Union[int, float, bool]]:
    """
    Executes the legacy uniform-entropy pointer simulation between Alice and Bob,
    returning performance and compression metrics.
    """
    start_time = time.perf_counter()
    tokens = encode_transmission(payload, entropy, min_match_len=min_match_len)
    encode_time = time.perf_counter() - start_time

    decode_start = time.perf_counter()
    reconstructed = decode_transmission(tokens, entropy)
    decode_time = time.perf_counter() - decode_start

    is_verified = reconstructed == payload
    raw_size = len(payload)
    wire_size = sum(token.wire_size() for token in tokens)

    pointer_tokens = [t for t in tokens if t.tag == Token.TAG_POINTER]
    literal_tokens = [t for t in tokens if t.tag == Token.TAG_LITERAL]

    pointer_covered_bytes = sum(t.length for t in pointer_tokens)
    literal_covered_bytes = sum(len(t.literal_bytes) for t in literal_tokens)

    compression_ratio = wire_size / raw_size if raw_size > 0 else 1.0

    return {
        "verified": is_verified,
        "raw_size": raw_size,
        "wire_size": wire_size,
        "compression_ratio": round(compression_ratio, 4),
        "pointer_tokens_count": len(pointer_tokens),
        "literal_tokens_count": len(literal_tokens),
        "pointer_covered_bytes": pointer_covered_bytes,
        "literal_covered_bytes": literal_covered_bytes,
        "entropy_pool_size": entropy.size,
        "encode_time_sec": round(encode_time, 4),
        "decode_time_sec": round(decode_time, 4),
    }


# ---------------------------------------------------------------------------
# 2. Predictive Arithmetic Coding & Online Adaptation Simulation
# ---------------------------------------------------------------------------


class OnlineContextModel(BasePredictiveModel):
    """
    Deterministic Order-1 Markov byte predictor with Laplace smoothing,
    optional shared base-prior pre-warming, and online adaptation.

    When initialized via `OnlineContextModel.from_corpus(corpus)`, `reset()`
    restores the shared pre-warmed transition table rather than wiping back
    to a flat uniform prior—eliminating cold-start warmup on small MTU packets.
    """

    def __init__(
        self,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        step_weight: int = DEFAULT_STEP_WEIGHT,
        max_total: int = DEFAULT_MAX_TOTAL,
        base_table: Optional[List[List[int]]] = None,
        max_row_total: Optional[int] = None,
    ):
        # `max_row_total` is the pre-refactor name for `max_total` (kept for compatibility).
        if max_row_total is not None:
            max_total = max_row_total
        super().__init__(vocab_size=vocab_size, step_weight=step_weight, max_total=max_total)
        self._prev_symbol: int = 0

        if base_table is not None:
            self._base_table: List[List[int]] = [row[:] for row in base_table]
        else:
            self._base_table = [[1] * self._vocab_size for _ in range(self._vocab_size)]

        self._table: List[List[int]] = [row[:] for row in self._base_table]
        self._row_totals: List[int] = [sum(row) for row in self._table]

    @classmethod
    def from_corpus(
        cls,
        corpus: bytes,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        step_weight: int = DEFAULT_STEP_WEIGHT,
        prior_weight: int = 4,
        max_total: int = DEFAULT_MAX_TOTAL,
    ) -> "OnlineContextModel":
        """
        Pre-warm a deterministic Order-1 transition prior from a shared corpus.
        Both sender and receiver can construct identical models from a shared
        reference corpus (or deterministic seed generator) with zero wire overhead.
        """
        warmed = cls(
            vocab_size=vocab_size,
            step_weight=prior_weight,
            max_total=max_total,
        )
        for b in corpus:
            warmed.observe(b)

        return cls(
            vocab_size=vocab_size,
            step_weight=step_weight,
            max_total=max_total,
            base_table=warmed._table,
        )

    def model_footprint_bytes(self) -> int:
        """
        Serialized parameter footprint (256x256 uint16 table = 131,072 bytes;
        0 bytes when initialized online from a flat prior).
        """
        return self._vocab_size * self._vocab_size * 2

    def get_cdf(self) -> List[int]:
        return self._freqs_to_cdf(self._table[self._prev_symbol])

    def observe(self, symbol: int) -> None:
        ctx = self._prev_symbol
        self._table[ctx][symbol] += self._step_weight
        self._row_totals[ctx] += self._step_weight

        if self._row_totals[ctx] >= self._max_total:
            new_total = 0
            row = self._table[ctx]
            for i in range(self._vocab_size):
                row[i] = max(1, row[i] >> 1)
                new_total += row[i]
            self._row_totals[ctx] = new_total

        self._prev_symbol = symbol

    def reset(self) -> None:
        """Restore context cursor and shared base prior for packet-isolated coding."""
        self._prev_symbol = 0
        for ctx in range(self._vocab_size):
            self._table[ctx] = self._base_table[ctx][:]
            self._row_totals[ctx] = sum(self._table[ctx])


class NGramContextModel(BasePredictiveModel):
    """
    Deterministic Variable-Order (up to `order`-byte context) sparse predictor
    with integer-only backoff blending and shared base-prior support.

    Captures multi-byte words, syntax tokens, and telemetry field names while
    guaranteeing bit-exact integer CDFs across CPU/GPU platforms.
    """

    def __init__(
        self,
        order: int = 4,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        step_weight: int = DEFAULT_STEP_WEIGHT * 2,
        max_total: int = DEFAULT_MAX_TOTAL >> 1,
        base_contexts: Optional[Dict[bytes, Dict[int, int]]] = None,
    ):
        super().__init__(vocab_size=vocab_size, step_weight=step_weight, max_total=max_total)
        self._order = max(1, order)
        self._history = bytearray()

        self._base_contexts: Dict[bytes, Dict[int, int]] = (
            {k: dict(v) for k, v in base_contexts.items()}
            if base_contexts is not None
            else {}
        )
        self._contexts: Dict[bytes, Dict[int, int]] = {
            k: dict(v) for k, v in self._base_contexts.items()
        }
        self._ctx_totals: Dict[bytes, int] = {
            k: sum(v.values()) for k, v in self._contexts.items()
        }

    @classmethod
    def from_corpus(
        cls,
        corpus: bytes,
        order: int = 4,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        step_weight: int = DEFAULT_STEP_WEIGHT * 2,
        prior_weight: int = 8,
        max_total: int = DEFAULT_MAX_TOTAL >> 1,
        min_count: int = 1,
    ) -> "NGramContextModel":
        """
        Pre-warm multi-order n-gram contexts from a shared reference corpus,
        optionally pruning `(context, next_byte)` transitions observed fewer than
        `min_count` times in `corpus` to shrink `model_footprint_bytes()`.
        """
        if min_count < 1:
            raise ValueError(f"min_count must be >= 1, got {min_count}")

        warmed = cls(
            order=order,
            vocab_size=vocab_size,
            step_weight=prior_weight,
            max_total=max_total,
        )
        raw_hits: Dict[bytes, Dict[int, int]] = {}
        hist = bytearray()
        for b in corpus:
            if min_count > 1:
                max_k = min(warmed._order, len(hist))
                for k in range(1, max_k + 1):
                    ctx = bytes(hist[-k:])
                    bucket = raw_hits.setdefault(ctx, {})
                    bucket[b] = bucket.get(b, 0) + 1
                hist.append(b)
                if len(hist) > warmed._order:
                    del hist[0]
            warmed.observe(b)

        base_contexts = warmed._contexts
        if min_count > 1:
            pruned: Dict[bytes, Dict[int, int]] = {}
            for ctx, counts in base_contexts.items():
                hits_bucket = raw_hits.get(ctx, {})
                kept = {
                    sym: cnt
                    for sym, cnt in counts.items()
                    if hits_bucket.get(sym, 0) >= min_count
                }
                if kept:
                    pruned[ctx] = kept
            base_contexts = pruned

        return cls(
            order=order,
            vocab_size=vocab_size,
            step_weight=step_weight,
            max_total=max_total,
            base_contexts=base_contexts,
        )

    def prune(self, min_weight: int) -> int:
        """
        In-place remove static base-prior transitions whose stored weight is below
        `min_weight`. Returns the number of pruned `(context, symbol)` entries.
        """
        if min_weight <= 1:
            return 0
        removed = 0
        for ctx in list(self._base_contexts.keys()):
            counts = self._base_contexts[ctx]
            before = len(counts)
            kept = {s: w for s, w in counts.items() if w >= min_weight}
            removed += before - len(kept)
            if kept:
                self._base_contexts[ctx] = kept
            else:
                del self._base_contexts[ctx]
        self.reset()
        return removed

    def model_footprint_bytes(self) -> int:
        """Approximate serialized footprint of sparse context entries (6 bytes/entry)."""
        entries = sum(len(counts) for counts in self._base_contexts.values())
        return entries * 6

    def _active_freqs(self) -> List[int]:
        """Blend longest matching context (orders `order`..1) with uniform Laplace floor."""
        freqs = [1] * self._vocab_size
        total = self._vocab_size

        hist_bytes = bytes(self._history)
        max_k = min(self._order, len(hist_bytes))
        for k in range(max_k, 0, -1):
            ctx = hist_bytes[-k:]
            counts = self._contexts.get(ctx)
            if counts:
                ctx_tot = self._ctx_totals[ctx]
                avail = self._max_total - total
                if avail <= 0:
                    break
                scale = min(1 << k, max(1, avail // max(1, ctx_tot)))
                for sym, cnt in counts.items():
                    added = cnt * scale
                    freqs[sym] += added
                    total += added
                break

        return freqs

    def get_cdf(self) -> List[int]:
        return self._freqs_to_cdf(self._active_freqs())

    def observe(self, symbol: int) -> None:
        hist_bytes = bytes(self._history)
        max_k = min(self._order, len(hist_bytes))
        for k in range(1, max_k + 1):
            ctx = hist_bytes[-k:]
            counts = self._contexts.get(ctx)
            if counts is None:
                counts = {}
                self._contexts[ctx] = counts
                self._ctx_totals[ctx] = 0

            counts[symbol] = counts.get(symbol, 0) + self._step_weight
            self._ctx_totals[ctx] += self._step_weight

            if self._ctx_totals[ctx] >= self._max_total:
                new_tot = 0
                for s in list(counts.keys()):
                    halved = counts[s] >> 1
                    if halved > 0:
                        counts[s] = halved
                        new_tot += halved
                    else:
                        del counts[s]
                self._ctx_totals[ctx] = new_tot

        self._history.append(symbol)
        if len(self._history) > self._order:
            del self._history[0]

    def reset(self) -> None:
        self._history.clear()
        self._contexts = {k: dict(v) for k, v in self._base_contexts.items()}
        self._ctx_totals = {k: sum(v.values()) for k, v in self._contexts.items()}


def run_predictive_simulation(
    payload: bytes,
    use_cdc: bool = True,
    encoder_model: Optional[PredictiveModel] = None,
    decoder_model: Optional[PredictiveModel] = None,
    context_cache: Optional[SharedContextCache] = None,
    drop_rate: float = 0.0,
    corruption_rate: float = 0.0,
    seed: Optional[int] = None,
    coder: str = CODER_ARITHMETIC,
    is_token_stream: bool = False,
) -> Dict[str, Union[int, float, bool]]:
    """
    Executes an end-to-end predictive arithmetic coding transmission between Alice and Bob.

    Measures:
- `bits_per_input_byte`: Compressed payload efficiency (< 8.0 indicates net gain).
- `compression_ratio`: Compressed payload bytes / raw bytes.
- `wire_compression_ratio`: Total framed wire bytes (with headers + CRC32) / raw bytes.
- `encode_time_sec` & `decode_time_sec`: Compute time traded for bandwidth savings.
- `verified`: Exact lossless round-trip verification.
    """
    enc_model = encoder_model if encoder_model is not None else OnlineContextModel()
    dec_model = decoder_model if decoder_model is not None else OnlineContextModel()

    # 1. Encode & Frame
    enc_start = time.perf_counter()
    if use_cdc:
        packets, cdc_stats = encode_cdc_packets(
            payload,
            model=enc_model,
            context_cache=context_cache,
            coder=coder,
            is_token_stream=is_token_stream,
        )
    else:
        packets = fragment_payload(
            payload,
            max_payload_per_packet=DEFAULT_MAX_PACKET_SIZE,
            is_token_stream=is_token_stream,
            use_arithmetic_coding=True,
            model=enc_model,
            reset_model_per_packet=True,
            coder=coder,
        )
        cdc_stats = {"total_chunks": len(packets), "cache_hits": 0, "encoded_chunks": len(packets)}

    wire_frames = [pkt.serialize() for pkt in packets]
    encode_time = time.perf_counter() - enc_start

    # 2. Transmit over lossy wireless channel
    channel = LossyWirelessChannel(
        drop_rate=drop_rate, corruption_rate=corruption_rate, seed=seed
    )
    delivered_frames, channel_stats = channel.transmit(wire_frames)

    # 3. Validate CRC32 & Decode
    dec_start = time.perf_counter()
    valid_packets: List[Packet] = []
    crc_errors = 0
    for frame in delivered_frames:
        try:
            valid_packets.append(Packet.deserialize(frame))
        except ValueError:
            crc_errors += 1

    reconstructed = b""
    verified = False
    try:
        decoded_parts: List[bytes] = []
        sorted_pkts = sorted(valid_packets, key=lambda p: p.seq_num)
        for i, pkt in enumerate(sorted_pkts):
            if pkt.seq_num != i:
                raise ValueError(f"Missing packet #{i}")
            if not pkt.is_arithmetic_coded and context_cache is not None:
                cached = context_cache.get(pkt.payload.hex())
                if cached is None:
                    raise ValueError("Missing digest in SharedContextCache")
                decoded_parts.append(cached)
            else:
                decoded_parts.append(decode_packet_payload(pkt, model=dec_model))

        reconstructed = b"".join(decoded_parts)
        verified = len(valid_packets) == len(packets) and reconstructed == payload
    except ValueError:
        verified = False
    decode_time = time.perf_counter() - dec_start

    raw_size = len(payload)
    compressed_payload_bytes = sum(len(p.payload) for p in packets)
    total_wire_bytes = sum(len(f) for f in wire_frames)

    compression_ratio = (compressed_payload_bytes / raw_size) if raw_size > 0 else 1.0
    wire_compression_ratio = (total_wire_bytes / raw_size) if raw_size > 0 else 1.0
    bits_per_input_byte = (compressed_payload_bytes * 8.0 / raw_size) if raw_size > 0 else 0.0

    return {
        "verified": verified,
        "raw_size": raw_size,
        "compressed_payload_bytes": compressed_payload_bytes,
        "total_wire_bytes": total_wire_bytes,
        "compression_ratio": round(compression_ratio, 4),
        "wire_compression_ratio": round(wire_compression_ratio, 4),
        "bits_per_input_byte": round(bits_per_input_byte, 4),
        "total_packets": len(packets),
        "cache_hits": cdc_stats["cache_hits"],
        "packets_dropped": channel_stats["dropped"],
        "crc_errors": crc_errors,
        "encode_time_sec": round(encode_time, 4),
        "decode_time_sec": round(decode_time, 4),
    }


def compare_transmission_strategies(
    payload: bytes,
    entropy_seed: int = 42,
    entropy_pool_size: int = 65536,
    prior_corpus: Optional[bytes] = None,
) -> Dict[str, Dict[str, Union[int, float, bool]]]:
    """
    Runs both the legacy uniform-entropy pointer scheme and the predictive arithmetic
    coding scheme on `payload` to quantify the time-for-bandwidth tradeoff.
    """
    entropy_stream = EntropyStream.from_seed(entropy_seed, entropy_pool_size)
    legacy_metrics = run_simulation(payload, entropy_stream)

    if prior_corpus:
        enc_model: PredictiveModel = NGramContextModel.from_corpus(prior_corpus)
        dec_model: PredictiveModel = NGramContextModel.from_corpus(prior_corpus)
    else:
        enc_model = NGramContextModel()
        dec_model = NGramContextModel()

    predictive_metrics = run_predictive_simulation(
        payload,
        use_cdc=True,
        encoder_model=enc_model,
        decoder_model=dec_model,
    )

    return {
        "legacy_entropy_pointers": legacy_metrics,
        "predictive_arithmetic_cdc": predictive_metrics,
    }


# ---------------------------------------------------------------------------
# 3. Hutter Total-Cost Amortization Benchmark
# ---------------------------------------------------------------------------


def _first_sustained_breakeven(
    strategy_costs: Sequence[int], baseline_costs: Sequence[int]
) -> Optional[int]:
    """
    Return the 1-based message index N* from which `strategy_costs[i] <= baseline_costs[i]`
    holds for all remaining messages i >= N* - 1, or None if never achieved.
    """
    n = len(strategy_costs)
    for start in range(n):
        if all(strategy_costs[j] <= baseline_costs[j] for j in range(start, n)):
            return start + 1
    return None


def benchmark_hutter_amortization(
    messages: Sequence[bytes],
    prior_corpus: Optional[bytes] = None,
    coder: str = CODER_ARITHMETIC,
    use_cdc: bool = False,
    max_packet_size: int = DEFAULT_MAX_PACKET_SIZE,
    reset_model_per_packet: bool = True,
    keyframe_interval: int = 0,
    min_count: int = 1,
    extra_models: Optional[
        Sequence[Tuple[str, Union[PredictiveModel, TokenPredictiveModel], Optional[int]]]
    ] = None,
    compact_lorawan: bool = False,
    compress_before_fragment: bool = False,
) -> Dict[str, object]:
    """
    Evaluate total amortized system cost (model_footprint_bytes + cumulative_wire_bytes)
    across a multi-message session (Hutter Prize accounting principle).

    Supports byte-level `PredictiveModel` and subword BPE `TokenPredictiveModel`
    (`FLAG_TOKEN_STREAM`) instances in `extra_models`, as well as 2-byte compact
    LoRaWAN framing (`compact_lorawan=True`) and compress-before-fragment MTU slicing.
    """
    if coder not in CODERS:
        raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")
    if not messages:
        raise ValueError("`messages` must contain at least one byte payload")

    strategies: List[Tuple[str, Optional[Union[PredictiveModel, TokenPredictiveModel]], int]] = [
        ("raw_framed", None, 0),
        ("zlib_per_message", None, 0),
        ("ngram_zero_prior", NGramContextModel(), 0),
    ]

    if prior_corpus:
        warm_ngram = NGramContextModel.from_corpus(prior_corpus, min_count=1)
        strategies.append(("ngram_prewarmed", warm_ngram, warm_ngram.model_footprint_bytes()))

        if min_count > 1:
            pruned_ngram = NGramContextModel.from_corpus(prior_corpus, min_count=min_count)
            strategies.append(
                (
                    f"ngram_pruned_m{min_count}",
                    pruned_ngram,
                    pruned_ngram.model_footprint_bytes(),
                )
            )

        warm_ctx = OnlineContextModel.from_corpus(prior_corpus)
        strategies.append(("context_prewarmed", warm_ctx, warm_ctx.model_footprint_bytes()))

    if extra_models:
        for name, model, override_bytes in extra_models:
            footprint = (
                override_bytes
                if override_bytes is not None
                else (
                    model.model_footprint_bytes()
                    if hasattr(model, "model_footprint_bytes")
                    else 0
                )
            )
            strategies.append((name, model, footprint))

    cum_raw: List[int] = []
    running_raw = 0
    for msg in messages:
        running_raw += len(msg)
        cum_raw.append(running_raw)
       
    use_stream_frag = compress_before_fragment or compact_lorawan
    results: Dict[str, Dict[str, object]] = {}

    for name, model, footprint in strategies:
        cum_wire: List[int] = []
        cum_total: List[int] = []
        running_wire = 0
        is_tok_stream = model is not None and hasattr(model, "get_token_table")

        for idx, msg in enumerate(messages):
            if name == "raw_framed":
                pkts = fragment_payload(
                    msg,
                    max_payload_per_packet=max_packet_size,
                    use_arithmetic_coding=False,
                    start_seq=idx * 1024,
                    compact_lorawan=compact_lorawan,
                    compress_before_fragment=use_stream_frag,
                )
            elif name == "zlib_per_message":
                compressed_msg = zlib.compress(msg, level=6)
                pkts = fragment_payload(
                    compressed_msg,
                    max_payload_per_packet=max_packet_size,
                    use_arithmetic_coding=False,
                    start_seq=idx * 1024,
                    compact_lorawan=compact_lorawan,
                    compress_before_fragment=use_stream_frag,
                )
            else:
                assert model is not None
                if use_cdc:
                    pkts, _ = encode_cdc_packets(
                        msg,
                        model=model,
                        max_size=max_packet_size,
                        start_seq=idx * 1024,
                        coder=coder,
                        is_token_stream=is_tok_stream,
                    )
                else:
                    pkts = fragment_payload(
                        msg,
                        max_payload_per_packet=max_packet_size,
                        is_token_stream=is_tok_stream,
                        use_arithmetic_coding=True,
                        model=model,
                        reset_model_per_packet=reset_model_per_packet,
                        coder=coder,
                        keyframe_interval=keyframe_interval,
                        start_seq=idx * 1024,
                        compact_lorawan=compact_lorawan,
                        compress_before_fragment=use_stream_frag,
                    )
                   
            msg_wire = sum(len(p.serialize(compact=compact_lorawan)) for p in pkts)
            running_wire += msg_wire
            cum_wire.append(running_wire)
            cum_total.append(footprint + running_wire)

        final_raw = cum_raw[-1]
        final_wire = cum_wire[-1]
        final_total = cum_total[-1]
        steady_bpb = (final_wire * 8.0 / final_raw) if final_raw > 0 else 0.0
        amortized_bpb = (final_total * 8.0 / final_raw) if final_raw > 0 else 0.0

        results[name] = {
            "model_footprint_bytes": footprint,
            "cumulative_wire_bytes": cum_wire,
            "cumulative_total_cost_bytes": cum_total,
            "final_wire_bytes": final_wire,
            "final_total_cost_bytes": final_total,
            "steady_state_bits_per_byte": round(steady_bpb, 4),
            "amortized_bits_per_byte": round(amortized_bpb, 4),
            "break_even_vs_raw": None,
            "break_even_vs_zlib": None,
        }

    raw_costs: Sequence[int] = results["raw_framed"]["cumulative_total_cost_bytes"]  # type: ignore[assignment]
    zlib_costs: Sequence[int] = results["zlib_per_message"]["cumulative_total_cost_bytes"]  # type: ignore[assignment]

    for name, metrics in results.items():
        costs: Sequence[int] = metrics["cumulative_total_cost_bytes"]  # type: ignore[assignment]
        metrics["break_even_vs_raw"] = (
            1 if name == "raw_framed" else _first_sustained_breakeven(costs, raw_costs)
        )
        metrics["break_even_vs_zlib"] = (
            1 if name == "zlib_per_message" else _first_sustained_breakeven(costs, zlib_costs)
        )

    return {
        "message_count": len(messages),
        "total_raw_bytes": cum_raw[-1],
        "cumulative_raw_bytes": cum_raw,
        "strategies": results,
    }


def benchmark_short_telemetry_frames(
    num_frames: int = 60,
    min_count: int = 2,
    coder: str = CODER_ARITHMETIC,
    extra_models: Optional[
        Sequence[Tuple[str, Union[PredictiveModel, TokenPredictiveModel], Optional[int]]]
    ] = None,
    max_packet_size: int = DEFAULT_MAX_PACKET_SIZE,
    compact_lorawan: bool = False,
    compress_before_fragment: bool = False,
) -> Dict[str, object]:
    """
    Generate realistic ~256-byte structured JSON telemetry frames and benchmark
    Hutter total-cost amortization (pruned NGram vs. unpruned NGram vs. zlib_per_message,
    plus any optional extra_models such as LLMTokenPredictiveModel).
    """
    prior_lines = [
        f'{{"node":"strat-{i % 4:02d}","seq":{1000 + i},"alt_m":{24100.0 + i * 3.5:.1f},'
        f'"temp_c":{-54.2 + (i % 7) * 0.3:.1f},"batt_v":{16.4 - (i % 5) * 0.1:.1f},'
        f'"gps_fix":3,"gnss_sats":{11 + (i % 4)},"link":"915MHz","status":"NOMINAL"}}\n'.encode(
            "utf-8"
        )
        for i in range(48)
    ]
    prior_corpus = b"".join(prior_lines)

    frames: List[bytes] = []
    for i in range(num_frames):
        rec_a = (
            f'{{"node":"strat-{i % 4:02d}","seq":{2000 + i * 2},"alt_m":{24500.0 + i * 2.1:.1f},'
            f'"temp_c":{-53.8 + (i % 6) * 0.2:.1f},"batt_v":16.2,"gps_fix":3,"gnss_sats":12,'
            f'"link":"915MHz","status":"NOMINAL"}}\n'
        )
        rec_b = (
            f'{{"node":"strat-{(i + 1) % 4:02d}","seq":{2001 + i * 2},"alt_m":{24510.5 + i * 2.1:.1f},'
            f'"temp_c":{-54.0 + (i % 6) * 0.2:.1f},"batt_v":16.1,"gps_fix":3,"gnss_sats":13,'
            f'"link":"915MHz","status":"NOMINAL"}}\n'
        )
        frames.append((rec_a + rec_b).encode("utf-8")[:256])

    return benchmark_hutter_amortization(
        frames,
        prior_corpus=prior_corpus,
        coder=coder,
        max_packet_size=max_packet_size,
        min_count=min_count,
        extra_models=extra_models,
        compact_lorawan=compact_lorawan,
        compress_before_fragment=compress_before_fragment,
    )


#Regional Presets, SX1262 ToA & Energy Profiling        
@dataclass(frozen=True)
class LoRaWANDataRateProfile:
    """Regional LoRaWAN data-rate configuration and radio parameters."""

    region: str
    dr: int
    sf: int
    bw_hz: int
    cr_denom: int  # e.g. 5 for 4/5
    max_frm_payload: int
    dwell_limit_ms: Optional[float] = None
    duty_cycle: Optional[float] = None


LORAWAN_REGIONS: Dict[str, Dict[int, LoRaWANDataRateProfile]] = {
    "US915": {
        0: LoRaWANDataRateProfile("US915", 0, 10, 125_000, 5, 11, dwell_limit_ms=400.0),
        1: LoRaWANDataRateProfile("US915", 1, 9, 125_000, 5, 53, dwell_limit_ms=400.0),
        2: LoRaWANDataRateProfile("US915", 2, 8, 125_000, 5, 125, dwell_limit_ms=400.0),
        3: LoRaWANDataRateProfile("US915", 3, 7, 125_000, 5, 242, dwell_limit_ms=400.0),
        4: LoRaWANDataRateProfile("US915", 4, 8, 500_000, 5, 242, dwell_limit_ms=400.0),
    },
    "EU868": {
        0: LoRaWANDataRateProfile("EU868", 0, 12, 125_000, 5, 51, duty_cycle=0.01),
        1: LoRaWANDataRateProfile("EU868", 1, 11, 125_000, 5, 51, duty_cycle=0.01),
        2: LoRaWANDataRateProfile("EU868", 2, 10, 125_000, 5, 51, duty_cycle=0.01),
        3: LoRaWANDataRateProfile("EU868", 3, 9, 125_000, 5, 115, duty_cycle=0.01),
        4: LoRaWANDataRateProfile("EU868", 4, 8, 125_000, 5, 242, duty_cycle=0.01),
        5: LoRaWANDataRateProfile("EU868", 5, 7, 125_000, 5, 242, duty_cycle=0.01),
    },
}


def get_lorawan_profile(region: str, dr: int) -> LoRaWANDataRateProfile:
    """Look up a validated LoRaWAN regional data-rate profile."""
    reg_key = region.strip().upper()
    if reg_key not in LORAWAN_REGIONS:
        raise ValueError(f"Unsupported LoRaWAN region '{region}'; expected one of {sorted(LORAWAN_REGIONS)}")
    dr_map = LORAWAN_REGIONS[reg_key]
    if dr not in dr_map:
        raise ValueError(f"Unsupported DR{dr} for region {reg_key}; valid DRs: {sorted(dr_map)}")
    return dr_map[dr]


def sx1262_tx_current_ma(tx_power_dbm: float) -> float:
    """
    Estimate SX1262 transmit current (mA) at 3.3 V supply from datasheet
    reference operating points (~90 mA at +14 dBm, ~118 mA at +22 dBm).
    """
    if tx_power_dbm <= 14.0:
        # Smooth sub-14 dBm scaling down from 90 mA at +14 dBm
        return max(24.0, 90.0 - (14.0 - tx_power_dbm) * 4.5)
    if tx_power_dbm >= 22.0:
        return 118.0  #
    frac = (tx_power_dbm - 14.0) / (22.0 - 14.0)
    return 90.0 + frac * (118.0 - 90.0)  #


def compute_lora_time_on_air_ms(
    payload_bytes: int,
    sf: int,
    bw_hz: int = 125_000,
    cr_denom: int = 5,
    preamble_symbols: int = 8,
    explicit_header: bool = True,
    crc_enabled: bool = True,
) -> float:
    """
    Compute LoRa packet Time-on-Air (in milliseconds) per Semtech AN1200.13
    with Low Data Rate Optimization (LDRO) enabled automatically when symbol
    duration exceeds 16 ms.
    """
    if payload_bytes < 0:
        raise ValueError("payload_bytes must be >= 0")
    if not (5 <= sf <= 12):
        raise ValueError(f"sf must be in 5..12, got {sf}")
    if bw_hz <= 0:
        raise ValueError(f"bw_hz must be > 0, got {bw_hz}")
    if cr_denom not in (5, 6, 7, 8):
        raise ValueError(f"cr_denom must be in 5..8, got {cr_denom}")

    t_sym_ms = ((1 << sf) / float(bw_hz)) * 1000.0
    ldro = 1 if t_sym_ms > 16.0 else 0
    ih = 0 if explicit_header else 1
    crc = 1 if crc_enabled else 0
    cr_index = cr_denom - 4  # 1..4 for 4/5..4/8

    numerator = (
        8 * payload_bytes
        - 4 * sf
        + 28
        + 16 * crc
        - 20 * ih
    )
    denom = 4 * (sf - 2 * ldro)
    coded_blocks = max(0, math.ceil(numerator / denom))
    n_payload = 8 + coded_blocks * (cr_index + 4)
    n_total = preamble_symbols + 4.25 + n_payload
    return round(n_total * t_sym_ms, 3)


def profile_lorawan_transmission(
    packet_sizes_bytes: List[int],
    region: str = "US915",
    dr: int = 1,
    tx_power_dbm: float = 20.0,
    supply_voltage_v: float = 3.3,
    lorawan_mac_overhead_bytes: int = 13,
) -> Dict[str, object]:
    """
    Profile one or more uplink frames against a LoRaWAN regional ADR preset
    and SX1262 transmit power budget.
    """
    profile = get_lorawan_profile(region, dr)
    i_tx_ma = sx1262_tx_current_ma(tx_power_dbm)
    power_mw = i_tx_ma * supply_voltage_v

    per_packet: List[Dict[str, object]] = []
    total_toa_ms = 0.0
    total_energy_mj = 0.0
    any_mtu_exceeded = False
    any_dwell_violation = False

    for idx, frm_len in enumerate(packet_sizes_bytes):
        mtu_ok = frm_len <= profile.max_frm_payload
        if not mtu_ok:
            any_mtu_exceeded = True
        phy_payload_len = frm_len + lorawan_mac_overhead_bytes
        toa_ms = compute_lora_time_on_air_ms(
            payload_bytes=phy_payload_len,
            sf=profile.sf,
            bw_hz=profile.bw_hz,
            cr_denom=profile.cr_denom,
        )
        dwell_ok = (
            True if profile.dwell_limit_ms is None else (toa_ms <= profile.dwell_limit_ms)
        )
        if not dwell_ok:
            any_dwell_violation = True
        energy_mj = round(power_mw * (toa_ms / 1000.0), 4)
        total_toa_ms += toa_ms
        total_energy_mj += energy_mj
        per_packet.append(
            {
                "index": idx,
                "frm_payload_bytes": frm_len,
                "phy_payload_bytes": phy_payload_len,
                "within_mtu": mtu_ok,
                "time_on_air_ms": toa_ms,
                "within_dwell_limit": dwell_ok,
                "energy_mj": energy_mj,
            }
        )

    return {
        "region": profile.region,
        "dr": profile.dr,
        "sf": profile.sf,
        "bw_hz": profile.bw_hz,
        "max_frm_payload": profile.max_frm_payload,
        "dwell_limit_ms": profile.dwell_limit_ms,
        "tx_power_dbm": tx_power_dbm,
        "tx_current_ma": round(i_tx_ma, 2),
        "packet_count": len(packet_sizes_bytes),
        "total_time_on_air_ms": round(total_toa_ms, 3),
        "total_energy_mj": round(total_energy_mj, 4),
        "any_mtu_exceeded": any_mtu_exceeded,
        "any_dwell_violation": any_dwell_violation,
        "packets": per_packet,
    }


                
def simulate_shard_chain(
    num_frames: int = 32,
    shard_id: Optional[int] = None,
    shard_count: int = 1,
    tag_bits: int = 16,
    anchor_interval: int = 16,
    reorder_window: int = 4,
    fec_nsym: int = 4,
    max_packet_size: int = 53,
    drop_rate: float = 0.0,
    corruption_rate: float = 0.0,
    universal_base_only: bool = False,
    seed: int = 42,
    base_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    shard_models: Optional[Dict[int, Union[PredictiveModel, TokenPredictiveModel]]] = None,
) -> Dict[str, object]:
    """
    Simulate per-shard hash-chained state synchronization over a lossy wireless
    channel (e.g., LoRaWAN US915 DR1 53 B MTU) and report outcome counts, wire
    frame sizes, gap recovery latency, and Hutter total system cost.
    """
    from shard_sync import ShardSyncEncoder, ShardSyncManager, canonical_serialize

    if shard_count < 1 or shard_count > 4096:
        raise ValueError(f"shard_count must be in 1..4096, got {shard_count}")

    rng = random.Random(seed)
    encoder = ShardSyncEncoder(
        tag_bits=tag_bits,
        fec_nsym=fec_nsym,
        max_packet_size=max_packet_size,
        base_model=base_model,
        shard_models=shard_models,
        universal_base_only=universal_base_only,
    )
    manager = ShardSyncManager(
        fec_nsym=fec_nsym,
        reorder_window=reorder_window,
        base_model=base_model,
        shard_models=shard_models,
    )

    wire_frames: List[bytes] = []
    total_raw_bytes = 0
    shard_updates: Dict[int, int] = {}

    for idx in range(num_frames):
        sid = shard_id if shard_id is not None else (idx % shard_count)
        count = shard_updates.get(sid, 0)
        is_anchor = count == 0 or (anchor_interval > 0 and count % anchor_interval == 0)
        rec = {"s": sid, "i": idx, "v": 100 + (idx % 10)}
        if is_anchor:
            frame, _ = encoder.encode_anchor(sid, rec)
        else:
            frame, _ = encoder.encode_delta(sid, rec)
        shard_updates[sid] = count + 1
        assert len(frame) <= max_packet_size, (
            f"Frame {idx} size {len(frame)} B exceeded max_packet_size {max_packet_size} B"
        )
        wire_frames.append(frame)
        total_raw_bytes += len(canonical_serialize(rec))

    for frame in wire_frames:
        if rng.random() < drop_rate:
            continue
        rx_frame = bytearray(frame)
        if rng.random() < corruption_rate and len(rx_frame) > 0:
            pos = rng.randrange(len(rx_frame))
            rx_frame[pos] ^= 0xFF
        manager.receive_frame(bytes(rx_frame))

    sizes = [len(f) for f in wire_frames]
    latencies = manager.stats.recovery_latencies
    base_bytes = (
        base_model.model_footprint_bytes()
        if base_model is not None and hasattr(base_model, "model_footprint_bytes")
        else 0
    )
    shard_cache_bytes = sum(
        m.model_footprint_bytes() if hasattr(m, "model_footprint_bytes") else 0
        for m in (shard_models or {}).values()
    )
    cum_wire = sum(sizes)
    total_cost = base_bytes + shard_cache_bytes + cum_wire
    amortized_bpb = (total_cost * 8.0 / total_raw_bytes) if total_raw_bytes > 0 else 0.0

    return {
        "frames_sent": len(wire_frames),
        "max_packet_size": max_packet_size,
        "wire_bytes_per_frame": {
            "min": min(sizes) if sizes else 0,
            "avg": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
            "max": max(sizes) if sizes else 0,
        },
        "outcomes": manager.stats.outcome_counts(),
        "recovery_latency": {
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "max": max(latencies) if latencies else 0,
        },
        "hutter_cost": {
            "base_model_bytes": base_bytes,
            "shard_cache_bytes": shard_cache_bytes,
            "cumulative_wire_bytes": cum_wire,
            "total_system_cost_bytes": total_cost,
            "total_raw_bytes": total_raw_bytes,
            "amortized_bits_per_byte": round(amortized_bpb, 4),
        },
    }


def simulate_urban_million_nodes(
    num_nodes: int = 1_000_000,
    num_gateways: int = 250,
    channels_per_gateway: int = 8,
    window_s: float = 60.0,
    p_emit_langent: float = 0.05,
    partial_reduce_fanin: int = 1,
    fec_nsym: int = 4,
    region: str = "US915",
    dr: int = 1,
    capture_margin_db: float = 6.0,
    shadowing_sigma_db: float = 8.0,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Evaluate theoretical performance of N = 1,000,000 LoRaWAN nodes in a dense
    urban city by combining:
      1) Exact Langent frame sizing & SX1262 ToA/energy micro-kernel
      2) Spatial gateway-cell Aloha + log-normal capture + RS FEC collision model
      3) ShardSyncManager convergence under the resulting empirical drop rate
    """
    import json as _json
    from shard_sync import (
        CMP_GT,
        ComputeRecord,
        OP_MAP_FILTER,
        SUPPRESS_NOOP,
        ShardSyncEncoder,
        encode_compute_record,
    )

    if num_nodes < 1 or num_gateways < 1 or channels_per_gateway < 1:
        raise ValueError("num_nodes, num_gateways, and channels_per_gateway must be >= 1")
    if partial_reduce_fanin < 1:
        raise ValueError("partial_reduce_fanin must be >= 1")

    rng = random.Random(seed)

    # 1. Exact packet sizing & RF profiling
    enc = ShardSyncEncoder(tag_bits=16, fec_nsym=fec_nsym, max_packet_size=53)
    rec = ComputeRecord(
        op_kind=OP_MAP_FILTER,
        flags=SUPPRESS_NOOP,
        ttl=2,
        out_shard=0,
        job_id=101,
        field_id=1,
        cmp_op=CMP_GT,
        threshold_i32=180,
        value_i32=224,
    )
    langent_frame, _ = enc.encode_delta(1, encode_compute_record(rec))
    raw_frame = _json.dumps(
        {"node": "n-000001", "job": 101, "seq": 1, "wind_gust_mps": 22.4, "temp_c": 14.2},
        separators=(",", ":"),
    ).encode("utf-8")

    rf_langent = profile_lorawan_transmission([len(langent_frame)], region=region, dr=dr)
    rf_raw = profile_lorawan_transmission([len(raw_frame)], region=region, dr=dr)

    toa_langent_s = float(rf_langent["total_time_on_air_ms"]) / 1000.0
    toa_raw_s = float(rf_raw["total_time_on_air_ms"]) / 1000.0
    energy_langent_mj = float(rf_langent["total_energy_mj"])
    energy_raw_mj = float(rf_raw["total_energy_mj"])

    nodes_per_cell = max(1, num_nodes // num_gateways)

    def _eval_cell(
        p_emit: float,
        toa_s: float,
        frame_bytes: int,
        fec_repair_bytes: int,
    ) -> Dict[str, float]:
        # Analytical offered load G per gateway-channel
        tx_count_cell = sum(1 for _ in range(nodes_per_cell) if rng.random() < p_emit)
        offered_g = (tx_count_cell * toa_s) / (window_s * channels_per_gateway)
        p_aloha = math.exp(-2.0 * offered_g)

        # Monte Carlo cell collision + capture + RS FEC
        per_chan: List[List[Tuple[float, float, float]]] = [[] for _ in range(channels_per_gateway)]
        for _ in range(tx_count_cell):
            t_start = rng.uniform(0.0, window_s)
            ch = rng.randrange(channels_per_gateway)
            pwr_dbm = -95.0 + rng.gauss(0.0, shadowing_sigma_db)
            per_chan[ch].append((t_start, t_start + toa_s, pwr_dbm))

        succeeded = 0
        fec_saved = 0
        max_repair_frac = (fec_repair_bytes / frame_bytes) if frame_bytes > 0 else 0.0

        for events in per_chan:
            events.sort(key=lambda e: e[0])
            n_ev = len(events)
            for idx in range(n_ev):
                t0, t1, pwr = events[idx]
                max_interf_pwr = -999.0
                max_overlap_frac = 0.0
                # Check neighbors whose intervals can overlap [t0, t1]
                j = idx - 1
                while j >= 0 and events[j][1] > t0:
                    ov = min(t1, events[j][1]) - max(t0, events[j][0])
                    max_overlap_frac = max(max_overlap_frac, ov / toa_s)
                    max_interf_pwr = max(max_interf_pwr, events[j][2])
                    j -= 1
                j = idx + 1
                while j < n_ev and events[j][0] < t1:
                    ov = min(t1, events[j][1]) - max(t0, events[j][0])
                    max_overlap_frac = max(max_overlap_frac, ov / toa_s)
                    max_interf_pwr = max(max_interf_pwr, events[j][2])
                    j += 1

                if max_interf_pwr < -900.0:
                    succeeded += 1
                elif (pwr - max_interf_pwr) >= capture_margin_db:
                    succeeded += 1
                elif max_repair_frac > 0.0 and max_overlap_frac <= max_repair_frac:
                    succeeded += 1
                    fec_saved += 1

        p_succ_mc = (succeeded / tx_count_cell) if tx_count_cell > 0 else 1.0
        goodput_city = p_succ_mc * (num_nodes * p_emit)
        return {
            "tx_per_cell": float(tx_count_cell),
            "offered_load_G": round(offered_g, 4),
            "aloha_success_prob": round(p_aloha, 4),
            "capture_fec_success_prob": round(p_succ_mc, 4),
            "drop_rate": round(1.0 - p_succ_mc, 4),
            "fec_saved_in_cell": float(fec_saved),
            "city_total_tx_packets": round(num_nodes * p_emit, 1),
            "city_delivered_packets": round(goodput_city, 1),
        }

    effective_p_langent = p_emit_langent / partial_reduce_fanin
    raw_cell = _eval_cell(1.0, toa_raw_s, len(raw_frame), 0)
    langent_cell = _eval_cell(effective_p_langent, toa_langent_s, len(langent_frame), fec_nsym // 2)

    # 3. Feed empirical Langent drop rate into ShardSyncManager convergence check
    sync_sim = simulate_shard_chain(
        num_frames=32,
        shard_count=4,
        tag_bits=16,
        anchor_interval=8,
        reorder_window=4,
        fec_nsym=fec_nsym,
        max_packet_size=53,
        drop_rate=langent_cell["drop_rate"],
        corruption_rate=0.0,
        seed=seed,
    )

    city_energy_raw_j = (num_nodes * energy_raw_mj) / 1000.0
    city_energy_langent_j = (num_nodes * effective_p_langent * energy_langent_mj) / 1000.0

    return {
        "num_nodes": num_nodes,
        "num_gateways": num_gateways,
        "channels_per_gateway": channels_per_gateway,
        "window_s": window_s,
        "straight_lorawan": {
            "frame_bytes": len(raw_frame),
            "mtu_exceeded": rf_raw["any_mtu_exceeded"],
            "toa_ms": round(toa_raw_s * 1000.0, 2),
            "city_energy_j": round(city_energy_raw_j, 2),
            **raw_cell,
        },
        "langent": {
            "frame_bytes": len(langent_frame),
            "mtu_exceeded": rf_langent["any_mtu_exceeded"],
            "toa_ms": round(toa_langent_s * 1000.0, 2),
            "city_energy_j": round(city_energy_langent_j, 2),
            **langent_cell,
        },
        "shard_sync_convergence": sync_sim["outcomes"],
    }


if __name__ == "__main__":
    # Quick empirical demonstration contrasting structured text vs. uniform random noise
    structured_sample = (
        b"We the People of the United States, in Order to form a more perfect Union, "
        b"establish Justice, insure domestic Tranquility, provide for the common defence, "
        b"promote the general Welfare, and secure the Blessings of Liberty to ourselves "
        b"and our Posterity, do ordain and establish this Constitution for the United States "
        b"of America. " * 12
    )
    random_sample = os.urandom(len(structured_sample))

    print("=== 1. Structured Text Payload ===")
    for name, res in compare_transmission_strategies(structured_sample).items():
        print(f"  {name}: {res}")

    print("\n=== 2. Uniform Random Noise Payload (Shannon Limit Test) ===")
    for name, res in compare_transmission_strategies(random_sample).items():
        print(f"  {name}: {res}")

