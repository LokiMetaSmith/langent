"""
protocol.py - Predictive Framing Protocol and Lossy Channel Simulator for Langent.

Implements finite-precision integer arithmetic coding, integer-state rANS, and
variable-length subword BPE token stream coding (`FLAG_TOKEN_STREAM`) driven by a
shared deterministic predictive model, packet-isolated coder states and keyframe
intervals to bound error propagation over lossy wireless links, Reed-Solomon FEC
integration, CRC32 integrity verification, compact 2-byte LoRaWAN framing, and
channel simulation.
"""

import bisect
import random
import struct
import zlib
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, Union

from fec import (
    ReedSolomonError,
    erasure_decode_shards,
    erasure_encode_shards,
    fec_decode_frame,
    fec_encode_frame,
)

MAGIC_BYTES = b"LN"  # Langent Network protocol identifier
PROTOCOL_VERSION = 2

# Standard Packet header format (Version 2):
# Magic:          2 bytes ('LN')
# Version:        1 byte  (uint8)
# Flags:          1 byte  (uint8)
# Sequence Num:   4 bytes (uint32)
# Decoded Length: 4 bytes (uint32) -> exact uncompressed byte count for decoding termination
# Payload Length: 2 bytes (uint16) -> wire byte length of compressed payload
# Header total  = 14 bytes
# Followed by:
# Payload:        N bytes
# CRC32 Checksum: 4 bytes (uint32)
HEADER_STRUCT = struct.Struct(">2s B B I I H")
CRC_STRUCT = struct.Struct(">I")
HEADER_SIZE = HEADER_STRUCT.size + CRC_STRUCT.size  # 18 bytes

# Compact LoRaWAN header format (2 bytes):
# Flags:          1 byte  (uint8, includes FLAG_COMPACT_HEADER = 0x20)
# Sequence Num:   1 byte  (uint8, seq_num & 0xFF; LoRaWAN MAC FCnt/MIC provides full seq & integrity)
COMPACT_HEADER_STRUCT = struct.Struct(">B B")
COMPACT_HEADER_SIZE = COMPACT_HEADER_STRUCT.size  # 2 bytes

# Sharded hash-chain compact header format (7 bytes for 8-bit tags, 9 bytes for 16-bit tags):
# Byte 0:     Legacy/base flags (all 8 FLAG_* bits preserved intact)
# Byte 1:     Sharded Ctrl [Ver(2) | DType(1) | CtxMode(2) | FECTier(2) | TagW(1)]
# Bytes 2..3: ShardID(12) | EpochNib(4) (big-endian uint16)
# Byte 4:     DecodedLen (uint8, 0..255 uncompressed bytes)
# Bytes 5..6 (TagW=0) or 5..8 (TagW=1): prev_tail + curr_tail
SHARDED_HEADER_BASE_STRUCT = struct.Struct(">B B H B")
SHARDED_TAGS_8_STRUCT = struct.Struct(">B B")
SHARDED_TAGS_16_STRUCT = struct.Struct(">H H")
SHARDED_VERSION = 0
DTYPE_DELTA = 0
DTYPE_SYNC_ANCHOR = 1
CTX_MODE_UNIVERSAL_BASE = 0
CTX_MODE_SHARD_CACHED = 1
CTX_MODE_SCHEMA_PRIMED = 2
CTX_MODE_SNAPSHOT_ANCHOR = 3
FEC_TIER_TO_NSYM = {0: 0, 1: 2, 2: 4, 3: 8}
NSYM_TO_FEC_TIER = {0: 0, 2: 1, 4: 2, 8: 3}

FLAG_LAST_PACKET = 0x01
FLAG_TOKEN_STREAM = 0x02      # Payload is encoded as variable-length subword/BPE tokens
FLAG_ARITHMETIC_CODED = 0x04
FLAG_STATE_RESET = 0x08       # Coder interval (and model state) resets on this packet
FLAG_RANS_CODED = 0x10        # Entropy-coded payload uses the rANS backend instead of arithmetic coder
FLAG_COMPACT_HEADER = 0x20    # 2-byte LoRaWAN header (omits magic, uint32 seq/len, and CRC32)
FLAG_STREAM_FRAGMENT = 0x40   # Compressed bitstream is split across multiple packets
FLAG_CONTEXT_CARRYOVER = 0x80 # Advances rolling context only after proof/ACK confirmation

# 32-bit integer arithmetic coding constants (Rissanen-Pasco renormalization)
CODE_VALUE_BITS = 32
TOP_VALUE = (1 << CODE_VALUE_BITS) - 1
FIRST_QTR = (TOP_VALUE >> 2) + 1
HALF = 2 * FIRST_QTR
THIRD_QTR = 3 * FIRST_QTR
MAX_FREQ = 1 << 16  # 16-bit quantized probability precision

# Shared predictor & framing defaults
DEFAULT_VOCAB_SIZE = 256
DEFAULT_STEP_WEIGHT = 16
DEFAULT_MAX_TOTAL = 1 << 14
DEFAULT_MAX_PACKET_SIZE = 1400

# Prefix for cross-packet erasure parity frames:
# [1 byte shard_index] [2 bytes original_stream_len (big-endian uint16)] [parity_bytes...]
ERASURE_PARITY_HEADER = struct.Struct(">B H")

class PredictiveModel(Protocol):
    """
    Interface for any shared deterministic byte-level predictor (e.g., quantized
    neural net, n-gram model, or PRNG-seeded online learner).

    CRITICAL INVARIANT: Given the same sequence of observed symbols, `get_cdf()`
    and `observe()` MUST produce bit-exact identical integer CDFs on both sender
    and receiver.
    """

    @property
    def vocab_size(self) -> int:
        ...

    def get_cdf(self) -> Sequence[int]:
        """
        Return cumulative frequencies of length `vocab_size + 1`.
        Must satisfy: cdf[0] == 0, cdf[i] < cdf[i+1], and cdf[-1] <= MAX_FREQ.
        """
        ...

    def observe(self, symbol: int) -> None:
        """Deterministically update internal context/weights after encoding/decoding `symbol`."""
        ...

    def reset(self) -> None:
        """Reset context/adaptation state to initial shared synchronization state."""
        ...


class TokenPredictiveModel(Protocol):
    """
    Interface for variable-length subword/BPE predictive models (`FLAG_TOKEN_STREAM`).

    At each step, `get_token_table()` returns `(tokens, cdf)` where `tokens` is a
    deterministically ordered list of non-empty byte strings covering all 256
    single-byte fallbacks plus top-K subwords, and `cdf` is a valid cumulative
    distribution of length `len(tokens) + 1`.
    """

    def get_token_table(self) -> Tuple[Sequence[bytes], Sequence[int]]:
        ...

    def observe_bytes(self, token_bytes: bytes) -> None:
        ...

    def reset(self) -> None:
        ...


class BasePredictiveModel:
    """
    Shared base class for deterministic integer-CDF predictors.
    Provides common vocabulary storage, CDF accumulation, and default hooks.
    """

    def __init__(
        self,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        step_weight: int = DEFAULT_STEP_WEIGHT,
        max_total: int = DEFAULT_MAX_TOTAL,
    ):
        self._vocab_size = vocab_size
        self._step_weight = step_weight
        self._max_total = min(max_total, MAX_FREQ - vocab_size)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _freqs_to_cdf(self, freqs: Sequence[int]) -> List[int]:
        """Convert a per-symbol frequency table into a cumulative distribution [0..total]."""
        cdf = [0] * (len(freqs) + 1)
        running = 0
        for i, f in enumerate(freqs):
            running += f
            cdf[i + 1] = running
        return cdf

    def get_cdf(self) -> Sequence[int]:
        raise NotImplementedError

    def observe(self, symbol: int) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        pass

    def model_footprint_bytes(self) -> int:
        return 0


class AdaptiveByteModel(BasePredictiveModel):
    """
    Zero-dependency deterministic byte-level predictor (vocab=256) with online
    Laplace-smoothed frequency adaptation. Serves as a baseline predictor and
    demonstrates deterministic on-the-fly synchronization without weight transmission.
    """

    def __init__(
        self,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        step_weight: int = 1,
        max_total: int = DEFAULT_MAX_TOTAL,
    ):
        super().__init__(vocab_size=vocab_size, step_weight=step_weight, max_total=max_total)
        self.freqs: List[int] = [1] * self._vocab_size
        self.total: int = self._vocab_size

    def get_cdf(self) -> List[int]:
        return self._freqs_to_cdf(self.freqs)

    def observe(self, symbol: int) -> None:
        self.freqs[symbol] += self._step_weight
        self.total += self._step_weight
        if self.total >= self._max_total:
            # Periodic integer halving preserves recency bias and prevents overflow
            new_total = 0
            for i in range(self._vocab_size):
                self.freqs[i] = max(1, self.freqs[i] >> 1)
                new_total += self.freqs[i]
            self.total = new_total

    def reset(self) -> None:
        self.freqs = [1] * self._vocab_size
        self.total = self._vocab_size


class ArithmeticEncoder:
    """
    Finite-precision 32-bit integer arithmetic encoder.
    Maps a sequence of symbols into a compact bitstream using quantized CDFs
    from a shared PredictiveModel, renormalizing the [low, high] interval at each step.
    """

    def __init__(self, model: PredictiveModel):
        self.model = model
        self.low = 0
        self.high = TOP_VALUE
        self.bits_to_follow = 0
        self._bit_buffer = 0
        self._bit_count = 0
        self._out = bytearray()

    def _emit_bit(self, bit: int) -> None:
        self._bit_buffer = (self._bit_buffer << 1) | (bit & 1)
        self._bit_count += 1
        if self._bit_count == 8:
            self._out.append(self._bit_buffer)
            self._bit_buffer = 0
            self._bit_count = 0

    def _bit_plus_follow(self, bit: int) -> None:
        self._emit_bit(bit)
        while self.bits_to_follow > 0:
            self._emit_bit(1 - bit)
            self.bits_to_follow -= 1

    def encode_symbol(self, symbol: int) -> None:
        cdf = self.model.get_cdf()
        total = cdf[-1]
        if total > MAX_FREQ or total <= 0:
            raise ValueError(f"Invalid CDF total {total}; must be in (0, {MAX_FREQ}]")

        sym_low = cdf[symbol]
        sym_high = cdf[symbol + 1]
        if sym_high <= sym_low:
            raise ValueError(f"Zero-probability symbol {symbol} cannot be losslessly encoded")

        interval_range = self.high - self.low + 1
        self.high = self.low + (interval_range * sym_high) // total - 1
        self.low = self.low + (interval_range * sym_low) // total

        while True:
            if self.high < HALF:
                self._bit_plus_follow(0)
            elif self.low >= HALF:
                self._bit_plus_follow(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= FIRST_QTR and self.high < THIRD_QTR:
                self.bits_to_follow += 1
                self.low -= FIRST_QTR
                self.high -= FIRST_QTR
            else:
                break
            self.low = (self.low << 1) & TOP_VALUE
            self.high = ((self.high << 1) | 1) & TOP_VALUE

        self.model.observe(symbol)

    def finish(self) -> bytes:
        self.bits_to_follow += 1
        if self.low < FIRST_QTR:
            self._bit_plus_follow(0)
        else:
            self._bit_plus_follow(1)

        if self._bit_count > 0:
            self._bit_buffer <<= 8 - self._bit_count
            self._out.append(self._bit_buffer)
            self._bit_buffer = 0
            self._bit_count = 0

        return bytes(self._out)


class ArithmeticDecoder:
    """
    Finite-precision 32-bit integer arithmetic decoder.
    Mirrors ArithmeticEncoder step-for-step using an identical PredictiveModel.
    """

    def __init__(self, model: PredictiveModel, compressed_data: bytes):
        self.model = model
        self.data = compressed_data
        self._byte_idx = 0
        self._bit_buffer = 0
        self._bits_remaining = 0

        self.low = 0
        self.high = TOP_VALUE
        self.value = 0
        for _ in range(CODE_VALUE_BITS):
            self.value = (self.value << 1) | self._read_bit()

    def _read_bit(self) -> int:
        if self._bits_remaining == 0:
            if self._byte_idx < len(self.data):
                self._bit_buffer = self.data[self._byte_idx]
                self._byte_idx += 1
            else:
                self._bit_buffer = 0  # Zero-pad past end of stream
            self._bits_remaining = 8

        bit = (self._bit_buffer >> 7) & 1
        self._bit_buffer = (self._bit_buffer << 1) & 0xFF
        self._bits_remaining -= 1
        return bit

    def decode_symbol(self) -> int:
        cdf = self.model.get_cdf()
        total = cdf[-1]
        interval_range = self.high - self.low + 1
        scaled_value = ((self.value - self.low + 1) * total - 1) // interval_range

        # Binary search CDF for symbol where cdf[sym] <= scaled_value < cdf[sym + 1]
        lo, hi = 0, len(cdf) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cdf[mid] <= scaled_value:
                lo = mid
            else:
                hi = mid - 1
        symbol = lo

        sym_low = cdf[symbol]
        sym_high = cdf[symbol + 1]
        self.high = self.low + (interval_range * sym_high) // total - 1
        self.low = self.low + (interval_range * sym_low) // total

        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.value -= HALF
                self.low -= HALF
                self.high -= HALF
            elif self.low >= FIRST_QTR and self.high < THIRD_QTR:
                self.value -= FIRST_QTR
                self.low -= FIRST_QTR
                self.high -= FIRST_QTR
            else:
                break
            self.low = (self.low << 1) & TOP_VALUE
            self.high = ((self.high << 1) | 1) & TOP_VALUE
            self.value = ((self.value << 1) | self._read_bit()) & TOP_VALUE

        self.model.observe(symbol)
        return symbol


def arithmetic_encode_bytes(data: bytes, model: Optional[PredictiveModel] = None) -> bytes:
    """Compress a byte sequence into an arithmetic-coded bitstream."""
    active_model = model if model is not None else AdaptiveByteModel()
    encoder = ArithmeticEncoder(active_model)
    for b in data:
        encoder.encode_symbol(b)
    return encoder.finish()


def arithmetic_decode_bytes(
    compressed_data: bytes,
    decoded_length: int,
    model: Optional[PredictiveModel] = None,
) -> bytes:
    """Decompress `decoded_length` bytes from an arithmetic-coded bitstream."""
    if decoded_length == 0:
        return b""
    active_model = model if model is not None else AdaptiveByteModel()
    decoder = ArithmeticDecoder(active_model, compressed_data)
    return bytes(decoder.decode_symbol() for _ in range(decoded_length))


# ---------------------------------------------------------------------------
# rANS (range Asymmetric Numeral Systems) backend
# ---------------------------------------------------------------------------

RANS_PROB_BITS = 16
RANS_PROB_SCALE = 1 << RANS_PROB_BITS
RANS_L = 1 << 23  # Lower bound of normalized state interval [L, 256 * L)
RANS_STATE_BYTES = 4


def quantize_cdf(cdf: Sequence[int], prob_bits: int = RANS_PROB_BITS) -> List[int]:
    """
    Deterministically rescale an integer CDF so its total is exactly 2**prob_bits,
    preserving every non-zero symbol frequency (>= 1). Pure integer arithmetic, so the
    result is bit-exact on every platform.
    """
    target = 1 << prob_bits
    total = cdf[-1]
    if total == target:
        return list(cdf)
    if total <= 0:
        raise ValueError(f"Invalid CDF total {total}")

    n = len(cdf) - 1
    freqs = [0] * n
    for i in range(n):
        f = cdf[i + 1] - cdf[i]
        if f > 0:
            freqs[i] = max(1, (f * target) // total)

    diff = target - sum(freqs)
    if diff != 0:
        # Distribute the rounding residual over the most probable symbols first.
        order = sorted(range(n), key=lambda i: (-freqs[i], i))
        idx = 0
        while diff != 0:
            sym = order[idx % n]
            if diff > 0:
                freqs[sym] += 1
                diff -= 1
            elif freqs[sym] > 1:
                freqs[sym] -= 1
                diff += 1
            idx += 1
            if idx > 4 * target:
                raise ValueError("Unable to quantize CDF (too many active symbols)")

    out = [0] * (n + 1)
    running = 0
    for i, f in enumerate(freqs):
        running += f
        out[i + 1] = running
    return out


class RANSEncoder:
    """
    Integer-state byte-wise rANS encoder driven by a shared PredictiveModel.

    rANS is LIFO: symbols are modeled forward (so adaptive models see the true
    causal context) and the recorded (start, freq) pairs are then coded in reverse.
    The resulting stream decodes forward. Each step is a single integer
    divide/modulo plus byte-aligned renormalization, which avoids the per-bit
    carry/follow loops of the classic arithmetic coder.
    """

    def __init__(self, model: PredictiveModel):
        self.model = model
        self._steps: List[Tuple[int, int]] = []

    def encode_symbol(self, symbol: int) -> None:
        cdf = quantize_cdf(self.model.get_cdf())
        start = cdf[symbol]
        freq = cdf[symbol + 1] - start
        if freq <= 0:
            raise ValueError(f"Zero-probability symbol {symbol} cannot be losslessly encoded")
        self._steps.append((start, freq))
        self.model.observe(symbol)

    def finish(self) -> bytes:
        x = RANS_L
        out = bytearray()
        x_max_base = (RANS_L >> RANS_PROB_BITS) << 8
        for start, freq in reversed(self._steps):
            x_max = x_max_base * freq
            while x >= x_max:
                out.append(x & 0xFF)
                x >>= 8
            x = ((x // freq) << RANS_PROB_BITS) + (x % freq) + start
        out.extend(x.to_bytes(RANS_STATE_BYTES, "little"))
        out.reverse()
        return bytes(out)


class RANSDecoder:
    """Forward rANS decoder mirroring RANSEncoder with an identical PredictiveModel."""

    def __init__(self, model: PredictiveModel, compressed_data: bytes):
        if len(compressed_data) < RANS_STATE_BYTES:
            raise ValueError("rANS stream too short to contain initial state")
        self.model = model
        self.data = compressed_data
        self.x = int.from_bytes(compressed_data[:RANS_STATE_BYTES], "big")
        self._pos = RANS_STATE_BYTES

    def decode_symbol(self) -> int:
        cdf = quantize_cdf(self.model.get_cdf())
        slot = self.x & (RANS_PROB_SCALE - 1)
        symbol = bisect.bisect_right(cdf, slot) - 1
        start = cdf[symbol]
        freq = cdf[symbol + 1] - start
        self.x = freq * (self.x >> RANS_PROB_BITS) + slot - start
        while self.x < RANS_L:
            nxt = self.data[self._pos] if self._pos < len(self.data) else 0
            self._pos += 1
            self.x = (self.x << 8) | nxt
        self.model.observe(symbol)
        return symbol


def rans_encode_bytes(data: bytes, model: Optional[PredictiveModel] = None) -> bytes:
    """Compress a byte sequence into an rANS stream."""
    active_model = model if model is not None else AdaptiveByteModel()
    encoder = RANSEncoder(active_model)
    for b in data:
        encoder.encode_symbol(b)
    return encoder.finish()


def rans_decode_bytes(
    compressed_data: bytes,
    decoded_length: int,
    model: Optional[PredictiveModel] = None,
) -> bytes:
    """Decompress `decoded_length` bytes from an rANS stream."""
    if decoded_length == 0:
        return b""
    active_model = model if model is not None else AdaptiveByteModel()
    decoder = RANSDecoder(active_model, compressed_data)
    return bytes(decoder.decode_symbol() for _ in range(decoded_length))


CODER_ARITHMETIC = "arithmetic"
CODER_RANS = "rans"
CODERS = (CODER_ARITHMETIC, CODER_RANS)


def entropy_encode_bytes(
    data: bytes, model: Optional[PredictiveModel] = None, coder: str = CODER_ARITHMETIC
) -> bytes:
    """Dispatch to the selected entropy coder backend."""
    if coder == CODER_RANS:
        return rans_encode_bytes(data, model=model)
    if coder == CODER_ARITHMETIC:
        return arithmetic_encode_bytes(data, model=model)
    raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")


# ---------------------------------------------------------------------------
# Variable-length subword / BPE token stream coding (`FLAG_TOKEN_STREAM`)
# ---------------------------------------------------------------------------


def _encode_dynamic_symbol(
    encoder: Union[ArithmeticEncoder, RANSEncoder],
    cdf: Sequence[int],
    symbol: int,
) -> None:
    """Encode a single symbol index against an explicit dynamic CDF."""
    if isinstance(encoder, RANSEncoder):
        q_cdf = quantize_cdf(cdf)
        start = q_cdf[symbol]
        freq = q_cdf[symbol + 1] - start
        if freq <= 0:
            raise ValueError(f"Zero-probability token symbol {symbol}")
        encoder._steps.append((start, freq))
        return

    total = cdf[-1]
    if total > MAX_FREQ or total <= 0:
        raise ValueError(f"Invalid CDF total {total}; must be in (0, {MAX_FREQ}]")
    sym_low = cdf[symbol]
    sym_high = cdf[symbol + 1]
    if sym_high <= sym_low:
        raise ValueError(f"Zero-probability token symbol {symbol}")

    interval_range = encoder.high - encoder.low + 1
    encoder.high = encoder.low + (interval_range * sym_high) // total - 1
    encoder.low = encoder.low + (interval_range * sym_low) // total

    while True:
        if encoder.high < HALF:
            encoder._bit_plus_follow(0)
        elif encoder.low >= HALF:
            encoder._bit_plus_follow(1)
            encoder.low -= HALF
            encoder.high -= HALF
        elif encoder.low >= FIRST_QTR and encoder.high < THIRD_QTR:
            encoder.bits_to_follow += 1
            encoder.low -= FIRST_QTR
            encoder.high -= FIRST_QTR
        else:
            break
        encoder.low = (encoder.low << 1) & TOP_VALUE
        encoder.high = ((encoder.high << 1) | 1) & TOP_VALUE


def _decode_dynamic_symbol(
    decoder: Union[ArithmeticDecoder, RANSDecoder],
    cdf: Sequence[int],
) -> int:
    """Decode a single symbol index against an explicit dynamic CDF."""
    if isinstance(decoder, RANSDecoder):
        q_cdf = quantize_cdf(cdf)
        slot = decoder.x & (RANS_PROB_SCALE - 1)
        symbol = bisect.bisect_right(q_cdf, slot) - 1
        start = q_cdf[symbol]
        freq = q_cdf[symbol + 1] - start
        decoder.x = freq * (decoder.x >> RANS_PROB_BITS) + slot - start
        while decoder.x < RANS_L:
            nxt = decoder.data[decoder._pos] if decoder._pos < len(decoder.data) else 0
            decoder._pos += 1
            decoder.x = (decoder.x << 8) | nxt
        return symbol

    total = cdf[-1]
    interval_range = decoder.high - decoder.low + 1
    scaled_value = ((decoder.value - decoder.low + 1) * total - 1) // interval_range

    lo, hi = 0, len(cdf) - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cdf[mid] <= scaled_value:
            lo = mid
        else:
            hi = mid - 1
    symbol = lo

    sym_low = cdf[symbol]
    sym_high = cdf[symbol + 1]
    decoder.high = decoder.low + (interval_range * sym_high) // total - 1
    decoder.low = decoder.low + (interval_range * sym_low) // total

    while True:
        if decoder.high < HALF:
            pass
        elif decoder.low >= HALF:
            decoder.value -= HALF
            decoder.low -= HALF
            decoder.high -= HALF
        elif decoder.low >= FIRST_QTR and decoder.high < THIRD_QTR:
            decoder.value -= FIRST_QTR
            decoder.low -= FIRST_QTR
            decoder.high -= FIRST_QTR
        else:
            break
        decoder.low = (decoder.low << 1) & TOP_VALUE
        decoder.high = ((decoder.high << 1) | 1) & TOP_VALUE
        decoder.value = ((decoder.value << 1) | decoder._read_bit()) & TOP_VALUE

    return symbol


def token_encode_bytes(
    data: bytes,
    model: TokenPredictiveModel,
    coder: str = CODER_ARITHMETIC,
) -> bytes:
    """
    Compress `data` at the subword token level using greedy longest-prefix matching
    against `model.get_token_table()` (1 predictor step per multi-byte token).
    """
    if coder not in CODERS:
        raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")
    encoder: Union[ArithmeticEncoder, RANSEncoder] = (
        RANSEncoder(model) if coder == CODER_RANS else ArithmeticEncoder(model)  # type: ignore[arg-type]
    )
    pos = 0
    n = len(data)
    while pos < n:
        tokens, cdf = model.get_token_table()
        best_idx = -1
        best_len = 0
        for idx, tok in enumerate(tokens):
            tlen = len(tok)
            if tlen > best_len and pos + tlen <= n and data.startswith(tok, pos):
                best_idx = idx
                best_len = tlen
        if best_idx < 0 or best_len <= 0:
            raise ValueError(f"Token table missing fallback for byte 0x{data[pos]:02x}")

        _encode_dynamic_symbol(encoder, cdf, best_idx)
        matched = tokens[best_idx]
        model.observe_bytes(matched)
        pos += best_len

    return encoder.finish()


def token_decode_bytes(
    compressed_data: bytes,
    decoded_length: int,
    model: TokenPredictiveModel,
    coder: str = CODER_ARITHMETIC,
) -> bytes:
    """
    Decompress `decoded_length` raw bytes from a subword token-coded stream.
    """
    if decoded_length == 0:
        return b""
    if coder not in CODERS:
        raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")
    decoder: Union[ArithmeticDecoder, RANSDecoder] = (
        RANSDecoder(model, compressed_data)  # type: ignore[arg-type]
        if coder == CODER_RANS
        else ArithmeticDecoder(model, compressed_data)  # type: ignore[arg-type]
    )
    out = bytearray()
    while len(out) < decoded_length:
        tokens, cdf = model.get_token_table()
        sym = _decode_dynamic_symbol(decoder, cdf)
        tok = tokens[sym]
        if not tok:
            raise ValueError("Decoded empty token in token stream")
        out.extend(tok)
        model.observe_bytes(tok)

    if len(out) != decoded_length:
        raise ValueError(
            f"Token stream length mismatch: expected {decoded_length}, decoded {len(out)}"
        )
    return bytes(out)


class Packet:
    """
    Structured packet frame supporting both the 18-byte standalone frame (with
    magic bytes, uint32 sequence/decoded length, and CRC32) and the 2-byte compact
    LoRaWAN frame (`FLAG_COMPACT_HEADER`, delegating sequence and MIC to LoRaWAN MAC).
    """

    def __init__(
        self,
        seq_num: int,
        payload: bytes,
        decoded_length: Optional[int] = None,
        is_last: bool = False,
        is_token_stream: bool = False,
        is_arithmetic_coded: bool = False,
        state_reset: bool = True,
        is_rans: bool = False,
        compact_header: bool = False,
        is_stream_fragment: bool = False,
        context_carryover: bool = False,
        shard_chain: bool = False,
        shard_id: Optional[int] = None,
        epoch_nib: int = 0,
        dtype: int = DTYPE_DELTA,
        ctx_mode: int = CTX_MODE_UNIVERSAL_BASE,
        fec_tier: int = 0,
        tag_bits: int = 16,
        prev_tail: int = 0,
        curr_tail: int = 0,
        sharded_version: int = SHARDED_VERSION,
    ):
        """
        `is_arithmetic_coded` marks the payload as entropy-coded by a shared predictor.
        `is_rans` additionally selects the rANS backend for that entropy-coded payload.
        `is_token_stream` marks variable-length subword BPE token coding.
        `compact_header` emits the 2-byte LoRaWAN header (`[flags, seq_num & 0xFF]`).
        `is_stream_fragment` indicates a single entropy-coded stream split across packets.
        `shard_chain` enables the 7-byte/9-byte sharded hash-chain header.
        """
        self.seq_num = seq_num
        self.payload = payload
        self.decoded_length = len(payload) if decoded_length is None else decoded_length
        self.is_last = is_last
        self.is_token_stream = is_token_stream
        self.is_arithmetic_coded = is_arithmetic_coded
        self.state_reset = state_reset
        self.is_rans = is_rans
        self.compact_header = compact_header
        self.is_stream_fragment = is_stream_fragment
        self.context_carryover = context_carryover
        self.shard_chain = shard_chain
        self.shard_id = 0 if shard_id is None else shard_id
        self.epoch_nib = epoch_nib
        self.dtype = dtype
        self.ctx_mode = ctx_mode
        self.fec_tier = fec_tier
        self.tag_bits = tag_bits
        self.prev_tail = prev_tail
        self.curr_tail = curr_tail
        self.sharded_version = sharded_version

    @property
    def flags(self) -> int:
        f = 0
        if self.is_last:
            f |= FLAG_LAST_PACKET
        if self.is_token_stream:
            f |= FLAG_TOKEN_STREAM
        if self.is_arithmetic_coded:
            f |= FLAG_ARITHMETIC_CODED
        if self.state_reset:
            f |= FLAG_STATE_RESET
        if self.is_rans:
            f |= FLAG_RANS_CODED
        if self.compact_header:
            f |= FLAG_COMPACT_HEADER
        if self.is_stream_fragment:
            f |= FLAG_STREAM_FRAGMENT
        if self.context_carryover: 
            f |= FLAG_CONTEXT_CARRYOVER
        return f

    @property
    def coder(self) -> Optional[str]:
        """Entropy coder backend for this packet, or None if the payload is raw."""
        if not self.is_arithmetic_coded:
            return None
        return CODER_RANS if self.is_rans else CODER_ARITHMETIC

    def serialize(
        self,
        compact: Optional[bool] = None,
        shard_chain: Optional[bool] = None,
        max_packet_size: Optional[int] = None,
        fec_nsym: int = 0,
    ) -> bytes:
        """Serialize packet into binary frame (sharded-chain, 2-byte compact LoRaWAN, or 18-byte standalone)."""
        use_shard = self.shard_chain if shard_chain is None else shard_chain
        if use_shard:
            if not (0 <= self.shard_id <= 4095):
                raise ValueError(f"shard_id must be in 0..4095, got {self.shard_id}")
            if not (0 <= self.epoch_nib <= 15):
                raise ValueError(f"epoch_nib must be in 0..15, got {self.epoch_nib}")
            if not (0 <= self.decoded_length <= 255):
                raise ValueError(
                    f"Sharded frame decoded_length must fit in uint8 (0..255), got {self.decoded_length}"
                )
            if self.tag_bits not in (8, 16):
                raise ValueError(f"tag_bits must be 8 or 16, got {self.tag_bits}")
            tag_w = 1 if self.tag_bits == 16 else 0
            tag_mask = (1 << self.tag_bits) - 1
            flags = self.flags | FLAG_COMPACT_HEADER
            sharded_ctrl = (
                ((self.sharded_version & 0x03) << 6)
                | ((self.dtype & 0x01) << 5)
                | ((self.ctx_mode & 0x03) << 3)
                | ((self.fec_tier & 0x03) << 1)
                | tag_w
            )
            shard_epoch = ((self.shard_id & 0x0FFF) << 4) | (self.epoch_nib & 0x0F)
            base = SHARDED_HEADER_BASE_STRUCT.pack(
                flags,
                sharded_ctrl,
                shard_epoch,
                self.decoded_length,
            )
            tag_struct = SHARDED_TAGS_16_STRUCT if tag_w else SHARDED_TAGS_8_STRUCT
            tags = tag_struct.pack(self.prev_tail & tag_mask, self.curr_tail & tag_mask)
            frame = base + tags + self.payload
            if max_packet_size is not None:
                max_pre_fec = _max_frame_bytes_for_fec(max_packet_size, fec_nsym)
                if len(frame) > max_pre_fec:
                    raise ValueError(
                        f"Sharded frame size {len(frame)} B exceeds pre-FEC MTU budget {max_pre_fec} B "
                        f"(max_packet_size={max_packet_size}, fec_nsym={fec_nsym})"
                    )
            return frame

        use_compact = self.compact_header if compact is None else compact
        if use_compact:
            flags = self.flags | FLAG_COMPACT_HEADER
            return COMPACT_HEADER_STRUCT.pack(flags, self.seq_num & 0xFF) + self.payload

        header = HEADER_STRUCT.pack(
            MAGIC_BYTES,
            PROTOCOL_VERSION,
            self.flags & ~FLAG_COMPACT_HEADER,
            self.seq_num,
            self.decoded_length,
            len(self.payload),
        )
        body = header + self.payload
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + CRC_STRUCT.pack(crc)

    @classmethod
    def deserialize(
        cls,
        data: bytes,
        compact: bool = False,
        decoded_length: Optional[int] = None,
        shard_chain: bool = False,
    ) -> "Packet":
        """
        Deserialize and validate packet frame.
        When `shard_chain=True`, parses the 7-byte (8-bit tags) or 9-byte (16-bit tags) sharded header.
        When `compact=True` and `shard_chain=False`, parses the 2-byte LoRaWAN header (`[flags, seq_low]`).
        """
        if shard_chain:
            if len(data) < SHARDED_HEADER_BASE_STRUCT.size + SHARDED_TAGS_8_STRUCT.size:
                raise ValueError(f"Sharded packet too short ({len(data)} bytes)")
            flags, sharded_ctrl, shard_epoch, hdr_decoded_len = SHARDED_HEADER_BASE_STRUCT.unpack_from(
                data, 0
            )
            sharded_version = (sharded_ctrl >> 6) & 0x03
            if sharded_version != SHARDED_VERSION:
                raise ValueError(f"Unsupported sharded protocol version: {sharded_version}")
            dtype = (sharded_ctrl >> 5) & 0x01
            ctx_mode = (sharded_ctrl >> 3) & 0x03
            fec_tier = (sharded_ctrl >> 1) & 0x03
            tag_w = sharded_ctrl & 0x01
            tag_bits = 16 if tag_w else 8
            tag_struct = SHARDED_TAGS_16_STRUCT if tag_w else SHARDED_TAGS_8_STRUCT
            hdr_len = SHARDED_HEADER_BASE_STRUCT.size + tag_struct.size
            if len(data) < hdr_len:
                raise ValueError(f"Sharded packet too short for {tag_bits}-bit tags ({len(data)} < {hdr_len})")
            prev_tail, curr_tail = tag_struct.unpack_from(data, SHARDED_HEADER_BASE_STRUCT.size)
            shard_id = (shard_epoch >> 4) & 0x0FFF
            epoch_nib = shard_epoch & 0x0F
            payload = data[hdr_len:]
            resolved_len = hdr_decoded_len if decoded_length is None else decoded_length
            return cls(
                seq_num=epoch_nib,
                payload=payload,
                decoded_length=resolved_len,
                is_last=bool(flags & FLAG_LAST_PACKET),
                is_token_stream=bool(flags & FLAG_TOKEN_STREAM),
                is_arithmetic_coded=bool(flags & FLAG_ARITHMETIC_CODED),
                state_reset=bool(flags & FLAG_STATE_RESET),
                is_rans=bool(flags & FLAG_RANS_CODED),
                compact_header=True,
                is_stream_fragment=bool(flags & FLAG_STREAM_FRAGMENT),
                context_carryover=bool(flags & FLAG_CONTEXT_CARRYOVER),
                shard_chain=True,
                shard_id=shard_id,
                epoch_nib=epoch_nib,
                dtype=dtype,
                ctx_mode=ctx_mode,
                fec_tier=fec_tier,
                tag_bits=tag_bits,
                prev_tail=prev_tail,
                curr_tail=curr_tail,
                sharded_version=sharded_version,
            )

        if compact:
            if len(data) < COMPACT_HEADER_SIZE:
                raise ValueError(
                    f"Compact packet too short ({len(data)} < {COMPACT_HEADER_SIZE})"
                )
            flags, seq_low = COMPACT_HEADER_STRUCT.unpack_from(data, 0)
            payload = data[COMPACT_HEADER_SIZE:]
            resolved_len = len(payload) if decoded_length is None else decoded_length
            return cls(
                seq_num=seq_low,
                payload=payload,
                decoded_length=resolved_len,
                is_last=bool(flags & FLAG_LAST_PACKET),
                is_token_stream=bool(flags & FLAG_TOKEN_STREAM),
                is_arithmetic_coded=bool(flags & FLAG_ARITHMETIC_CODED),
                state_reset=bool(flags & FLAG_STATE_RESET),
                is_rans=bool(flags & FLAG_RANS_CODED),
                compact_header=True,
                is_stream_fragment=bool(flags & FLAG_STREAM_FRAGMENT),
                context_carryover=bool(flags & FLAG_CONTEXT_CARRYOVER),
            )

        min_len = HEADER_STRUCT.size + CRC_STRUCT.size
        if len(data) < min_len:
            raise ValueError(f"Packet data too short ({len(data)} < {min_len})")

        magic, version, flags, seq_num, decoded_len, payload_len = HEADER_STRUCT.unpack_from(
            data, 0
        )
        if magic != MAGIC_BYTES:
            raise ValueError(f"Invalid magic bytes: {magic}")
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {version}")

        expected_total = HEADER_STRUCT.size + payload_len + CRC_STRUCT.size
        if len(data) != expected_total:
            raise ValueError(
                f"Packet length mismatch: expected {expected_total}, got {len(data)}"
            )

        payload = data[HEADER_STRUCT.size : HEADER_STRUCT.size + payload_len]
        (received_crc,) = CRC_STRUCT.unpack_from(data, HEADER_STRUCT.size + payload_len)

        computed_crc = zlib.crc32(data[: HEADER_STRUCT.size + payload_len]) & 0xFFFFFFFF
        if computed_crc != received_crc:
            raise ValueError(
                f"CRC32 mismatch on packet #{seq_num}: computed {hex(computed_crc)}, got {hex(received_crc)}"
            )

        return cls(
            seq_num=seq_num,
            payload=payload,
            decoded_length=decoded_len if decoded_length is None else decoded_length,
            is_last=bool(flags & FLAG_LAST_PACKET),
            is_token_stream=bool(flags & FLAG_TOKEN_STREAM),
            is_arithmetic_coded=bool(flags & FLAG_ARITHMETIC_CODED),
            state_reset=bool(flags & FLAG_STATE_RESET),
            is_rans=bool(flags & FLAG_RANS_CODED),
            compact_header=False,
            is_stream_fragment=bool(flags & FLAG_STREAM_FRAGMENT),
            context_carryover=bool(flags & FLAG_CONTEXT_CARRYOVER),
        )
        
def _max_frame_bytes_for_fec(max_wire_bytes: int, fec_nsym: int) -> int:
    """
    Compute the maximum pre-FEC serialized frame size (in bytes) whose Reed-Solomon
    encoded output will not exceed `max_wire_bytes` (255-byte RS codeword blocks).
    """
    if fec_nsym <= 0:
        return max_wire_bytes
    if fec_nsym >= 255:
        raise ValueError(f"fec_nsym must be < 255, got {fec_nsym}")

    data_per_block = 255 - fec_nsym
    full_blocks = max_wire_bytes // 255
    rem_wire = max_wire_bytes % 255
    rem_data = max(0, rem_wire - fec_nsym)
    return full_blocks * data_per_block + rem_data
    
def fragment_payload(
    payload: bytes,
    max_payload_per_packet: int = DEFAULT_MAX_PACKET_SIZE,
    is_token_stream: bool = False,
    use_arithmetic_coding: bool = True,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    reset_model_per_packet: bool = True,
    coder: str = CODER_ARITHMETIC,
    keyframe_interval: int = 0,
    start_seq: int = 0,
    compact_lorawan: bool = False,
    compress_before_fragment: bool = False,
    fec_nsym: int = 0,
    context_carryover: bool = False,
    carryover_session: Optional["ContextCarryoverSession"] = None,
) -> List[Packet]:
    """
    Encode and fragment a payload into MTU-bounded Packet objects.

    - `compress_before_fragment=True`: entropy-codes the full message once
      before slicing into MTU wire fragments (`max_payload_per_packet - header_size`),
      eliminating per-fragment rANS/arithmetic flushes and cold-start entropy overhead.
    - `compress_before_fragment=False`: slices raw input into chunks first, coding
      each chunk independently (with keyframes governed by `reset_model_per_packet`
      and `keyframe_interval`).
    - `compact_lorawan=True`: uses the 2-byte compact LoRaWAN header (`[flags, seq]`)
      instead of the 18-byte standalone header.
    - `fec_nsym`: reserves Reed-Solomon parity bytes so FEC-encoded frames stay within
      `max_payload_per_packet`.
    - `context_carryover=True`: sets `FLAG_CONTEXT_CARRYOVER` on each packet and, when
      `carryover_session` is supplied, stages outbound plaintext bytes per sequence.
    """
    if coder not in CODERS:
        raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")
    use_rans = use_arithmetic_coding and coder == CODER_RANS
    hdr_size = COMPACT_HEADER_SIZE if compact_lorawan else HEADER_SIZE
    max_serialized_bytes = _max_frame_bytes_for_fec(max_payload_per_packet, fec_nsym)
    wire_budget = max(1, max_serialized_bytes - hdr_size)

    if not payload:
        pkt = Packet(
            start_seq,
            b"",
            decoded_length=0,
            is_last=True,
            is_token_stream=is_token_stream,
            is_arithmetic_coded=use_arithmetic_coding,
            state_reset=True,
            is_rans=use_rans,
            compact_header=compact_lorawan,
            is_stream_fragment=False,
            context_carryover=context_carryover,
        )
        if carryover_session is not None and context_carryover:
            carryover_session.stage_transmission(start_seq, b"")
        return [pkt]

    active_model: Union[PredictiveModel, TokenPredictiveModel] = (
        model if model is not None else AdaptiveByteModel()
    )

    if compress_before_fragment:
        if use_arithmetic_coding:
            if reset_model_per_packet:
                active_model.reset()
            if is_token_stream:
                wire_stream = token_encode_bytes(payload, model=active_model, coder=coder)  # type: ignore[arg-type]
            else:
                wire_stream = entropy_encode_bytes(payload, model=active_model, coder=coder)  # type: ignore[arg-type]
        else:
            wire_stream = payload

        chunks = (
            [b""]
            if not wire_stream
            else [
                wire_stream[i : i + wire_budget]
                for i in range(0, len(wire_stream), wire_budget)
            ]
        )
        total_frags = len(chunks)
        is_multi = total_frags > 1
        packets: List[Packet] = []

        for idx, wire_chunk in enumerate(chunks):
            is_first = idx == 0
            is_last = idx == total_frags - 1
            seq_num = start_seq + idx
            packets.append(
                Packet(
                    seq_num=seq_num,
                    payload=wire_chunk,
                    decoded_length=len(payload) if is_first else 0,
                    is_last=is_last,
                    is_token_stream=is_token_stream,
                    is_arithmetic_coded=use_arithmetic_coding,
                    state_reset=(reset_model_per_packet and is_first),
                    is_rans=use_rans,
                    compact_header=compact_lorawan,
                    is_stream_fragment=is_multi,
                    context_carryover=context_carryover,
                )
            )
            if carryover_session is not None and context_carryover:
                carryover_session.stage_transmission(seq_num, payload if is_first else b"")
        return packets

    # Per-chunk independent compression mode
    chunk_step = wire_budget if fec_nsym > 0 else max_payload_per_packet
    packets = []
    total_len = len(payload)
    seq = start_seq

    for offset in range(0, total_len, chunk_step):
        raw_chunk = payload[offset : offset + chunk_step]
        is_last = (offset + chunk_step) >= total_len

        index = seq - start_seq
        is_keyframe = (
            reset_model_per_packet
            or index == 0
            or (keyframe_interval > 0 and index % keyframe_interval == 0)
        )

        if use_arithmetic_coding:
            if is_keyframe:
                active_model.reset()
            if is_token_stream:
                wire_payload = token_encode_bytes(raw_chunk, model=active_model, coder=coder)  # type: ignore[arg-type]
            else:
                wire_payload = entropy_encode_bytes(raw_chunk, model=active_model, coder=coder)  # type: ignore[arg-type]
        else:
            wire_payload = raw_chunk

        packets.append(
            Packet(
                seq_num=seq,
                payload=wire_payload,
                decoded_length=len(raw_chunk),
                is_last=is_last,
                is_token_stream=is_token_stream,
                is_arithmetic_coded=use_arithmetic_coding,
                state_reset=is_keyframe,
                is_rans=use_rans,
                compact_header=compact_lorawan,
                is_stream_fragment=False,
                context_carryover=context_carryover,
            )
        )
        if carryover_session is not None and context_carryover:
            carryover_session.stage_transmission(seq, raw_chunk)
        seq += 1

    return packets


def _decode_stream_bytes(
    compressed_stream: bytes,
    decoded_length: int,
    is_arithmetic_coded: bool,
    is_token_stream: bool,
    is_rans: bool,
    state_reset: bool,
    model: Union[PredictiveModel, TokenPredictiveModel],
) -> bytes:
    """Decode a contiguous compressed or raw payload stream."""
    if not is_arithmetic_coded:
        return compressed_stream
    if state_reset:
        model.reset()
    if is_token_stream:
        return token_decode_bytes(
            compressed_stream,
            decoded_length=decoded_length,
            model=model,  # type: ignore[arg-type]
            coder=CODER_RANS if is_rans else CODER_ARITHMETIC,
        )
    if is_rans:
        return rans_decode_bytes(
            compressed_stream, decoded_length=decoded_length, model=model  # type: ignore[arg-type]
        )
    return arithmetic_decode_bytes(
        compressed_stream, decoded_length=decoded_length, model=model  # type: ignore[arg-type]
    )


def decode_packet_payload(
    pkt: Packet,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    decoded_length: Optional[int] = None,
) -> bytes:
    """Decode a single standalone Packet's payload (decompressing if entropy-coded)."""
    active_model: Union[PredictiveModel, TokenPredictiveModel] = (
        model if model is not None else AdaptiveByteModel()
    )
    target_len = pkt.decoded_length if decoded_length is None else decoded_length
    return _decode_stream_bytes(
        pkt.payload,
        decoded_length=target_len,
        is_arithmetic_coded=pkt.is_arithmetic_coded,
        is_token_stream=pkt.is_token_stream,
        is_rans=pkt.is_rans,
        state_reset=pkt.state_reset,
        model=active_model,
    )


def reassemble_packets(
    packets: List[Packet],
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    decoded_length: Optional[int] = None,
    carryover_session: Optional["ContextCarryoverSession"] = None,
    auto_ack_carryover: bool = True,
) -> bytes:
    """
    Reassembles and decodes ordered packets into original payload bytes.
    Supports both stream-fragmented messages (`FLAG_STREAM_FRAGMENT`) and
    per-packet independent chunks, optionally synchronizing `FLAG_CONTEXT_CARRYOVER`
    with `carryover_session`.
    """
    if not packets:
        return b""

    sorted_pkts = sorted(packets, key=lambda p: p.seq_num)

    for i, pkt in enumerate(sorted_pkts):
        if pkt.seq_num != i:
            if carryover_session is not None and pkt.context_carryover:
                carryover_session.reject_or_reset(seq_num=i)
            raise ValueError(f"Missing packet sequence: expected #{i}, found #{pkt.seq_num}")

    active_model: Union[PredictiveModel, TokenPredictiveModel] = (
        model if model is not None else AdaptiveByteModel()
    )

    # Stream-fragmented message: concatenate wire fragments first, then entropy-decode once
    if any(p.is_stream_fragment for p in sorted_pkts):
        first = sorted_pkts[0]
        if not sorted_pkts[-1].is_last:
            if carryover_session is not None and first.context_carryover:
                carryover_session.reject_or_reset(seq_num=sorted_pkts[-1].seq_num + 1)
            raise ValueError("Incomplete stream fragment sequence (missing final fragment)")
        combined_wire = b"".join(p.payload for p in sorted_pkts)
        target_len = first.decoded_length if decoded_length is None else decoded_length
        try:
            decoded = _decode_stream_bytes(
                combined_wire,
                decoded_length=target_len,
                is_arithmetic_coded=first.is_arithmetic_coded,
                is_token_stream=first.is_token_stream,
                is_rans=first.is_rans,
                state_reset=first.state_reset,
                model=active_model,
            )
        except Exception:
            if carryover_session is not None and first.context_carryover:
                carryover_session.reject_or_reset(seq_num=first.seq_num)
            raise
        if (
            carryover_session is not None
            and auto_ack_carryover
            and any(p.context_carryover for p in sorted_pkts)
        ):
            for idx, p in enumerate(sorted_pkts):
                if p.context_carryover:
                    carryover_session.confirm_ack(
                        p.seq_num, confirmed_bytes=decoded if idx == 0 else b""
                    )
        return decoded

    if len(sorted_pkts) == 1 and decoded_length is not None:
        pkt = sorted_pkts[0]
        try:
            chunk = decode_packet_payload(
                pkt, model=active_model, decoded_length=decoded_length
            )
        except Exception:
            if carryover_session is not None and pkt.context_carryover:
                carryover_session.reject_or_reset(seq_num=pkt.seq_num)
            raise
        if carryover_session is not None and auto_ack_carryover and pkt.context_carryover:
            carryover_session.confirm_ack(pkt.seq_num, confirmed_bytes=chunk)
        return chunk

    decoded_chunks: List[bytes] = []
    for pkt in sorted_pkts:
        try:
            chunk = decode_packet_payload(pkt, model=active_model)
        except Exception:
            if carryover_session is not None and pkt.context_carryover:
                carryover_session.reject_or_reset(seq_num=pkt.seq_num)
            raise
        decoded_chunks.append(chunk)
        if carryover_session is not None and auto_ack_carryover and pkt.context_carryover:
            carryover_session.confirm_ack(pkt.seq_num, confirmed_bytes=chunk)
    return b"".join(decoded_chunks)


class ContextCarryoverSession:
    """
    Maintains a bounded rolling context window synchronized by proof/ACK events.
    Unacknowledged payload bytes remain staged until `confirm_ack(seq_num)` is called,
    preventing sender/receiver drift when packets drop or fail verification.
    """

    def __init__(
        self,
        max_context_bytes: int = 4096,
        encoder_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
        decoder_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
        strict_inorder: bool = False,
    ):
        if max_context_bytes < 0:
            raise ValueError("max_context_bytes must be non-negative")
        self.max_context_bytes = max_context_bytes
        self.encoder_model = encoder_model
        self.decoder_model = decoder_model
        self.strict_inorder = strict_inorder
        self._committed_context = bytearray()
        self._pending_by_seq: Dict[int, bytes] = {}
        self._buffered_acks: Dict[int, bytes] = {}
        self.acked_seqs: List[int] = []

    @property
    def committed_context(self) -> bytes:
        return bytes(self._committed_context)

    @property
    def buffered_ack_seqs(self) -> List[int]:
        return sorted(self._buffered_acks.keys())

    def stage_transmission(self, seq_num: int, plaintext_bytes: bytes) -> None:
        """Record outbound plaintext bytes awaiting delivery proof or link ACK."""
        self._pending_by_seq[seq_num] = bytes(plaintext_bytes)

    def _append_committed(self, data: bytes) -> None:
        if not data or self.max_context_bytes == 0:
            return
        self._committed_context.extend(data)
        overflow = len(self._committed_context) - self.max_context_bytes
        if overflow > 0:
            del self._committed_context[:overflow]

    def _replay_model(
        self,
        model: Optional[Union[PredictiveModel, TokenPredictiveModel]],
        context_bytes: bytes,
    ) -> None:
        if model is None:
            return
        model.reset()
        if hasattr(model, "observe_bytes"):
            model.observe_bytes(context_bytes)  # type: ignore[attr-defined]
            return
        for b in context_bytes:
            model.observe(b)  # type: ignore[union-attr]

    def _sync_models(self) -> bytes:
        snapshot = bytes(self._committed_context)
        self._replay_model(self.encoder_model, snapshot)
        self._replay_model(self.decoder_model, snapshot)
        return snapshot

    def _drain_ready_buffered_acks(self) -> bool:
        """
        Commit any buffered out-of-order ACKs that no longer have an earlier
        pending sequence blocking them. Returns True if any bytes committed.
        """
        if not self._buffered_acks:
            return False

        min_pending = min(self._pending_by_seq) if self._pending_by_seq else None
        ready_seqs = [
            s
            for s in sorted(self._buffered_acks.keys())
            if min_pending is None or s < min_pending
        ]
        if not ready_seqs:
            return False

        for s in ready_seqs:
            payload = self._buffered_acks.pop(s)
            self._append_committed(payload)
            self.acked_seqs.append(s)
        return True

    def confirm_ack(self, seq_num: int, confirmed_bytes: Optional[bytes] = None) -> bytes:
        """
        Commit staged bytes for `seq_num` upon proof/ACK receipt (or buffer until
        earlier pending sequences resolve when `strict_inorder=True`), then
        synchronize encoder and decoder models to the committed rolling context.
        """
        staged = self._pending_by_seq.pop(seq_num, b"")
        self._buffered_acks.pop(seq_num, None)
        payload = staged if confirmed_bytes is None else bytes(confirmed_bytes)

        if self.strict_inorder and self._pending_by_seq:
            earliest_pending = min(self._pending_by_seq)
            if seq_num > earliest_pending:
                self._buffered_acks[seq_num] = payload
                return bytes(self._committed_context)

        self._append_committed(payload)
        self.acked_seqs.append(seq_num)
        self._drain_ready_buffered_acks()
        return self._sync_models()

    def reject_or_reset(self, seq_num: Optional[int] = None, clear_history: bool = False) -> bytes:
        """
        Discard unconfirmed bytes (for `seq_num` or all pending sequences) and
        re-seed models from the last ACK-confirmed context (or empty if `clear_history=True`).
        """
        if seq_num is None:
            self._pending_by_seq.clear()
            self._buffered_acks.clear()
        else:
            self._pending_by_seq.pop(seq_num, None)
            self._buffered_acks.pop(seq_num, None)

        if clear_history:
            self._committed_context.clear()
            self._buffered_acks.clear()
        elif self.strict_inorder:
            self._drain_ready_buffered_acks()

        return self._sync_models()

class LossyWirelessChannel:
    """
    Simulates a lossy wireless transmission medium with packet drop and corruption rates.
    """

    def __init__(
        self,
        drop_rate: float = 0.0,
        corruption_rate: float = 0.0,
        seed: Optional[int] = None,
    ):
        self.drop_rate = drop_rate
        self.corruption_rate = corruption_rate
        self.rng = random.Random(seed)

    def transmit(self, raw_frames: List[bytes]) -> Tuple[List[bytes], Dict[str, int]]:
        """
        Transmit packet frames through the lossy channel.

        Returns:
            Tuple of (received_frames, channel_stats).
        """
        received: List[bytes] = []
        dropped_count = 0
        corrupted_count = 0

        for frame in raw_frames:
            if self.rng.random() < self.drop_rate:
                dropped_count += 1
                continue

            frame_data = bytearray(frame)
            if self.rng.random() < self.corruption_rate and len(frame_data) > 0:
                corrupted_count += 1
                flip_idx = self.rng.randint(0, len(frame_data) - 1)
                frame_data[flip_idx] ^= 0xFF

            received.append(bytes(frame_data))

        stats = {
            "total_sent": len(raw_frames),
            "delivered": len(received),
            "dropped": dropped_count,
            "corrupted": corrupted_count,
        }
        return received, stats

def encode_erasure_burst(
    fragments: Sequence[bytes],
    parity_count: int,
    start_seq: int = 0,
) -> Tuple[List[bytes], List[Tuple[int, bytes]], int]:
    """
    Given `K` ordered wire fragments from a stream-fragmented message, pad to
    equal shard width and generate `M = parity_count` systematic GF(2^8) parity
    shards.

    Returns:
        (padded_data_shards, parity_frames_with_seq, original_stream_bytes)
    """
    k = len(fragments)
    if k == 0 or parity_count <= 0:
        return list(fragments), [], sum(len(f) for f in fragments)

    original_len = sum(len(f) for f in fragments)
    shard_len = max(len(f) for f in fragments)
    padded_data = [f.ljust(shard_len, b"\x00") for f in fragments]
    all_shards = erasure_encode_shards(padded_data, parity_count)

    parity_entries: List[Tuple[int, bytes]] = []
    for idx in range(k, k + parity_count):
        seq = start_seq + idx
        wire_parity = ERASURE_PARITY_HEADER.pack(idx, original_len) + all_shards[idx]
        parity_entries.append((seq, wire_parity))

    return padded_data, parity_entries, original_len


def decode_erasure_burst(
    data_shards_by_idx: Dict[int, bytes],
    parity_frames: List[Tuple[int, bytes]],
    k: int,
    original_stream_len: int,
) -> bytes:
    """
    Reconstruct the exact `original_stream_len` compressed bitstream from any
    `>= K` surviving data and/or parity shards.
    """
    parsed_parity: List[Tuple[int, bytes]] = []
    lengths: List[int] = [len(b) for b in data_shards_by_idx.values() if b]

    for _seq, raw_parity in parity_frames:
        if len(raw_parity) < ERASURE_PARITY_HEADER.size:
            continue
        shard_idx, _orig_len = ERASURE_PARITY_HEADER.unpack_from(raw_parity, 0)
        shard_bytes = raw_parity[ERASURE_PARITY_HEADER.size :]
        parsed_parity.append((shard_idx, shard_bytes))
        if shard_bytes:
            lengths.append(len(shard_bytes))

    if not lengths:
        raise ValueError("No valid shards available for erasure decoding")

    target_shard_len = max(lengths)
    shard_pool: Dict[int, bytes] = {
        idx: (shard.ljust(target_shard_len, b"\x00") if len(shard) < target_shard_len else shard)
        for idx, shard in data_shards_by_idx.items()
    }

    for shard_idx, shard_bytes in parsed_parity:
        if len(shard_bytes) == target_shard_len and shard_idx not in shard_pool:
            shard_pool[shard_idx] = shard_bytes

    reconstructed = erasure_decode_shards(shard_pool, k=k)
    combined = b"".join(reconstructed)
    return combined[:original_stream_len]

def simulate_packet_transfer(
    payload: bytes,
    drop_rate: float = 0.0,
    corruption_rate: float = 0.0,
    max_packet_size: int = DEFAULT_MAX_PACKET_SIZE,
    use_arithmetic_coding: bool = True,
    encoder_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    decoder_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    seed: Optional[int] = None,
    coder: str = CODER_ARITHMETIC,
    reset_model_per_packet: bool = True,
    keyframe_interval: int = 0,
    fec_nsym: int = 0,
    erasure_parity: int = 0,
    is_token_stream: bool = False,
    compact_lorawan: bool = False,
    compress_before_fragment: bool = False,
) -> Dict[str, Union[int, float, bool]]:
    """
    Simulates encoding, framing, optional Reed-Solomon FEC parity protection,
    optional cross-packet K-of-(K+M) erasure coding across stream fragments, and
    transmission over a lossy wireless channel.
    """
    packets = fragment_payload(
        payload,
        max_payload_per_packet=max_packet_size,
        is_token_stream=is_token_stream,
        use_arithmetic_coding=use_arithmetic_coding,
        model=encoder_model,
        reset_model_per_packet=reset_model_per_packet,
        coder=coder,
        keyframe_interval=keyframe_interval,
        compact_lorawan=compact_lorawan,
        compress_before_fragment=compress_before_fragment,
        fec_nsym=fec_nsym,
    )

    k_data = len(packets)
    use_erasure = (
        erasure_parity > 0
        and compress_before_fragment
        and k_data > 1
        and all(p.is_stream_fragment for p in packets)
    )

    parity_meta: List[Tuple[int, bytes, Packet]] = []
    if use_erasure:
        raw_frags = [p.payload for p in packets]
        _, parity_entries, _ = encode_erasure_burst(
            raw_frags,
            parity_count=erasure_parity,
            start_seq=packets[0].seq_num,
        )
        first_pkt = packets[0]
        for p_seq, p_wire in parity_entries:
            p_pkt = Packet(
                seq_num=p_seq,
                payload=p_wire,
                decoded_length=0,
                is_last=False,
                is_token_stream=first_pkt.is_token_stream,
                is_arithmetic_coded=first_pkt.is_arithmetic_coded,
                state_reset=False,
                is_rans=first_pkt.is_rans,
                compact_header=compact_lorawan,
                is_stream_fragment=False,
            )
            parity_meta.append((p_seq, p_wire, p_pkt))

    all_tx_packets = packets + [entry[2] for entry in parity_meta]
    raw_frames = [pkt.serialize(compact=compact_lorawan) for pkt in all_tx_packets]
    wire_frames = (
        [fec_encode_frame(frame, fec_nsym) for frame in raw_frames]
        if fec_nsym > 0
        else raw_frames
    )

    compressed_payload_bytes = sum(len(pkt.payload) for pkt in packets)
    erasure_parity_bytes = sum(len(entry[1]) for entry in parity_meta)
    total_wire_bytes = sum(len(frame) for frame in wire_frames)
    fec_parity_bytes = total_wire_bytes - sum(len(f) for f in raw_frames)

    channel = LossyWirelessChannel(
        drop_rate=drop_rate, corruption_rate=corruption_rate, seed=seed
    )
    delivered_frames, channel_stats = channel.transmit(wire_frames)

    valid_data_packets: List[Packet] = []
    received_parity_frames: List[Tuple[int, bytes]] = []
    crc_errors = 0
    fec_unrecoverable = 0
    fec_corrected_bytes = 0

    for idx, frame in enumerate(delivered_frames):
        try:
            if fec_nsym > 0:
                repaired_frame, fixed = fec_decode_frame(frame, fec_nsym)
                fec_corrected_bytes += fixed
            else:
                repaired_frame = frame
            pkt = Packet.deserialize(
                repaired_frame,
                compact=compact_lorawan,
                decoded_length=(len(payload) if (compact_lorawan and idx == 0) else None),
            )
            if use_erasure and pkt.seq_num >= k_data:
                received_parity_frames.append((pkt.seq_num, pkt.payload))
            else:
                valid_data_packets.append(pkt)
        except ReedSolomonError:
            fec_unrecoverable += 1
        except ValueError:
            crc_errors += 1

    dec_model: Union[PredictiveModel, TokenPredictiveModel] = (
        decoder_model if decoder_model is not None else AdaptiveByteModel()
    )
    sorted_valid = sorted(valid_data_packets, key=lambda p: p.seq_num)

    recovered_chunks: List[bytes] = []
    recovered_bytes = 0

    if any(p.is_stream_fragment for p in sorted_valid):
        first = sorted_valid[0]
        target_len = len(payload) if compact_lorawan else first.decoded_length
        original_stream_len = sum(len(p.payload) for p in packets)

        if len(sorted_valid) == k_data and [p.seq_num for p in sorted_valid] == list(range(k_data)):
            combined_wire = b"".join(p.payload for p in sorted_valid)
            decoded_all = _decode_stream_bytes(
                combined_wire,
                decoded_length=target_len,
                is_arithmetic_coded=first.is_arithmetic_coded,
                is_token_stream=first.is_token_stream,
                is_rans=first.is_rans,
                state_reset=first.state_reset,
                model=dec_model,
            )
            recovered_chunks.append(decoded_all)
            recovered_bytes = len(decoded_all)
        elif use_erasure and (len(sorted_valid) + len(received_parity_frames)) >= k_data:
            try:
                data_map = {p.seq_num: p.payload for p in sorted_valid}
                reconstructed_wire = decode_erasure_burst(
                    data_map,
                    parity_frames=received_parity_frames,
                    k=k_data,
                    original_stream_len=original_stream_len,
                )
                decoded_all = _decode_stream_bytes(
                    reconstructed_wire,
                    decoded_length=target_len,
                    is_arithmetic_coded=first.is_arithmetic_coded,
                    is_token_stream=first.is_token_stream,
                    is_rans=first.is_rans,
                    state_reset=packets[0].state_reset,
                    model=dec_model,
                )
                recovered_chunks.append(decoded_all)
                recovered_bytes = len(decoded_all)
            except (ValueError, ZeroDivisionError):
                pass
    elif not use_erasure:
        in_sync = False
        expected_seq = 0

        for pkt in sorted_valid:
            if pkt.state_reset or reset_model_per_packet:
                in_sync = True
            elif pkt.seq_num != expected_seq:
                in_sync = False

            if in_sync:
                target_len = len(payload) if (compact_lorawan and len(packets) == 1) else None
                decoded_chunk = decode_packet_payload(
                    pkt, model=dec_model, decoded_length=target_len
                )
                recovered_chunks.append(decoded_chunk)
                recovered_bytes += len(decoded_chunk)
                expected_seq = pkt.seq_num + 1

    can_reconstruct = (
        recovered_bytes == len(payload)
        and b"".join(recovered_chunks) == payload
    )

    bits_per_input_byte = (
        (compressed_payload_bytes * 8.0 / len(payload)) if len(payload) > 0 else 0.0
    )

    return {
        "raw_payload_bytes": len(payload),
        "compressed_payload_bytes": compressed_payload_bytes,
        "fec_parity_bytes": fec_parity_bytes,
        "erasure_parity_bytes": erasure_parity_bytes,
        "total_wire_bytes": total_wire_bytes,
        "bits_per_input_byte": round(bits_per_input_byte, 4),
        "total_packets": len(all_tx_packets),
        "packets_sent": channel_stats["total_sent"],
        "packets_dropped": channel_stats["dropped"],
        "packets_corrupted": channel_stats["corrupted"],
        "fec_corrected_bytes": fec_corrected_bytes,
        "fec_unrecoverable": fec_unrecoverable,
        "crc_errors_detected": crc_errors,
        "valid_packets_received": len(valid_data_packets) + len(received_parity_frames),
        "recovered_payload_bytes": recovered_bytes,
        "reconstructed_successfully": can_reconstruct,
    }
