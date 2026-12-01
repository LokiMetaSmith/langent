"""
protocol.py - Predictive Arithmetic Framing Protocol and Lossy Channel Simulator for Langent.

Implements finite-precision integer arithmetic coding and rANS driven by a shared
deterministic predictive model, packet-isolated coder states and keyframe intervals
to bound error propagation over lossy wireless links, Reed-Solomon FEC integration,
CRC32 integrity verification, and channel simulation.
"""

import bisect
import random
import struct
import zlib
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, Union

from fec import ReedSolomonError, fec_decode_frame, fec_encode_frame

MAGIC_BYTES = b"LN"  # Langent Network protocol identifier
PROTOCOL_VERSION = 2

# Packet header format (Version 2):
# Magic:          2 bytes ('LN')
# Version:        1 byte  (uint8)
# Flags:          1 byte  (uint8)
# Sequence Num:   4 bytes (uint32)
# Decoded Length: 4 bytes (uint32) -> exact symbol/byte count for entropy decoding termination
# Payload Length: 2 bytes (uint16) -> wire byte length of compressed payload
# Header total  = 14 bytes
# Followed by:
# Payload:        N bytes
# CRC32 Checksum: 4 bytes (uint32)
HEADER_STRUCT = struct.Struct(">2s B B I I H")
CRC_STRUCT = struct.Struct(">I")

FLAG_LAST_PACKET = 0x01
FLAG_TOKEN_STREAM = 0x02
FLAG_ARITHMETIC_CODED = 0x04
FLAG_STATE_RESET = 0x08  # Coder interval (and optionally model state) resets on this packet
FLAG_RANS_CODED = 0x10  # Entropy-coded payload uses the rANS backend instead of the arithmetic coder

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


class PredictiveModel(Protocol):
    """
    Interface for any shared deterministic predictor (e.g., quantized neural net,
    n-gram model, or PRNG-seeded online learner).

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
        cdf = [0] * (self._vocab_size + 1)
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


class Packet:
    """
    Structured packet frame with CRC32 integrity checking and independent coder state support.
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
    ):
        """
        `is_arithmetic_coded` marks the payload as entropy-coded by a shared predictor.
        `is_rans` additionally selects the rANS backend for that entropy-coded payload.
        """
        self.seq_num = seq_num
        self.payload = payload
        self.decoded_length = len(payload) if decoded_length is None else decoded_length
        self.is_last = is_last
        self.is_token_stream = is_token_stream
        self.is_arithmetic_coded = is_arithmetic_coded
        self.state_reset = state_reset
        self.is_rans = is_rans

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
        return f

    @property
    def coder(self) -> Optional[str]:
        """Entropy coder backend for this packet, or None if the payload is raw."""
        if not self.is_arithmetic_coded:
            return None
        return CODER_RANS if self.is_rans else CODER_ARITHMETIC

    def serialize(self) -> bytes:
        """Serialize packet into binary frame with CRC32."""
        header = HEADER_STRUCT.pack(
            MAGIC_BYTES,
            PROTOCOL_VERSION,
            self.flags,
            self.seq_num,
            self.decoded_length,
            len(self.payload),
        )
        body = header + self.payload
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + CRC_STRUCT.pack(crc)

    @classmethod
    def deserialize(cls, data: bytes) -> "Packet":
        """
        Deserialize and validate packet frame.
        Raises ValueError if invalid magic, version, length, or CRC failure.
        """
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
            decoded_length=decoded_len,
            is_last=bool(flags & FLAG_LAST_PACKET),
            is_token_stream=bool(flags & FLAG_TOKEN_STREAM),
            is_arithmetic_coded=bool(flags & FLAG_ARITHMETIC_CODED),
            state_reset=bool(flags & FLAG_STATE_RESET),
            is_rans=bool(flags & FLAG_RANS_CODED),
        )


def fragment_payload(
    payload: bytes,
    max_payload_per_packet: int = DEFAULT_MAX_PACKET_SIZE,
    is_token_stream: bool = False,
    use_arithmetic_coding: bool = True,
    model: Optional[PredictiveModel] = None,
    reset_model_per_packet: bool = True,
    coder: str = CODER_ARITHMETIC,
    keyframe_interval: int = 0,
    start_seq: int = 0,
) -> List[Packet]:
    """
    Fragments a payload into framed Packet objects.

    When `use_arithmetic_coding=True`, each chunk is entropy-coded with the selected
    `coder` backend ("arithmetic" or "rans").

    - `reset_model_per_packet=True` (default): every packet is a self-contained
      keyframe (`state_reset=True`) so drops never desynchronize later packets.
    - `reset_model_per_packet=False`: the predictive model keeps adapting across
      packets (sliding-window context carryover). The first packet, and every
      `keyframe_interval`-th packet when > 0, is still emitted as a keyframe so the
      receiver has bounded resynchronization points.
    """
    if coder not in CODERS:
        raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")
    use_rans = use_arithmetic_coding and coder == CODER_RANS
    if not payload:
        return [
            Packet(
                start_seq,
                b"",
                decoded_length=0,
                is_last=True,
                is_token_stream=is_token_stream,
                is_arithmetic_coded=use_arithmetic_coding,
                state_reset=True,
                is_rans=use_rans,
            )
        ]

    active_model = model if model is not None else AdaptiveByteModel()
    packets: List[Packet] = []
    total_len = len(payload)
    seq = start_seq

    for offset in range(0, total_len, max_payload_per_packet):
        raw_chunk = payload[offset : offset + max_payload_per_packet]
        is_last = (offset + max_payload_per_packet) >= total_len

        index = seq - start_seq
        is_keyframe = (
            reset_model_per_packet
            or index == 0
            or (keyframe_interval > 0 and index % keyframe_interval == 0)
        )

        if use_arithmetic_coding:
            if is_keyframe:
                active_model.reset()
            wire_payload = entropy_encode_bytes(raw_chunk, model=active_model, coder=coder)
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
            )
        )
        seq += 1

    return packets


def decode_packet_payload(
    pkt: Packet,
    model: Optional[PredictiveModel] = None,
) -> bytes:
    """Decode a single Packet's payload (decompressing if entropy-coded)."""
    if not pkt.is_arithmetic_coded:
        return pkt.payload

    active_model = model if model is not None else AdaptiveByteModel()
    if pkt.state_reset:
        active_model.reset()
    if pkt.is_rans:
        return rans_decode_bytes(
            pkt.payload, decoded_length=pkt.decoded_length, model=active_model
        )
    return arithmetic_decode_bytes(
        pkt.payload, decoded_length=pkt.decoded_length, model=active_model
    )


def reassemble_packets(
    packets: List[Packet],
    model: Optional[PredictiveModel] = None,
) -> bytes:
    """
    Reassembles and decodes ordered packets into original payload bytes.
    Verifies sequential order.
    """
    if not packets:
        return b""

    sorted_pkts = sorted(packets, key=lambda p: p.seq_num)

    for i, pkt in enumerate(sorted_pkts):
        if pkt.seq_num != i:
            raise ValueError(f"Missing packet sequence: expected #{i}, found #{pkt.seq_num}")

    active_model = model if model is not None else AdaptiveByteModel()
    decoded_chunks = [decode_packet_payload(pkt, model=active_model) for pkt in sorted_pkts]
    return b"".join(decoded_chunks)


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


def simulate_packet_transfer(
    payload: bytes,
    drop_rate: float = 0.0,
    corruption_rate: float = 0.0,
    max_packet_size: int = DEFAULT_MAX_PACKET_SIZE,
    use_arithmetic_coding: bool = True,
    encoder_model: Optional[PredictiveModel] = None,
    decoder_model: Optional[PredictiveModel] = None,
    seed: Optional[int] = None,
    coder: str = CODER_ARITHMETIC,
    reset_model_per_packet: bool = True,
    keyframe_interval: int = 0,
    fec_nsym: int = 0,
) -> Dict[str, Union[int, float, bool]]:
    """
    Simulates encoding, framing, optional Reed-Solomon FEC parity protection,
    and transmission over a lossy wireless channel.
    """
    packets = fragment_payload(
        payload,
        max_payload_per_packet=max_packet_size,
        use_arithmetic_coding=use_arithmetic_coding,
        model=encoder_model,
        reset_model_per_packet=reset_model_per_packet,
        coder=coder,
        keyframe_interval=keyframe_interval,
    )
    raw_frames = [pkt.serialize() for pkt in packets]
    wire_frames = (
        [fec_encode_frame(frame, fec_nsym) for frame in raw_frames]
        if fec_nsym > 0
        else raw_frames
    )

    compressed_payload_bytes = sum(len(pkt.payload) for pkt in packets)
    total_wire_bytes = sum(len(frame) for frame in wire_frames)
    fec_parity_bytes = total_wire_bytes - sum(len(f) for f in raw_frames)

    channel = LossyWirelessChannel(
        drop_rate=drop_rate, corruption_rate=corruption_rate, seed=seed
    )
    delivered_frames, channel_stats = channel.transmit(wire_frames)

    valid_packets: List[Packet] = []
    crc_errors = 0
    fec_unrecoverable = 0
    fec_corrected_bytes = 0

    for frame in delivered_frames:
        try:
            if fec_nsym > 0:
                repaired_frame, fixed = fec_decode_frame(frame, fec_nsym)
                fec_corrected_bytes += fixed
            else:
                repaired_frame = frame
            pkt = Packet.deserialize(repaired_frame)
            valid_packets.append(pkt)
        except ReedSolomonError:
            fec_unrecoverable += 1
        except ValueError:
            crc_errors += 1

    # Single synchronized pass tracking keyframe boundaries and sequence continuity
    dec_model = decoder_model if decoder_model is not None else AdaptiveByteModel()
    sorted_valid = sorted(valid_packets, key=lambda p: p.seq_num)

    recovered_chunks: List[bytes] = []
    recovered_bytes = 0
    in_sync = False
    expected_seq = 0

    for pkt in sorted_valid:
        if pkt.state_reset or reset_model_per_packet:
            in_sync = True
        elif pkt.seq_num != expected_seq:
            in_sync = False

        if in_sync:
            decoded_chunk = decode_packet_payload(pkt, model=dec_model)
            recovered_chunks.append(decoded_chunk)
            recovered_bytes += len(decoded_chunk)
            expected_seq = pkt.seq_num + 1

    can_reconstruct = (
        len(sorted_valid) == len(packets)
        and recovered_bytes == len(payload)
        and b"".join(recovered_chunks) == payload
    )

    bits_per_input_byte = (
        (compressed_payload_bytes * 8.0 / len(payload)) if len(payload) > 0 else 0.0
    )

    return {
        "raw_payload_bytes": len(payload),
        "compressed_payload_bytes": compressed_payload_bytes,
        "fec_parity_bytes": fec_parity_bytes,
        "total_wire_bytes": total_wire_bytes,
        "bits_per_input_byte": round(bits_per_input_byte, 4),
        "total_packets": len(packets),
        "packets_sent": channel_stats["total_sent"],
        "packets_dropped": channel_stats["dropped"],
        "packets_corrupted": channel_stats["corrupted"],
        "fec_corrected_bytes": fec_corrected_bytes,
        "fec_unrecoverable": fec_unrecoverable,
        "crc_errors_detected": crc_errors,
        "valid_packets_received": len(valid_packets),
        "recovered_payload_bytes": recovered_bytes,
        "reconstructed_successfully": can_reconstruct,
    }
