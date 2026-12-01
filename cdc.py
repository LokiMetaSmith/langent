"""
cdc.py - Content-Defined Chunking (CDC) and Sync-Boundary Framing for Langent.

Splits arbitrary binary data into variable-size chunks using a rolling polynomial
hash boundary (Rabin-style fingerprinting). In Langent's predictive architecture,
CDC boundaries serve two functions:
1. Shift-resilient resynchronization points for entropy-coded packets.
2. Exact deduplication against shared structured history/context stores
   (replacing the ineffective uniform-entropy dictionary lookup).
"""

import hashlib
from typing import Dict, List, NamedTuple, Optional, Set, Tuple, Union

from protocol import (
    AdaptiveByteModel,
    CODER_ARITHMETIC,
    CODER_RANS,
    CODERS,
    Packet,
    PredictiveModel,
    TokenPredictiveModel,
    entropy_encode_bytes,
    token_encode_bytes,
)


class Chunk(NamedTuple):
    offset: int
    length: int
    digest: str  # SHA-256 hex digest
    data: bytes


DEFAULT_MIN_CHUNK_SIZE = 256
DEFAULT_AVG_CHUNK_SIZE = 1024
DEFAULT_MAX_CHUNK_SIZE = 1400
DEFAULT_CHUNK_MASK = 0x3FF  # 1024-byte average chunk boundary mask (MTU-aligned)


def mask_for_avg_size(avg_size: int) -> int:
    """Boundary mask whose expected trigger spacing ~= the largest power of two <= avg_size."""
    if avg_size <= 1:
        return 0
    return (1 << (avg_size.bit_length() - 1)) - 1


def chunk_data(
    data: bytes,
    min_size: int = DEFAULT_MIN_CHUNK_SIZE,
    avg_size: int = DEFAULT_AVG_CHUNK_SIZE,
    max_size: int = DEFAULT_MAX_CHUNK_SIZE,
    mask: Optional[int] = None,
) -> List[Chunk]:
    """
    Partition byte data into variable-sized chunks using a rolling hash boundary.
    """
    if mask is None:
        mask = mask_for_avg_size(avg_size)
    if not data:
        return []

    chunks: List[Chunk] = []
    n = len(data)
    start = 0

    # Rolling hash parameters
    window_size = 16
    radix = 256
    modulus = 2147483647
    h_multiplier = pow(radix, window_size - 1, modulus)

    while start < n:
        remaining = n - start
        if remaining <= min_size:
            chunk_bytes = data[start:n]
            digest = hashlib.sha256(chunk_bytes).hexdigest()
            chunks.append(Chunk(start, len(chunk_bytes), digest, chunk_bytes))
            break

        # Calculate initial rolling hash over the window
        eff_window = min(window_size, min_size)
        window_start = start + min_size - eff_window
        w_bytes = data[window_start : window_start + eff_window]
        h = 0
        for b in w_bytes:
            h = (radix * h + b) % modulus

        split_found = False
        limit = min(n, start + max_size)

        for curr_pos in range(start + min_size, limit):
            b_in = data[curr_pos]
            b_out = data[curr_pos - window_size]

            # Update rolling hash
            h = (h - h_multiplier * b_out) % modulus
            h = (h * radix + b_in) % modulus
            h = (h + modulus) % modulus

            # Check boundary condition
            if (h & mask) == 0:
                chunk_len = curr_pos - start + 1
                chunk_bytes = data[start : start + chunk_len]
                digest = hashlib.sha256(chunk_bytes).hexdigest()
                chunks.append(Chunk(start, chunk_len, digest, chunk_bytes))
                start = curr_pos + 1
                split_found = True
                break

        if not split_found:
            # Reached max_size or EOF without trigger
            chunk_len = min(max_size, remaining)
            chunk_bytes = data[start : start + chunk_len]
            digest = hashlib.sha256(chunk_bytes).hexdigest()
            chunks.append(Chunk(start, chunk_len, digest, chunk_bytes))
            start += chunk_len

    return chunks


class SharedContextCache:
    """
    Synchronized content-addressed cache of previously seen structured chunks
    shared between sender and receiver (e.g., prior transmissions or common templates).
    """

    def __init__(self) -> None:
        self._chunks: Dict[str, bytes] = {}

    def add_data(
        self,
        data: bytes,
        min_size: int = DEFAULT_MIN_CHUNK_SIZE,
        avg_size: int = DEFAULT_AVG_CHUNK_SIZE,
        max_size: int = DEFAULT_MAX_CHUNK_SIZE,
        mask: Optional[int] = None,
    ) -> List[Chunk]:
        chunks = chunk_data(
            data, min_size=min_size, avg_size=avg_size, max_size=max_size, mask=mask
        )
        for c in chunks:
            self._chunks[c.digest] = c.data
        return chunks

    def contains(self, digest: str) -> bool:
        return digest in self._chunks

    def get(self, digest: str) -> Optional[bytes]:
        return self._chunks.get(digest)

    def __len__(self) -> int:
        return len(self._chunks)


def encode_cdc_packets(
    payload: bytes,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    context_cache: Optional[SharedContextCache] = None,
    min_size: int = DEFAULT_MIN_CHUNK_SIZE,
    avg_size: int = DEFAULT_AVG_CHUNK_SIZE,
    max_size: int = DEFAULT_MAX_CHUNK_SIZE,
    mask: Optional[int] = None,
    start_seq: int = 0,
    coder: str = CODER_ARITHMETIC,
    is_token_stream: bool = False,
) -> Tuple[List[Packet], Dict[str, int]]:
    """
    Partition `payload` along content-defined boundaries and encode each chunk into an
    independent, state-reset Packet.

    - If `context_cache` already holds a chunk's SHA-256 digest, emits a compact
      32-byte raw digest reference packet (`is_arithmetic_coded=False`, `decoded_length=chunk.length`).
    - Otherwise, resets the predictive model and entropy-codes the chunk into a
      self-contained packet (`is_arithmetic_coded=True`, `state_reset=True`), either
      byte-by-byte or as variable-length subword BPE tokens (`is_token_stream=True`).
    """
    if coder not in CODERS:
        raise ValueError(f"Unknown coder '{coder}'; expected one of {CODERS}")
    use_rans = coder == CODER_RANS

    if not payload:
        return (
            [
                Packet(
                    start_seq,
                    b"",
                    decoded_length=0,
                    is_last=True,
                    is_token_stream=is_token_stream,
                    is_arithmetic_coded=True,
                    state_reset=True,
                    is_rans=use_rans,
                )
            ],
            {"total_chunks": 0, "cache_hits": 0, "encoded_chunks": 0},
        )

    chunks = chunk_data(
        payload, min_size=min_size, avg_size=avg_size, max_size=max_size, mask=mask
    )
    active_model: Union[PredictiveModel, TokenPredictiveModel] = (
        model if model is not None else AdaptiveByteModel()
    )
    packets: List[Packet] = []

    cache_hits = 0
    encoded_chunks = 0

    for idx, chunk in enumerate(chunks):
        seq = start_seq + idx
        is_last = idx == (len(chunks) - 1)

        if context_cache is not None and context_cache.contains(chunk.digest):
            cache_hits += 1
            packets.append(
                Packet(
                    seq_num=seq,
                    payload=bytes.fromhex(chunk.digest),
                    decoded_length=chunk.length,
                    is_last=is_last,
                    is_token_stream=False,
                    is_arithmetic_coded=False,
                    state_reset=True,
                    is_rans=False,
                )
            )
        else:
            encoded_chunks += 1
            active_model.reset()
            if is_token_stream:
                wire_payload = token_encode_bytes(chunk.data, model=active_model, coder=coder)  # type: ignore[arg-type]
            else:
                wire_payload = entropy_encode_bytes(chunk.data, model=active_model, coder=coder)  # type: ignore[arg-type]
            packets.append(
                Packet(
                    seq_num=seq,
                    payload=wire_payload,
                    decoded_length=chunk.length,
                    is_last=is_last,
                    is_token_stream=is_token_stream,
                    is_arithmetic_coded=True,
                    state_reset=True,
                    is_rans=use_rans,
                )
            )

    stats = {
        "total_chunks": len(chunks),
        "cache_hits": cache_hits,
        "encoded_chunks": encoded_chunks,
    }
    return packets, stats


def evaluate_chunk_overlap(
    payload: bytes,
    entropy: bytes,
    min_size: int = DEFAULT_MIN_CHUNK_SIZE,
    avg_size: int = DEFAULT_AVG_CHUNK_SIZE,
    max_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> Dict[str, object]:
    """
    Baseline diagnostic: chunks both `payload` and a reference stream (`entropy` or
    prior structured history) to measure exact SHA-256 chunk hit rates.
    Demonstrates ~0.0 hit rate against uniform noise vs. high hit rates against
    shared structured state.
    """
    payload_chunks = chunk_data(payload, min_size=min_size, avg_size=avg_size, max_size=max_size)
    entropy_chunks = chunk_data(entropy, min_size=min_size, avg_size=avg_size, max_size=max_size)

    entropy_digests: Set[str] = {c.digest for c in entropy_chunks}

    matched_chunks = 0
    matched_bytes = 0

    for c in payload_chunks:
        if c.digest in entropy_digests:
            matched_chunks += 1
            matched_bytes += c.length

    total_chunks = len(payload_chunks)
    total_bytes = len(payload)
    chunk_hit_ratio = matched_chunks / total_chunks if total_chunks > 0 else 0.0
    byte_hit_ratio = matched_bytes / total_bytes if total_bytes > 0 else 0.0

    return {
        "payload_bytes": total_bytes,
        "payload_chunks": total_chunks,
        "entropy_chunks": len(entropy_chunks),
        "matched_chunks": matched_chunks,
        "matched_bytes": matched_bytes,
        "chunk_hit_ratio": round(chunk_hit_ratio, 4),
        "byte_hit_ratio": round(byte_hit_ratio, 4),
    }
