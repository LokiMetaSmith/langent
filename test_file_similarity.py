#!/usr/bin/env python3
"""
test_file_similarity.py - File similarity, predictive transmission simulation, and entropy CLI toolkit.

Provides:
- Rabin-Karp pattern searching (in-memory and chunked streaming)
- SequenceMatcher comparison
- Legacy entropy-pointer transmission simulation (Alice/Bob model)
- Predictive arithmetic coding & online adaptation simulation (CDC + rANS/Arithmetic Coder)
- XOR stream cipher, environmental noise divergence, and predictive residual modeling
- Framed binary packet protocol and lossy wireless channel simulation
- Content-Defined Chunking (CDC) dictionary & shared context cache matching
- Performance benchmarking
"""

import argparse
import difflib
import glob
import os
import sys
import time
from typing import BinaryIO, Generator, List, Optional, Sequence, Tuple, Union

from cdc import (
    SharedContextCache,
    chunk_data,
    encode_cdc_packets,
    evaluate_chunk_overlap,
)
from protocol import AdaptiveByteModel, simulate_packet_transfer
from simulation import (
    EntropyStream,
    OnlineContextModel,
    compare_transmission_strategies,
    decode_transmission,
    encode_transmission,
    run_predictive_simulation,
    run_simulation,
)
from xor_stream import run_predictive_residual_simulation, run_xor_simulation


def rabin_karp_matcher(
    text: Union[str, bytes],
    pattern: Union[str, bytes],
    d: int = 256,
    q: int = 2147483647,
) -> List[int]:
    """
    Search for occurrences of pattern in text using the Rabin-Karp algorithm.
    """
    if isinstance(text, str):
        text_bytes = [ord(c) for c in text]
    else:
        text_bytes = list(text)

    if isinstance(pattern, str):
        pattern_bytes = [ord(c) for c in pattern]
    else:
        pattern_bytes = list(pattern)

    n = len(text_bytes)
    m = len(pattern_bytes)

    if m == 0 or n == 0 or m > n:
        return []

    h = pow(d, m - 1, q)
    p = 0
    t = 0
    result: List[int] = []

    # Preprocessing / initial hash calculation
    for i in range(m):
        p = (d * p + pattern_bytes[i]) % q
        t = (d * t + text_bytes[i]) % q

    # Slide window over text
    for s in range(n - m + 1):
        if p == t:
            if pattern_bytes == text_bytes[s : s + m]:
                result.append(s)
        if s < n - m:
            t = (t - h * text_bytes[s]) % q
            t = (t * d + text_bytes[s + m]) % q
            t = (t + q) % q

    return result


def stream_rabin_karp_matcher(
    stream: BinaryIO,
    pattern: bytes,
    chunk_size: int = 65536,
    d: int = 256,
    q: int = 2147483647,
) -> Generator[int, None, None]:
    """
    Stream-based Rabin-Karp matcher for large files without loading entire file into memory.
    """
    m = len(pattern)
    if m == 0:
        return

    pattern_bytes = list(pattern)
    h = pow(d, m - 1, q)
    p = 0
    for i in range(m):
        p = (d * p + pattern_bytes[i]) % q

    window = bytearray(stream.read(m))
    if len(window) < m:
        return

    t = 0
    for b in window:
        t = (d * t + b) % q

    offset = 0
    if p == t and list(window) == pattern_bytes:
        yield offset

    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break

        for byte_val in chunk:
            first_byte = window.pop(0)
            window.append(byte_val)
            offset += 1

            t = (t - h * first_byte) % q
            t = (t * d + byte_val) % q
            t = (t + q) % q

            if p == t and list(window) == pattern_bytes:
                yield offset


def find_longest_match(
    data_a: bytes, data_b: bytes
) -> Tuple[int, int, int]:
    """Find the longest common subsequence match between two binary sequences."""
    matcher = difflib.SequenceMatcher(None, data_a, data_b)
    match = matcher.find_longest_match(0, len(data_a), 0, len(data_b))
    return (match.a, match.b, match.size)


def compare_files(
    capture_path: str, target_path: str
) -> Tuple[int, List[Tuple[str, int, int, int, int]]]:
    """Compare a capture file against a target file using SequenceMatcher."""
    with open(capture_path, "rb") as fa:
        data_a = fa.read()
    with open(target_path, "rb") as fb:
        data_b = fb.read()

    matcher = difflib.SequenceMatcher(None, data_a, data_b)
    opcodes = matcher.get_opcodes()

    total_delta = 0
    for tag, alo, ahi, blo, bhi in opcodes:
        total_delta += (bhi - blo) - 5

    return total_delta, opcodes


def compare_downloads(capture_path: str, glob_pattern: str) -> List[Tuple[str, int, int, int]]:
    """Compare a capture file against all files matching a glob pattern."""
    if not os.path.exists(capture_path):
        raise FileNotFoundError(f"Capture file not found: {capture_path}")

    with open(capture_path, "rb") as fa:
        data_a = fa.read()

    results = []
    for infile in glob.iglob(glob_pattern):
        if os.path.isfile(infile):
            with open(infile, "rb") as fb:
                data_b = fb.read()
            a_idx, b_idx, size = find_longest_match(data_a, data_b)
            results.append((infile, a_idx, b_idx, size))
            print(
                f"{infile}: longest match at capture offset {a_idx}, "
                f"target offset {b_idx}, length {size}"
            )
    return results


def run_benchmark(size: int = 1_000_000, pattern_len: int = 16) -> int:
    """Run benchmark comparing Rabin-Karp against built-in search on random bytes."""
    import random

    print(f"Generating {size:,} bytes of synthetic entropy stream...")
    rng = random.Random(1337)
    data = (
        rng.randbytes(size)
        if hasattr(rng, "randbytes")
        else rng.getrandbits(size * 8).to_bytes(size, "big")
    )

    target_offset = size // 2
    pattern = (
        rng.randbytes(pattern_len)
        if hasattr(rng, "randbytes")
        else rng.getrandbits(pattern_len * 8).to_bytes(pattern_len, "big")
    )
    data = data[:target_offset] + pattern + data[target_offset + pattern_len :]

    print(f"Benchmarking Rabin-Karp pattern search (pattern length: {pattern_len} bytes)...")
    t0 = time.perf_counter()
    matches = rabin_karp_matcher(data, pattern)
    elapsed_rk = time.perf_counter() - t0
    speed_rk = (size / (1024 * 1024)) / elapsed_rk if elapsed_rk > 0 else 0

    print(f"Rabin-Karp found match at: {matches} in {elapsed_rk:.4f}s ({speed_rk:.2f} MB/s)")

    print("Benchmarking Python built-in bytes.find()...")
    t1 = time.perf_counter()
    builtin_match = data.find(pattern)
    elapsed_builtin = time.perf_counter() - t1
    speed_builtin = (size / (1024 * 1024)) / elapsed_builtin if elapsed_builtin > 0 else 0

    print(
        f"Built-in find at: {builtin_match} in {elapsed_builtin:.4f}s ({speed_builtin:.2f} MB/s)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="langent",
        description="Langent - Predictive arithmetic compression and wireless entropy toolkit.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to run")

    # downloads subcommand
    downloads_parser = subparsers.add_parser(
        "downloads", help="Compare a capture file against a pattern of files."
    )
    downloads_parser.add_argument(
        "--capture", "-c", required=True, help="Path to capture reference file"
    )
    downloads_parser.add_argument(
        "--pattern", "-p", required=True, help="Glob pattern for target files to compare"
    )

    # file subcommand
    file_parser = subparsers.add_parser(
        "file", help="Compare a single file against a capture reference file."
    )
    file_parser.add_argument(
        "--capture", "-c", required=True, help="Path to capture reference file"
    )
    file_parser.add_argument(
        "--target", "-t", required=True, help="Path to target file"
    )

    # rabin subcommand
    rabin_parser = subparsers.add_parser(
        "rabin", help="Search for a pattern or file in capture data using Rabin-Karp."
    )
    rabin_parser.add_argument(
        "--capture", "-c", required=True, help="Path to capture reference file"
    )
    group = rabin_parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--pattern", "-p", help="Literal text/bytes pattern to search for"
    )
    group.add_argument(
        "--pattern-file", "-f", help="Path to pattern file to search for"
    )
    rabin_parser.add_argument(
        "-d", "--radix", type=int, default=256, help="Radix/alphabet size (default: 256)"
    )
    rabin_parser.add_argument(
        "-q",
        "--modulus",
        type=int,
        default=2147483647,
        help="Modulus prime (default: 2147483647)",
    )
    rabin_parser.add_argument(
        "--stream", action="store_true", help="Process capture in streaming mode chunk by chunk"
    )

    # simulate subcommand (legacy uniform-entropy pointer baseline)
    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Simulate legacy uniform-entropy pointer transmission between Alice and Bob.",
    )
    simulate_parser.add_argument(
        "--target", "-t", required=True, help="Payload file to transmit"
    )
    entropy_group = simulate_parser.add_mutually_exclusive_group(required=True)
    entropy_group.add_argument(
        "--seed", "-s", type=int, help="PRNG integer seed for shared entropy"
    )
    entropy_group.add_argument(
        "--entropy-file", "-e", help="Path to shared entropy reference file"
    )
    simulate_parser.add_argument(
        "--entropy-size",
        type=int,
        default=1_000_000,
        help="Size of PRNG entropy stream (default: 1,000,000)",
    )
    simulate_parser.add_argument(
        "--min-match", type=int, default=8, help="Minimum match length in bytes (default: 8)"
    )

    # predict subcommand (predictive arithmetic coding + CDC simulation)
    predict_parser = subparsers.add_parser(
        "predict",
        help="Simulate predictive arithmetic coding transmission and benchmark time-for-space savings.",
    )
    predict_parser.add_argument(
        "--target", "-t", required=True, help="Payload file to compress and transmit"
    )
    predict_parser.add_argument(
        "--model",
        choices=["context", "adaptive"],
        default="context",
        help="Predictive model: 'context' (Order-1 Markov) or 'adaptive' (unigram Laplace) (default: context)",
    )
    predict_parser.add_argument(
        "--cache-file",
        "-c",
        default=None,
        help="Optional shared reference file to pre-populate SharedContextCache",
    )
    predict_parser.add_argument(
        "--no-cdc",
        action="store_true",
        help="Use fixed 1024-byte packet boundaries instead of content-defined chunking",
    )
    predict_parser.add_argument(
        "--drop-rate",
        type=float,
        default=0.0,
        help="Simulated wireless packet drop rate (default: 0.0)",
    )
    predict_parser.add_argument(
        "--corruption-rate",
        type=float,
        default=0.0,
        help="Simulated wireless packet corruption rate (default: 0.0)",
    )
    predict_parser.add_argument(
        "--compare-legacy",
        action="store_true",
        help="Also run legacy uniform-entropy pointer baseline side-by-side",
    )
    predict_parser.add_argument(
        "--seed", type=int, default=42, help="PRNG seed for channel/baseline comparison (default: 42)"
    )

    # xor subcommand
    xor_parser = subparsers.add_parser(
        "xor",
        help="Simulate XOR stream cipher, noise divergence, or predictive residual entropy.",
    )
    xor_parser.add_argument(
        "--target", "-t", required=True, help="Message file to encrypt/transmit"
    )
    xor_entropy_group = xor_parser.add_mutually_exclusive_group(required=False)
    xor_entropy_group.add_argument(
        "--seed", "-s", type=int, help="PRNG integer seed for shared entropy pad"
    )
    xor_entropy_group.add_argument(
        "--entropy-file", "-e", help="Path to shared entropy pad file"
    )
    xor_parser.add_argument(
        "--predictive",
        action="store_true",
        help="Evaluate predictive residual stream (R = M ^ M_hat) instead of uniform OTP",
    )
    xor_parser.add_argument(
        "--ber",
        type=float,
        default=0.0,
        help="Simulated receiver/state bit error rate (default: 0.0)",
    )
    xor_parser.add_argument(
        "--noise-seed",
        type=int,
        default=None,
        help="PRNG seed for reproducible noise generation",
    )

    # channel subcommand
    channel_parser = subparsers.add_parser(
