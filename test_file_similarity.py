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
- Hutter total-cost amortization benchmarking
- Network-port LLM predictive coding adapter (byte-level and subword BPE token streams)
"""

import argparse
import difflib
import glob
import inspect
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
from llm_predictor import (
    DEFAULT_LLM_HOST,
    DEFAULT_LLM_PORT,
    LLMPredictiveModel,
    LLMTokenPredictiveModel,
)
from protocol import (
    CODER_ARITHMETIC,
    CODER_RANS,
    CODERS,
    DEFAULT_MAX_PACKET_SIZE,
    AdaptiveByteModel,
    PredictiveModel,
    TokenPredictiveModel,
    simulate_packet_transfer,
)
from simulation import (
    EntropyStream,
    NGramContextModel,
    OnlineContextModel,
    benchmark_hutter_amortization,
    benchmark_short_telemetry_frames,
    compare_transmission_strategies,
    decode_transmission,
    encode_transmission,
    get_lorawan_profile,
    profile_lorawan_transmission,
    run_predictive_simulation,
    run_simulation,
    simulate_shard_chain,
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


def _add_framing_args(parser: argparse.ArgumentParser) -> None:
    """Attach MTU packet-size and compact LoRaWAN header flags to subcommands."""
    parser.add_argument(
        "--max-packet-size",
        "--packet-size",
        dest="max_packet_size",
        type=int,
        default=DEFAULT_MAX_PACKET_SIZE,
        help=f"Maximum wire packet size in bytes (e.g., 53 for LoRaWAN US915 DR1; default: {DEFAULT_MAX_PACKET_SIZE})",
    )
    parser.add_argument(
        "--compact-lorawan",
        action="store_true",
        help="Use 2-byte compact LoRaWAN header ([flags, seq]) and compress before MTU fragmentation",
    )
    parser.add_argument(
        "--shard-chain",
        action="store_true",
        help="Enable per-shard hash-chain framing and ShardSyncManager",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="Target shard ID (0..4095) when --shard-chain is enabled",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="Partition synthetic/telemetry records across K shards (1..4096, default: 1)",
    )
    parser.add_argument(
        "--chain-tag-bits",
        type=int,
        choices=[8, 16],
        default=16,
        help="Chain digest width in bits (default: 16)",
    )
    parser.add_argument(
        "--anchor-interval",
        type=int,
        default=16,
        help="Emit a DType == 1 Sync Anchor every N updates per shard (0 disables periodic anchors, default: 16)",
    )
    parser.add_argument(
        "--reorder-window",
        type=int,
        default=4,
        help="Max out-of-order frames buffered per shard while waiting for a missing parent link (default: 4)",
    )
    parser.add_argument(
        "--universal-base-only",
        action="store_true",
        help="Force CtxMode = UNIVERSAL_BASE (00) so receivers without shard context can decode",
    )


def _create_model(
    model_name: str,
    prior_bytes: bytes = b"",
    min_count: int = 1,
    llm_host: str = DEFAULT_LLM_HOST,
    llm_port: int = DEFAULT_LLM_PORT,
    llm_model: str = "local-model",
    llm_endpoint: str = "/v1/completions",
    token_stream: bool = False,
    llm_system_prompt: str = "",
) -> Union[PredictiveModel, TokenPredictiveModel]:
    """Instantiate a deterministic predictive model (local n-gram/Markov or network LLM port)."""
    if model_name == "llm":
        cls = LLMTokenPredictiveModel if token_stream else LLMPredictiveModel
        return cls(
            host=llm_host,
            port=llm_port,
            model_name=llm_model,
            endpoint_path=llm_endpoint,
            system_prompt=llm_system_prompt,
        )
    if model_name == "adaptive":
        return AdaptiveByteModel()
    if model_name == "context":
        return (
            OnlineContextModel.from_corpus(prior_bytes)
            if prior_bytes
            else OnlineContextModel()
        )
    if model_name == "ngram":
        if not prior_bytes:
            return NGramContextModel()
        if "min_count" in inspect.signature(NGramContextModel.from_corpus).parameters:
            return NGramContextModel.from_corpus(prior_bytes, min_count=min_count)
        return NGramContextModel.from_corpus(prior_bytes)
    raise ValueError(f"Unknown predictive model: {model_name}")


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    """Attach network-port LLM flags to subcommands that instantiate a PredictiveModel."""
    parser.add_argument(
        "--llm-host",
        default=DEFAULT_LLM_HOST,
        help=f"Hostname or IP of local/remote LLM server when --model llm (default: {DEFAULT_LLM_HOST})",
    )
    parser.add_argument(
        "--llm-port",
        type=int,
        default=DEFAULT_LLM_PORT,
        help=f"Network port of local/remote LLM server when --model llm (default: {DEFAULT_LLM_PORT})",
    )
    parser.add_argument(
        "--llm-model",
        default="local-model",
        help="Model identifier sent to OpenAI-compatible /v1/completions endpoint (default: local-model)",
    )
    parser.add_argument(
        "--llm-endpoint",
        choices=["/v1/completions", "/completion"],
        default="/v1/completions",
        help="LLM server endpoint path (default: /v1/completions)",
    )
    parser.add_argument(
        "--token-stream",
        action="store_true",
        help="Use subword BPE token-level coding (FLAG_TOKEN_STREAM) instead of byte-by-byte coding",
    )
    prompt_group = parser.add_mutually_exclusive_group(required=False)
    prompt_group.add_argument(
        "--llm-system-prompt",
        default="",
        help="Shared system/schema prefix prepended to LLM prompts at zero wire cost",
    )
    prompt_group.add_argument(
        "--llm-system-prompt-file",
        default=None,
        help="Path to a UTF-8 file containing a shared schema/context prefix prepended to LLM prompts",
    )


def _resolve_llm_system_prompt(args: argparse.Namespace) -> str:
    """Return the resolved LLM system/schema prefix from CLI string or file."""
    prompt_file = getattr(args, "llm_system_prompt_file", None)
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as spf:
            return spf.read()
    return getattr(args, "llm_system_prompt", "") or ""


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

    # amortize subcommand (Hutter total-cost amortization benchmark)
    amortize_parser = subparsers.add_parser(
        "amortize",
        help="Benchmark Hutter total-cost amortization (wire bytes + model footprint) across repeated sessions.",
    )
    amortize_target_group = amortize_parser.add_mutually_exclusive_group(required=True)
    amortize_target_group.add_argument(
        "--target", "-t", help="Message payload file to transmit repeatedly"
    )
    amortize_target_group.add_argument(
        "--telemetry-frames",
        action="store_true",
        help="Benchmark synthetic 256-byte JSON telemetry frames against zlib_per_message",
    )
    amortize_parser.add_argument(
        "--prior-file",
        default=None,
        help="Optional shared reference corpus to pre-warm base models (incurs model_footprint_bytes)",
    )
    amortize_parser.add_argument(
        "--repeats",
        "-n",
        type=int,
        default=50,
        help="Number of sequential message transmissions to simulate (default: 50)",
    )
    amortize_parser.add_argument(
        "--coder",
        choices=["arithmetic", "rans"],
        default="rans",
        help="Entropy coder backend: 'arithmetic' or 'rans' (default: rans)",
    )
    amortize_parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum transition count to retain when pre-warming NGramContextModel (default: 1)",
    )
    amortize_parser.add_argument(
        "--include-llm",
        action="store_true",
        help="Include network-port LLMTokenPredictiveModel (subword BPE) in the amortization table",
    )
    amortize_parser.add_argument(
        "--llm-footprint",
        type=int,
        default=0,
        help="Optional Hutter parameter footprint in bytes to charge the LLM strategy (default: 0 for pre-deployed endpoint)",
    )
    amortize_parser.add_argument(
        "--lora-region",
        choices=["US915", "EU868"],
        default=None,
        help="Optional LoRaWAN regional preset (US915 or EU868) for SX1262 ToA and energy profiling",
    )
    amortize_parser.add_argument(
        "--dr",
        type=int,
        default=1,
        help="LoRaWAN data rate index for --lora-region (default: 1)",
    )
    amortize_parser.add_argument(
        "--tx-power-dbm",
        type=float,
        default=20.0,
        help="SX1262 transmit output power in dBm (default: 20.0)",
    )
    _add_llm_args(amortize_parser)
    _add_framing_args(amortize_parser)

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
        choices=["llm", "ngram", "context", "adaptive"],
        default="ngram",
        help="Predictive model: 'llm' (network port), 'ngram' (Order-4 sparse), 'context' (Order-1 Markov), or 'adaptive' (unigram Laplace) (default: ngram)",
    )
    predict_parser.add_argument(
        "--prior-file",
        default=None,
        help="Optional shared reference corpus to pre-warm the model's base prior (zero wire overhead)",
    )
    predict_parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum transition count to retain when pre-warming NGramContextModel (default: 1)",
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
    _add_llm_args(predict_parser)
    predict_parser.add_argument(
        "--coder",
        choices=["arithmetic", "rans"],
        default="arithmetic",
        help="Entropy coder backend: 'arithmetic' or 'rans' (default: arithmetic)",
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
        "channel",
        help="Simulate packet framing and lossy wireless channel transmission.",
    )
    channel_parser.add_argument(
        "--target", "-t", required=True, help="Payload file to packetize and transmit"
    )
    channel_parser.add_argument(
        "--drop-rate", type=float, default=0.0, help="Packet drop probability (default: 0.0)"
    )
    channel_parser.add_argument(
        "--corruption-rate",
        type=float,
        default=0.0,
        help="Packet corruption probability (default: 0.0)",
    )
    channel_parser.add_argument(
        "--no-arithmetic",
        action="store_true",
        help="Send raw uncoded bytes instead of arithmetic-coded packets",
    )
    channel_parser.add_argument(
        "--seed", type=int, default=42, help="PRNG seed for channel simulation (default: 42)"
    )
    channel_parser.add_argument(
        "--coder",
        choices=["arithmetic", "rans"],
        default="arithmetic",
        help="Entropy coder backend: 'arithmetic' or 'rans' (default: arithmetic)",
    )
    channel_parser.add_argument(
        "--fec-nsym",
        type=int,
        default=0,
        help="Reed-Solomon parity symbols per 255-byte block (0 disables FEC, e.g., 16 repairs up to 8 corrupted bytes/block)",
    )
    channel_parser.add_argument(
        "--keyframe-interval",
        type=int,
        default=0,
        help="Packets between model state resets (0 resets every packet; >0 enables carryover) (default: 0)",
    )
    channel_parser.add_argument(
        "--model",
        choices=["llm", "ngram", "context", "adaptive"],
        default="adaptive",
        help="Predictive model: 'llm' (network port), 'ngram' (Order-4 sparse), 'context' (Order-1 Markov), or 'adaptive' (unigram Laplace) (default: adaptive)",
    )
    channel_parser.add_argument(
        "--prior-file",
        default=None,
        help="Optional shared reference corpus to pre-warm the model's base prior",
    )
    channel_parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum transition count to retain when pre-warming NGramContextModel (default: 1)",
    )
    channel_parser.add_argument(
        "--erasure-parity",
        type=int,
        default=0,
        help="Number of systematic GF(2^8) cross-packet erasure parity shards for stream fragments",
    )
    _add_llm_args(channel_parser)
    _add_framing_args(channel_parser)

    # cdc subcommand
    cdc_parser = subparsers.add_parser(
        "cdc",
        help="Run Content-Defined Chunking (CDC) and SharedContextCache analysis.",
    )
    cdc_parser.add_argument(
        "--target", "-t", required=True, help="Target file to chunk"
    )
    cdc_group = cdc_parser.add_mutually_exclusive_group(required=False)
    cdc_group.add_argument(
        "--entropy-file", "-e", help="Reference file to compare chunk digest overlap"
    )
    cdc_group.add_argument(
        "--cache-file",
        "-c",
        help="Reference file to pre-populate SharedContextCache for predictive encoding",
    )
    cdc_parser.add_argument(
        "--min-size", type=int, default=64, help="Minimum chunk size (default: 64)"
    )
    cdc_parser.add_argument(
        "--avg-size", type=int, default=256, help="Average chunk size (default: 256)"
    )
    cdc_parser.add_argument(
        "--max-size", type=int, default=1024, help="Maximum chunk size (default: 1024)"
    )

    # benchmark subcommand
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark Rabin-Karp matcher against built-in bytes.find().",
    )
    benchmark_parser.add_argument(
        "--size", type=int, default=1_000_000, help="Synthetic stream size in bytes (default: 1,000,000)"
    )
    benchmark_parser.add_argument(
        "--pattern-len", type=int, default=16, help="Pattern length in bytes (default: 16)"
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "downloads":
        compare_downloads(args.capture, args.pattern)
        return 0

    if args.command == "file":
        delta, opcodes = compare_files(args.capture, args.target)
        print(f"Total delta: {delta}, opcodes: {len(opcodes)}")
        return 0

    if args.command == "amortize":
        extra_models = []
        if args.include_llm:
            llm_system_prompt = _resolve_llm_system_prompt(args)
            llm_tok_model = LLMTokenPredictiveModel(
                host=args.llm_host,
                port=args.llm_port,
                model_name=args.llm_model,
                endpoint_path=args.llm_endpoint,
                system_prompt=llm_system_prompt,
                footprint_bytes=args.llm_footprint,
            )
            extra_models.append(("llm_subword", llm_tok_model, args.llm_footprint))

        if args.telemetry_frames:
            report = benchmark_short_telemetry_frames(
                num_frames=args.repeats,
                min_count=args.min_count,
                coder=args.coder,
                extra_models=extra_models or None,
                max_packet_size=args.max_packet_size,
                compact_lorawan=args.compact_lorawan,
                compress_before_fragment=args.compact_lorawan,
            )
        else:
            with open(args.target, "rb") as tf:
                target_bytes = tf.read()
            prior_bytes = b""
            if args.prior_file:
                with open(args.prior_file, "rb") as pf:
                    prior_bytes = pf.read()
            report = benchmark_hutter_amortization(
                [target_bytes] * args.repeats,
                prior_corpus=prior_bytes or None,
                coder=args.coder,
                max_packet_size=args.max_packet_size,
                min_count=args.min_count,
                extra_models=extra_models or None,
                compact_lorawan=args.compact_lorawan,
                compress_before_fragment=args.compact_lorawan,
            )
        avg_msg_size = (
            int(report["total_raw_bytes"]) // int(report["message_count"])
            if int(report["message_count"]) > 0
            else 0
        )
        print("=== Hutter Total-Cost Amortization Report ===")
        print(
            f"Messages: {report['message_count']} | "
            f"Msg Size: {avg_msg_size} B | "
            f"Total Raw: {report['total_raw_bytes']} B"
        )
        print(
            f"{'Strategy':<20} {'Model(B)':>10} {'Wire(B)':>10} {'Total(B)':>10} "
            f"{'Amort b/B':>10} {'BE Raw':>8} {'BE zlib':>8}"
        )
        strategies: dict = report["strategies"]  # type: ignore[assignment]
        for s_name, m in strategies.items():
            be_raw = str(m["break_even_vs_raw"]) if m["break_even_vs_raw"] is not None else "Never"
            be_zlib = str(m["break_even_vs_zlib"]) if m["break_even_vs_zlib"] is not None else "Never"
            print(
                f"{s_name:<20} {m['model_footprint_bytes']:>10} {m['final_wire_bytes']:>10} "
                f"{m['final_total_cost_bytes']:>10} {m['amortized_bits_per_byte']:>10.4f} "
                f"{be_raw:>8} {be_zlib:>8}"
            )

        if args.lora_region:
            profile = get_lorawan_profile(args.lora_region, args.dr)
            msg_count = max(1, int(report["message_count"]))
            print(
                f"\n=== SX1262 Radio Profile ({profile.region} DR{profile.dr}, "
                f"SF{profile.sf}, BW {profile.bw_hz // 1000} kHz, "
                f"Tx {args.tx_power_dbm:.1f} dBm, MTU {profile.max_frm_payload} B) ==="
            )
            print(
                f"{'Strategy':<20} {'Pkts/Msg':>9} {'ToA(ms)':>11} {'Energy(mJ)':>12} {'MTU/Dwell':>11}"
            )
            for s_name, m in strategies.items():
                wire_total = int(m["final_wire_bytes"])
                per_msg_bytes = wire_total // msg_count
                rem_bytes = wire_total % msg_count
                pkt_sizes: List[int] = []
                for i in range(msg_count):
                    m_bytes = per_msg_bytes + (1 if i < rem_bytes else 0)
                    full_pkts, tail = divmod(m_bytes, profile.max_frm_payload)
                    pkt_sizes.extend([profile.max_frm_payload] * full_pkts)
                    if tail > 0 or full_pkts == 0:
                        pkt_sizes.append(tail)

                radio_stats = profile_lorawan_transmission(
                    pkt_sizes,
                    region=profile.region,
                    dr=profile.dr,
                    tx_power_dbm=args.tx_power_dbm,
                )
                pkts_per_msg = float(radio_stats["packet_count"]) / msg_count
                flag_status = (
                    "WARN"
                    if (radio_stats["any_mtu_exceeded"] or radio_stats["any_dwell_violation"])
                    else "OK"
                )
                print(
                    f"{s_name:<20} {pkts_per_msg:>9.2f} "
                    f"{float(radio_stats['total_time_on_air_ms']):>11.3f} "
                    f"{float(radio_stats['total_energy_mj']):>12.4f} "
                    f"{flag_status:>11}"
                )
        return 0

    if args.command == "rabin":
        if args.pattern is not None:
            pattern_bytes = args.pattern.encode("utf-8")
        else:
            with open(args.pattern_file, "rb") as pf:
                pattern_bytes = pf.read()

        if args.stream:
            with open(args.capture, "rb") as cf:
                matches = list(
                    stream_rabin_karp_matcher(cf, pattern_bytes, d=args.radix, q=args.modulus)
                )
        else:
            with open(args.capture, "rb") as cf:
                data = cf.read()
            matches = rabin_karp_matcher(data, pattern_bytes, d=args.radix, q=args.modulus)

        print(f"Found {len(matches)} match(es): {matches}")
        return 0

    if args.command == "simulate":
        with open(args.target, "rb") as tf:
            payload = tf.read()
        if args.entropy_file:
            entropy_stream = EntropyStream.from_file(args.entropy_file)
        else:
            entropy_stream = EntropyStream.from_seed(args.seed, args.entropy_size)

        metrics = run_simulation(payload, entropy_stream, min_match_len=args.min_match)
        print("=== Legacy Entropy-Pointer Simulation Report ===")
        print(f"Round-trip Verified:   {metrics['verified']}")
        print(f"Raw Size:              {metrics['raw_size']} bytes")
        print(f"Wire Size:             {metrics['wire_size']} bytes")
        print(f"Compression Ratio:     {metrics['compression_ratio']}")
        print(f"Pointer Tokens:        {metrics['pointer_tokens_count']} ({metrics['pointer_covered_bytes']} bytes)")
        print(f"Literal Tokens:        {metrics['literal_tokens_count']} ({metrics['literal_covered_bytes']} bytes)")
        return 0

    if args.command == "predict":
        with open(args.target, "rb") as tf:
            payload = tf.read()
        prior_bytes = b""
        if args.prior_file:
            with open(args.prior_file, "rb") as pf:
                prior_bytes = pf.read()

        use_tokens = args.token_stream and args.model == "llm"
        llm_system_prompt = _resolve_llm_system_prompt(args)
        enc_model = _create_model(
            args.model,
            prior_bytes,
            min_count=args.min_count,
            llm_host=args.llm_host,
            llm_port=args.llm_port,
            llm_model=args.llm_model,
            llm_endpoint=args.llm_endpoint,
            token_stream=use_tokens,
            llm_system_prompt=llm_system_prompt,
        )
        dec_model = _create_model(
            args.model,
            prior_bytes,
            min_count=args.min_count,
            llm_host=args.llm_host,
            llm_port=args.llm_port,
            llm_model=args.llm_model,
            llm_endpoint=args.llm_endpoint,
            token_stream=use_tokens,
            llm_system_prompt=llm_system_prompt,
        )
        cache = None
        if args.cache_file:
            cache = SharedContextCache()
            with open(args.cache_file, "rb") as cf:
                cache.add_data(cf.read())

        metrics = run_predictive_simulation(
            payload,
            use_cdc=not args.no_cdc,
            encoder_model=enc_model,  # type: ignore[arg-type]
            decoder_model=dec_model,  # type: ignore[arg-type]
            context_cache=cache,
            drop_rate=args.drop_rate,
            corruption_rate=args.corruption_rate,
            seed=args.seed,
            coder=args.coder,
            is_token_stream=use_tokens,
        )
        print("=== Predictive Arithmetic Coding Simulation Report ===")
        print(f"Model / Prior Bytes:   {args.model} / {len(prior_bytes)}")
        print(f"Round-trip Verified:   {metrics['verified']}")
        print(f"Raw Size:              {metrics['raw_size']} bytes")
        print(f"Compressed Payload:    {metrics['compressed_payload_bytes']} bytes")
        print(f"Total Wire Size:       {metrics['total_wire_bytes']} bytes")
        print(f"Bits/Input Byte:       {metrics['bits_per_input_byte']}")
        print(f"Compression Ratio:     {metrics['compression_ratio']}")
        print(f"Wire Ratio:            {metrics['wire_compression_ratio']}")
        print(f"Packets / Cache Hits:  {metrics['total_packets']} / {metrics['cache_hits']}")
        if args.compare_legacy:
            comp = compare_transmission_strategies(
                payload, entropy_seed=args.seed, prior_corpus=prior_bytes or None
            )
            print(f"Legacy Wire Size:      {comp['legacy_entropy_pointers']['wire_size']} bytes")
        return 0

    if args.command == "xor":
        with open(args.target, "rb") as tf:
            msg = tf.read()
        if args.predictive:
            res = run_predictive_residual_simulation(
                msg, state_desync_ber=args.ber, noise_seed=args.noise_seed
            )
            print("=== Predictive Residual Stream Report ===")
            print(f"Exact Match:           {res['exact_match']}")
            print(f"Bits/Input Byte:       {res['bits_per_input_byte']}")
            print(f"Message Entropy:       {res['message_entropy']} bits/byte")
            print(f"Residual Entropy:      {res['residual_entropy']} bits/byte")
            print(f"Prediction Hit Rate:   {res['prediction_hit_rate']}")
            print(f"Bit Errors:            {res['message_bit_errors']}")
        else:
            if args.entropy_file:
                with open(args.entropy_file, "rb") as ef:
                    entropy_pad = ef.read()
            else:
                from simulation import generate_prng_entropy
                entropy_pad = generate_prng_entropy(
                    args.seed if args.seed is not None else 42, len(msg)
                )
            res = run_xor_simulation(
                msg,
                entropy_pad=entropy_pad,
                receiver_ber=args.ber,
                noise_seed=args.noise_seed,
            )
            print("=== XOR Stream Simulation Report ===")
            print(f"Exact Match:           {res['exact_match']}")
            print(f"Ciphertext Entropy:    {res['ciphertext_entropy']} bits/byte")
            print(f"Bit Errors:            {res['message_bit_errors']}")
        return 0

    if args.command == "channel":
        with open(args.target, "rb") as tf:
            payload = tf.read()
        prior_bytes = b""
        if args.prior_file:
            with open(args.prior_file, "rb") as pf:
                prior_bytes = pf.read()

        use_tokens = args.token_stream and args.model == "llm"
        llm_system_prompt = _resolve_llm_system_prompt(args)
        enc_model = _create_model(
            args.model,
            prior_bytes,
            min_count=args.min_count,
            llm_host=args.llm_host,
            llm_port=args.llm_port,
            llm_model=args.llm_model,
            llm_endpoint=args.llm_endpoint,
            token_stream=use_tokens,
            llm_system_prompt=llm_system_prompt,
        )
        dec_model = _create_model(
            args.model,
            prior_bytes,
            min_count=args.min_count,
            llm_host=args.llm_host,
            llm_port=args.llm_port,
            llm_model=args.llm_model,
            llm_endpoint=args.llm_endpoint,
            token_stream=use_tokens,
            llm_system_prompt=llm_system_prompt,
        )

        if getattr(args, "shard_chain", False):
            sc_metrics = simulate_shard_chain(
                shard_id=args.shard_id,
                shard_count=args.shard_count,
                tag_bits=args.chain_tag_bits,
                anchor_interval=args.anchor_interval,
                reorder_window=args.reorder_window,
                fec_nsym=args.fec_nsym,
                max_packet_size=args.max_packet_size,
                drop_rate=args.drop_rate,
                corruption_rate=args.corruption_rate,
                universal_base_only=args.universal_base_only,
                seed=args.seed,
                base_model=enc_model,
            )
            print("=== Sharded Hash-Chain Channel Simulation Report ===")
            for k, v in sc_metrics.items():
                print(f"  {k}: {v}")
            return 0

        metrics = simulate_packet_transfer(
            payload,
            drop_rate=args.drop_rate,
            corruption_rate=args.corruption_rate,
            max_packet_size=args.max_packet_size,
            use_arithmetic_coding=not args.no_arithmetic,
            encoder_model=enc_model,  # type: ignore[arg-type]
            decoder_model=dec_model,  # type: ignore[arg-type]
            seed=args.seed,
            coder=args.coder,
            reset_model_per_packet=(args.keyframe_interval == 0),
            keyframe_interval=args.keyframe_interval,
            fec_nsym=args.fec_nsym,
            erasure_parity=args.erasure_parity,
            is_token_stream=use_tokens,
            compact_lorawan=args.compact_lorawan,
            compress_before_fragment=args.compact_lorawan,
        )
        print("=== Lossy Wireless Channel Simulation Report ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        return 0

    if args.command == "cdc":
        with open(args.target, "rb") as tf:
            payload = tf.read()
        if args.entropy_file:
            with open(args.entropy_file, "rb") as ef:
                ref_data = ef.read()
            stats = evaluate_chunk_overlap(
                payload,
                ref_data,
                min_size=args.min_size,
                avg_size=args.avg_size,
                max_size=args.max_size,
            )
            print("=== CDC Chunk Overlap Report ===")
            print(f"Payload Chunks:        {stats['payload_chunks']}")
            print(f"Matched Chunks:        {stats['matched_chunks']}")
            print(f"Byte Hit Ratio:        {stats['byte_hit_ratio']}")
        elif args.cache_file:
            cache = SharedContextCache()
            with open(args.cache_file, "rb") as cf:
                cache.add_data(
                    cf.read(),
                    min_size=args.min_size,
                    avg_size=args.avg_size,
                    max_size=args.max_size,
                )
            packets, stats = encode_cdc_packets(
                payload,
                context_cache=cache,
                min_size=args.min_size,
                avg_size=args.avg_size,
                max_size=args.max_size,
            )
            print("=== CDC Shared Context Cache & Predictive Encoding Report ===")
            print(f"Total Chunks:          {stats['total_chunks']}")
            print(f"Cache Hits:            {stats['cache_hits']}")
            print(f"Encoded Chunks:        {stats['encoded_chunks']}")
            print(f"Total Packets:         {len(packets)}")
        else:
            chunks = chunk_data(
                payload,
                min_size=args.min_size,
                avg_size=args.avg_size,
                max_size=args.max_size,
            )
            print(f"Generated {len(chunks)} content-defined chunks for {len(payload)} bytes.")
        return 0

    if args.command == "benchmark":
        return run_benchmark(size=args.size, pattern_len=args.pattern_len)

    return 1


if __name__ == "__main__":
    sys.exit(main())
