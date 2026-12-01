"""
Tests for cdc.py - Content-Defined Chunking, SharedContextCache, and predictive packet framing.
"""

import pytest
from cdc import (
    Chunk,
    SharedContextCache,
    chunk_data,
    encode_cdc_packets,
    evaluate_chunk_overlap,
)
from protocol import AdaptiveByteModel, decode_packet_payload
from test_file_similarity import main


def test_chunk_data_empty():
    assert chunk_data(b"") == []


def test_chunk_data_small():
    data = b"small_payload"
    chunks = chunk_data(data, min_size=64, avg_size=128, max_size=256)
    assert len(chunks) == 1
    assert chunks[0].data == data
    assert chunks[0].offset == 0
    assert chunks[0].length == len(data)


def test_chunk_data_reconstruction():
    # Deterministic patterned byte stream
    data = b"BLOCK_A_12345678" * 50 + b"BLOCK_B_87654321" * 50
    chunks = chunk_data(data, min_size=32, avg_size=128, max_size=512)
    assert len(chunks) > 1

    # Verify each chunk boundary meets constraints
    for c in chunks:
        assert c.length <= 512

    # Verify perfect reconstruction
    reconstructed = b"".join(c.data for c in chunks)
    assert reconstructed == data


def test_evaluate_chunk_overlap():
    base = b"COMMON_CHUNK_PAYLOAD_TEST_" * 30
    payload = base + b"UNIQUE_PAYLOAD_SECTION_" * 10
    entropy = b"PREFIX_ENTROPY_" * 5 + base + b"SUFFIX_ENTROPY_" * 5

    res = evaluate_chunk_overlap(payload, entropy, min_size=32, avg_size=128, max_size=512)
    assert res["matched_chunks"] > 0
    assert res["matched_bytes"] > 0
    assert res["chunk_hit_ratio"] > 0.0


def test_shared_context_cache():
    cache = SharedContextCache()
    assert len(cache) == 0

    sample = b"STRUCTURED_HEADER_DATA_" * 40
    chunks = cache.add_data(sample, min_size=32, avg_size=128, max_size=512)
    assert len(chunks) > 0
    assert len(cache) == len(set(c.digest for c in chunks))

    first = chunks[0]
    assert cache.contains(first.digest)
    assert cache.get(first.digest) == first.data
    assert not cache.contains("0" * 64)
    assert cache.get("0" * 64) is None


def test_encode_cdc_packets_empty():
    packets, stats = encode_cdc_packets(b"")
    assert len(packets) == 1
    assert packets[0].is_last is True
    assert packets[0].decoded_length == 0
    assert stats == {"total_chunks": 0, "cache_hits": 0, "encoded_chunks": 0}


def test_encode_cdc_packets_with_cache_and_shift_resilience():
    # Build an initial shared corpus and populate the cache
    original = (
        b"Header: Langent Telemetry Stream v2\n" * 15
        + b"Sensor_A: 101.325 kPa | Temp: 298.15 K\n" * 20
        + b"Footer: END_OF_FRAME\n" * 15
    )
    cache = SharedContextCache()
    cache.add_data(original, min_size=32, avg_size=128, max_size=512)

    # Prepend bytes at offset 0: fixed-offset chunking would miss every block,
    # whereas CDC realigns boundaries after the first chunk and hits the cache.
    edited = b"PREPEND_INSERTION_" + original
    enc_model = AdaptiveByteModel()
    packets, stats = encode_cdc_packets(
        edited,
        model=enc_model,
        context_cache=cache,
        min_size=32,
        avg_size=128,
        max_size=512,
    )

    assert stats["total_chunks"] > 1
    assert stats["cache_hits"] > 0
    assert stats["encoded_chunks"] >= 1
    assert packets[-1].is_last is True

    # Reconstruct on Bob's side using the shared cache + synchronized decoder model
    dec_model = AdaptiveByteModel()
    reconstructed = bytearray()
    for pkt in packets:
        assert pkt.state_reset is True
        if not pkt.is_arithmetic_coded:
            cached_bytes = cache.get(pkt.payload.hex())
            assert cached_bytes is not None
            assert len(cached_bytes) == pkt.decoded_length
            reconstructed.extend(cached_bytes)
        else:
            reconstructed.extend(decode_packet_payload(pkt, model=dec_model))

    assert bytes(reconstructed) == edited


def test_cli_cdc_subcommand(tmp_path, capsys):
    target = tmp_path / "payload.bin"
    target.write_bytes(b"A" * 1000 + b"B" * 1000)

    # Simple chunking listing
    ret = main(["cdc", "-t", str(target), "--min-size", "64", "--max-size", "256"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "Generated" in captured.out
    assert "content-defined chunks" in captured.out

    # Chunking overlap comparison
    entropy = tmp_path / "entropy.bin"
    entropy.write_bytes(b"A" * 1000 + b"C" * 1000)
    ret2 = main(["cdc", "-t", str(target), "-e", str(entropy), "--min-size", "64", "--max-size", "256"])
    assert ret2 == 0
    captured2 = capsys.readouterr()
    assert "=== CDC Chunk Overlap Report ===" in captured2.out
    assert "Matched Chunks:" in captured2.out

    # Shared context cache + predictive encoding report
    ret3 = main(["cdc", "-t", str(target), "-c", str(entropy), "--min-size", "64", "--max-size", "256"])
    assert ret3 == 0
    captured3 = capsys.readouterr()
    assert "=== CDC Shared Context Cache & Predictive Encoding Report ===" in captured3.out
    assert "Cache Hits:" in captured3.out
