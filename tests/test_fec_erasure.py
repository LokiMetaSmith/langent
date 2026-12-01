import pytest
from fec import erasure_decode_shards, erasure_encode_shards
from protocol import (
    CODER_RANS,
    AdaptiveByteModel,
    decode_erasure_burst,
    encode_erasure_burst,
    fragment_payload,
)


def test_gf256_erasure_recovers_dropped_data_shards():
    shards = [b"alpha_block_0001", b"bravo_block_0002", b"charlie_blk_0003", b"delta_block_0004"]
    encoded = erasure_encode_shards(shards, parity_count=2)
    assert len(encoded) == 6

    # Drop data shards 0 and 2; keep data shards 1, 3 and parity shards 4, 5 (4 of 6 -> K=4)
    surviving = {1: encoded[1], 3: encoded[3], 4: encoded[4], 5: encoded[5]}
    recovered = erasure_decode_shards(surviving, k=4)
    assert recovered == shards


def test_gf256_erasure_insufficient_shards_raises():
    shards = [b"block_a_", b"block_b_", b"block_c_"]
    encoded = erasure_encode_shards(shards, parity_count=1)
    with pytest.raises(ValueError, match="Insufficient shards"):
        erasure_decode_shards({0: encoded[0], 2: encoded[2]}, k=3)


def test_stream_fragment_erasure_burst_roundtrip():
    payload = (
        b'{"node":"strat-02","seq":512,"alt_m":24400.0,"temp_c":-53.5,"status":"NOMINAL"}\n'
        * 6
    )
    frags = fragment_payload(
        payload,
        max_payload_per_packet=53,
        use_arithmetic_coding=True,
        model=AdaptiveByteModel(),
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
    )
    assert len(frags) >= 2

    raw_frags = [p.payload for p in frags]
    _, parity_frames, orig_len = encode_erasure_burst(raw_frags, parity_count=1, start_seq=0)
    assert len(parity_frames) == 1

    # Drop fragment 0 and reconstruct using remaining data fragments + parity shard
    surviving_data = {i: raw_frags[i] for i in range(1, len(raw_frags))}
    reconstructed_wire = decode_erasure_burst(
        surviving_data,
        parity_frames=parity_frames,
        k=len(raw_frags),
        original_stream_len=orig_len,
    )
    assert reconstructed_wire == b"".join(raw_frags)
