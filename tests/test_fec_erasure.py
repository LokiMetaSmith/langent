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

def test_simulate_packet_transfer_recovers_dropped_fragment_with_erasure_parity(monkeypatch):
    from protocol import LossyWirelessChannel, simulate_packet_transfer

    payload = (
        b'{"node":"strat-03","seq":777,"alt_m":24650.0,"temp_c":-53.2,"batt_v":16.1,"status":"NOMINAL"}\n'
        * 6
    )

    # Without erasure parity, dropping a single packet in a multi-fragment stream fails
    no_fec_sim = simulate_packet_transfer(
        payload,
        drop_rate=0.25,
        corruption_rate=0.0,
        max_packet_size=53,
        use_arithmetic_coding=True,
        encoder_model=AdaptiveByteModel(),
        decoder_model=AdaptiveByteModel(),
        seed=11,
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
        erasure_parity=0,
    )
    assert no_fec_sim["total_packets"] > 1
    assert no_fec_sim["packets_dropped"] > 0
    assert no_fec_sim["reconstructed_successfully"] is False

    # Drop exactly data fragment #0 deterministically while keeping remaining data + parity shards
    orig_transmit = LossyWirelessChannel.transmit

    def _drop_first_frame(self, raw_frames):
        delivered, stats = orig_transmit(self, raw_frames)
        if len(raw_frames) >= 3 and len(delivered) == len(raw_frames):
            stats["dropped"] += 1
            stats["delivered"] -= 1
            return delivered[1:], stats
        return delivered, stats

    monkeypatch.setattr(LossyWirelessChannel, "transmit", _drop_first_frame)

    erasure_sim = simulate_packet_transfer(
        payload,
        drop_rate=0.0,
        corruption_rate=0.0,
        max_packet_size=53,
        use_arithmetic_coding=True,
        encoder_model=AdaptiveByteModel(),
        decoder_model=AdaptiveByteModel(),
        seed=11,
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
        erasure_parity=1,
    )
    assert erasure_sim["erasure_parity_bytes"] > 0
    assert erasure_sim["packets_dropped"] == 1
    assert erasure_sim["reconstructed_successfully"] is True
    assert erasure_sim["recovered_payload_bytes"] == len(payload)


def test_channel_cli_erasure_parity_recovers_dropped_fragment(tmp_path, monkeypatch, capsys):
    from protocol import LossyWirelessChannel
    from test_file_similarity import main

    payload = (
        b'{"node":"strat-04","seq":888,"alt_m":24800.0,"temp_c":-52.9,"batt_v":16.0,"status":"NOMINAL"}\n'
        * 6
    )
    target_file = tmp_path / "telemetry_burst.json"
    target_file.write_bytes(payload)

    orig_transmit = LossyWirelessChannel.transmit

    def _drop_first_frame(self, raw_frames):
        delivered, stats = orig_transmit(self, raw_frames)
        if len(raw_frames) >= 3 and len(delivered) == len(raw_frames):
            stats["dropped"] += 1
            stats["delivered"] -= 1
            return delivered[1:], stats
        return delivered, stats

    monkeypatch.setattr(LossyWirelessChannel, "transmit", _drop_first_frame)

    rc = main(
        [
            "channel",
            "-t",
            str(target_file),
            "--coder",
            "rans",
            "--max-packet-size",
            "53",
            "--compact-lorawan",
            "--erasure-parity",
            "1",
            "--seed",
            "11",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "packets_dropped: 1" in out
    assert "reconstructed_successfully: True" in out
    assert f"recovered_payload_bytes: {len(payload)}" in out
