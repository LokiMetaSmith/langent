"""
Tests for protocol.py - Predictive arithmetic framing protocol and lossy channel simulation.
"""

import pytest
from protocol import (
    AdaptiveByteModel,
    ArithmeticDecoder,
    ArithmeticEncoder,
    HEADER_STRUCT,
    LossyWirelessChannel,
    Packet,
    arithmetic_decode_bytes,
    arithmetic_encode_bytes,
    decode_packet_payload,
    fragment_payload,
    reassemble_packets,
    simulate_packet_transfer,
)
from test_file_similarity import main


def test_packet_serialize_and_deserialize():
    payload = b"Hello Network Protocol Frame!"
    pkt = Packet(
        seq_num=7,
        payload=payload,
        decoded_length=128,
        is_last=True,
        is_token_stream=True,
        is_arithmetic_coded=True,
        state_reset=True,
    )
    frame = pkt.serialize()

    deserialized = Packet.deserialize(frame)
    assert deserialized.seq_num == 7
    assert deserialized.payload == payload
    assert deserialized.decoded_length == 128
    assert deserialized.is_last is True
    assert deserialized.is_token_stream is True
    assert deserialized.is_arithmetic_coded is True
    assert deserialized.state_reset is True


def test_packet_crc_corruption():
    pkt = Packet(seq_num=1, payload=b"Payload data")
    frame = bytearray(pkt.serialize())

    # Tamper with first payload byte immediately after the 14-byte header
    frame[HEADER_STRUCT.size] ^= 0xFF

    with pytest.raises(ValueError, match="CRC32 mismatch"):
        Packet.deserialize(bytes(frame))


def test_packet_invalid_header():
    with pytest.raises(ValueError, match="Packet data too short"):
        Packet.deserialize(b"short")

    corrupted_magic = b"XX" + b"\x00" * 20
    with pytest.raises(ValueError, match="Invalid magic bytes"):
        Packet.deserialize(corrupted_magic)


def test_arithmetic_coding_roundtrip_and_compression():
    # Highly predictable structured data should compress well below 8 bits/byte
    structured = b"We the People of the United States, in Order to form a more perfect Union. " * 25
    compressed = arithmetic_encode_bytes(structured, model=AdaptiveByteModel())
    assert len(compressed) < len(structured)

    decompressed = arithmetic_decode_bytes(
        compressed, decoded_length=len(structured), model=AdaptiveByteModel()
    )
    assert decompressed == structured


def test_arithmetic_coding_edge_cases():
    # Empty stream
    assert arithmetic_decode_bytes(b"", decoded_length=0) == b""

    # Single repeated symbol (exercises interval renormalization under extreme skew)
    repeated = b"A" * 2048
    compressed = arithmetic_encode_bytes(repeated, model=AdaptiveByteModel())
    assert len(compressed) < 200
    assert (
        arithmetic_decode_bytes(compressed, decoded_length=len(repeated), model=AdaptiveByteModel())
        == repeated
    )

    # Full 0x00..0xFF byte alphabet coverage
    all_bytes = bytes(range(256)) * 4
    compressed_all = arithmetic_encode_bytes(all_bytes, model=AdaptiveByteModel())
    assert (
        arithmetic_decode_bytes(
            compressed_all, decoded_length=len(all_bytes), model=AdaptiveByteModel()
        )
        == all_bytes
    )


def test_fragment_and_reassemble_raw_and_arithmetic():
    data = b"0123456789" * 300  # 3000 bytes

    # Raw (uncompressed) framing
    raw_packets = fragment_payload(
        data, max_payload_per_packet=1000, use_arithmetic_coding=False
    )
    assert len(raw_packets) == 3
    assert raw_packets[0].is_last is False
    assert raw_packets[1].is_last is False
    assert raw_packets[2].is_last is True
    assert reassemble_packets(raw_packets) == data

    # Arithmetic-coded framing with per-packet state reset
    coded_packets = fragment_payload(
        data, max_payload_per_packet=1000, use_arithmetic_coding=True
    )
    assert len(coded_packets) == 3
    assert all(p.is_arithmetic_coded and p.state_reset for p in coded_packets)
    assert sum(len(p.payload) for p in coded_packets) < len(data)
    assert reassemble_packets(coded_packets) == data


def test_packet_isolated_state_recovery_on_drop():
    # Verify that dropping packet #1 does not desynchronize packet #0 or #2
    chunk0 = b"Alpha_Telemetry_Block_" * 20
    chunk1 = b"Bravo_Telemetry_Block_" * 20
    chunk2 = b"Charlie_Telemetry_Block_" * 20
    chunk_size = len(chunk0)

    packets = fragment_payload(
        chunk0 + chunk1 + chunk2,
        max_payload_per_packet=chunk_size,
        use_arithmetic_coding=True,
        reset_model_per_packet=True,
    )
    assert len(packets) == 4

    # Simulate packet #1 being dropped in transit
    surviving = [packets[0], packets[2], packets[3]]
    dec_model = AdaptiveByteModel()
    assert decode_packet_payload(surviving[0], model=dec_model) == chunk0
    assert decode_packet_payload(surviving[1], model=dec_model) + decode_packet_payload(
        surviving[2], model=dec_model
    ) == chunk2


def test_reassemble_out_of_order():
    packets = [
        Packet(seq_num=1, payload=b"world"),
        Packet(seq_num=0, payload=b"hello "),
    ]
    assert reassemble_packets(packets) == b"hello world"


def test_reassemble_missing_packet():
    packets = [
        Packet(seq_num=0, payload=b"hello "),
        Packet(seq_num=2, payload=b"missing packet #1"),
    ]
    with pytest.raises(ValueError, match="Missing packet sequence"):
        reassemble_packets(packets)


def test_simulate_packet_transfer_clean_and_lossy():
    payload = b"Telemetry sensor packet data repeating pattern. " * 25
    clean = simulate_packet_transfer(payload, drop_rate=0.0, corruption_rate=0.0, seed=42)
    assert clean["reconstructed_successfully"] is True
    assert clean["bits_per_input_byte"] < 8.0

    lossy = simulate_packet_transfer(
        payload, drop_rate=0.5, corruption_rate=0.0, max_packet_size=200, seed=42
    )
    assert lossy["reconstructed_successfully"] is False
    assert lossy["recovered_payload_bytes"] > 0

def test_rans_coder_roundtrip_and_compression():
    from protocol import CODER_RANS, rans_decode_bytes, rans_encode_bytes

    structured = b"rANS integer-state entropy coding test payload. " * 30
    compressed = rans_encode_bytes(structured, model=AdaptiveByteModel())
    assert len(compressed) < len(structured)

    decompressed = rans_decode_bytes(
        compressed, decoded_length=len(structured), model=AdaptiveByteModel()
    )
    assert decompressed == structured

    # Packet-level rANS framing + sliding-window keyframe carryover
    packets = fragment_payload(
        structured,
        max_payload_per_packet=256,
        use_arithmetic_coding=True,
        reset_model_per_packet=False,
        keyframe_interval=2,
        coder=CODER_RANS,
    )
    assert [p.state_reset for p in packets] == [True, False, True, False, True, False]
    assert all(p.is_rans for p in packets)
    assert reassemble_packets(packets) == structured
def test_compact_lorawan_header_and_stream_fragmentation():
    from protocol import (
        CODER_RANS,
        COMPACT_HEADER_SIZE,
        FLAG_COMPACT_HEADER,
        FLAG_STREAM_FRAGMENT,
        AdaptiveByteModel,
        Packet,
        fragment_payload,
        reassemble_packets,
        simulate_packet_transfer,
    )

    payload = (
        b'{"node":"strat-01","seq":2048,"alt_m":24512.4,"temp_c":-53.8,'
        b'"batt_v":16.2,"gps_fix":3,"gnss_sats":12,"link":"915MHz","status":"NOMINAL"}\n'
    ) * 4

    # Compress whole stream first, then fragment into 53-byte LoRaWAN DR1 frames
    packets = fragment_payload(
        payload,
        max_payload_per_packet=53,
        use_arithmetic_coding=True,
        model=AdaptiveByteModel(),
        reset_model_per_packet=True,
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
    )

    assert len(packets) >= 1
    assert packets[0].compact_header is True
    assert packets[0].flags & FLAG_COMPACT_HEADER
    if len(packets) > 1:
        assert all(p.is_stream_fragment for p in packets)
        assert all(p.flags & FLAG_STREAM_FRAGMENT for p in packets)

    # Every serialized frame uses the 2-byte compact header and fits within 53 B MTU
    raw_frames = [pkt.serialize(compact=True) for pkt in packets]
    for pkt, frame in zip(packets, raw_frames):
        assert len(frame) == COMPACT_HEADER_SIZE + len(pkt.payload)
        assert len(frame) <= 53

    # Deserialize and verify lossless round-trip reconstruction
    deserialized = [
        Packet.deserialize(
            frame,
            compact=True,
            decoded_length=(len(payload) if i == 0 else None),
        )
        for i, frame in enumerate(raw_frames)
    ]
    recovered = reassemble_packets(
        deserialized,
        model=AdaptiveByteModel(),
        decoded_length=len(payload),
    )
    assert recovered == payload

    # End-to-end channel simulation with compact LoRaWAN framing at 53-byte MTU
    sim = simulate_packet_transfer(
        payload,
        drop_rate=0.0,
        corruption_rate=0.0,
        max_packet_size=53,
        use_arithmetic_coding=True,
        encoder_model=AdaptiveByteModel(),
        decoder_model=AdaptiveByteModel(),
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
    )
    assert sim["reconstructed_successfully"] is True
    assert sim["recovered_payload_bytes"] == len(payload)
    assert sim["total_wire_bytes"] == sum(len(f) for f in raw_frames)
    assert sim["bits_per_input_byte"] < 8.0


def test_compact_lorawan_packet_drop_prevents_partial_corrupt_decode():
    from protocol import CODER_RANS, AdaptiveByteModel, simulate_packet_transfer

    # Multi-fragment stream under 50% drop rate must fail cleanly rather than corrupt
    payload = b"LoRaWAN_DR1_multi_fragment_stream_payload_" * 16
    sim = simulate_packet_transfer(
        payload,
        drop_rate=0.5,
        corruption_rate=0.0,
        max_packet_size=32,
        use_arithmetic_coding=True,
        encoder_model=AdaptiveByteModel(),
        decoder_model=AdaptiveByteModel(),
        seed=7,
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
    )
    assert sim["total_packets"] > 1
    assert sim["packets_dropped"] > 0
    assert sim["reconstructed_successfully"] is False
    assert sim["recovered_payload_bytes"] == 0
    
def test_compact_lorawan_with_fec_repairs_corruption_at_53b_mtu():
    from fec import fec_encode_frame
    from protocol import (
        CODER_RANS,
        AdaptiveByteModel,
        fragment_payload,
        simulate_packet_transfer,
    )

    # Large enough with unique sequence numbers so the rANS stream spans multiple
    # fragments under the 53-byte DR1 MTU (2 B compact header + 47 B payload + 4 B RS parity).
    payload = b"".join(
        f'{{"node":"strat-{i % 4:02d}","seq":{1000 + i},"alt_m":{24100.0 + i * 3.5:.1f},'
        f'"temp_c":{-54.2 + (i % 7) * 0.3:.1f},"batt_v":16.4,"status":"NOMINAL"}}\n'.encode("utf-8")
        for i in range(6)
    )

    # 1. Verify every post-FEC wire frame stays <= 53 bytes across multi-fragment output
    packets = fragment_payload(
        payload,
        max_payload_per_packet=53,
        use_arithmetic_coding=True,
        model=AdaptiveByteModel(),
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
        fec_nsym=4,
    )
    assert len(packets) > 1

    post_fec_frames = [fec_encode_frame(pkt.serialize(compact=True), 4) for pkt in packets]
    assert all(len(frame) <= 53 for frame in post_fec_frames)

    # 2. Verify end-to-end channel simulation repairs 100% single-byte packet corruption
    sim = simulate_packet_transfer(
        payload,
        drop_rate=0.0,
        corruption_rate=1.0,
        max_packet_size=53,
        use_arithmetic_coding=True,
        encoder_model=AdaptiveByteModel(),
        decoder_model=AdaptiveByteModel(),
        seed=42,
        coder=CODER_RANS,
        fec_nsym=4,
        compact_lorawan=True,
        compress_before_fragment=True,
    )

    assert sim["total_packets"] == len(packets)
    assert sim["packets_corrupted"] == sim["total_packets"]
    assert sim["fec_parity_bytes"] == 4 * sim["total_packets"]
    assert sim["fec_corrected_bytes"] == sim["packets_corrupted"]
    assert sim["fec_unrecoverable"] == 0
    assert sim["crc_errors_detected"] == 0
    assert sim["reconstructed_successfully"] is True
    assert sim["recovered_payload_bytes"] == len(payload)
