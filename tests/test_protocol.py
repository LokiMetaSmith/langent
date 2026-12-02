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


def test_fragment_and_reassemble_with_context_carryover_auto_ack():
    from protocol import CODER_RANS, FLAG_CONTEXT_CARRYOVER, ContextCarryoverSession

    payload = b'{"node":"strat-00","seq":10,"status":"NOMINAL"}\n' * 3
    tx_session = ContextCarryoverSession(max_context_bytes=64)
    rx_session = ContextCarryoverSession(max_context_bytes=64)

    packets = fragment_payload(
        payload,
        max_payload_per_packet=40,
        coder=CODER_RANS,
        context_carryover=True,
        carryover_session=tx_session,
    )
    assert len(packets) > 1
    assert all(pkt.context_carryover is True for pkt in packets)
    assert all(pkt.flags & FLAG_CONTEXT_CARRYOVER for pkt in packets)

    wire_packets = [Packet.deserialize(pkt.serialize()) for pkt in packets]
    assert all(pkt.context_carryover is True for pkt in wire_packets)

    assert rx_session.committed_context == b""
    recovered = reassemble_packets(
        wire_packets,
        carryover_session=rx_session,
        auto_ack_carryover=True,
    )
    assert recovered == payload
    assert rx_session.acked_seqs == [pkt.seq_num for pkt in wire_packets]
    assert rx_session.committed_context == payload[-64:]


def test_reassemble_manual_carryover_ack_and_rollback():
    from protocol import ContextCarryoverSession

    payload = b"alpha-frame-01;beta-frame-02;gamma-frame-03;"
    tx_session = ContextCarryoverSession(max_context_bytes=128)
    rx_session = ContextCarryoverSession(max_context_bytes=128)

    packets = fragment_payload(
        payload,
        max_payload_per_packet=20,
        use_arithmetic_coding=False,
        context_carryover=True,
        carryover_session=tx_session,
    )
    assert len(packets) >= 2

    recovered = reassemble_packets(
        packets,
        carryover_session=rx_session,
        auto_ack_carryover=False,
    )
    assert recovered == payload
    assert rx_session.committed_context == b""
    assert rx_session.acked_seqs == []

    first_chunk = packets[0].payload
    rx_session.stage_transmission(packets[0].seq_num, first_chunk)
    rx_session.confirm_ack(packets[0].seq_num, confirmed_bytes=first_chunk)
    assert rx_session.committed_context == first_chunk

    rx_session.stage_transmission(packets[1].seq_num, packets[1].payload)
    rx_session.reject_or_reset(seq_num=packets[1].seq_num)
    assert rx_session.committed_context == first_chunk


def test_reassemble_missing_packet_triggers_carryover_rollback():
    from protocol import ContextCarryoverSession

    class _SpyCarryoverSession(ContextCarryoverSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rollback_calls = []

        def reject_or_reset(self, seq_num=None, clear_history: bool = False) -> bytes:
            self.rollback_calls.append((seq_num, clear_history))
            return super().reject_or_reset(seq_num=seq_num, clear_history=clear_history)

    payload = b"frame-0000-alpha;frame-0001-beta;frame-0002-gamma;frame-0003-delta;"
    tx_session = ContextCarryoverSession(max_context_bytes=128)
    rx_session = _SpyCarryoverSession(max_context_bytes=128)

    packets = fragment_payload(
        payload,
        max_payload_per_packet=25,
        use_arithmetic_coding=False,
        context_carryover=True,
        carryover_session=tx_session,
    )
    assert len(packets) >= 3

    for pkt in packets:
        rx_session.stage_transmission(pkt.seq_num, pkt.payload)

    dropped_seq = packets[1].seq_num
    incomplete_packets = [packets[0]] + packets[2:]

    with pytest.raises(ValueError, match="Missing packet sequence"):
        reassemble_packets(
            incomplete_packets,
            carryover_session=rx_session,
            auto_ack_carryover=True,
        )

    assert rx_session.rollback_calls == [(dropped_seq, False)]
    assert rx_session.committed_context == b""
    assert rx_session.acked_seqs == []


def test_reassemble_corrupted_rans_payload_triggers_carryover_rollback():
    from protocol import CODER_RANS, ContextCarryoverSession

    class _SpyCarryoverSession(ContextCarryoverSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rollback_calls = []

        def reject_or_reset(self, seq_num=None, clear_history: bool = False) -> bytes:
            self.rollback_calls.append((seq_num, clear_history))
            return super().reject_or_reset(seq_num=seq_num, clear_history=clear_history)

    payload = (
        b'{"node":"strat-00","seq":42,"alt_m":24100.0,"temp_c":-54.2,"status":"NOMINAL"}\n' * 3
    )
    tx_session = ContextCarryoverSession(max_context_bytes=128)
    rx_session = _SpyCarryoverSession(max_context_bytes=128)

    packets = fragment_payload(
        payload,
        max_payload_per_packet=40,
        coder=CODER_RANS,
        context_carryover=True,
        carryover_session=tx_session,
    )
    assert len(packets) >= 2

    for pkt in packets:
        rx_session.stage_transmission(pkt.seq_num, pkt.payload)

    target_idx = 1 if len(packets) > 1 else 0
    orig = packets[target_idx]
    # Truncate rANS payload to trigger a decoder error after wire CRC validation
    tampered_pkt = Packet(
        seq_num=orig.seq_num,
        payload=b"",
        decoded_length=orig.decoded_length,
        is_last=orig.is_last,
        is_token_stream=orig.is_token_stream,
        is_arithmetic_coded=orig.is_arithmetic_coded,
        state_reset=orig.state_reset,
        is_rans=orig.is_rans,
        compact_header=orig.compact_header,
        is_stream_fragment=orig.is_stream_fragment,
        context_carryover=orig.context_carryover,
    )
    wire_pkt = Packet.deserialize(tampered_pkt.serialize())

    reordered = list(packets)
    reordered[target_idx] = wire_pkt

    with pytest.raises(Exception):
        reassemble_packets(
            reordered,
            carryover_session=rx_session,
            auto_ack_carryover=True,
        )

    assert rx_session.rollback_calls == [(orig.seq_num, False)]
    assert rx_session.acked_seqs == [0]
    assert orig.seq_num not in rx_session.acked_seqs


def test_reassemble_rans_fec_recovery_vs_exhausted_parity_rollback():
    from fec import fec_decode_frame, fec_encode_frame
    from protocol import CODER_RANS, ContextCarryoverSession

    class _SpyCarryoverSession(ContextCarryoverSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rollback_calls = []

        def reject_or_reset(self, seq_num=None, clear_history: bool = False) -> bytes:
            self.rollback_calls.append((seq_num, clear_history))
            return super().reject_or_reset(seq_num=seq_num, clear_history=clear_history)

    payload = (
        b'{"node":"strat-00","seq":77,"alt_m":24150.0,"temp_c":-53.8,"status":"NOMINAL"}\n' * 3
    )
    fec_nsym = 6  # Corrects up to floor(6 / 2) = 3 symbol errors per RS block

    # Case 1: Recoverable mutation (2 bytes flipped <= 3 error correction capacity)
    tx_ok = ContextCarryoverSession(max_context_bytes=256)
    rx_ok = _SpyCarryoverSession(max_context_bytes=256)
    ok_packets = fragment_payload(
        payload,
        max_payload_per_packet=64,
        coder=CODER_RANS,
        fec_nsym=fec_nsym,
        context_carryover=True,
        carryover_session=tx_ok,
    )
    assert len(ok_packets) >= 2

    target_idx = 1 if len(ok_packets) > 1 else 0
    fec_frame = bytearray(fec_encode_frame(ok_packets[target_idx].serialize(), fec_nsym))
    fec_frame[0] ^= 0x01
    fec_frame[-1] ^= 0x80
    repaired_raw, fixed = fec_decode_frame(bytes(fec_frame), fec_nsym)
    assert fixed == 2

    ok_stream = list(ok_packets)
    ok_stream[target_idx] = Packet.deserialize(repaired_raw)
    recovered = reassemble_packets(
        ok_stream,
        carryover_session=rx_ok,
        auto_ack_carryover=True,
    )
    assert recovered == payload
    assert rx_ok.rollback_calls == []
    assert rx_ok.acked_seqs == [pkt.seq_num for pkt in ok_packets]

    # Case 2: Exhausted RS parity (5 byte mutations > 3 error correction capacity)
    rx_fail = _SpyCarryoverSession(max_context_bytes=256)
    for pkt in ok_packets:
        rx_fail.stage_transmission(pkt.seq_num, pkt.payload)

    broken_frame = bytearray(fec_encode_frame(ok_packets[target_idx].serialize(), fec_nsym))
    for offset in range(5):
        broken_frame[offset] ^= 0x5A

    with pytest.raises(Exception):
        fec_decode_frame(bytes(broken_frame), fec_nsym)

    rx_fail.reject_or_reset(seq_num=ok_packets[target_idx].seq_num)
    assert rx_fail.rollback_calls == [(ok_packets[target_idx].seq_num, False)]
    assert rx_fail.committed_context == b""
    assert rx_fail.acked_seqs == []


def test_compact_lorawan_53b_mtu_with_context_carryover_rans_and_fec():
    from fec import fec_decode_frame, fec_encode_frame
    from protocol import CODER_RANS, FLAG_CONTEXT_CARRYOVER, ContextCarryoverSession

    class _SpyCarryoverSession(ContextCarryoverSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rollback_calls = []

        def reject_or_reset(self, seq_num=None, clear_history: bool = False) -> bytes:
            self.rollback_calls.append((seq_num, clear_history))
            return super().reject_or_reset(seq_num=seq_num, clear_history=clear_history)

    payload = (
        b'{"node":"strat-00","seq":108,"alt_m":24180.0,"temp_c":-54.0,"batt_v":16.3,"status":"NOMINAL"}\n' * 3
    )
    mtu = 53
    fec_nsym = 4  # Up to floor(4 / 2) = 2 symbol errors per RS block

    tx_session = ContextCarryoverSession(max_context_bytes=128)
    rx_session = _SpyCarryoverSession(max_context_bytes=128)

    packets = fragment_payload(
        payload,
        max_payload_per_packet=mtu,
        coder=CODER_RANS,
        compact_lorawan=True,
        compress_before_fragment=True,
        fec_nsym=fec_nsym,
        context_carryover=True,
        carryover_session=tx_session,
    )
    assert len(packets) > 1
    assert all(pkt.context_carryover is True for pkt in packets)
    assert all(pkt.flags & FLAG_CONTEXT_CARRYOVER for pkt in packets)

    fec_frames = []
    for pkt in packets:
        raw_fec = fec_encode_frame(pkt.serialize(compact=True), fec_nsym)
        assert len(raw_fec) <= mtu
        fec_frames.append(raw_fec)

    # Flip 1 byte in packet 1's FEC frame (within 2-symbol RS correction budget)
    target_idx = 1 if len(fec_frames) > 1 else 0
    corrupted_fec = bytearray(fec_frames[target_idx])
    corrupted_fec[-1] ^= 0x40
    fec_frames[target_idx] = bytes(corrupted_fec)

    wire_packets = []
    for orig, frame in zip(packets, fec_frames):
        repaired_raw, _ = fec_decode_frame(frame, fec_nsym)
        wire_packets.append(
            Packet.deserialize(repaired_raw, compact=True, decoded_length=orig.decoded_length)
        )

    recovered = reassemble_packets(
        wire_packets,
        carryover_session=rx_session,
        auto_ack_carryover=True,
    )
    assert recovered == payload
    assert rx_session.rollback_calls == []
    assert rx_session.acked_seqs == [pkt.seq_num for pkt in wire_packets]
    assert rx_session.committed_context == payload[-128:]


def test_fragment_and_reassemble_keyframe_interval_with_context_carryover():
    from protocol import CODER_RANS, FLAG_CONTEXT_CARRYOVER, ContextCarryoverSession

    class _CountingResetModel(AdaptiveByteModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1
            super().reset()

    payload = (
        b'{"node":"strat-00","seq":201,"alt_m":24200.0,"temp_c":-54.1,"status":"NOMINAL"}\n' * 4
    )
    tx_model = _CountingResetModel()
    rx_model = _CountingResetModel()
    tx_session = ContextCarryoverSession(max_context_bytes=128)
    rx_session = ContextCarryoverSession(max_context_bytes=128)

    packets = fragment_payload(
        payload,
        max_payload_per_packet=42,
        model=tx_model,
        reset_model_per_packet=False,
        coder=CODER_RANS,
        keyframe_interval=2,
        context_carryover=True,
        carryover_session=tx_session,
    )
    assert len(packets) >= 5
    assert all(pkt.context_carryover is True for pkt in packets)
    assert all(pkt.flags & FLAG_CONTEXT_CARRYOVER for pkt in packets)

    expected_resets = [pkt.seq_num for pkt in packets if pkt.seq_num % 2 == 0]
    assert len(expected_resets) >= 2
    assert [pkt.seq_num for pkt in packets if pkt.state_reset] == expected_resets

    wire_packets = [Packet.deserialize(pkt.serialize()) for pkt in packets]
    assert [pkt.state_reset for pkt in wire_packets] == [pkt.state_reset for pkt in packets]

    recovered = reassemble_packets(
        wire_packets,
        model=rx_model,
        carryover_session=rx_session,
        auto_ack_carryover=True,
    )
    assert recovered == payload
    assert rx_session.acked_seqs == [pkt.seq_num for pkt in wire_packets]
    assert rx_session.committed_context == payload[-128:]
    assert rx_model.reset_calls >= len(expected_resets)


def test_keyframe_interval_with_strict_inorder_carryover_and_out_of_order_acks():
    from protocol import CODER_RANS, ContextCarryoverSession

    payload = (
        b'{"node":"strat-00","seq":301,"alt_m":24250.0,"temp_c":-53.9,"status":"NOMINAL"}\n' * 3
    )
    tx_model = AdaptiveByteModel()
    dec_model = AdaptiveByteModel()
    session = ContextCarryoverSession(
        max_context_bytes=128,
        encoder_model=tx_model,
        decoder_model=dec_model,
        strict_inorder=True,
    )

    packets = fragment_payload(
        payload,
        max_payload_per_packet=40,
        model=tx_model,
        reset_model_per_packet=False,
        coder=CODER_RANS,
        keyframe_interval=2,
        context_carryover=True,
    )
    assert len(packets) >= 4
    assert packets[2].state_reset is True

    for pkt in packets:
        session.stage_transmission(pkt.seq_num, pkt.payload)

    assert session.confirm_ack(packets[2].seq_num) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == [packets[2].seq_num]
    assert session.acked_seqs == []

    assert session.confirm_ack(packets[0].seq_num) == packets[0].payload
    assert session.buffered_ack_seqs == [packets[2].seq_num]
    assert session.acked_seqs == [packets[0].seq_num]

    expected_after_drain = (packets[0].payload + packets[2].payload)[-128:]
    assert session.reject_or_reset(seq_num=packets[1].seq_num) == expected_after_drain
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [packets[0].seq_num, packets[2].seq_num]


def test_strict_inorder_drain_enforces_max_context_bytes_window():
    from protocol import ContextCarryoverSession

    enc_model = AdaptiveByteModel()
    dec_model = AdaptiveByteModel()
    max_ctx = 12
    session = ContextCarryoverSession(
        max_context_bytes=max_ctx,
        encoder_model=enc_model,
        decoder_model=dec_model,
        strict_inorder=True,
    )

    session.stage_transmission(1, b"AAAA-")
    session.stage_transmission(2, b"SKIP-")
    session.stage_transmission(3, b"BBBB-1234")

    assert session.confirm_ack(3) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == [3]

    assert session.confirm_ack(1) == b"AAAA-"
    assert session.committed_context == b"AAAA-"
    assert session.buffered_ack_seqs == [3]

    drained = session.reject_or_reset(seq_num=2)
    expected_window = (b"AAAA-" + b"BBBB-1234")[-max_ctx:]
    assert len(expected_window) == max_ctx
    assert drained == expected_window
    assert session.committed_context == expected_window
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [1, 3]
    assert enc_model.get_cdf() == dec_model.get_cdf()


def test_strict_inorder_max_context_bytes_zero_keeps_context_empty():
    from protocol import ContextCarryoverSession

    enc_model = AdaptiveByteModel()
    dec_model = AdaptiveByteModel()
    session = ContextCarryoverSession(
        max_context_bytes=0,
        encoder_model=enc_model,
        decoder_model=dec_model,
        strict_inorder=True,
    )

    session.stage_transmission(1, b"first-")
    session.stage_transmission(2, b"second-")
    session.stage_transmission(3, b"third")

    assert session.confirm_ack(3) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == [3]

    assert session.confirm_ack(1) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == [3]
    assert session.acked_seqs == [1]

    assert session.reject_or_reset(seq_num=2) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [1, 3]
    assert enc_model.get_cdf() == dec_model.get_cdf()


def test_strict_inorder_clear_history_and_bulk_reset():
    from protocol import ContextCarryoverSession

    enc_model = AdaptiveByteModel()
    dec_model = AdaptiveByteModel()
    session = ContextCarryoverSession(
        max_context_bytes=64,
        encoder_model=enc_model,
        decoder_model=dec_model,
        strict_inorder=True,
    )

    session.stage_transmission(1, b"committed-base;")
    assert session.confirm_ack(1) == b"committed-base;"
    assert session.committed_context == b"committed-base;"
    assert session.acked_seqs == [1]

    session.stage_transmission(2, b"pending-two;")
    session.stage_transmission(3, b"buffered-three;")
    session.stage_transmission(4, b"buffered-four")

    assert session.confirm_ack(3) == b"committed-base;"
    assert session.confirm_ack(4) == b"committed-base;"
    assert session.buffered_ack_seqs == [3, 4]
    assert session.acked_seqs == [1]

    # Bulk reset with clear_history=False preserves committed_context and clears pending/buffered
    assert session.reject_or_reset(clear_history=False) == b"committed-base;"
    assert session.committed_context == b"committed-base;"
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [1]
    assert enc_model.get_cdf() == dec_model.get_cdf()

    # Re-stage and buffer out of order, then wipe everything with clear_history=True
    session.stage_transmission(2, b"retry-two;")
    session.stage_transmission(3, b"retry-three")
    assert session.confirm_ack(3) == b"committed-base;"
    assert session.buffered_ack_seqs == [3]

    assert session.reject_or_reset(clear_history=True) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == []
    assert enc_model.get_cdf() == dec_model.get_cdf()


def test_strict_inorder_restage_cleared_seqs_and_reverse_commit_evicts_window():
    from protocol import ContextCarryoverSession

    enc_model = AdaptiveByteModel()
    dec_model = AdaptiveByteModel()
    max_ctx = 14
    session = ContextCarryoverSession(
        max_context_bytes=max_ctx,
        encoder_model=enc_model,
        decoder_model=dec_model,
        strict_inorder=True,
    )

    session.stage_transmission(1, b"S1-")
    session.stage_transmission(2, b"OLD-S2-")
    session.stage_transmission(3, b"OLD-S3-")
    session.stage_transmission(4, b"S4-OK;")

    assert session.confirm_ack(2) == b""
    assert session.confirm_ack(3) == b""
    assert session.confirm_ack(4) == b""
    assert session.buffered_ack_seqs == [2, 3, 4]

    # Targeted rollbacks remove seq 2 and seq 3 from staging and _buffered_acks; seq 4 stays queued
    assert session.reject_or_reset(seq_num=2) == b""
    assert session.reject_or_reset(seq_num=3) == b""
    assert session.buffered_ack_seqs == [4]

    # Commit seq 1 -> commits b"S1-" and drains b"S4-OK;"
    assert session.confirm_ack(1) == b"S1-S4-OK;"
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [1, 4]

    # Re-stage seq 2 and seq 3; ACK seq 3 out of order so it buffers while seq 2 is pending
    session.stage_transmission(2, b"REV2-A;")
    session.stage_transmission(3, b"REV3-B!")
    assert session.confirm_ack(3) == b"S1-S4-OK;"
    assert session.buffered_ack_seqs == [3]

    # Commit seq 2 -> appends b"REV2-A;" and drains buffered seq 3 -> b"REV3-B!"
    after_drain = session.confirm_ack(2)
    expected_after_seq2 = (b"S1-S4-OK;" + b"REV2-A;")[-max_ctx:]
    expected_final = (expected_after_seq2 + b"REV3-B!")[-max_ctx:]
    assert after_drain == expected_final
    assert session.committed_context == expected_final
    assert len(session.committed_context) <= max_ctx
    assert b"OLD-S2-" not in session.committed_context
    assert b"OLD-S3-" not in session.committed_context
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [1, 4, 2, 3]
    assert enc_model.get_cdf() == dec_model.get_cdf()
