"""
Tests for fec.py - Reed-Solomon GF(2^8) Forward Error Correction and channel repair.
"""

import pytest
from fec import (
    ReedSolomonError,
    fec_decode_frame,
    fec_encode_frame,
    fec_overhead_bytes,
    rs_decode_block,
    rs_encode_block,
)
from protocol import simulate_packet_transfer


def test_rs_block_encode_and_repair():
    msg = b"Langent RS(255, 239) block test payload!"
    nsym = 16  # Repairs up to 8 corrupted bytes
    cw = bytearray(rs_encode_block(msg, nsym))
    assert len(cw) == len(msg) + nsym

    # Clean decode
    decoded, fixed = rs_decode_block(bytes(cw), nsym)
    assert decoded == msg
    assert fixed == 0

    # Corrupt 8 bytes (maximum correctable threshold t = nsym // 2)
    for idx in (0, 3, 7, 12, 19, 25, len(msg), len(cw) - 1):
        cw[idx] ^= 0xA5

    repaired, fixed = rs_decode_block(bytes(cw), nsym)
    assert repaired == msg
    assert fixed == 8

    # 9th corrupted byte exceeds t = 8 capacity
    cw[1] ^= 0xFF
    with pytest.raises(ReedSolomonError):
        rs_decode_block(bytes(cw), nsym)


def test_fec_multi_block_frame_and_overhead():
    # Spans 3 RS blocks when nsym=16 (k = 239 bytes per block)
    frame = bytes(range(256)) * 2 + b"TAIL_BYTES"
    nsym = 16
    encoded = fec_encode_frame(frame, nsym)
    assert len(encoded) == len(frame) + fec_overhead_bytes(len(frame), nsym)

    # Inject errors into each of the 3 blocks independently
    corrupted = bytearray(encoded)
    corrupted[10] ^= 0x55
    corrupted[260] ^= 0xAA
    corrupted[520] ^= 0xFF

    repaired, total_fixed = fec_decode_frame(bytes(corrupted), nsym)
    assert repaired == frame
    assert total_fixed == 3


def test_lossy_channel_fec_recovers_corrupted_packets():
    # LossyWirelessChannel flips 1 byte per corrupted packet; RS(nsym=8) repairs up to 4 bytes/block
    payload = b"Telemetry packet protected by Reed-Solomon FEC!\n" * 60

    no_fec = simulate_packet_transfer(
        payload, drop_rate=0.0, corruption_rate=0.5, seed=42, fec_nsym=0
    )
    assert no_fec["packets_corrupted"] > 0
    assert no_fec["crc_errors_detected"] == no_fec["packets_corrupted"]
    assert no_fec["reconstructed_successfully"] is False

    with_fec = simulate_packet_transfer(
        payload, drop_rate=0.0, corruption_rate=0.5, seed=42, fec_nsym=8
    )
    assert with_fec["packets_corrupted"] > 0
    assert with_fec["fec_corrected_bytes"] == with_fec["packets_corrupted"]
    assert with_fec["crc_errors_detected"] == 0
    assert with_fec["reconstructed_successfully"] is True
