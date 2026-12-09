import shutil
import subprocess
from pathlib import Path
from typing import List

from fec import ReedSolomonError, fec_decode_frame, fec_encode_frame
from protocol import AdaptiveByteModel, Packet, rans_decode_bytes, rans_encode_bytes
from shard_sync import ShardSyncEncoder, ShardSyncManager

SDR_PREAMBLE = b"\xAA" * 4
SDR_SYNC_WORD = b"\xD3\x91"
DR1_MAX_FRAME_BYTES = 53


def sdr_wrap_burst(wire_frame: bytes) -> bytes:
    """Wrap a <= 53 B Langent frame in PREAMBLE + SYNC_WORD + wire_len."""
    assert 1 <= len(wire_frame) <= DR1_MAX_FRAME_BYTES
    return SDR_PREAMBLE + SDR_SYNC_WORD + bytes([len(wire_frame)]) + wire_frame


def sdr_rx_slice(byte_stream: bytes) -> tuple[List[bytes], int]:
    """
    Byte-level RX slicer mirroring langent_sdr_rx_poll() in langent_sdr_bridge.h:
    WAIT_SYNC (sliding 16-bit sync_shift) -> READ_LEN (1..53) -> READ_PAYLOAD.
    """
    WAIT_SYNC, READ_LEN, READ_PAYLOAD = 0, 1, 2
    state = WAIT_SYNC
    sync_shift = 0
    expected_len = 0
    buf = bytearray()
    frames: List[bytes] = []
    invalid_lens = 0

    for b in byte_stream:
        if state == WAIT_SYNC:
            sync_shift = ((sync_shift << 8) | b) & 0xFFFF
            if sync_shift == 0xD391:
                state = READ_LEN
                sync_shift = 0
        elif state == READ_LEN:
            if b == 0 or b > DR1_MAX_FRAME_BYTES:
                invalid_lens += 1
                state = WAIT_SYNC
                sync_shift = b
            else:
                expected_len = b
                buf.clear()
                state = READ_PAYLOAD
        elif state == READ_PAYLOAD:
            buf.append(b)
            if len(buf) >= expected_len:
                frames.append(bytes(buf))
                state = WAIT_SYNC
                sync_shift = 0

    return frames, invalid_lens


def test_rans_decoded_len_stops_cleanly_with_trailing_bytes():
    """Explicit uint8 DecodedLen stops rans_decode_bytes cleanly even with trailing bytes."""
    raw = b'{"t":22.5,"ok":1}'
    enc_model = AdaptiveByteModel()
    enc_model.reset()
    compressed = rans_encode_bytes(raw, model=enc_model)

    # Append arbitrary trailing bytes; explicit decoded_length must still recover exact raw bytes
    dec_model = AdaptiveByteModel()
    dec_model.reset()
    decoded = rans_decode_bytes(compressed + b"\xDE\xAD\xBE\xEF", decoded_length=len(raw), model=dec_model)
    assert decoded == raw


def test_sdr_loopback_slicer_fec_repair_and_rejection():
    """
    End-to-end loopback through SDR burst framing (PREAMBLE + SYNC_WORD + wire_len),
    slicer noise/invalid-length recovery, RS FEC 2-byte repair (including header),
    and 3-byte fec_error rejection without mutating ShardState.
    """
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=DR1_MAX_FRAME_BYTES)
    manager = ShardSyncManager(fec_nsym=4, reorder_window=2)

    f_anc, _ = encoder.encode_anchor(1, {"v": 0})
    f_d1, _ = encoder.encode_delta(1, {"v": 1})
    f_d2, _ = encoder.encode_delta(1, {"v": 2})
    assert all(len(f) <= DR1_MAX_FRAME_BYTES for f in (f_anc, f_d1, f_d2))

    # Corrupt 2 bytes of f_d1 (Byte 0 header + last byte) -> RS(nsym=4) must repair
    f_d1_2err = bytearray(f_d1)
    f_d1_2err[0] ^= 0xFF
    f_d1_2err[-1] ^= 0x5A

    # Corrupt 3 bytes of f_d2 -> exceeds RS(nsym=4) capacity -> must return fec_error
    f_d2_3err = bytearray(f_d2)
    f_d2_3err[0] ^= 0xFF
    f_d2_3err[2] ^= 0xAA
    f_d2_3err[-1] ^= 0x33

    # Build noisy SDR byte stream with false-prefix 0xD3, invalid wire_len (0, 99), and valid bursts
    noise_and_invalid = (
        b"\x11\x22\xD3"  # partial sync byte before real preamble
        + SDR_PREAMBLE + SDR_SYNC_WORD + b"\x00"   # invalid wire_len == 0
        + SDR_PREAMBLE + SDR_SYNC_WORD + b"\x63"   # invalid wire_len == 99 (> 53)
    )
    stream = (
        noise_and_invalid
        + sdr_wrap_burst(f_anc)
        + b"\xD3"  # overlapping 0xD3 before next burst
        + sdr_wrap_burst(bytes(f_d1_2err))
        + sdr_wrap_burst(bytes(f_d2_3err))
    )

    sliced_frames, invalid_lens = sdr_rx_slice(stream)
    assert invalid_lens == 2
    assert len(sliced_frames) == 3

    assert manager.receive_frame(sliced_frames[0]) == "anchor_applied"
    assert manager.receive_frame(sliced_frames[1]) == "applied"
    assert manager.stats.fec_repaired_bytes >= 2
    tail_before_err = manager.get_shard(1).local_tail

    assert manager.receive_frame(sliced_frames[2]) == "fec_error"
    assert manager.get_shard(1).local_tail == tail_before_err
    assert manager.stats.fec_error == 1

    # Direct fec.py sanity check on Packet roundtrip
    repaired, n_fixed = fec_decode_frame(sliced_frames[1], 4)
    assert n_fixed == 2
    pkt = Packet.deserialize(repaired, shard_chain=True)
    assert pkt.shard_id == 1
    assert fec_encode_frame(repaired, 4) == f_d1


def test_sdr_loopback_gap_sync_anchor_epoch64_and_replay():
    """
    Verify missed frames flag gap_unsynced, a single-packet DType == 1 Sync Anchor
    recovers epoch_64 (> 2^32) and local_tail, and replays return duplicate.
    """
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=DR1_MAX_FRAME_BYTES)
    manager = ShardSyncManager(fec_nsym=4, reorder_window=1)

    high_epoch = (1 << 32) + 500
    encoder.set_shard_state(9, epoch_64=high_epoch, local_tail=0x4321)
    f_anc0, _ = encoder.encode_anchor(9, {"s": 0})
    _dropped, _ = encoder.encode_delta(9, {"s": 1})
    f_gap1, _ = encoder.encode_delta(9, {"s": 2})
    f_gap2, _ = encoder.encode_delta(9, {"s": 3})

    # Skip > 16 anchors to exercise >4-bit EpochNib wrap recovery via Sync Anchor
    for k in range(18):
        encoder.encode_anchor(9, {"k": k})
    f_anc_resync, _ = encoder.encode_anchor(9, {"s": "resync"})
    f_post, _ = encoder.encode_delta(9, {"s": 4})

    stream = b"".join(
        sdr_wrap_burst(f)
        for f in (f_anc0, f_gap1, f_gap2, f_anc_resync, f_post, f_post)
    )
    sliced, invalid_lens = sdr_rx_slice(stream)
    assert invalid_lens == 0
    assert len(sliced) == 6

    outcomes = [manager.receive_frame(f) for f in sliced]
    assert outcomes == [
        "anchor_applied",
        "buffered_gap",
        "gap_unsynced",
        "anchor_applied",
        "applied",
        "duplicate",
    ]
    assert manager.get_shard(9).epoch_64 == encoder.get_epoch(9)
    assert manager.get_shard(9).local_tail == encoder.get_tail(9)
    assert manager.get_shard(9).payload_state == {"s": 4}


def test_c11_sdr_bridge_header_compiles_cleanly():
    """Compile experimental/esp32_sdr/langent_sdr_bridge.h with -Wall -Wextra -Werror -std=c11 if gcc is installed."""
    gcc = shutil.which("gcc")
    if gcc is None:
        return
    hdr = Path(__file__).resolve().parent.parent / "experimental" / "esp32_sdr" / "langent_sdr_bridge.h"
    proc = subprocess.run(
        [gcc, "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-std=c11", "-x", "c", str(hdr)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"gcc failed: {proc.stderr}"
