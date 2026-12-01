"""
Unit tests for reticulum_transport.py - Reticulum RNS.Packet single-hop framing
and RNS.Link proof-synchronized context carryover.
"""

from dataclasses import dataclass
import pytest

from protocol import (
    CODER_RANS,
    COMPACT_HEADER_SIZE,
    AdaptiveByteModel,
    Packet,
)
from reticulum_transport import (
    RECEIPT_DELIVERED,
    RECEIPT_FAILED,
    RETICULUM_DEFAULT_MDU,
    ProofSyncedLinkChannel,
    build_single_hop_frames,
    decode_single_hop_frames,
    resolve_link_mdu,
    send_reticulum_single_packet,
)


@dataclass
class _FakeReceipt:
    status: int


class _FakeLink:
    MDU = 465

    def __init__(self, channel: ProofSyncedLinkChannel, drop_next: bool = False):
        self.channel = channel
        self.drop_next = drop_next
        self.sent_frames: list[bytes] = []
        self.delivered_payloads: list[bytes] = []

    def deliver(self, frame: bytes, decoded_length: int) -> _FakeReceipt:
        self.sent_frames.append(frame)
        if self.drop_next:
            self.drop_next = False
            return _FakeReceipt(status=RECEIPT_FAILED)
        recovered = self.channel.receive_frame(frame, decoded_length=decoded_length)
        self.delivered_payloads.append(recovered)
        return _FakeReceipt(status=RECEIPT_DELIVERED)


def test_single_hop_compact_framing_and_roundtrip():
    payload = (
        b'{"node":"rnode-01","seq":42,"alt_m":24310.5,"temp_c":-52.1,"status":"NOMINAL"}\n'
        * 5
    )
    frames = build_single_hop_frames(
        payload=payload,
        max_packet_size=RETICULUM_DEFAULT_MDU,
        use_arithmetic_coding=True,
        model=AdaptiveByteModel(),
        coder=CODER_RANS,
        compact_header=True,
        compress_before_fragment=True,
    )
    assert len(frames) >= 1
    assert all(len(f) <= RETICULUM_DEFAULT_MDU for f in frames)
    assert all(len(f) > COMPACT_HEADER_SIZE for f in frames)

    # Verify compact header flag is set on serialized frames
    first_pkt = Packet.deserialize(frames[0], compact=True, decoded_length=len(payload))
    assert first_pkt.compact_header is True
    assert first_pkt.is_rans is True

    recovered = decode_single_hop_frames(
        frames=frames,
        decoded_length=len(payload),
        model=AdaptiveByteModel(),
        compact_header=True,
    )
    assert recovered == payload


def test_send_reticulum_single_packet_dispatches_frames():
    dispatched: list[tuple[object, bytes]] = []

    class _FakeRNSPacket:
        def __init__(self, dest, data):
            self.dest = dest
            self.data = data

        def send(self):
            dispatched.append((self.dest, self.data))
            return _FakeReceipt(status=RECEIPT_DELIVERED)

    payload = b'{"telemetry":"ok","rssi":-94,"snr":6.5}\n' * 3
    receipts = send_reticulum_single_packet(
        rns_destination="dest-hash-01",
        payload=payload,
        mdu=128,
        coder=CODER_RANS,
        packet_factory=lambda dest, raw: _FakeRNSPacket(dest, raw),
    )
    assert len(receipts) >= 1
    assert len(dispatched) == len(receipts)
    assert all(dest == "dest-hash-01" for dest, _ in dispatched)
    assert all(len(raw) <= 128 for _, raw in dispatched)

    recovered = decode_single_hop_frames(
        frames=[raw for _, raw in dispatched],
        decoded_length=len(payload),
        compact_header=True,
    )
    assert recovered == payload


def test_proof_synchronized_link_carryover_and_failure_reset():
    ch = ProofSyncedLinkChannel(
        encoder_model=AdaptiveByteModel(),
        decoder_model=AdaptiveByteModel(),
        mdu=465,
        coder=CODER_RANS,
        compact_header=True,
        allow_carryover=True,
    )
    link = _FakeLink(channel=ch)

    msg1 = b'{"seq":1,"alt_m":24000.0,"temp_c":-54.0,"status":"NOMINAL"}\n' * 2
    msg2 = b'{"seq":2,"alt_m":24015.0,"temp_c":-54.1,"status":"NOMINAL"}\n' * 2
    msg3 = b'{"seq":3,"alt_m":24030.0,"temp_c":-54.2,"status":"NOMINAL"}\n' * 2

    def _make_pkt(target_link: _FakeLink, raw_frame: bytes, expected_len: int):
        return type(
            "P",
            (),
            {
                "send": staticmethod(
                    lambda tl=target_link, rf=raw_frame, el=expected_len: tl.deliver(rf, el)
                )
            },
        )()

    # Packet 0: always a keyframe (state_reset=True); receipt succeeds -> enables carryover for pkt 1
    pkt0, _ = ch.send_over_link(
        link,
        msg1,
        is_last=False,
        packet_factory=lambda l, raw: _make_pkt(l, raw, len(msg1)),
    )
    assert pkt0.state_reset is True

    # Packet 1: prior proof confirmed -> state_reset=False carryover
    pkt1, _ = ch.send_over_link(
        link,
        msg2,
        is_last=False,
        packet_factory=lambda l, raw: _make_pkt(l, raw, len(msg2)),
    )
    assert pkt1.state_reset is False

    # Force a failed receipt on packet 2; packet 3 must reset state_reset=True to prevent drift
    link.drop_next = True
    pkt2, _ = ch.send_over_link(
        link,
        msg3,
        is_last=False,
        packet_factory=lambda l, raw: _make_pkt(l, raw, len(msg3)),
    )
    assert pkt2.state_reset is False

    pkt3, _ = ch.send_over_link(
        link,
        msg3,
        is_last=True,
        packet_factory=lambda l, raw: _make_pkt(l, raw, len(msg3)),
    )
    assert pkt3.state_reset is True
    assert link.delivered_payloads == [msg1, msg2, msg3]

def test_resolve_link_mdu_fallback():
    assert resolve_link_mdu(None, fallback_mdu=465) == 465

    class _CustomLink:
        MDU = 300

    assert resolve_link_mdu(_CustomLink()) == 300
