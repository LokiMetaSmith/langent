"""
reticulum_transport.py - Reticulum (RNS) transport integration for Langent.

Provides:
1. Single-hop / datagram framing over `RNS.Packet` using Langent's compact
   2-byte header (`compact_lorawan=True`) so Reticulum's link/destination layer
   handles addressing, encryption, and integrity while Langent minimizes wire bytes.
2. Proof-synchronized rolling context carryover (`state_reset=False`) over
   `RNS.Link` using `RNS.PacketReceipt` delivery confirmations (`DELIVERED` vs.
   timeout/failure), resetting back to a keyframe (`state_reset=True`) whenever a
   packet proof is not confirmed so sender and receiver CDFs never drift.
3. A deterministic in-memory loopback/mock transport (`LoopbackLinkSession`) so
   the full protocol lifecycle can be tested offline without a running `RNS` node.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

from protocol import (
    CODER_ARITHMETIC,
    CODER_RANS,
    CODERS,
    DEFAULT_MAX_PACKET_SIZE,
    AdaptiveByteModel,
    Packet,
    PredictiveModel,
    TokenPredictiveModel,
    decode_packet_payload,
    fragment_payload,
)

# Standard Reticulum MDU headroom within a 500-byte MTU
RETICULUM_DEFAULT_MDU = 465

# Receipt status constants matching RNS.PacketReceipt conventions
RECEIPT_SENT = 0x01
RECEIPT_DELIVERED = 0x02
RECEIPT_FAILED = 0x04

try:  # Optional live dependency: `pip install rns`
    import RNS as _RNS  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _RNS = None


def resolve_link_mdu(rns_link: Optional[object] = None, fallback_mdu: int = RETICULUM_DEFAULT_MDU) -> int:
    """Resolve the effective payload MDU for a Reticulum link or packet transport."""
    if rns_link is not None:
        mdu = getattr(rns_link, "MDU", None)
        if isinstance(mdu, int) and mdu > 0:
            return mdu
        link_cls = type(rns_link)
        cls_mdu = getattr(link_cls, "MDU", None)
        if isinstance(cls_mdu, int) and cls_mdu > 0:
            return cls_mdu
    if _RNS is not None:
        link_type = getattr(getattr(_RNS, "Link", None), "MDU", None)
        if isinstance(link_type, int) and link_type > 0:
            return link_type
    return fallback_mdu


def build_single_hop_frames(
    payload: bytes,
    max_packet_size: int = RETICULUM_DEFAULT_MDU,
    is_token_stream: bool = False,
    use_arithmetic_coding: bool = True,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    coder: str = CODER_ARITHMETIC,
    compact_header: bool = True,
    compress_before_fragment: bool = True,
    fec_nsym: int = 0,
    start_seq: int = 0,
) -> List[bytes]:
    """
    Encode and serialize `payload` into Reticulum-ready wire frames using
    Langent's compact 2-byte header by default.
    """
    if max_packet_size <= 0:
        raise ValueError(f"max_packet_size must be > 0, got {max_packet_size}")
    packets = fragment_payload(
        payload=payload,
        max_payload_per_packet=max_packet_size,
        is_token_stream=is_token_stream,
        use_arithmetic_coding=use_arithmetic_coding,
        model=model,
        reset_model_per_packet=True,
        coder=coder,
        start_seq=start_seq,
        compact_lorawan=compact_header,
        compress_before_fragment=compress_before_fragment,
        fec_nsym=fec_nsym,
    )
    frames = [pkt.serialize(compact=compact_header) for pkt in packets]
    for frame in frames:
        if len(frame) > max_packet_size:
            raise ValueError(
                f"Serialized frame ({len(frame)} B) exceeds MDU ({max_packet_size} B)"
            )
    return frames


def decode_single_hop_frames(
    frames: List[bytes],
    decoded_length: int,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    compact_header: bool = True,
) -> bytes:
    """
    Deserialize and decode a complete list of single-hop frames into `payload` bytes.
    For multi-fragment `compress_before_fragment` streams, concatenates the
    compressed payloads before running a single entropy-decoder pass.
    """
    if not frames:
        return b""

    packets = [
        Packet.deserialize(
            frame,
            compact=compact_header,
            decoded_length=(decoded_length if i == 0 else None),
        )
        for i, frame in enumerate(frames)
    ]
    packets.sort(key=lambda p: p.seq_num)

    active_model: Union[PredictiveModel, TokenPredictiveModel] = (
        model if model is not None else AdaptiveByteModel()
    )

    if any(p.is_stream_fragment for p in packets):
        if len(packets) != packets[-1].seq_num - packets[0].seq_num + 1:
            raise ValueError("Missing fragment in stream-fragmented message")
        first = packets[0]
        combined_payload = b"".join(p.payload for p in packets)
        synthetic = Packet(
            seq_num=first.seq_num,
            payload=combined_payload,
            decoded_length=decoded_length,
            is_last=packets[-1].is_last,
            is_token_stream=first.is_token_stream,
            is_arithmetic_coded=first.is_arithmetic_coded,
            state_reset=first.state_reset,
            is_rans=first.is_rans,
            compact_header=first.compact_header,
            is_stream_fragment=False,
        )
        return decode_packet_payload(synthetic, model=active_model, decoded_length=decoded_length)

    return b"".join(
        decode_packet_payload(
            pkt,
            model=active_model,
            decoded_length=(decoded_length if len(packets) == 1 else None),
        )
        for pkt in packets
    )


def send_reticulum_single_packet(
    rns_destination: object,
    payload: bytes,
    mdu: int = RETICULUM_DEFAULT_MDU,
    is_token_stream: bool = False,
    use_arithmetic_coding: bool = True,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
    coder: str = CODER_ARITHMETIC,
    compact_header: bool = True,
    compress_before_fragment: bool = True,
    fec_nsym: int = 0,
    packet_factory: Optional[Callable[[object, bytes], object]] = None,
) -> List[object]:
    """
    Fragment `payload` for a single-hop or destination `RNS.Packet` send and
    dispatch each frame via `RNS.Packet(rns_destination, frame).send()`.
    Returns the list of sent `RNS.Packet` / receipt objects.
    """
    if _RNS is None and packet_factory is None:
        raise RuntimeError(
            "Reticulum ('RNS') is not installed; pass a packet_factory or use ProofSyncedLinkChannel"
        )
    frames = build_single_hop_frames(
        payload=payload,
        max_packet_size=mdu,
        is_token_stream=is_token_stream,
        use_arithmetic_coding=use_arithmetic_coding,
        model=model,
        coder=coder,
        compact_header=compact_header,
        compress_before_fragment=compress_before_fragment,
        fec_nsym=fec_nsym,
    )
    make_pkt = (
        packet_factory
        if packet_factory is not None
        else (lambda dest, raw: _RNS.Packet(dest, raw))  # type: ignore[union-attr]
    )
    sent: List[object] = []
    for frame in frames:
        rns_pkt = make_pkt(rns_destination, frame)
        send_fn = getattr(rns_pkt, "send", None)
        if callable(send_fn):
            sent.append(send_fn())
        else:
            sent.append(rns_pkt)
    return sent


@dataclass
class ProofSyncedLinkChannel:
    """
    Manages proof-synchronized rolling context carryover (`state_reset=False`)
    over an `RNS.Link` (or compatible link abstraction).

    Invariant:
    - When the previous packet's delivery proof (`DELIVERED`) has been confirmed,
      the sender may keep the shared predictor state synchronized across packets
      (`state_reset=False`), saving header/reset overhead and exploiting
      temporal correlation.
    - If a proof is not yet confirmed or failed (`FAILED` / timeout), the next
      packet forces a keyframe (`state_reset=True`, resetting `encoder_model` and
      `decoder_model`) so the receiver never decodes against a drifted state.
    """

    encoder_model: Union[PredictiveModel, TokenPredictiveModel] = field(
        default_factory=AdaptiveByteModel
    )
    decoder_model: Union[PredictiveModel, TokenPredictiveModel] = field(
        default_factory=AdaptiveByteModel
    )
    mdu: int = RETICULUM_DEFAULT_MDU
    coder: str = CODER_ARITHMETIC
    compact_header: bool = True
    is_token_stream: bool = False
    use_arithmetic_coding: bool = True
    allow_carryover: bool = True
    next_seq: int = 0
    _last_proof_confirmed: bool = False
    _pending_receipts: Dict[int, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.coder not in CODERS:
            raise ValueError(f"Unknown coder '{self.coder}'; expected one of {CODERS}")

    def mark_proof_confirmed(self, seq_num: Optional[int] = None) -> None:
        """Record that a delivery proof (`DELIVERED`) was received."""
        self._last_proof_confirmed = True
        if seq_num is not None:
            self._pending_receipts.pop(seq_num, None)

    def mark_proof_failed(self, seq_num: Optional[int] = None) -> None:
        """Record that a delivery proof timed out or failed; forces next packet to be a keyframe."""
        self._last_proof_confirmed = False
        if seq_num is not None:
            self._pending_receipts.pop(seq_num, None)

    def sync_receipt(self, receipt: object, seq_num: Optional[int] = None) -> None:
        """Inspect an `RNS.PacketReceipt`-like object and update proof confirmation state."""
        status = getattr(receipt, "status", None)
        delivered_val = getattr(
            getattr(_RNS, "PacketReceipt", None), "DELIVERED", RECEIPT_DELIVERED
        )
        failed_val = getattr(
            getattr(_RNS, "PacketReceipt", None), "FAILED", RECEIPT_FAILED
        )
        if status == delivered_val:
            self.mark_proof_confirmed(seq_num)
        elif status == failed_val:
            self.mark_proof_failed(seq_num)

    def prepare_packet(
        self,
        payload: bytes,
        force_keyframe: bool = False,
        is_last: bool = False,
    ) -> Tuple[Packet, bytes]:
        """
        Encode a single message into a `Packet` and serialized wire frame,
        setting `state_reset=False` only when `allow_carryover` is enabled and
        the prior packet's delivery proof was confirmed.
        """
        use_rans = self.use_arithmetic_coding and self.coder == CODER_RANS
        hdr_size = 2 if self.compact_header else 18
        max_payload = max(1, self.mdu - hdr_size)

        state_reset = (
            True
            if (force_keyframe or not self.allow_carryover or self.next_seq == 0 or not self._last_proof_confirmed)
            else False
        )

        if self.use_arithmetic_coding:
            if state_reset:
                self.encoder_model.reset()
            if self.is_token_stream:
                from protocol import token_encode_bytes

                encoded = token_encode_bytes(
                    payload, model=self.encoder_model, coder=self.coder  # type: ignore[arg-type]
                )
            else:
                from protocol import entropy_encode_bytes

                encoded = entropy_encode_bytes(
                    payload, model=self.encoder_model, coder=self.coder  # type: ignore[arg-type]
                )
        else:
            encoded = payload

        if len(encoded) > max_payload:
            raise ValueError(
                f"Encoded frame payload ({len(encoded)} B) exceeds link MDU budget ({max_payload} B)"
            )

        pkt = Packet(
            seq_num=self.next_seq,
            payload=encoded,
            decoded_length=len(payload),
            is_last=is_last,
            is_token_stream=self.is_token_stream,
            is_arithmetic_coded=self.use_arithmetic_coding,
            state_reset=state_reset,
            is_rans=use_rans,
            compact_header=self.compact_header,
            is_stream_fragment=False,
        )
        frame = pkt.serialize(compact=self.compact_header)
        self.next_seq += 1
        # Reset proof flag until the newly sent packet's receipt is confirmed
        self._last_proof_confirmed = False
        return pkt, frame

    def receive_frame(
        self,
        frame: bytes,
        decoded_length: Optional[int] = None,
    ) -> bytes:
        """
        Deserialize and decode an incoming link frame against `decoder_model`.
        If a packet arrives with `state_reset=True`, `decode_packet_payload`
        resets `decoder_model` before decoding; if `state_reset=False`, it
        continues from the synchronized model state.
        """
        pkt = Packet.deserialize(
            frame,
            compact=self.compact_header,
            decoded_length=decoded_length,
        )
        return decode_packet_payload(
            pkt,
            model=self.decoder_model,
            decoded_length=decoded_length,
        )

    def send_over_link(
        self,
        rns_link: object,
        payload: bytes,
        force_keyframe: bool = False,
        is_last: bool = False,
        packet_factory: Optional[Callable[[object, bytes], object]] = None,
    ) -> Tuple[Packet, object]:
        """
        Prepare a frame using proof-synchronized carryover state and transmit
        it over `rns_link` via `RNS.Packet(rns_link, frame).send()`.
        """
        if _RNS is None and packet_factory is None:
            raise RuntimeError(
                "Reticulum ('RNS') is not installed; pass a packet_factory"
            )
        effective_mdu = resolve_link_mdu(rns_link, fallback_mdu=self.mdu)
        self.mdu = effective_mdu
        pkt, frame = self.prepare_packet(
            payload=payload,
            force_keyframe=force_keyframe,
            is_last=is_last,
        )
        make_pkt = (
            packet_factory
            if packet_factory is not None
            else (lambda link, raw: _RNS.Packet(link, raw))  # type: ignore[union-attr]
        )
        rns_pkt = make_pkt(rns_link, frame)
        send_fn = getattr(rns_pkt, "send", None)
        receipt = send_fn() if callable(send_fn) else rns_pkt
        if receipt is not None:
            self._pending_receipts[pkt.seq_num] = receipt
            self.sync_receipt(receipt, seq_num=pkt.seq_num)
        return pkt, receipt
