"""
shard_sync.py - Per-shard truncated hash-chain state synchronization and
Sync-Anchor recovery for constrained LoRaWAN links in Langent.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import struct
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from fec import ReedSolomonError, fec_decode_frame, fec_encode_frame
from protocol import (
    AdaptiveByteModel,
    CODER_RANS,
    CTX_MODE_SCHEMA_PRIMED,
    CTX_MODE_SHARD_CACHED,
    CTX_MODE_SNAPSHOT_ANCHOR,
    CTX_MODE_UNIVERSAL_BASE,
    DEFAULT_MAX_PACKET_SIZE,
    DTYPE_DELTA,
    DTYPE_SYNC_ANCHOR,
    FEC_TIER_TO_NSYM,
    NSYM_TO_FEC_TIER,
    Packet,
    PredictiveModel,
    TokenPredictiveModel,
    decode_packet_payload,
    entropy_encode_bytes,
    token_encode_bytes,
)

ANCHOR_EPOCH_STRUCT = struct.Struct(">Q")
DEFAULT_MAX_SEEN_TRANSITIONS = 128
DEFAULT_REORDER_WINDOW = 4

# Stateless Compute Payload Constants & Canonical Structs
OP_CA_EDGE_UPDATE = 0x01
OP_MAP_FILTER = 0x02
OP_PARTIAL_REDUCE = 0x03

EMIT_ON_CHANGE = 0x10
SUPPRESS_NOOP = 0x20
EMIT_IS_HIT = 0x40

CMP_GT = 0
CMP_GE = 1
CMP_LT = 2
CMP_LE = 3
CMP_EQ = 4
CMP_NE = 5

AGG_SUM = 0
AGG_MIN = 1
AGG_MAX = 2
AGG_COUNT = 3

COMPUTE_HEADER_STRUCT = struct.Struct(">B B H")
CA_PARAM_STRUCT = struct.Struct(">B B B B B")
MAP_PARAM_STRUCT = struct.Struct(">H B B i i")
REDUCE_PARAM_STRUCT = struct.Struct(">H B i")


@dataclass(frozen=True)
class ComputeRecord:
    """Canonical stateless compute instruction carried inside a sharded rANS payload."""

    op_kind: int
    flags: int = SUPPRESS_NOOP
    ttl: int = 1
    out_shard: int = 0
    # OpKind == 0x01 (CA_EDGE_UPDATE)
    rule_id: int = 0
    src_x: int = 0
    src_y: int = 0
    new_state: int = 0
    gen_delta: int = 1
    # OpKind == 0x02 / 0x03 (MAP_FILTER / PARTIAL_REDUCE)
    job_id: int = 0
    field_id: int = 0
    cmp_op: int = CMP_GT
    threshold_i32: int = 0
    agg_op: int = AGG_SUM
    value_i32: int = 0


@dataclass
class ComputeEvalResult:
    """Result of pure stateless compute evaluation."""

    updated_state: Dict[str, Any]
    outbound_record: Optional[ComputeRecord]
    matched: bool = False
    suppressed: bool = False


def encode_compute_record(rec: ComputeRecord) -> bytes:
    """Encode a ComputeRecord into canonical deterministic big-endian bytes."""
    if not (0 <= rec.ttl <= 15):
        raise ValueError(f"ttl must be in 0..15, got {rec.ttl}")
    if not (0 <= rec.out_shard <= 4095):
        raise ValueError(f"out_shard must be in 0..4095, got {rec.out_shard}")
    emit_ctrl_ttl = (rec.flags & 0xF0) | (rec.ttl & 0x0F)
    hdr = COMPUTE_HEADER_STRUCT.pack(rec.op_kind & 0xFF, emit_ctrl_ttl, rec.out_shard & 0x0FFF)
    if rec.op_kind == OP_CA_EDGE_UPDATE:
        body = CA_PARAM_STRUCT.pack(
            rec.rule_id & 0xFF,
            rec.src_x & 0xFF,
            rec.src_y & 0xFF,
            rec.new_state & 0xFF,
            rec.gen_delta & 0xFF,
        )
    elif rec.op_kind == OP_MAP_FILTER:
        body = MAP_PARAM_STRUCT.pack(
            rec.job_id & 0xFFFF,
            rec.field_id & 0xFF,
            rec.cmp_op & 0xFF,
            rec.threshold_i32,
            rec.value_i32,
        )
    elif rec.op_kind == OP_PARTIAL_REDUCE:
        body = REDUCE_PARAM_STRUCT.pack(
            rec.job_id & 0xFFFF,
            rec.agg_op & 0xFF,
            rec.value_i32,
        )
    else:
        raise ValueError(f"Unsupported op_kind: 0x{rec.op_kind:02x}")
    return hdr + body


def decode_compute_record(data: bytes) -> ComputeRecord:
    """Decode canonical compute bytes into a ComputeRecord."""
    if len(data) < COMPUTE_HEADER_STRUCT.size:
        raise ValueError(f"Compute record too short ({len(data)} bytes)")
    op_kind, emit_ctrl_ttl, out_shard = COMPUTE_HEADER_STRUCT.unpack_from(data, 0)
    flags = emit_ctrl_ttl & 0xF0
    ttl = emit_ctrl_ttl & 0x0F
    offset = COMPUTE_HEADER_STRUCT.size
    if op_kind == OP_CA_EDGE_UPDATE:
        if len(data) != offset + CA_PARAM_STRUCT.size:
            raise ValueError(f"Malformed CA_EDGE_UPDATE length {len(data)}")
        rule_id, src_x, src_y, new_state, gen_delta = CA_PARAM_STRUCT.unpack_from(data, offset)
        return ComputeRecord(
            op_kind=op_kind,
            flags=flags,
            ttl=ttl,
            out_shard=out_shard,
            rule_id=rule_id,
            src_x=src_x,
            src_y=src_y,
            new_state=new_state,
            gen_delta=gen_delta,
        )
    if op_kind == OP_MAP_FILTER:
        if len(data) != offset + MAP_PARAM_STRUCT.size:
            raise ValueError(f"Malformed MAP_FILTER length {len(data)}")
        job_id, field_id, cmp_op, threshold_i32, value_i32 = MAP_PARAM_STRUCT.unpack_from(
            data, offset
        )
        return ComputeRecord(
            op_kind=op_kind,
            flags=flags,
            ttl=ttl,
            out_shard=out_shard,
            job_id=job_id,
            field_id=field_id,
            cmp_op=cmp_op,
            threshold_i32=threshold_i32,
            value_i32=value_i32,
        )
    if op_kind == OP_PARTIAL_REDUCE:
        if len(data) != offset + REDUCE_PARAM_STRUCT.size:
            raise ValueError(f"Malformed PARTIAL_REDUCE length {len(data)}")
        job_id, agg_op, value_i32 = REDUCE_PARAM_STRUCT.unpack_from(data, offset)
        return ComputeRecord(
            op_kind=op_kind,
            flags=flags,
            ttl=ttl,
            out_shard=out_shard,
            job_id=job_id,
            agg_op=agg_op,
            value_i32=value_i32,
        )
    raise ValueError(f"Unsupported op_kind: 0x{op_kind:02x}")


def _eval_cmp(cmp_op: int, value: int, threshold: int) -> bool:
    if cmp_op == CMP_GT:
        return value > threshold
    if cmp_op == CMP_GE:
        return value >= threshold
    if cmp_op == CMP_LT:
        return value < threshold
    if cmp_op == CMP_LE:
        return value <= threshold
    if cmp_op == CMP_EQ:
        return value == threshold
    if cmp_op == CMP_NE:
        return value != threshold
    raise ValueError(f"Unsupported cmp_op: {cmp_op}")


class StatelessComputeEvaluator:
    """
    Pure stateless evaluator for OpKind 0x01 (2D CA edge update),
    0x02 (sparse map filter), and 0x03 (partial reduce).
    """

    def evaluate(
        self,
        record: ComputeRecord,
        local_shard_state: Union[bytes, Dict[str, Any]],
    ) -> ComputeEvalResult:
        state_dict: Dict[str, Any] = (
            dict(local_shard_state) if isinstance(local_shard_state, dict) else {}
        )

        if record.op_kind == OP_CA_EDGE_UPDATE:
            cells: Dict[str, int] = dict(state_dict.get("cells", {}))
            cell_key = f"{record.src_x},{record.src_y}"
            prev_val = cells.get(cell_key)
            changed = prev_val != record.new_state
            cells[cell_key] = record.new_state
            state_dict["cells"] = cells
            state_dict["gen"] = int(state_dict.get("gen", 0)) + record.gen_delta

            suppress = bool(record.flags & SUPPRESS_NOOP) and not changed
            if suppress or record.ttl == 0:
                return ComputeEvalResult(
                    updated_state=state_dict,
                    outbound_record=None,
                    matched=changed,
                    suppressed=True,
                )
            outbound = ComputeRecord(
                op_kind=OP_CA_EDGE_UPDATE,
                flags=record.flags,
                ttl=record.ttl - 1,
                out_shard=record.out_shard,
                rule_id=record.rule_id,
                src_x=record.src_x,
                src_y=record.src_y,
                new_state=record.new_state,
                gen_delta=record.gen_delta,
            )
            return ComputeEvalResult(
                updated_state=state_dict,
                outbound_record=outbound,
                matched=changed,
                suppressed=False,
            )

        if record.op_kind == OP_MAP_FILTER:
            hit = _eval_cmp(record.cmp_op, record.value_i32, record.threshold_i32)
            hits: List[Dict[str, int]] = list(state_dict.get("hits", []))
            if hit:
                hits.append(
                    {
                        "job_id": record.job_id,
                        "field_id": record.field_id,
                        "value": record.value_i32,
                    }
                )
                state_dict["hits"] = hits
            if not hit or record.ttl == 0:
                return ComputeEvalResult(
                    updated_state=state_dict,
                    outbound_record=None,
                    matched=hit,
                    suppressed=True,
                )
            outbound = ComputeRecord(
                op_kind=OP_MAP_FILTER,
                flags=record.flags | EMIT_IS_HIT,
                ttl=record.ttl - 1,
                out_shard=record.out_shard,
                job_id=record.job_id,
                field_id=record.field_id,
                cmp_op=record.cmp_op,
                threshold_i32=record.threshold_i32,
                value_i32=record.value_i32,
            )
            return ComputeEvalResult(
                updated_state=state_dict,
                outbound_record=outbound,
                matched=True,
                suppressed=False,
            )

        if record.op_kind == OP_PARTIAL_REDUCE:
            accums: Dict[str, int] = dict(state_dict.get("reduce", {}))
            acc_key = f"{record.job_id}:{record.agg_op}"
            prev_acc = accums.get(acc_key)
            if record.agg_op == AGG_SUM:
                new_acc = (0 if prev_acc is None else prev_acc) + record.value_i32
            elif record.agg_op == AGG_MIN:
                new_acc = record.value_i32 if prev_acc is None else min(prev_acc, record.value_i32)
            elif record.agg_op == AGG_MAX:
                new_acc = record.value_i32 if prev_acc is None else max(prev_acc, record.value_i32)
            elif record.agg_op == AGG_COUNT:
                inc = record.value_i32 if record.value_i32 > 0 else 1
                new_acc = (0 if prev_acc is None else prev_acc) + inc
            else:
                raise ValueError(f"Unsupported agg_op: {record.agg_op}")

            updated = prev_acc != new_acc
            accums[acc_key] = new_acc
            state_dict["reduce"] = accums

            suppress = bool(record.flags & SUPPRESS_NOOP) and not updated
            if suppress or record.ttl == 0:
                return ComputeEvalResult(
                    updated_state=state_dict,
                    outbound_record=None,
                    matched=updated,
                    suppressed=True,
                )
            outbound = ComputeRecord(
                op_kind=OP_PARTIAL_REDUCE,
                flags=record.flags,
                ttl=record.ttl - 1,
                out_shard=record.out_shard,
                job_id=record.job_id,
                agg_op=record.agg_op,
                value_i32=new_acc,
            )
            return ComputeEvalResult(
                updated_state=state_dict,
                outbound_record=outbound,
                matched=updated,
                suppressed=False,
            )

        raise ValueError(f"Unsupported op_kind: 0x{record.op_kind:02x}")


def canonical_serialize(obj: Union[bytes, bytearray, Dict[str, Any], List[Any], str, int, float, bool, None]) -> bytes:
    """Deterministic canonical serialization for delta/state hashing."""
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_chain_tail(
    prev_tail: int,
    shard_id: int,
    canonical_delta_bytes: bytes,
    tag_bits: int = 16,
) -> int:
    """
    Compute truncated BLAKE2b hash-chain tag:
      H_n = BLAKE2b(prev_tail_be || shard_id_be16 || canonical_delta_bytes, digest_size=8)
      t_n = int.from_bytes(H_n, "big") & ((1 << tag_bits) - 1)
    """
    if tag_bits not in (8, 16):
        raise ValueError(f"tag_bits must be 8 or 16, got {tag_bits}")
    if not (0 <= shard_id <= 4095):
        raise ValueError(f"shard_id must be in 0..4095, got {shard_id}")
    tag_bytes = 2 if tag_bits == 16 else 1
    tag_mask = (1 << tag_bits) - 1
    prev_bytes = (prev_tail & tag_mask).to_bytes(tag_bytes, "big")
    shard_bytes = shard_id.to_bytes(2, "big")
    digest = hashlib.blake2b(prev_bytes + shard_bytes + canonical_delta_bytes, digest_size=8).digest()
    return int.from_bytes(digest, "big") & tag_mask


def _parse_payload_state(raw_bytes: bytes) -> Union[bytes, Dict[str, Any]]:
    if not raw_bytes:
        return b""
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, dict):
            return parsed
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    return raw_bytes


def _default_apply_delta(
    current_state: Union[bytes, Dict[str, Any]],
    delta_bytes: bytes,
) -> Union[bytes, Dict[str, Any]]:
    """Apply a canonical JSON dict merge or raw byte replacement/update."""
    parsed = _parse_payload_state(delta_bytes)
    if isinstance(parsed, dict):
        base: Dict[str, Any] = dict(current_state) if isinstance(current_state, dict) else {}
        base.update(parsed)
        return base
    return delta_bytes


@dataclass
class PendingFrame:
    """Out-of-order chained delta buffered while waiting for its parent link."""

    pkt: Packet
    raw_frame: bytes
    arrival_seq: int


@dataclass
class ShardState:
    """Per-shard synchronization state, replay cache, and reorder buffer."""

    shard_id: int
    local_tail: int = 0
    epoch_64: int = 0
    payload_state: Union[bytes, Dict[str, Any]] = b""
    seen_transitions: "OrderedDict[Tuple[int, int, int], None]" = field(default_factory=OrderedDict)
    pending_buffer: Dict[int, PendingFrame] = field(default_factory=dict)
    in_gap: bool = False
    gap_frames_seen: int = 0


@dataclass
class ShardSyncStats:
    """Telemetry counters for sharded hash-chain synchronization."""

    applied: int = 0
    anchor_applied: int = 0
    buffered_gap: int = 0
    gap_unsynced: int = 0
    hash_mismatch: int = 0
    duplicate: int = 0
    missing_shard_context: int = 0
    fec_error: int = 0
    fec_tier_mismatch: int = 0
    fec_repaired_bytes: int = 0
    compute_emitted: int = 0
    compute_suppressed: int = 0
    wire_sizes: List[int] = field(default_factory=list)
    recovery_latencies: List[int] = field(default_factory=list)

    def outcome_counts(self) -> Dict[str, int]:
        return {
            "applied": self.applied,
            "anchor_applied": self.anchor_applied,
            "buffered_gap": self.buffered_gap,
            "gap_unsynced": self.gap_unsynced,
            "hash_mismatch": self.hash_mismatch,
            "duplicate": self.duplicate,
            "missing_shard_context": self.missing_shard_context,
            "fec_error": self.fec_error,
        }


def _encode_rans_payload(
    raw_bytes: bytes,
    model: Optional[Union[PredictiveModel, TokenPredictiveModel]],
) -> Tuple[bytes, bool]:
    """Encode raw_bytes with rANS (state_reset=True) using byte or token predictive model."""
    active_model: Union[PredictiveModel, TokenPredictiveModel] = (
        model if model is not None else AdaptiveByteModel()
    )
    active_model.reset()
    is_token = hasattr(active_model, "get_token_table")
    if is_token:
        encoded = token_encode_bytes(raw_bytes, model=active_model, coder=CODER_RANS)  # type: ignore[arg-type]
    else:
        encoded = entropy_encode_bytes(raw_bytes, model=active_model, coder=CODER_RANS)  # type: ignore[arg-type]
    return encoded, is_token


class ShardSyncEncoder:
    """Maintains per-shard hash chains and emits MTU-bounded sharded LoRaWAN frames."""

    def __init__(
        self,
        tag_bits: int = 16,
        fec_nsym: int = 0,
        max_packet_size: int = DEFAULT_MAX_PACKET_SIZE,
        base_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
        shard_models: Optional[Dict[int, Union[PredictiveModel, TokenPredictiveModel]]] = None,
        universal_base_only: bool = False,
    ) -> None:
        if tag_bits not in (8, 16):
            raise ValueError(f"tag_bits must be 8 or 16, got {tag_bits}")
        self.tag_bits = tag_bits
        self.fec_nsym = fec_nsym
        self.max_packet_size = max_packet_size
        self.base_model = base_model
        self.shard_models: Dict[int, Union[PredictiveModel, TokenPredictiveModel]] = (
            dict(shard_models) if shard_models else {}
        )
        self.universal_base_only = universal_base_only
        self._tails: Dict[int, int] = {}
        self._epochs: Dict[int, int] = {}

    def get_tail(self, shard_id: int) -> int:
        return self._tails.get(shard_id, 0)

    def get_epoch(self, shard_id: int) -> int:
        return self._epochs.get(shard_id, 0)

    def set_shard_state(self, shard_id: int, epoch_64: int, local_tail: int = 0) -> None:
        """Explicitly set shard epoch/tail (e.g., for testing >2^32 epoch progression)."""
        self._epochs[shard_id] = epoch_64
        self._tails[shard_id] = local_tail & ((1 << self.tag_bits) - 1)

    def _resolve_model_and_ctx(
        self, shard_id: int, ctx_mode: Optional[int]
    ) -> Tuple[Optional[Union[PredictiveModel, TokenPredictiveModel]], int]:
        if self.universal_base_only or ctx_mode == CTX_MODE_UNIVERSAL_BASE:
            return self.base_model, CTX_MODE_UNIVERSAL_BASE
        if ctx_mode is not None:
            if ctx_mode == CTX_MODE_SHARD_CACHED:
                return self.shard_models.get(shard_id, self.base_model), CTX_MODE_SHARD_CACHED
            return self.base_model, ctx_mode
        if shard_id in self.shard_models:
            return self.shard_models[shard_id], CTX_MODE_SHARD_CACHED
        return self.base_model, CTX_MODE_UNIVERSAL_BASE

    def _build_wire_frame(
        self,
        shard_id: int,
        epoch_64: int,
        dtype: int,
        ctx_mode: int,
        prev_tail: int,
        curr_tail: int,
        raw_payload: bytes,
        model: Optional[Union[PredictiveModel, TokenPredictiveModel]],
    ) -> Tuple[bytes, Packet]:
        if len(raw_payload) > 255:
            raise ValueError(
                f"Uncompressed sharded payload length {len(raw_payload)} exceeds uint8 DecodedLen limit (255)"
            )
        compressed, is_token = _encode_rans_payload(raw_payload, model)
        fec_tier = NSYM_TO_FEC_TIER.get(self.fec_nsym, 0)
        pkt = Packet(
            seq_num=epoch_64 & 0xFF,
            payload=compressed,
            decoded_length=len(raw_payload),
            is_last=True,
            is_token_stream=is_token,
            is_arithmetic_coded=True,
            state_reset=True,
            is_rans=True,
            compact_header=True,
            shard_chain=True,
            shard_id=shard_id,
            epoch_nib=epoch_64 & 0x0F,
            dtype=dtype,
            ctx_mode=ctx_mode,
            fec_tier=fec_tier,
            tag_bits=self.tag_bits,
            prev_tail=prev_tail,
            curr_tail=curr_tail,
        )
        serialized = pkt.serialize(
            shard_chain=True,
            max_packet_size=self.max_packet_size,
            fec_nsym=self.fec_nsym,
        )
        wire_frame = fec_encode_frame(serialized, self.fec_nsym) if self.fec_nsym > 0 else serialized
        if len(wire_frame) > self.max_packet_size:
            raise ValueError(
                f"Wire frame size {len(wire_frame)} B exceeds max_packet_size {self.max_packet_size} B"
            )
        return wire_frame, pkt

    def encode_delta(
        self,
        shard_id: int,
        delta: Union[bytes, bytearray, Dict[str, Any], List[Any], str],
        ctx_mode: Optional[int] = None,
    ) -> Tuple[bytes, Packet]:
        """Encode an incremental chained delta (DType = 0) for `shard_id`."""
        canonical_bytes = canonical_serialize(delta)
        prev_tail = self._tails.get(shard_id, 0)
        next_epoch = self._epochs.get(shard_id, 0) + 1
        curr_tail = compute_chain_tail(prev_tail, shard_id, canonical_bytes, self.tag_bits)
        model, resolved_ctx = self._resolve_model_and_ctx(shard_id, ctx_mode)
        wire_frame, pkt = self._build_wire_frame(
            shard_id=shard_id,
            epoch_64=next_epoch,
            dtype=DTYPE_DELTA,
            ctx_mode=resolved_ctx,
            prev_tail=prev_tail,
            curr_tail=curr_tail,
            raw_payload=canonical_bytes,
            model=model,
        )
        self._tails[shard_id] = curr_tail
        self._epochs[shard_id] = next_epoch
        return wire_frame, pkt

    def encode_anchor(
        self,
        shard_id: int,
        baseline_state: Union[bytes, bytearray, Dict[str, Any], List[Any], str],
        ctx_mode: Optional[int] = None,
    ) -> Tuple[bytes, Packet]:
        """
        Encode a single-packet Sync Anchor (DType = 1) carrying full 64-bit `epoch_64`
        plus canonical baseline state/digest so receivers recover after arbitrary loss
        or multi-billion-packet epoch progression.
        """
        canonical_baseline = canonical_serialize(baseline_state)
        prev_tail = self._tails.get(shard_id, 0)
        next_epoch = self._epochs.get(shard_id, 0) + 1
        anchor_payload = ANCHOR_EPOCH_STRUCT.pack(next_epoch) + canonical_baseline
        curr_tail = compute_chain_tail(prev_tail, shard_id, anchor_payload, self.tag_bits)
        if self.universal_base_only:
            resolved_ctx = CTX_MODE_UNIVERSAL_BASE
            model = self.base_model
        elif ctx_mode is not None:
            model, resolved_ctx = self._resolve_model_and_ctx(shard_id, ctx_mode)
        else:
            resolved_ctx = CTX_MODE_SNAPSHOT_ANCHOR
            model = self.base_model
        wire_frame, pkt = self._build_wire_frame(
            shard_id=shard_id,
            epoch_64=next_epoch,
            dtype=DTYPE_SYNC_ANCHOR,
            ctx_mode=resolved_ctx,
            prev_tail=prev_tail,
            curr_tail=curr_tail,
            raw_payload=anchor_payload,
            model=model,
        )
        self._tails[shard_id] = curr_tail
        self._epochs[shard_id] = next_epoch
        return wire_frame, pkt


class ShardSyncManager:
    """
    Receiver-side per-shard hash-chain validator, reorder buffer, and Sync-Anchor
    recovery state machine.
    """

    def __init__(
        self,
        fec_nsym: int = 0,
        reorder_window: int = DEFAULT_REORDER_WINDOW,
        max_seen_transitions: int = DEFAULT_MAX_SEEN_TRANSITIONS,
        base_model: Optional[Union[PredictiveModel, TokenPredictiveModel]] = None,
        shard_models: Optional[Dict[int, Union[PredictiveModel, TokenPredictiveModel]]] = None,
        known_shards: Optional[Set[int]] = None,
        apply_fn: Optional[
            Callable[[Union[bytes, Dict[str, Any]], bytes], Union[bytes, Dict[str, Any]]]
        ] = None,
        compute_evaluator: Optional[StatelessComputeEvaluator] = None,
    ) -> None:
        self.fec_nsym = fec_nsym
        self.reorder_window = reorder_window
        self.max_seen_transitions = max_seen_transitions
        self.base_model = base_model
        self.shard_models: Dict[int, Union[PredictiveModel, TokenPredictiveModel]] = (
            dict(shard_models) if shard_models else {}
        )
        self.known_shards = set(known_shards) if known_shards is not None else None
        self.apply_fn = apply_fn or _default_apply_delta
        self.compute_evaluator = compute_evaluator
        self.outbound_records: List[ComputeRecord] = []
        self.shards: Dict[int, ShardState] = {}
        self.stats = ShardSyncStats()
        self._arrival_counter = 0

    def get_shard(self, shard_id: int) -> ShardState:
        if shard_id not in self.shards:
            self.shards[shard_id] = ShardState(shard_id=shard_id)
        return self.shards[shard_id]

    def _record_transition(self, state: ShardState, key: Tuple[int, int, int]) -> None:
        state.seen_transitions[key] = None
        state.seen_transitions.move_to_end(key)
        while len(state.seen_transitions) > self.max_seen_transitions:
            state.seen_transitions.popitem(last=False)

    def _resolve_decode_model(
        self, pkt: Packet
    ) -> Optional[Union[PredictiveModel, TokenPredictiveModel]]:
        if pkt.ctx_mode == CTX_MODE_SHARD_CACHED:
            has_shard = (
                pkt.shard_id in self.shard_models
                if self.known_shards is None
                else pkt.shard_id in self.known_shards
            )
            if not has_shard:
                return None
            return self.shard_models.get(pkt.shard_id, self.base_model or AdaptiveByteModel())
        return self.base_model if self.base_model is not None else AdaptiveByteModel()

    def _close_gap_if_active(self, state: ShardState) -> None:
        if state.in_gap:
            self.stats.recovery_latencies.append(state.gap_frames_seen)
            state.in_gap = False
            state.gap_frames_seen = 0

    def _apply_delta_packet(
        self,
        state: ShardState,
        pkt: Packet,
        model: Union[PredictiveModel, TokenPredictiveModel],
        count_stat: bool = True,
    ) -> str:
        decoded = decode_packet_payload(pkt, model=model)
        expected_curr = compute_chain_tail(
            state.local_tail, pkt.shard_id, decoded, pkt.tag_bits
        )
        if expected_curr != pkt.curr_tail:
            self.stats.hash_mismatch += 1
            return "hash_mismatch"

        if self.compute_evaluator is not None and decoded and decoded[0] in (
            OP_CA_EDGE_UPDATE,
            OP_MAP_FILTER,
            OP_PARTIAL_REDUCE,
        ):
            rec = decode_compute_record(decoded)
            eval_res = self.compute_evaluator.evaluate(rec, state.payload_state)
            state.payload_state = eval_res.updated_state
            if eval_res.outbound_record is not None:
                self.outbound_records.append(eval_res.outbound_record)
                self.stats.compute_emitted += 1
            else:
                self.stats.compute_suppressed += 1
        else:
            state.payload_state = self.apply_fn(state.payload_state, decoded)
        state.local_tail = pkt.curr_tail
        state.epoch_64 += 1
        self._record_transition(state, (pkt.epoch_nib, pkt.prev_tail, pkt.curr_tail))
        if state.in_gap:
            state.gap_frames_seen += 1
            self._close_gap_if_active(state)
        if count_stat:
            self.stats.applied += 1
        return "applied"

    def _drain_pending(self, state: ShardState) -> None:
        while state.local_tail in state.pending_buffer:
            pending = state.pending_buffer.pop(state.local_tail)
            model = self._resolve_decode_model(pending.pkt)
            if model is None:
                self.stats.missing_shard_context += 1
                break
            outcome = self._apply_delta_packet(state, pending.pkt, model, count_stat=True)
            if outcome != "applied":
                break

    def receive_frame(self, raw_frame: bytes) -> str:
        """
        Process one incoming wire frame through:
        1) FEC Gate (fec.py)
        2) Header & MTU parse
        3) Collision-safe duplicate/replay check
        4) Sync Anchor (DType == 1) or Chained Delta (DType == 0) + reorder buffer
        """
        self._arrival_counter += 1
        self.stats.wire_sizes.append(len(raw_frame))

        # 1. FEC Gate First
        if self.fec_nsym > 0:
            try:
                repaired, n_fixed = fec_decode_frame(raw_frame, self.fec_nsym)
                self.stats.fec_repaired_bytes += n_fixed
            except (ReedSolomonError, ValueError):
                self.stats.fec_error += 1
                return "fec_error"
        else:
            repaired = raw_frame

        # 2. Header Parse & FECTier validation
        try:
            pkt = Packet.deserialize(repaired, shard_chain=True)
        except ValueError:
            self.stats.fec_error += 1
            return "fec_error"

        expected_tier = NSYM_TO_FEC_TIER.get(self.fec_nsym)
        if expected_tier is not None and pkt.fec_tier != expected_tier:
            self.stats.fec_tier_mismatch += 1

        state = self.get_shard(pkt.shard_id)
        trans_key = (pkt.epoch_nib, pkt.prev_tail, pkt.curr_tail)

        # 3. Collision-safe Duplicate / Replay Check
        is_expected_successor = (
            pkt.dtype == DTYPE_DELTA
            and pkt.prev_tail == state.local_tail
            and pkt.epoch_nib == ((state.epoch_64 + 1) & 0x0F)
        )
        if trans_key in state.seen_transitions and not is_expected_successor:
            self.stats.duplicate += 1
            return "duplicate"

        # 4. Context check
        model = self._resolve_decode_model(pkt)
        if model is None:
            self.stats.missing_shard_context += 1
            return "missing_shard_context"

        # 5. Sync Anchor (DType == 1)
        if pkt.dtype == DTYPE_SYNC_ANCHOR:
            decoded = decode_packet_payload(pkt, model=model)
            if len(decoded) < ANCHOR_EPOCH_STRUCT.size:
                self.stats.hash_mismatch += 1
                return "hash_mismatch"
            expected_curr = compute_chain_tail(
                pkt.prev_tail, pkt.shard_id, decoded, pkt.tag_bits
            )
            if expected_curr != pkt.curr_tail:
                self.stats.hash_mismatch += 1
                return "hash_mismatch"

            (epoch_64,) = ANCHOR_EPOCH_STRUCT.unpack_from(decoded, 0)
            baseline_bytes = decoded[ANCHOR_EPOCH_STRUCT.size :]
            state.epoch_64 = epoch_64
            state.payload_state = _parse_payload_state(baseline_bytes)
            state.local_tail = pkt.curr_tail
            state.pending_buffer.clear()
            state.seen_transitions = OrderedDict([(trans_key, None)])
            if state.in_gap:
                state.gap_frames_seen += 1
                self._close_gap_if_active(state)
            self.stats.anchor_applied += 1
            return "anchor_applied"

        # 6. Chained Delta (DType == 0)
        if pkt.prev_tail == state.local_tail:
            outcome = self._apply_delta_packet(state, pkt, model, count_stat=True)
            if outcome == "applied":
                self._drain_pending(state)
            return outcome

        # Out-of-order / post-drop gap
        if not state.in_gap:
            state.in_gap = True
            state.gap_frames_seen = 1
        else:
            state.gap_frames_seen += 1

        if len(state.pending_buffer) < self.reorder_window and pkt.prev_tail not in state.pending_buffer:
            state.pending_buffer[pkt.prev_tail] = PendingFrame(
                pkt=pkt,
                raw_frame=raw_frame,
                arrival_seq=self._arrival_counter,
            )
            self.stats.buffered_gap += 1
            return "buffered_gap"

        self.stats.gap_unsynced += 1
        return "gap_unsynced"
