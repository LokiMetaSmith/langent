import pytest

from protocol import (
    CTX_MODE_SHARD_CACHED,
    CTX_MODE_UNIVERSAL_BASE,
    DTYPE_DELTA,
    DTYPE_SYNC_ANCHOR,
    FLAG_COMPACT_HEADER,
    FLAG_CONTEXT_CARRYOVER,
    FLAG_LAST_PACKET,
    FLAG_RANS_CODED,
    FLAG_STATE_RESET,
    FLAG_STREAM_FRAGMENT,
    FLAG_TOKEN_STREAM,
    Packet,
)
from shard_sync import (
    AGG_COUNT,
    AGG_MAX,
    AGG_MIN,
    AGG_SUM,
    CMP_GT,
    ComputeRecord,
    OP_CA_EDGE_UPDATE,
    OP_MAP_FILTER,
    OP_PARTIAL_REDUCE,
    SUPPRESS_NOOP,
    ShardSyncEncoder,
    ShardSyncManager,
    StatelessComputeEvaluator,
    canonical_serialize,
    compute_chain_tail,
    encode_compute_record,
)
from simulation import NGramContextModel, simulate_shard_chain
from test_file_similarity import main as cli_main


def test_legacy_compact_lorawan_no_collision():
    legacy = Packet(
        seq_num=42,
        payload=b"\x01\x02\x03\x04",
        decoded_length=10,
        is_last=True,
        is_token_stream=True,
        is_arithmetic_coded=True,
        state_reset=True,
        is_rans=True,
        compact_header=True,
        is_stream_fragment=True,
        context_carryover=True,
    )
    raw_legacy = legacy.serialize(compact=True)
    assert len(raw_legacy) == 2 + 4
    assert raw_legacy[0] & FLAG_COMPACT_HEADER
    parsed_legacy = Packet.deserialize(raw_legacy, compact=True, decoded_length=10)
    assert parsed_legacy.seq_num == 42
    assert parsed_legacy.payload == b"\x01\x02\x03\x04"
    assert parsed_legacy.is_last and parsed_legacy.is_token_stream and parsed_legacy.is_rans
    assert parsed_legacy.is_stream_fragment and parsed_legacy.context_carryover
    assert not parsed_legacy.shard_chain

    sharded = Packet(
        seq_num=7,
        payload=b"\xAA\xBB",
        decoded_length=12,
        is_last=True,
        is_arithmetic_coded=True,
        state_reset=True,
        is_rans=True,
        compact_header=True,
        shard_chain=True,
        shard_id=315,
        epoch_nib=9,
        dtype=DTYPE_DELTA,
        ctx_mode=CTX_MODE_UNIVERSAL_BASE,
        fec_tier=2,
        tag_bits=16,
        prev_tail=0x1234,
        curr_tail=0xABCD,
    )
    raw_sharded = sharded.serialize(shard_chain=True)
    assert len(raw_sharded) == 9 + 2  # 9-byte sharded header (16-bit tags) + 2 B payload
    parsed_sharded = Packet.deserialize(raw_sharded, shard_chain=True)
    assert parsed_sharded.shard_chain is True
    assert parsed_sharded.shard_id == 315
    assert parsed_sharded.epoch_nib == 9
    assert parsed_sharded.decoded_length == 12
    assert parsed_sharded.prev_tail == 0x1234
    assert parsed_sharded.curr_tail == 0xABCD
    assert parsed_sharded.fec_tier == 2
    assert parsed_sharded.payload == b"\xAA\xBB"


def test_shard_isolation_and_canonical_hashing():
    # Key ordering invariance in canonical serialization
    c1 = canonical_serialize({"b": 2, "a": 1})
    c2 = canonical_serialize({"a": 1, "b": 2})
    assert c1 == c2

    t1 = compute_chain_tail(0, 1, c1, tag_bits=16)
    # Single-bit change in canonical delta changes tail
    c3 = canonical_serialize({"a": 1, "b": 3})
    t2 = compute_chain_tail(0, 1, c3, tag_bits=16)
    assert t1 != t2

    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=0, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=0)

    for sid in (0, 1, 2):
        f_anc, _ = encoder.encode_anchor(sid, {"init": sid})
        assert manager.receive_frame(f_anc) == "anchor_applied"
        f_del, _ = encoder.encode_delta(sid, {"v": sid * 10 + 1})
        assert manager.receive_frame(f_del) == "applied"

    tails = {sid: manager.get_shard(sid).local_tail for sid in (0, 1, 2)}
    assert len(set(tails.values())) == 3
    for sid in (0, 1, 2):
        assert manager.get_shard(sid).payload_state == {"init": sid, "v": sid * 10 + 1}


def test_dr1_53_byte_mtu_decoded_len_and_fec_order():
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=4)

    f0, p0 = encoder.encode_anchor(1, {"k": "a"})
    assert len(f0) <= 53
    assert p0.decoded_length > 0
    assert manager.receive_frame(f0) == "anchor_applied"

    f1, p1 = encoder.encode_delta(1, {"k": "b", "n": 1})
    assert len(f1) <= 53
    # Corrupt 2 bytes including Byte 0 and Byte 1 (header bytes!) -> RS(nsym=4) repairs 2 bytes
    corrupted_2 = bytearray(f1)
    corrupted_2[0] ^= 0xFF
    corrupted_2[1] ^= 0x55
    assert manager.receive_frame(bytes(corrupted_2)) == "applied"
    assert manager.stats.fec_repaired_bytes >= 2
    tail_after_f1 = manager.get_shard(1).local_tail

    # Corrupt 3 bytes -> exceeds RS(nsym=4) capacity (2 bytes); must fail FEC cleanly without mutating tail
    f2, _ = encoder.encode_delta(1, {"k": "c", "n": 2})
    assert len(f2) <= 53
    corrupted_3 = bytearray(f2)
    corrupted_3[0] ^= 0xFF
    corrupted_3[2] ^= 0xFF
    corrupted_3[-1] ^= 0xFF
    assert manager.receive_frame(bytes(corrupted_3)) == "fec_error"
    assert manager.get_shard(1).local_tail == tail_after_f1


def test_8bit_tag_no_false_duplicates():
    encoder = ShardSyncEncoder(tag_bits=8, fec_nsym=4, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=4)

    f_anc, _ = encoder.encode_anchor(0, {"s": 0})
    assert manager.receive_frame(f_anc) == "anchor_applied"

    last_frame = f_anc
    for i in range(1, 320):
        frame, _ = encoder.encode_delta(0, {"i": i})
        assert len(frame) <= 53
        outcome = manager.receive_frame(frame)
        assert outcome == "applied", f"Frame {i} unexpectedly returned {outcome}"
        last_frame = frame

    assert manager.stats.duplicate == 0
    # True replay of the last frame must be caught as duplicate
    assert manager.receive_frame(last_frame) == "duplicate"
    assert manager.stats.duplicate == 1


def test_packet_drop_and_sync_anchor_recovery():
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=4, reorder_window=2)

    f0, _ = encoder.encode_anchor(5, {"v": 0})
    assert manager.receive_frame(f0) == "anchor_applied"

    # Drop frame 1; send frames 2, 3, 4 (exceeding reorder_window=2)
    _dropped_1, _ = encoder.encode_delta(5, {"v": 1})
    f2, _ = encoder.encode_delta(5, {"v": 2})
    f3, _ = encoder.encode_delta(5, {"v": 3})
    f4, _ = encoder.encode_delta(5, {"v": 4})

    assert manager.receive_frame(f2) == "buffered_gap"
    assert manager.receive_frame(f3) == "buffered_gap"
    assert manager.receive_frame(f4) == "gap_unsynced"
    tail_before_anchor = manager.get_shard(5).local_tail

    # Next Sync Anchor restores baseline and local_tail so subsequent deltas apply
    f_anc, _ = encoder.encode_anchor(5, {"v": 4})
    assert len(f_anc) <= 53
    assert manager.receive_frame(f_anc) == "anchor_applied"
    assert manager.get_shard(5).local_tail != tail_before_anchor
    assert manager.get_shard(5).pending_buffer == {}

    f5, _ = encoder.encode_delta(5, {"v": 5})
    assert manager.receive_frame(f5) == "applied"
    assert manager.get_shard(5).payload_state == {"v": 5}


def test_billion_packet_epoch64_sync_across_missed_anchors():
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=4)

    # Start past 2^32 (4,294,967,296)
    base_epoch = (1 << 32) + 100
    encoder.set_shard_state(7, epoch_64=base_epoch, local_tail=0x1234)
    f_init, _ = encoder.encode_anchor(7, {"e": "init"})
    assert manager.receive_frame(f_init) == "anchor_applied"
    assert manager.get_shard(7).epoch_64 == base_epoch + 1

    # Skip > 20 anchors (> 16 EpochNib wrap) on the wire
    for k in range(22):
        _skipped, _ = encoder.encode_anchor(7, {"e": k})

    f_sync, _ = encoder.encode_anchor(7, {"e": "final"})
    assert len(f_sync) <= 53
    assert manager.receive_frame(f_sync) == "anchor_applied"
    assert manager.get_shard(7).epoch_64 == base_epoch + 1 + 22 + 1
    assert manager.get_shard(7).payload_state == {"e": "final"}


def test_reorder_buffer_and_universal_base_vs_shard_cached():
    shard_model = NGramContextModel.from_corpus(b'{"temp":21.5,"ok":true}' * 8)
    encoder = ShardSyncEncoder(
        tag_bits=16,
        fec_nsym=4,
        max_packet_size=53,
        shard_models={3: shard_model},
    )
    # Receiver 1 holds shard 3 context and tests out-of-order flush within reorder_window=4
    rx_with_shard = ShardSyncManager(
        fec_nsym=4,
        reorder_window=4,
        shard_models={3: NGramContextModel.from_corpus(b'{"temp":21.5,"ok":true}' * 8)},
    )
    # Receiver 2 lacks shard 3 context
    rx_no_shard = ShardSyncManager(fec_nsym=4, reorder_window=4, known_shards=set())

    f_anc, _ = encoder.encode_anchor(3, {"t": 20})
    assert rx_with_shard.receive_frame(f_anc) == "anchor_applied"
    assert rx_no_shard.receive_frame(f_anc) == "anchor_applied"

    # Send k+1 before k (both SHARD_CACHED)
    f_k, _ = encoder.encode_delta(3, {"t": 21}, ctx_mode=CTX_MODE_SHARD_CACHED)
    f_k1, _ = encoder.encode_delta(3, {"t": 22}, ctx_mode=CTX_MODE_SHARD_CACHED)
    assert rx_with_shard.receive_frame(f_k1) == "buffered_gap"
    assert rx_with_shard.receive_frame(f_k) == "applied"
    assert rx_with_shard.get_shard(3).payload_state == {"t": 22}

    # Receiver without shard 3 context rejects SHARD_CACHED cleanly
    assert rx_no_shard.receive_frame(f_k) == "missing_shard_context"

    # Re-anchor, then encode with UNIVERSAL_BASE (00) -> receiver without shard 3 context decodes losslessly
    f_anc2, _ = encoder.encode_anchor(3, {"t": 22})
    assert rx_with_shard.receive_frame(f_anc2) == "anchor_applied"
    assert rx_no_shard.receive_frame(f_anc2) == "anchor_applied"

    f_univ, _ = encoder.encode_delta(3, {"u": 99}, ctx_mode=CTX_MODE_UNIVERSAL_BASE)
    assert len(f_univ) <= 53
    assert rx_with_shard.receive_frame(f_univ) == "applied"
    assert rx_no_shard.receive_frame(f_univ) == "applied"
    assert rx_no_shard.get_shard(3).payload_state == {"t": 22, "u": 99}


def test_simulate_shard_chain_and_cli_smoke(tmp_path):
    report = simulate_shard_chain(
        num_frames=20,
        shard_count=2,
        tag_bits=16,
        anchor_interval=8,
        reorder_window=4,
        fec_nsym=4,
        max_packet_size=53,
        drop_rate=0.1,
        corruption_rate=0.1,
        seed=7,
    )
    assert report["wire_bytes_per_frame"]["max"] <= 53
    assert report["outcomes"]["anchor_applied"] >= 1

    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("hello")
    rc = cli_main([
        "channel",
        "--target", str(dummy_file),
        "--shard-chain",
        "--shard-count", "2",
        "--chain-tag-bits", "16",
        "--anchor-interval", "8",
        "--reorder-window", "4",
        "--fec-nsym", "4",
        "--max-packet-size", "53",
        "--universal-base-only",
    ])
    assert rc == 0


def test_2d_ca_cross_shard_update_and_drop_recovery():
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    evaluator = StatelessComputeEvaluator()
    manager = ShardSyncManager(
        fec_nsym=4,
        reorder_window=1,
        compute_evaluator=evaluator,
    )

    # Initialize Shard 10 and Shard 11 via Sync Anchors
    f_anc10, _ = encoder.encode_anchor(10, {"cells": {}, "gen": 0})
    f_anc11, _ = encoder.encode_anchor(11, {"cells": {}, "gen": 0})
    assert len(f_anc10) <= 53 and len(f_anc11) <= 53
    assert manager.receive_frame(f_anc10) == "anchor_applied"
    assert manager.receive_frame(f_anc11) == "anchor_applied"

    # Cell update in Shard 10 (OpKind=0x01) targeting OutShard=11 with TTL=1
    ca_in = ComputeRecord(
        op_kind=OP_CA_EDGE_UPDATE,
        flags=SUPPRESS_NOOP,
        ttl=1,
        out_shard=11,
        rule_id=1,
        src_x=3,
        src_y=4,
        new_state=1,
        gen_delta=1,
    )
    f_s10, _ = encoder.encode_delta(10, encode_compute_record(ca_in))
    assert len(f_s10) <= 53
    assert manager.receive_frame(f_s10) == "applied"
    assert manager.get_shard(10).payload_state["cells"] == {"3,4": 1}
    assert len(manager.outbound_records) == 1

    # Cross-shard edge update emitted from Shard 10 into Shard 11 (TTL decremented to 0)
    ca_out = manager.outbound_records.pop(0)
    assert ca_out.out_shard == 11
    assert ca_out.ttl == 0
    f_s11_1, _ = encoder.encode_delta(11, encode_compute_record(ca_out))
    assert len(f_s11_1) <= 53
    assert manager.receive_frame(f_s11_1) == "applied"
    assert manager.get_shard(11).payload_state["cells"] == {"3,4": 1}

    # Drop an intermediate frame on Shard 11; next two frames exceed reorder_window=1 -> gap_unsynced
    _dropped, _ = encoder.encode_delta(
        11,
        encode_compute_record(
            ComputeRecord(op_kind=OP_CA_EDGE_UPDATE, ttl=0, out_shard=11, src_x=5, src_y=5, new_state=9)
        ),
    )
    f_s11_2, _ = encoder.encode_delta(
        11,
        encode_compute_record(
            ComputeRecord(op_kind=OP_CA_EDGE_UPDATE, ttl=0, out_shard=11, src_x=6, src_y=6, new_state=2)
        ),
    )
    f_s11_3, _ = encoder.encode_delta(
        11,
        encode_compute_record(
            ComputeRecord(op_kind=OP_CA_EDGE_UPDATE, ttl=0, out_shard=11, src_x=7, src_y=7, new_state=3)
        ),
    )
    assert manager.receive_frame(f_s11_2) == "buffered_gap"
    assert manager.receive_frame(f_s11_3) == "gap_unsynced"
    # Cell state on Shard 11 must remain uncorrupted
    assert manager.get_shard(11).payload_state["cells"] == {"3,4": 1}

    # Next DType == 1 Sync Anchor restores epoch_64 and local_tail so subsequent updates apply
    f_anc11_resync, _ = encoder.encode_anchor(11, {"cells": {}, "gen": 3})
    assert len(f_anc11_resync) <= 53
    assert manager.receive_frame(f_anc11_resync) == "anchor_applied"
    assert manager.get_shard(11).epoch_64 == encoder.get_epoch(11)
    assert manager.get_shard(11).local_tail == encoder.get_tail(11)

    f_s11_4, _ = encoder.encode_delta(
        11,
        encode_compute_record(
            ComputeRecord(op_kind=OP_CA_EDGE_UPDATE, ttl=0, out_shard=11, src_x=8, src_y=8, new_state=4)
        ),
    )
    assert manager.receive_frame(f_s11_4) == "applied"
    assert manager.get_shard(11).payload_state["cells"]["8,8"] == 4


def test_ca_noop_suppression_and_ttl_expiry():
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=4, compute_evaluator=StatelessComputeEvaluator())

    f_anc, _ = encoder.encode_anchor(12, {"cells": {"1,1": 7}, "gen": 0})
    assert manager.receive_frame(f_anc) == "anchor_applied"

    # Unchanged CA state with SUPPRESS_NOOP and TTL=3 must NOT emit outbound record
    noop_rec = ComputeRecord(
        op_kind=OP_CA_EDGE_UPDATE,
        flags=SUPPRESS_NOOP,
        ttl=3,
        out_shard=13,
        src_x=1,
        src_y=1,
        new_state=7,
    )
    f_noop, _ = encoder.encode_delta(12, encode_compute_record(noop_rec))
    assert len(f_noop) <= 53
    assert manager.receive_frame(f_noop) == "applied"
    assert manager.outbound_records == []
    assert manager.stats.compute_suppressed == 1

    # Changed CA state with TTL=0 must update state but NOT emit outbound record
    ttl0_rec = ComputeRecord(
        op_kind=OP_CA_EDGE_UPDATE,
        flags=SUPPRESS_NOOP,
        ttl=0,
        out_shard=13,
        src_x=1,
        src_y=1,
        new_state=8,
    )
    f_ttl0, _ = encoder.encode_delta(12, encode_compute_record(ttl0_rec))
    assert len(f_ttl0) <= 53
    assert manager.receive_frame(f_ttl0) == "applied"
    assert manager.get_shard(12).payload_state["cells"]["1,1"] == 8
    assert manager.outbound_records == []
    assert manager.stats.compute_suppressed == 2


def test_sparse_map_filter_and_reduce_aggregation():
    encoder = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    manager = ShardSyncManager(fec_nsym=4, compute_evaluator=StatelessComputeEvaluator())

    # 1) OpKind=0x02 (MAP_FILTER) on Shard 20 -> non-matching records emit nothing
    f_anc20, _ = encoder.encode_anchor(20, {})
    assert manager.receive_frame(f_anc20) == "anchor_applied"

    miss_rec = ComputeRecord(
        op_kind=OP_MAP_FILTER,
        ttl=2,
        out_shard=21,
        job_id=42,
        field_id=1,
        cmp_op=CMP_GT,
        threshold_i32=100,
        value_i32=50,
    )
    f_miss, _ = encoder.encode_delta(20, encode_compute_record(miss_rec))
    assert len(f_miss) <= 53
    assert manager.receive_frame(f_miss) == "applied"
    assert manager.outbound_records == []

    # Matching hit produces compact <= 53 B outbound record
    hit_rec = ComputeRecord(
        op_kind=OP_MAP_FILTER,
        ttl=2,
        out_shard=21,
        job_id=42,
        field_id=1,
        cmp_op=CMP_GT,
        threshold_i32=100,
        value_i32=250,
    )
    f_hit, _ = encoder.encode_delta(20, encode_compute_record(hit_rec))
    assert len(f_hit) <= 53
    assert manager.receive_frame(f_hit) == "applied"
    assert len(manager.outbound_records) == 1
    out_hit = manager.outbound_records.pop(0)
    assert out_hit.ttl == 1 and out_hit.value_i32 == 250
    f_out_hit, _ = encoder.encode_delta(out_hit.out_shard, encode_compute_record(out_hit))
    assert len(f_out_hit) <= 53

    # 2) OpKind=0x03 (PARTIAL_REDUCE) across SUM / MIN / MAX / COUNT on Shard 30
    f_anc30, _ = encoder.encode_anchor(30, {})
    assert manager.receive_frame(f_anc30) == "anchor_applied"

    reduce_ops = [
        (AGG_SUM, 10),
        (AGG_SUM, 25),
        (AGG_MIN, 40),
        (AGG_MIN, 12),
        (AGG_MAX, 5),
        (AGG_MAX, 99),
        (AGG_COUNT, 1),
        (AGG_COUNT, 3),
    ]
    for agg_op, val in reduce_ops:
        rec = ComputeRecord(
            op_kind=OP_PARTIAL_REDUCE,
            flags=SUPPRESS_NOOP,
            ttl=1,
            out_shard=31,
            job_id=7,
            agg_op=agg_op,
            value_i32=val,
        )
        frame, _ = encoder.encode_delta(30, encode_compute_record(rec))
        assert len(frame) <= 53
        assert manager.receive_frame(frame) == "applied"

    reduced = manager.get_shard(30).payload_state["reduce"]
    assert reduced[f"7:{AGG_SUM}"] == 35
    assert reduced[f"7:{AGG_MIN}"] == 12
    assert reduced[f"7:{AGG_MAX}"] == 99
    assert reduced[f"7:{AGG_COUNT}"] == 4
    assert manager.get_shard(30).local_tail == encoder.get_tail(30)

