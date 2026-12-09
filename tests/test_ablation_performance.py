import json

from shard_sync import (
    AGG_COUNT,
    AGG_MAX,
    CMP_GT,
    ComputeRecord,
    OP_MAP_FILTER,
    OP_PARTIAL_REDUCE,
    SUPPRESS_NOOP,
    ShardSyncEncoder,
    ShardSyncManager,
    StatelessComputeEvaluator,
    encode_compute_record,
)
from simulation import profile_lorawan_transmission, simulate_urban_million_nodes


def test_ablation_remove_rans_compression_breaks_53b_mtu_and_inflates_bytes():
    """Removing rANS + compact binary framing inflates payloads past the 53 B DR1 MTU."""
    samples = [55 + (i % 8) * 10 for i in range(18)] + [224, 241]

    # Baseline: Langent sharded + rANS + sparse filter + RS FEC(4)
    enc = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    ev = StatelessComputeEvaluator()
    q_rec = ComputeRecord(
        op_kind=OP_MAP_FILTER,
        flags=SUPPRESS_NOOP,
        ttl=2,
        out_shard=20,
        job_id=101,
        field_id=1,
        cmp_op=CMP_GT,
        threshold_i32=180,
        value_i32=0,
    )
    f_anc, _ = enc.encode_anchor(21, encode_compute_record(q_rec))
    langent_sizes = [len(f_anc)]
    for v in samples:
        rec = ComputeRecord(
            op_kind=OP_MAP_FILTER,
            flags=SUPPRESS_NOOP,
            ttl=2,
            out_shard=20,
            job_id=101,
            field_id=1,
            cmp_op=CMP_GT,
            threshold_i32=180,
            value_i32=v,
        )
        if ev.evaluate(rec, {}).matched:
            f_hit, _ = enc.encode_delta(21, encode_compute_record(rec))
            langent_sizes.append(len(f_hit))

    # Ablation: raw JSON without rANS or sparse suppression
    raw_sizes = [
        len(
            json.dumps(
                {"node": "drone-21", "job": 101, "seq": i, "wind_gust_mps": v / 10.0, "temp_c": 14.2},
                separators=(",", ":"),
            ).encode("utf-8")
        )
        for i, v in enumerate(samples)
    ]

    rf_langent = profile_lorawan_transmission(langent_sizes, region="US915", dr=1)
    rf_raw = profile_lorawan_transmission(raw_sizes, region="US915", dr=1)

    assert rf_langent["any_mtu_exceeded"] is False
    assert rf_raw["any_mtu_exceeded"] is True
    assert sum(raw_sizes) > sum(langent_sizes) * 10
    assert rf_raw["total_time_on_air_ms"] > rf_langent["total_time_on_air_ms"] * 8
    assert rf_raw["total_energy_mj"] > rf_langent["total_energy_mj"] * 8


def test_ablation_remove_sparse_suppression_multiplies_packets_and_energy():
    """Removing sparse predicate suppression forces all 20 samples over the air."""
    samples = [55 + (i % 8) * 10 for i in range(18)] + [224, 241]

    def _run_sweep(suppress_misses: bool):
        enc = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
        ev = StatelessComputeEvaluator()
        f_anc, _ = enc.encode_anchor(21, b"q")
        sizes = [len(f_anc)]
        for v in samples:
            rec = ComputeRecord(
                op_kind=OP_MAP_FILTER,
                flags=SUPPRESS_NOOP,
                ttl=2,
                out_shard=20,
                job_id=101,
                field_id=1,
                cmp_op=CMP_GT,
                threshold_i32=180,
                value_i32=v,
            )
            res = ev.evaluate(rec, {})
            if (not suppress_misses) or res.matched:
                frame, _ = enc.encode_delta(21, encode_compute_record(rec))
                sizes.append(len(frame))
        return sizes, profile_lorawan_transmission(sizes, region="US915", dr=1)

    sparse_sizes, rf_sparse = _run_sweep(suppress_misses=True)
    dense_sizes, rf_dense = _run_sweep(suppress_misses=False)

    assert len(sparse_sizes) == 3
    assert len(dense_sizes) == 21
    assert sum(dense_sizes) > sum(sparse_sizes) * 5
    assert rf_dense["total_time_on_air_ms"] > rf_sparse["total_time_on_air_ms"] * 5
    assert rf_dense["total_energy_mj"] > rf_sparse["total_energy_mj"] * 5


def test_ablation_remove_fec_causes_unrepaired_drops():
    """Removing RS FEC (fec_nsym=0) causes 100% failure under 1-2 byte RF corruptions."""
    def _run_corrupted_stream(fec_nsym: int):
        enc = ShardSyncEncoder(tag_bits=16, fec_nsym=fec_nsym, max_packet_size=53)
        mgr = ShardSyncManager(fec_nsym=fec_nsym)
        f_anc, _ = enc.encode_anchor(1, {"v": 0})
        assert mgr.receive_frame(f_anc) == "anchor_applied"
        for i in range(1, 11):
            frame, _ = enc.encode_delta(1, {"v": i})
            corrupted = bytearray(frame)
            corrupted[0] ^= 0xFF
            corrupted[-1] ^= 0xAA
            mgr.receive_frame(bytes(corrupted))
        return mgr.stats

    stats_fec = _run_corrupted_stream(fec_nsym=4)
    stats_no_fec = _run_corrupted_stream(fec_nsym=0)

    assert stats_fec.applied == 10
    assert stats_fec.fec_error == 0
    assert stats_fec.fec_repaired_bytes == 20
    assert stats_no_fec.applied == 0
    assert stats_no_fec.fec_repaired_bytes == 0
    assert (
        stats_no_fec.fec_error
        + stats_no_fec.hash_mismatch
        + stats_no_fec.buffered_gap
        + stats_no_fec.gap_unsynced
    ) == 10


def test_ablation_remove_sync_anchors_stalls_permanently_after_drop():
    """Disabling Sync Anchors (anchor_interval=0) leaves a shard permanently stalled after a drop."""
    def _run_with_drop(anchor_interval: int):
        enc = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
        mgr = ShardSyncManager(fec_nsym=4, reorder_window=2)
        f0, _ = enc.encode_anchor(5, {"v": 0})
        assert mgr.receive_frame(f0) == "anchor_applied"

        for i in range(1, 16):
            if anchor_interval > 0 and i % anchor_interval == 0:
                frame, _ = enc.encode_anchor(5, {"v": i})
            else:
                frame, _ = enc.encode_delta(5, {"v": i})
            # Drop frame 2 (exceeding reorder_window=2 across frames 3..5)
            if i == 2:
                continue
            mgr.receive_frame(frame)
        return mgr.stats

    stats_with_anchors = _run_with_drop(anchor_interval=8)
    stats_no_anchors = _run_with_drop(anchor_interval=0)

    assert stats_with_anchors.anchor_applied == 2
    assert stats_with_anchors.applied >= 8
    assert stats_no_anchors.anchor_applied == 1
    assert stats_no_anchors.applied == 1  # Only frame 1 applied before drop at frame 2
    assert stats_no_anchors.gap_unsynced >= 10


def test_ablation_remove_reorder_window_drops_out_of_order_frames():
    """Setting reorder_window=0 turns minor 1-frame reordering into gap_unsynced drops."""
    def _run_reordered(reorder_window: int):
        enc = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
        mgr = ShardSyncManager(fec_nsym=4, reorder_window=reorder_window)
        f0, _ = enc.encode_anchor(2, {"v": 0})
        assert mgr.receive_frame(f0) == "anchor_applied"

        for _ in range(4):
            f_a, _ = enc.encode_delta(2, {"v": 1})
            f_b, _ = enc.encode_delta(2, {"v": 2})
            # Deliver f_b before f_a
            mgr.receive_frame(f_b)
            mgr.receive_frame(f_a)
        return mgr.stats

    stats_buf = _run_reordered(reorder_window=4)
    stats_nobuf = _run_reordered(reorder_window=0)

    assert stats_buf.applied == 8
    assert stats_buf.gap_unsynced == 0
    assert stats_nobuf.applied == 1
    assert stats_nobuf.gap_unsynced == 7


def test_ablation_remove_partial_reduce_increases_uplink_burst_cost():
    """Removing OP_PARTIAL_REDUCE forces forwarding all 10 raw hits instead of 2 summary frames."""
    enc = ShardSyncEncoder(tag_bits=16, fec_nsym=4, max_packet_size=53)
    f_anc, _ = enc.encode_anchor(30, {})
    assert len(f_anc) <= 53

    # With partial reduce: 2 summary frames (MAX + COUNT)
    reduce_sizes = []
    for agg_op, val in [(AGG_MAX, 241), (AGG_COUNT, 10)]:
        rec = ComputeRecord(
            op_kind=OP_PARTIAL_REDUCE, flags=SUPPRESS_NOOP, ttl=1, out_shard=0,
            job_id=7, agg_op=agg_op, value_i32=val,
        )
        frame, _ = enc.encode_delta(30, encode_compute_record(rec))
        reduce_sizes.append(len(frame))

    # Without partial reduce: 10 individual hit frames
    hit_sizes = []
    for i in range(10):
        rec = ComputeRecord(
            op_kind=OP_MAP_FILTER, flags=SUPPRESS_NOOP, ttl=1, out_shard=0,
            job_id=7, field_id=1, cmp_op=CMP_GT, threshold_i32=180, value_i32=190 + i,
        )
        frame, _ = enc.encode_delta(30, encode_compute_record(rec))
        hit_sizes.append(len(frame))

    rf_reduce = profile_lorawan_transmission(reduce_sizes, region="US915", dr=1)
    rf_hits = profile_lorawan_transmission(hit_sizes, region="US915", dr=1)

    assert rf_reduce["packet_count"] == 2
    assert rf_hits["packet_count"] == 10
    assert rf_reduce["total_time_on_air_ms"] < rf_hits["total_time_on_air_ms"] * 0.25
    assert rf_reduce["total_energy_mj"] < rf_hits["total_energy_mj"] * 0.25


def test_urban_million_nodes_straight_vs_langent():
    """Compare N=1,000,000 dense urban nodes: straight LoRaWAN collapses while Langent stays high-delivery."""
    res = simulate_urban_million_nodes(
        num_nodes=1_000_000,
        num_gateways=250,
        channels_per_gateway=8,
        window_s=60.0,
        p_emit_langent=0.05,
        partial_reduce_fanin=1,
        fec_nsym=4,
        seed=42,
    )
    raw = res["straight_lorawan"]
    lg = res["langent"]

    assert raw["mtu_exceeded"] is True
    assert lg["mtu_exceeded"] is False
    # Straight LoRaWAN offered load G >> 1 causes severe Aloha/capture collapse
    assert raw["offered_load_G"] > 3.0
    assert raw["aloha_success_prob"] < 0.01
    assert raw["capture_fec_success_prob"] < 0.20

    # Langent cuts offered load > 20x, achieving high delivery and >25x lower city-wide TX energy
    assert lg["offered_load_G"] < 0.15
    assert lg["capture_fec_success_prob"] > 0.80
    assert lg["city_energy_j"] < raw["city_energy_j"] / 25.0
    assert res["shard_sync_convergence"]["anchor_applied"] >= 1

