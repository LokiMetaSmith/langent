"""
Tests for benchmark_carryover.py - Context carryover, rANS, Reed-Solomon FEC,
and deterministic rollback benchmarks on constrained 53-byte links.
"""

from benchmark_carryover import (
    run_all_carryover_benchmarks,
    run_fec_threshold_benchmark,
    run_loss_sweep_benchmark,
    run_out_of_order_ack_benchmark,
    run_window_eviction_benchmark,
    run_workload_regime_benchmark,
)


def test_loss_sweep_benchmark_compares_baselines_and_zero_divergence():
    res = run_loss_sweep_benchmark(mtu=53, fec_sweep=(0, 4), seed=42)
    assert res["scenario"] == "uniform_and_burst_loss_sweep"
    assert res["mtu"] == 53
    assert "raw_framed" in res["baselines"]
    assert "reset_on_error_rans" in res["baselines"]
    assert len(res["fec_sweep"]) == 2

    # At fec_nsym=4, FEC recovers the 1-byte and 2-byte corruptions without rollback
    fec4_carryover = res["fec_sweep"][1]["carryover"]
    assert fec4_carryover["fec_recovered_frames"] == 2
    assert fec4_carryover["model_divergence_count"] == 0
    assert fec4_carryover["compression_ratio"] > 1.0
    assert fec4_carryover["airtime_ms"] > 0
    assert fec4_carryover["energy_mj"] > 0


def test_fec_threshold_benchmark_below_at_and_above_capacity():
    res = run_fec_threshold_benchmark(fec_nsym=4, mtu=53, seed=42)
    assert res["t_cap"] == 2
    cases = res["cases"]

    below = cases["below_threshold"]
    at_cap = cases["at_threshold"]
    above = cases["above_threshold"]

    assert below["fec_recovered_frames"] == 2
    assert below["residual_unrecoverable_frames"] == 0
    assert below["model_divergence_count"] == 0

    assert at_cap["fec_recovered_frames"] == 2
    assert at_cap["residual_unrecoverable_frames"] == 0
    assert at_cap["model_divergence_count"] == 0

    assert above["residual_unrecoverable_frames"] == 2
    assert above["rollbacks_triggered"] == 2
    assert above["model_divergence_count"] == 0


def test_out_of_order_ack_benchmark_strict_inorder_buffers_and_tracks_latency():
    res = run_out_of_order_ack_benchmark(seed=42)
    unordered = res["unordered"]
    strict = res["strict_inorder"]

    assert unordered["model_divergence_count"] == 0
    assert strict["model_divergence_count"] == 0
    assert strict["peak_buffered_acks"] >= 1
    assert strict["max_commit_latency_steps"] >= 1
    assert strict["rollbacks_triggered"] == 1


def test_window_eviction_benchmark_tight_and_zero_windows():
    res = run_window_eviction_benchmark(seed=42)
    tight = res["results"]["tight_16b"]
    zero = res["results"]["zero_0b"]

    assert tight["model_divergence_count"] == 0
    assert tight["peak_buffer_bytes"] > 0
    assert zero["model_divergence_count"] == 0
    assert zero["rollbacks_triggered"] == 1


def test_workload_regime_benchmark_compresses_structured_better_than_random():
    res = run_workload_regime_benchmark(seed=42)
    regimes = res["regimes"]

    rep_ngram = regimes["repetitive_telemetry"]["ngram_order4"]
    rand_ngram = regimes["high_entropy_random"]["ngram_order4"]

    assert rep_ngram["model_divergence_count"] == 0
    assert rand_ngram["model_divergence_count"] == 0
    assert rep_ngram["compression_ratio"] > rand_ngram["compression_ratio"]
    assert regimes["structured_json_deltas"]["llm_byte_stub"]["model_divergence_count"] == 0


def test_run_all_carryover_benchmarks_end_to_end():
    all_res = run_all_carryover_benchmarks(seed=42)
    assert set(all_res.keys()) == {
        "loss_sweep",
        "fec_threshold",
        "out_of_order_ack",
        "window_eviction",
        "workload_regimes",
    }
