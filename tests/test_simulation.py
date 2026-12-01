"""
Unit and integration tests for simulation.py and streaming/benchmark capabilities.
"""

import io
import os
import pytest
from cdc import SharedContextCache
from simulation import (
    EntropyStream,
    OnlineContextModel,
    Token,
    benchmark_hutter_amortization,
    build_entropy_index,
    compare_transmission_strategies,
    decode_transmission,
    encode_transmission,
    generate_prng_entropy,
    run_predictive_simulation,
    run_simulation,
)
from test_file_similarity import main, stream_rabin_karp_matcher


class TestSimulation:
    def test_prng_entropy_deterministic(self):
        e1 = generate_prng_entropy(1234, 100)
        e2 = generate_prng_entropy(1234, 100)
        e3 = generate_prng_entropy(5678, 100)
        assert e1 == e2
        assert len(e1) == 100
        assert e1 != e3

    def test_entropy_stream_from_file(self, tmp_path):
        f = tmp_path / "entropy.bin"
        f.write_bytes(b"0123456789ABCDEF")
        stream = EntropyStream.from_file(str(f))
        assert stream.size == 16
        assert stream.slice(10, 6) == b"ABCDEF"

        with pytest.raises(IndexError):
            stream.slice(10, 10)

    def test_token_serialization(self):
        # Test pointer token
        ptr = Token(Token.TAG_POINTER, offset=42000, length=250)
        packed_ptr = ptr.pack()
        unpacked_ptr = Token.unpack_from(io.BytesIO(packed_ptr))
        assert unpacked_ptr is not None
        assert unpacked_ptr.tag == Token.TAG_POINTER
        assert unpacked_ptr.offset == 42000
        assert unpacked_ptr.length == 250
        assert ptr.wire_size() == 7

        # Test literal token
        lit = Token(Token.TAG_LITERAL, literal_bytes=b"hello_entropy")
        packed_lit = lit.pack()
        unpacked_lit = Token.unpack_from(io.BytesIO(packed_lit))
        assert unpacked_lit is not None
        assert unpacked_lit.tag == Token.TAG_LITERAL
        assert unpacked_lit.literal_bytes == b"hello_entropy"
        assert lit.wire_size() == 3 + len(b"hello_entropy")

    def test_roundtrip_encode_decode(self):
        entropy = EntropyStream.from_seed(999, 50000)
        # Create composite payload: literal prefix + slice from entropy + literal suffix
        match_slice = entropy.slice(1200, 24)
        payload = b"HEADER_" + match_slice + b"_FOOTER"

        tokens = encode_transmission(payload, entropy, min_match_len=8)
        reconstructed = decode_transmission(tokens, entropy)
        assert reconstructed == payload

        metrics = run_simulation(payload, entropy, min_match_len=8)
        assert metrics["verified"] is True
        assert metrics["pointer_tokens_count"] >= 1
        assert metrics["literal_tokens_count"] >= 1

    def test_simulation_with_no_matches(self):
        entropy = EntropyStream(b"ABCDEFGH")
        payload = b"12345678"
        metrics = run_simulation(payload, entropy, min_match_len=4)
        assert metrics["verified"] is True
        assert metrics["pointer_tokens_count"] == 0
        assert metrics["literal_tokens_count"] == 1


class TestPredictiveSimulation:
    def test_online_context_model_determinism_and_reset(self):
        m1 = OnlineContextModel(vocab_size=256, step_weight=16, max_row_total=512)
        m2 = OnlineContextModel(vocab_size=256, step_weight=16, max_row_total=512)

        sample = b"deterministic_online_adaptation_sequence_" * 30
        for b in sample:
            assert m1.get_cdf() == m2.get_cdf()
            m1.observe(b)
            m2.observe(b)

        assert m1.model_footprint_bytes() == 256 * 256 * 2

        m1.reset()
        fresh = OnlineContextModel(vocab_size=256, step_weight=16, max_row_total=512)
        assert m1.get_cdf() == fresh.get_cdf()

    def test_predictive_simulation_structured_vs_random(self):
        structured = (
            b"We the People of the United States, in Order to form a more perfect Union, "
            b"establish Justice, insure domestic Tranquility, provide for the common defence. "
        ) * 15
        res_struct = run_predictive_simulation(structured, use_cdc=False)
        assert res_struct["verified"] is True
        assert res_struct["compression_ratio"] < 0.6
        assert res_struct["bits_per_input_byte"] < 4.8

        res_cdc = run_predictive_simulation(structured, use_cdc=True)
        assert res_cdc["verified"] is True
        assert res_cdc["compression_ratio"] < 0.9

        # Uniform random noise cannot be compressed below Shannon's 8 bits/byte limit
        random_bytes = os.urandom(2048)
        res_rand = run_predictive_simulation(random_bytes, use_cdc=False)
        assert res_rand["verified"] is True
        assert res_rand["bits_per_input_byte"] >= 7.9

    def test_predictive_simulation_with_shared_cache_and_loss(self):
        base = b"Telemetry Packet Frame: Node=0x4A Status=NOMINAL\n" * 40
        cache = SharedContextCache()
        cache.add_data(base)

        clean_res = run_predictive_simulation(
            base, use_cdc=True, context_cache=cache, drop_rate=0.0
        )
        assert clean_res["verified"] is True
        assert clean_res["cache_hits"] > 0

        lossy_res = run_predictive_simulation(
            base, use_cdc=True, context_cache=cache, drop_rate=0.5, seed=42
        )
        assert lossy_res["verified"] is False
        assert lossy_res["packets_dropped"] > 0

    def test_compare_transmission_strategies(self):
        payload = b"Repeated structured protocol message.\n" * 40
        comp = compare_transmission_strategies(payload, entropy_seed=7, entropy_pool_size=8192)
        legacy = comp["legacy_entropy_pointers"]
        predictive = comp["predictive_arithmetic_cdc"]

        assert legacy["verified"] is True
        assert predictive["verified"] is True
        # Legacy pointer search exhibits negative compression (> 1.0), whereas predictive compresses (< 1.0)
        assert legacy["compression_ratio"] >= 1.0
        assert predictive["compression_ratio"] < legacy["compression_ratio"]

    def test_hutter_amortization_breakeven_and_random_limit(self):
        corpus = (
            b'{"node":"strat-01","alt_m":24510.4,"temp_c":-54.2,"status":"NOMINAL"}\n' * 12
        )
        msg = b'{"node":"strat-01","alt_m":24890.1,"temp_c":-55.0,"status":"NOMINAL"}\n' * 4
        report = benchmark_hutter_amortization([msg] * 40, prior_corpus=corpus, coder="rans")

        strats = report["strategies"]
        warm_ngram = strats["ngram_prewarmed"]
        warm_ctx = strats["context_prewarmed"]
        raw = strats["raw_framed"]

        # Pre-warmed models pay upfront Hutter footprint on message 1
        assert warm_ngram["model_footprint_bytes"] > 0
        assert warm_ctx["model_footprint_bytes"] == 256 * 256 * 2
        assert warm_ctx["cumulative_total_cost_bytes"][0] > raw["cumulative_total_cost_bytes"][0]

        # Over 40 telemetry messages, pre-warmed NGram breaks even vs raw and beats steady-state
        assert warm_ngram["break_even_vs_raw"] is not None
        assert warm_ngram["final_total_cost_bytes"] < raw["final_total_cost_bytes"]
        assert warm_ngram["amortized_bits_per_byte"] < raw["amortized_bits_per_byte"]

        # Uniform random messages never reach break-even (Shannon limit)
        rand_msgs = [os.urandom(256) for _ in range(10)]
        rand_report = benchmark_hutter_amortization(rand_msgs, prior_corpus=corpus, coder="rans")
        assert rand_report["strategies"]["ngram_prewarmed"]["break_even_vs_raw"] is None

    def test_hutter_amortization_compact_lorawan_53b_mtu(self):
        from protocol import CODER_RANS
        from simulation import benchmark_hutter_amortization, benchmark_short_telemetry_frames

        # 1. Verify benchmark_short_telemetry_frames with compact_lorawan=True at 53-byte DR1 MTU
        compact_report = benchmark_short_telemetry_frames(
            num_frames=50,
            min_count=2,
            coder=CODER_RANS,
            max_packet_size=53,
            compact_lorawan=True,
        )
        standard_report = benchmark_short_telemetry_frames(
            num_frames=50,
            min_count=2,
            coder=CODER_RANS,
            max_packet_size=53,
            compact_lorawan=False,
        )

        compact_strats = compact_report["strategies"]
        standard_strats = standard_report["strategies"]

        # Compact 2-byte header + compress-before-fragment sharply reduces wire bytes vs 18-byte header
        assert (
            compact_strats["ngram_pruned_m2"]["final_wire_bytes"]
            < standard_strats["ngram_pruned_m2"]["final_wire_bytes"]
        )
        # Each 256-byte frame compresses to ~33.5 B + 2 B compact header = 35.5 B (1 DR1 packet/frame)
        assert compact_strats["ngram_pruned_m2"]["final_wire_bytes"] <= 50 * 53
        # Pruned n-gram (5,184 B) saves ~127.8 B/frame over zlib and breaks even at frame 41
        be_zlib = compact_strats["ngram_pruned_m2"]["break_even_vs_zlib"]
        assert be_zlib is not None and be_zlib <= 50

        # 2. Verify benchmark_hutter_amortization directly with custom repeated messages at 53 B MTU
        prior = (
            b'{"node":"strat-00","seq":100,"alt_m":24100.0,"temp_c":-54.2,"status":"NOMINAL"}\n'
        ) * 16
        msgs = [
            f'{{"node":"strat-01","seq":{200 + i},"alt_m":24200.0,"temp_c":-53.9,"status":"NOMINAL"}}\n'.encode(
                "utf-8"
            )
            * 3
            for i in range(12)
        ]

        direct_report = benchmark_hutter_amortization(
            msgs,
            prior_corpus=prior,
            coder=CODER_RANS,
            max_packet_size=53,
            min_count=2,
            compact_lorawan=True,
        )
        direct_strats = direct_report["strategies"]
        assert direct_strats["ngram_pruned_m2"]["steady_state_bits_per_byte"] < (
            direct_strats["zlib_per_message"]["steady_state_bits_per_byte"]
        )
        assert direct_strats["raw_framed"]["break_even_vs_raw"] == 1


class TestStreamingRabinKarp:
    def test_streaming_matches_in_memory(self):
        data = b"0123456789" * 50 + b"MATCH_HERE" + b"0123456789" * 20 + b"MATCH_HERE"
        pattern = b"MATCH_HERE"
        matches = list(stream_rabin_karp_matcher(io.BytesIO(data), pattern, chunk_size=16))
        assert len(matches) == 2
        assert data[matches[0] : matches[0] + len(pattern)] == pattern
        assert data[matches[1] : matches[1] + len(pattern)] == pattern

    def test_streaming_empty_or_short(self):
        assert list(stream_rabin_karp_matcher(io.BytesIO(b""), b"abc")) == []
        assert list(stream_rabin_karp_matcher(io.BytesIO(b"ab"), b"abc")) == []
        assert list(stream_rabin_karp_matcher(io.BytesIO(b"abc"), b"")) == []


class TestLoRaWANADRAndSX1262Profiling:
    def test_lorawan_regional_presets_and_mtu(self):
        from simulation import get_lorawan_profile

        us_dr0 = get_lorawan_profile("US915", 0)
        us_dr1 = get_lorawan_profile("US915", 1)
        eu_dr0 = get_lorawan_profile("EU868", 0)

        assert us_dr0.sf == 10 and us_dr0.max_frm_payload == 11 and us_dr0.dwell_limit_ms == 400.0
        assert us_dr1.sf == 9 and us_dr1.max_frm_payload == 53
        assert eu_dr0.sf == 12 and eu_dr0.max_frm_payload == 51 and eu_dr0.duty_cycle == 0.01

    def test_sx1262_toa_and_energy_single_vs_multi_packet(self):
        from simulation import profile_lorawan_transmission

        # Single 38-byte compact frame vs 6x 53-byte raw fragments on US915 DR1
        single_prof = profile_lorawan_transmission([38], region="US915", dr=1, tx_power_dbm=20.0)
        multi_prof = profile_lorawan_transmission(
            [53, 53, 53, 53, 53, 18], region="US915", dr=1, tx_power_dbm=20.0
        )

        assert single_prof["any_mtu_exceeded"] is False
        assert single_prof["any_dwell_violation"] is False
        assert single_prof["total_time_on_air_ms"] < multi_prof["total_time_on_air_ms"]
        assert single_prof["total_energy_mj"] < multi_prof["total_energy_mj"]


class TestExtendedCLI:
    def test_cli_streaming_rabin(self, tmp_path, capsys):
        cap = tmp_path / "large_cap.bin"
        cap.write_bytes(b"start" + b"target_marker" * 3 + b"end")
        ret = main(["rabin", "-c", str(cap), "-p", "target_marker", "--stream"])
        assert ret == 0
        captured = capsys.readouterr()
        assert "Found 3 match(es): [5, 18, 31]" in captured.out

    def test_cli_simulate_subcommand(self, tmp_path, capsys):
        target = tmp_path / "payload.bin"
        target.write_bytes(b"test transmission payload for simulation")
        ret = main(["simulate", "-t", str(target), "-s", "42", "--entropy-size", "10000"])
        assert ret == 0
        captured = capsys.readouterr()
        assert "=== Legacy Entropy-Pointer Simulation Report ===" in captured.out
        assert "Round-trip Verified:   True" in captured.out

    def test_cli_benchmark_subcommand(self, capsys):
        ret = main(["benchmark", "--size", "10000", "--pattern-len", "16"])
        assert ret == 0
        captured = capsys.readouterr()
        assert "Rabin-Karp found match at:" in captured.out

    def test_cli_amortize_subcommand(self, tmp_path, capsys):
        prior = tmp_path / "prior.txt"
        prior.write_bytes(b'{"node":"strat-01","status":"NOMINAL"}\n' * 10)
        target = tmp_path / "msg.txt"
        target.write_bytes(b'{"node":"strat-01","status":"NOMINAL"}\n' * 4)

        ret = main(
            ["amortize", "-t", str(target), "--prior-file", str(prior), "-n", "10", "--coder", "rans"]
        )
        assert ret == 0
        captured = capsys.readouterr()
        assert "=== Hutter Total-Cost Amortization Report ===" in captured.out
        assert "ngram_prewarmed" in captured.out

    def test_cli_amortize_with_lorawan_sx1262_profile(self, capsys):
        rc = main(
            [
                "amortize",
                "--telemetry-frames",
                "--repeats",
                "10",
                "--min-count",
                "2",
                "--max-packet-size",
                "53",
                "--compact-lorawan",
                "--lora-region",
                "US915",
                "--dr",
                "1",
                "--tx-power-dbm",
                "20.0",
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert "=== SX1262 Radio Profile (US915 DR1" in out
        assert "ToA(ms)" in out
        assert "Energy(mJ)" in out
        assert "ngram_pruned_m2" in out
