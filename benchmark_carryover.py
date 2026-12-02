"""
benchmark_carryover.py - Benchmarks comparing predictive context carryover with
rANS, Reed-Solomon FEC, and deterministic rollbacks against baseline framing
on constrained and lossy links (e.g., 53-byte LoRaWAN US915 DR1 MTU).
"""

import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from fec import ReedSolomonError, fec_decode_frame, fec_encode_frame
from llm_predictor import LLMPredictiveModel, NetworkLogitClient
from protocol import (
    CODER_RANS,
    COMPACT_HEADER_SIZE,
    HEADER_SIZE,
    AdaptiveByteModel,
    ContextCarryoverSession,
    Packet,
    PredictiveModel,
    TokenPredictiveModel,
    entropy_encode_bytes,
    rans_decode_bytes,
)
from simulation import NGramContextModel, OnlineContextModel, profile_lorawan_transmission


class _DeterministicTelemetryLogitClient(NetworkLogitClient):
    """Offline deterministic logit client for repeatable LLM carryover benchmarks."""

    def __init__(self) -> None:
        super().__init__(host="127.0.0.1", port=0, endpoint_path="/completion")

    def fetch_top_token_logprobs(self, prompt: str) -> Dict[str, float]:
        if prompt.endswith('"status":"'):
            return {"NOMINAL": -0.05, "WARN": -3.2}
        if prompt.endswith('"node":"'):
            return {"strat-00": -0.1, "strat-01": -2.4}
        if prompt.endswith(',"'):
            return {"seq": -0.6, "alt_m": -0.9, "temp_c": -1.1, "status": -1.3}
        return {"}": -0.8, '"': -1.0, ",": -1.2, "0": -1.5, "\n": -1.8}


def build_workload_datasets(seed: int = 42) -> Dict[str, bytes]:
    """Generate deterministic payloads across telemetry, JSON delta, and random regimes."""
    rng = random.Random(seed)
    repetitive_telemetry = (
        b'{"node":"strat-00","status":"NOMINAL","batt_v":16.4,"mode":"CRUISE"}\n' * 8
    )
    structured_deltas = b"".join(
        (
            f'{{"node":"strat-{i % 3:02d}","seq":{100 + i},'
            f'"alt_m":{24000.0 + i * 2.5:.1f},"temp_c":{-54.0 + (i % 5) * 0.2:.1f},'
            f'"status":"NOMINAL"}}\n'
        ).encode("utf-8")
        for i in range(8)
    )
    high_entropy = bytes(rng.getrandbits(8) for _ in range(len(repetitive_telemetry)))
    return {
        "repetitive_telemetry": repetitive_telemetry,
        "structured_json_deltas": structured_deltas,
        "high_entropy_random": high_entropy,
    }


def _make_model(
    model_factory: Optional[Callable[[], Union[PredictiveModel, TokenPredictiveModel]]],
) -> Union[PredictiveModel, TokenPredictiveModel]:
    return AdaptiveByteModel() if model_factory is None else model_factory()


def _model_footprint(model: Union[PredictiveModel, TokenPredictiveModel]) -> int:
    fn = getattr(model, "model_footprint_bytes", None)
    return int(fn()) if callable(fn) else 0


def _inject_channel_faults(
    wire_frames: List[bytes],
    drop_indices: Sequence[int],
    corrupt_byte_counts: Dict[int, int],
    rng: random.Random,
) -> Tuple[List[Optional[bytes]], int]:
    """Apply deterministic drops and symbol corruptions to serialized wire frames."""
    drop_set = set(drop_indices)
    received: List[Optional[bytes]] = []
    injected_errors = 0

    for idx, frame in enumerate(wire_frames):
        if idx in drop_set:
            received.append(None)
            injected_errors += 1
            continue
        n_corrupt = corrupt_byte_counts.get(idx, 0)
        if n_corrupt <= 0:
            received.append(frame)
            continue
        buf = bytearray(frame)
        positions = rng.sample(range(len(buf)), min(n_corrupt, len(buf)))
        for pos in positions:
            buf[pos] ^= 0x5A
        received.append(bytes(buf))
        injected_errors += 1

    return received, injected_errors


def _run_packet_stream_strategy(
    strategy_name: str,
    chunks: List[bytes],
    mtu: int = 53,
    compact: bool = True,
    use_rans: bool = True,
    fec_nsym: int = 0,
    keyframe_interval: int = 0,
    use_carryover: bool = False,
    strict_inorder: bool = False,
    max_context_bytes: int = 512,
    drop_indices: Sequence[int] = (),
    corrupt_byte_counts: Optional[Dict[int, int]] = None,
    ack_order: Optional[Sequence[int]] = None,
    model_factory: Optional[Callable[[], Union[PredictiveModel, TokenPredictiveModel]]] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Execute a single strategy across chunked telemetry frames and collect
    goodput, reliability, divergence, latency, memory, and timing metrics.
    """
    rng = random.Random(seed)
    corrupt_map = corrupt_byte_counts or {}
    enc_model = _make_model(model_factory)
    dec_model = _make_model(model_factory)

    session: Optional[ContextCarryoverSession] = None
    if use_carryover:
        session = ContextCarryoverSession(
            max_context_bytes=max_context_bytes,
            encoder_model=enc_model,
            decoder_model=dec_model,
            strict_inorder=strict_inorder,
        )

    wire_frames: List[bytes] = []
    packets: List[Packet] = []
    encode_time_s = 0.0
    fec_time_s = 0.0
    decode_time_s = 0.0
    staged_step: Dict[int, int] = {}
    peak_buffer_bytes = 0
    peak_buffered_acks = 0
    control_overhead_bytes = 0
    hdr_size = COMPACT_HEADER_SIZE if compact else HEADER_SIZE

    fec_recovered = 0
    residual_failures = 0
    rollbacks = 0
    divergence_count = 0
    net_delivered_bytes = 0
    raw_errors = 0
    commit_latencies: List[int] = []
    resync_gaps: List[int] = []
    in_fault = False
    fault_start_seq = 0
    drop_set = set(drop_indices)

    def _encode_one(seq: int, chunk: bytes) -> Tuple[Packet, bytes]:
        nonlocal encode_time_s, fec_time_s, control_overhead_bytes
        is_keyframe = (
            not use_carryover
            and (
                keyframe_interval == 0
                or seq == 0
                or (keyframe_interval > 0 and seq % keyframe_interval == 0)
            )
        )
        t0 = time.perf_counter()
        if use_rans:
            if use_carryover:
                if ack_order is not None:
                    enc_model.reset()
            elif is_keyframe:
                enc_model.reset()
            wire_payload = entropy_encode_bytes(chunk, model=enc_model, coder=CODER_RANS)  # type: ignore[arg-type]
        else:
            wire_payload = chunk
        encode_time_s += time.perf_counter() - t0

        pkt = Packet(
            seq_num=seq,
            payload=wire_payload,
            decoded_length=len(chunk),
            is_last=(seq == len(chunks) - 1),
            is_arithmetic_coded=use_rans,
            state_reset=is_keyframe or not use_carryover,
            is_rans=use_rans,
            compact_header=compact,
            context_carryover=use_carryover,
        )
        raw_pkt = pkt.serialize(compact=compact)
        control_overhead_bytes += hdr_size

        if fec_nsym > 0:
            tf0 = time.perf_counter()
            frame = fec_encode_frame(raw_pkt, fec_nsym)
            fec_time_s += time.perf_counter() - tf0
            control_overhead_bytes += fec_nsym
        else:
            frame = raw_pkt
        return pkt, frame

    def _deliver_one(step_idx: int, seq: int, orig_pkt: Packet, frame: Optional[bytes]) -> None:
        nonlocal fec_time_s, decode_time_s, fec_recovered, residual_failures
        nonlocal rollbacks, divergence_count, net_delivered_bytes, control_overhead_bytes
        nonlocal in_fault, fault_start_seq, peak_buffer_bytes, peak_buffered_acks

        if frame is None:
            residual_failures += 1
            if not in_fault:
                in_fault = True
                fault_start_seq = step_idx
            if session is not None:
                session.reject_or_reset(seq_num=seq)
                rollbacks += 1
                control_overhead_bytes += 2
            elif not use_carryover and use_rans and keyframe_interval > 0:
                dec_model.reset()
                rollbacks += 1
            return

        pkt_bytes = frame
        if fec_nsym > 0:
            tf0 = time.perf_counter()
            try:
                pkt_bytes, fixed = fec_decode_frame(frame, fec_nsym)
                if fixed > 0:
                    fec_recovered += 1
            except ReedSolomonError:
                fec_time_s += time.perf_counter() - tf0
                residual_failures += 1
                if not in_fault:
                    in_fault = True
                    fault_start_seq = step_idx
                if session is not None:
                    session.reject_or_reset(seq_num=seq)
                    rollbacks += 1
                    control_overhead_bytes += 2
                return
            fec_time_s += time.perf_counter() - tf0

        td0 = time.perf_counter()
        try:
            rx_pkt = Packet.deserialize(
                pkt_bytes, compact=compact, decoded_length=orig_pkt.decoded_length
            )
            if use_rans:
                if use_carryover and ack_order is not None:
                    in_flight_dec = _make_model(model_factory)
                    decoded = rans_decode_bytes(
                        rx_pkt.payload, decoded_length=rx_pkt.decoded_length, model=in_flight_dec  # type: ignore[arg-type]
                    )
                else:
                    if not use_carryover and rx_pkt.state_reset:
                        dec_model.reset()
                    decoded = rans_decode_bytes(
                        rx_pkt.payload, decoded_length=rx_pkt.decoded_length, model=dec_model  # type: ignore[arg-type]
                    )
            else:
                decoded = rx_pkt.payload
        except Exception:
            decode_time_s += time.perf_counter() - td0
            residual_failures += 1
            if not in_fault:
                in_fault = True
                fault_start_seq = step_idx
            if session is not None:
                session.reject_or_reset(seq_num=seq)
                rollbacks += 1
                control_overhead_bytes += 2
            return
        decode_time_s += time.perf_counter() - td0

        if decoded != chunks[seq]:
            divergence_count += 1
            if session is not None:
                session.reject_or_reset(seq_num=seq)
                rollbacks += 1
            return

        net_delivered_bytes += len(decoded)
        if in_fault:
            resync_gaps.append(step_idx - fault_start_seq)
            in_fault = False

        if session is not None:
            before_acked = len(session.acked_seqs)
            session.confirm_ack(seq, confirmed_bytes=decoded)
            control_overhead_bytes += 1
            if len(session.acked_seqs) > before_acked:
                for committed_seq in session.acked_seqs[before_acked:]:
                    commit_latencies.append(step_idx - staged_step[committed_seq])
            if enc_model.get_cdf() != dec_model.get_cdf():
                divergence_count += 1
            buf_bytes = (
                len(session.committed_context)
                + sum(len(v) for v in session._pending_by_seq.values())
                + sum(len(v) for v in session._buffered_acks.values())
            )
            peak_buffer_bytes = max(peak_buffer_bytes, buf_bytes)
            peak_buffered_acks = max(peak_buffered_acks, len(session._buffered_acks))
        else:
            commit_latencies.append(0)
            if use_rans and enc_model.get_cdf() != dec_model.get_cdf():
                divergence_count += 1

    if ack_order is None:
        # Sequential link simulation: carryover syncs enc/dec per confirmed packet
        for seq, chunk in enumerate(chunks):
            if session is not None:
                session._sync_models()
                session.stage_transmission(seq, chunk)
                staged_step[seq] = seq
            pkt, frame = _encode_one(seq, chunk)
            packets.append(pkt)
            wire_frames.append(frame)
            received, step_errs = _inject_channel_faults(
                [frame],
                drop_indices=[0] if seq in drop_set else [],
                corrupt_byte_counts={0: corrupt_map[seq]} if seq in corrupt_map else {},
                rng=rng,
            )
            raw_errors += step_errs
            _deliver_one(seq, seq, pkt, received[0])
    else:
        # Out-of-order pipelined window: stage all, then deliver/ACK in ack_order
        for seq, chunk in enumerate(chunks):
            pkt, frame = _encode_one(seq, chunk)
            packets.append(pkt)
            wire_frames.append(frame)
            if session is not None:
                session.stage_transmission(seq, chunk)
                staged_step[seq] = seq
        received_frames, raw_errors = _inject_channel_faults(
            wire_frames, drop_indices=drop_indices, corrupt_byte_counts=corrupt_map, rng=rng
        )
        for step_idx, seq in enumerate(ack_order):
            _deliver_one(step_idx, seq, packets[seq], received_frames[seq])

    total_wire_bytes = sum(len(f) for f in wire_frames)
    source_bytes = sum(len(c) for c in chunks)
    lora_prof = profile_lorawan_transmission([len(f) for f in wire_frames], region="US915", dr=1)
    within_mtu_frames = sum(1 for f in wire_frames if len(f) <= mtu)

    return {
        "strategy": strategy_name,
        "source_bytes": source_bytes,
        "net_payload_bytes_delivered": net_delivered_bytes,
        "total_wire_bytes": total_wire_bytes,
        "frames_transmitted": len(wire_frames),
        "within_mtu_frames": within_mtu_frames,
        "net_payload_bytes_per_frame": round(net_delivered_bytes / max(1, len(wire_frames)), 2),
        "compression_ratio": round(source_bytes / max(1, total_wire_bytes), 4),
        "control_recovery_overhead_bytes": control_overhead_bytes,
        "rollbacks_triggered": rollbacks,
        "airtime_ms": lora_prof["total_time_on_air_ms"],
        "energy_mj": lora_prof["total_energy_mj"],
        "raw_channel_errors": raw_errors,
        "fec_recovered_frames": fec_recovered,
        "residual_unrecoverable_frames": residual_failures,
        "model_divergence_count": divergence_count,
        "mean_packets_to_resync": round(
            sum(resync_gaps) / len(resync_gaps), 2
        ) if resync_gaps else 0.0,
        "mean_commit_latency_steps": round(
            sum(commit_latencies) / len(commit_latencies), 2
        ) if commit_latencies else 0.0,
        "max_commit_latency_steps": max(commit_latencies) if commit_latencies else 0,
        "peak_buffer_bytes": peak_buffer_bytes,
        "peak_buffered_acks": peak_buffered_acks,
        "model_footprint_bytes": _model_footprint(enc_model),
        "encode_time_ms": round(encode_time_s * 1000.0, 3),
        "decode_time_ms": round(decode_time_s * 1000.0, 3),
        "fec_time_ms": round(fec_time_s * 1000.0, 3),
        "total_compute_ms": round((encode_time_s + decode_time_s + fec_time_s) * 1000.0, 3),
    }


def _split_chunks(payload: bytes, chunk_size: int) -> List[bytes]:
    return [payload[i : i + chunk_size] for i in range(0, len(payload), chunk_size)]


def run_loss_sweep_benchmark(
    mtu: int = 53,
    fec_sweep: Sequence[int] = (0, 2, 4, 6),
    seed: int = 42,
) -> Dict[str, object]:
    """
    Scenario 1: Uniform & burst packet loss + single-byte corruption across a 53-byte MTU,
    sweeping Reed-Solomon parity budgets and comparing all four framing baselines.
    """
    payload = build_workload_datasets(seed)["structured_json_deltas"]
    chunks = _split_chunks(payload, 36)
    drop_burst = (2, 3)  # Contiguous 2-frame burst drop
    corrupt_map = {1: 1, 5: 2}  # Single-byte & 2-byte RF corruptions

    baseline_raw = _run_packet_stream_strategy(
        "raw_framed", chunks, mtu=mtu, use_rans=False, fec_nsym=0,
        drop_indices=drop_burst, corrupt_byte_counts=corrupt_map, seed=seed,
    )
    baseline_reset = _run_packet_stream_strategy(
        "reset_on_error_rans", chunks, mtu=mtu, use_rans=True, fec_nsym=0,
        keyframe_interval=4, drop_indices=drop_burst, corrupt_byte_counts=corrupt_map, seed=seed,
    )

    sweep_results: List[Dict[str, object]] = []
    for nsym in fec_sweep:
        stateless = _run_packet_stream_strategy(
            f"stateless_rans_fec{nsym}", chunks, mtu=mtu, use_rans=True, fec_nsym=nsym,
            drop_indices=drop_burst, corrupt_byte_counts=corrupt_map, seed=seed,
        )
        carryover = _run_packet_stream_strategy(
            f"carryover_rans_fec{nsym}", chunks, mtu=mtu, use_rans=True, fec_nsym=nsym,
            use_carryover=True, strict_inorder=True,
            drop_indices=drop_burst, corrupt_byte_counts=corrupt_map, seed=seed,
        )
        sweep_results.append({"fec_nsym": nsym, "stateless": stateless, "carryover": carryover})

    return {
        "scenario": "uniform_and_burst_loss_sweep",
        "mtu": mtu,
        "baselines": {"raw_framed": baseline_raw, "reset_on_error_rans": baseline_reset},
        "fec_sweep": sweep_results,
    }


def run_fec_threshold_benchmark(fec_nsym: int = 4, mtu: int = 53, seed: int = 42) -> Dict[str, object]:
    """
    Scenario 2: Bit/symbol corruption just below (t-1), at (t), and above (t+1)
    Reed-Solomon correction capacity t = fec_nsym // 2.
    """
    payload = build_workload_datasets(seed)["repetitive_telemetry"]
    chunks = _split_chunks(payload, 36)
    t_cap = fec_nsym // 2
    cases: Dict[str, Dict[str, object]] = {}

    for label, errs in (
        ("below_threshold", max(0, t_cap - 1)),
        ("at_threshold", t_cap),
        ("above_threshold", t_cap + 1),
    ):
        cases[label] = _run_packet_stream_strategy(
            f"carryover_rans_fec{fec_nsym}_{label}",
            chunks,
            mtu=mtu,
            use_rans=True,
            fec_nsym=fec_nsym,
            use_carryover=True,
            strict_inorder=True,
            corrupt_byte_counts={1: errs, 4: errs},
            seed=seed,
        )

    return {"scenario": "fec_threshold_boundary", "fec_nsym": fec_nsym, "t_cap": t_cap, "cases": cases}


def run_out_of_order_ack_benchmark(seed: int = 42) -> Dict[str, object]:
    """
    Scenario 3: Out-of-order delivery & ACK reordering comparing strict_inorder=True
    vs strict_inorder=False, including targeted rollback and clear_history=True.
    """
    payload = build_workload_datasets(seed)["repetitive_telemetry"][:256]
    chunks = _split_chunks(payload, 32)
    ack_order = [0, 3, 2, 1, 5, 4, 7, 6][: len(chunks)]

    unordered = _run_packet_stream_strategy(
        "carryover_unordered", chunks, use_rans=True, fec_nsym=2,
        use_carryover=True, strict_inorder=False, ack_order=ack_order,
        drop_indices=(2,), seed=seed,
    )
    strict = _run_packet_stream_strategy(
        "carryover_strict_inorder", chunks, use_rans=True, fec_nsym=2,
        use_carryover=True, strict_inorder=True, ack_order=ack_order,
        drop_indices=(2,), seed=seed,
    )

    return {
        "scenario": "out_of_order_ack_reordering",
        "unordered": unordered,
        "strict_inorder": strict,
    }


def run_window_eviction_benchmark(seed: int = 42) -> Dict[str, object]:
    """
    Scenario 4: Sliding-window eviction across tight max_context_bytes (16 B) and
    max_context_bytes=0 with out-of-order buffering and sequence reuse.
    """
    chunks = [f"chunk-{i:02d};".encode("utf-8") for i in range(8)]
    results: Dict[str, Dict[str, object]] = {}

    for label, max_ctx in (("tight_16b", 16), ("zero_0b", 0)):
        results[label] = _run_packet_stream_strategy(
            f"carryover_{label}",
            chunks,
            use_rans=True,
            fec_nsym=0,
            use_carryover=True,
            strict_inorder=True,
            max_context_bytes=max_ctx,
            ack_order=[0, 2, 1, 4, 3, 6, 5, 7],
            drop_indices=(1,),
            seed=seed,
        )
    return {"scenario": "sliding_window_eviction", "results": results}


def run_workload_regime_benchmark(seed: int = 42) -> Dict[str, object]:
    """
    Scenario 5: Compare AdaptiveByteModel, NGramContextModel, and LLMPredictiveModel
    across repetitive telemetry, structured JSON deltas, and high-entropy random data.
    """
    datasets = build_workload_datasets(seed)
    regimes: Dict[str, Dict[str, Dict[str, object]]] = {}

    model_factories: Dict[str, Callable[[], Union[PredictiveModel, TokenPredictiveModel]]] = {
        "adaptive": AdaptiveByteModel,
        "online_markov": OnlineContextModel,
        "ngram_order4": lambda: NGramContextModel(order=4),
        "llm_byte_stub": lambda: LLMPredictiveModel(
            client=_DeterministicTelemetryLogitClient(), max_context_bytes=256
        ),
    }

    for workload_name, data in datasets.items():
        chunks = _split_chunks(data[:288], 36)
        regimes[workload_name] = {}
        for model_name, factory in model_factories.items():
            regimes[workload_name][model_name] = _run_packet_stream_strategy(
                f"{workload_name}_{model_name}",
                chunks,
                mtu=53,
                use_rans=True,
                fec_nsym=4,
                use_carryover=True,
                strict_inorder=True,
                model_factory=factory,
                seed=seed,
            )

    return {"scenario": "workload_and_predictor_regimes", "regimes": regimes}


def run_all_carryover_benchmarks(seed: int = 42) -> Dict[str, object]:
    """Run all five carryover benchmark scenarios and return structured metrics."""
    return {
        "loss_sweep": run_loss_sweep_benchmark(seed=seed),
        "fec_threshold": run_fec_threshold_benchmark(seed=seed),
        "out_of_order_ack": run_out_of_order_ack_benchmark(seed=seed),
        "window_eviction": run_window_eviction_benchmark(seed=seed),
        "workload_regimes": run_workload_regime_benchmark(seed=seed),
    }
