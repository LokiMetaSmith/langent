"""
Tests for llm_predictor.py - Network-port LLM PredictiveModel & TokenPredictiveModel over localhost HTTP.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from llm_predictor import (
    LLMPredictiveModel,
    LLMTokenPredictiveModel,
    NetworkLogitClient,
    quantize_logprobs_to_freqs,
    AckSynchronizedContextModel,
    KVCacheSlotManager,
    LlamaCppSlotConfig,
)
from protocol import (
    CODER_ARITHMETIC,
    CODER_RANS,
    MAX_FREQ,
    simulate_packet_transfer,
    AdaptiveByteModel, 
    ContextCarryoverSession,
)
from test_file_similarity import main

_TELEMETRY_LINE = '{"node":"strat-01","status":"NOMINAL"}\n'

class _FakeLogitClient(NetworkLogitClient):
    """Deterministic stub client recording prompt queries without network I/O."""

    def __init__(self) -> None:
        super().__init__(host="127.0.0.1", port=8080, endpoint_path="/completion")
        self.prompts = []

    def fetch_top_token_logprobs(self, prompt: str):
        self.prompts.append(prompt)
        return {"a": -0.2, "b": -1.5}


def test_llm_cdf_cache_clears_on_reset_during_carryover_ack_and_rollback():
    client = _FakeLogitClient()
    model = LLMPredictiveModel(client=client, max_context_bytes=32)
    session = ContextCarryoverSession(
        max_context_bytes=32,
        encoder_model=model,
        decoder_model=model,
    )

    # Warm _cdf_cache for initial context
    model.observe(ord("x"))
    _ = model.get_cdf()
    assert len(model._cdf_cache) == 1
    assert len(client.prompts) == 1

    # Confirm ACK -> session resets model and replays committed context
    session.stage_transmission(1, b"abc")
    session.confirm_ack(1)
    assert len(model._cdf_cache) == 0

    # Re-query after ACK replay populates fresh cache entry
    _ = model.get_cdf()
    assert len(model._cdf_cache) == 1
    assert len(client.prompts) == 2

    # Rollback with clear_history=True -> resets model and clears _cdf_cache
    session.reject_or_reset(clear_history=True)
    assert len(model._cdf_cache) == 0


def test_llm_token_table_cache_clears_on_reset_during_carryover_ack_and_rollback():
    client = _FakeLogitClient()
    model = LLMTokenPredictiveModel(client=client, max_context_bytes=32)
    session = ContextCarryoverSession(
        max_context_bytes=32,
        encoder_model=model,
        decoder_model=model,
    )

    # Warm _table_cache for initial context
    model.observe_bytes(b"hdr:")
    _ = model.get_token_table()
    assert len(model._table_cache) == 1
    assert len(client.prompts) == 1

    # Confirm ACK -> session resets model and replays committed context
    session.stage_transmission(2, b"pkt1")
    session.confirm_ack(2)
    assert len(model._table_cache) == 0

    # Re-query after ACK replay populates fresh table cache entry
    _ = model.get_token_table()
    assert len(model._table_cache) == 1
    assert len(client.prompts) == 2

    # Rollback -> resets model and clears _table_cache
    session.reject_or_reset(clear_history=True)
    assert len(model._table_cache) == 0

class _MockLLMHandler(BaseHTTPRequestHandler):
    """Simulates a deterministic local/remote LLM server returning next-token logprobs."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt: str = body.get("prompt", "")

        # Align prompt suffix with the repeating telemetry schema (simulating an LLM's context prediction)
        tail = prompt[-len(_TELEMETRY_LINE) :]
        matched_len = 0
        for k in range(len(tail), 0, -1):
            if _TELEMETRY_LINE.startswith(tail[-k:]):
                matched_len = k
                break

        remainder = _TELEMETRY_LINE[matched_len:] if matched_len < len(_TELEMETRY_LINE) else _TELEMETRY_LINE
        # Offer both the full remaining subword/chunk and shorter prefixes as top-K candidates
        top = {
            remainder: -0.05,
            remainder[: max(1, len(remainder) // 2)]: -2.5,
            remainder[0]: -3.0,
        }

        resp = {
            "id": "cmpl-test",
            "choices": [{"text": "", "logprobs": {"top_logprobs": [top]}}],
        }
        encoded = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        pass  # Silence HTTP access logs during pytest


def test_ack_synchronized_carryover_commits_and_rolls_back():
    enc_base = AdaptiveByteModel()
    dec_base = AdaptiveByteModel()
    session = ContextCarryoverSession(
        max_context_bytes=32,
        encoder_model=enc_base,
        decoder_model=dec_base,
    )
    model = AckSynchronizedContextModel(
        base_model=enc_base,
        session=session,
        max_context_bytes=32,
    )

    frame1 = b'{"seq":1,"status":"NOMINAL"}\n'
    model.observe_bytes(frame1)
    model.stage_packet(seq_num=1)

    # Un-ACKed packet does not commit to rolling context yet
    assert session.committed_context == b""
    assert model.on_ack(seq_num=1) == frame1
    assert session.committed_context == frame1
    assert enc_base.get_cdf() == dec_base.get_cdf()

    # Failed/NACKed packet leaves committed context intact
    frame2 = b'{"seq":2,"status":"DEGRADED"}\n'
    model.stage_packet(seq_num=2, plaintext_bytes=frame2)
    assert model.on_nack(seq_num=2, clear_history=False) == frame1
    assert session.committed_context == frame1


def test_kv_cache_slot_pinning_and_http_slot_erase():
    erased_paths = []

    class _SlotAwareLLMHandler(_MockLLMHandler):
        def do_POST(self):
            if self.path.startswith("/slots/") and "action=erase" in self.path:
                erased_paths.append(self.path)
                payload = b'{"id_slot": 4, "n_erase": 1}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlotAwareLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        slot_cfg = LlamaCppSlotConfig(
            slot_id=4,
            cache_prompt=True,
            slots_base_url=f"http://127.0.0.1:{port}",
        )
        slot_mgr = KVCacheSlotManager(slot_cfg)
        base = AdaptiveByteModel()
        model = AckSynchronizedContextModel(base_model=base, slot_manager=slot_mgr)

        req_payload = model.build_completion_request(
            {"prompt": _TELEMETRY_LINE, "n_predict": 8, "temperature": 0.0}
        )
        assert req_payload["id_slot"] == 4
        assert req_payload["cache_prompt"] is True

        # Trigger reset with slot erase against the local HTTP handler
        model.on_nack(clear_history=True, erase_slot=True)
        assert slot_mgr.erase_count == 1
        assert erased_paths == ["/slots/4?action=erase"]
    finally:
        server.shutdown()
        server.server_close()

def test_quantize_logprobs_to_freqs_invariants():
    freqs = quantize_logprobs_to_freqs({65: -0.1, 66: -2.5, 67: -15.0})
    assert len(freqs) == 256
    assert all(f >= 1 for f in freqs)
    assert sum(freqs) <= MAX_FREQ
    assert freqs[65] > freqs[66] > freqs[67]

def test_context_carryover_out_of_order_ack_and_rollback():
    class _RecordingModel(AdaptiveByteModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.observed_symbols = []
            self.reset_count = 0

        def observe(self, symbol: int) -> None:
            self.observed_symbols.append(symbol)
            super().observe(symbol)

        def reset(self) -> None:
            self.reset_count += 1
            super().reset()

    enc_model = _RecordingModel()
    dec_model = _RecordingModel()
    session = ContextCarryoverSession(
        max_context_bytes=64,
        encoder_model=enc_model,
        decoder_model=dec_model,
    )

    session.stage_transmission(10, b"base-")
    session.stage_transmission(11, b"lost!")
    session.stage_transmission(12, b"pkt12;")

    assert session.confirm_ack(10) == b"base-"
    assert session.confirm_ack(12) == b"base-pkt12;"
    assert session.acked_seqs == [10, 12]
    assert enc_model.get_cdf() == dec_model.get_cdf()

    assert session.reject_or_reset(seq_num=11) == b"base-pkt12;"
    assert b"lost!" not in session.committed_context
    assert enc_model.get_cdf() == dec_model.get_cdf()

    session.stage_transmission(13, b"pending13")
    session.stage_transmission(14, b"pending14")
    assert session.reject_or_reset() == b"base-pkt12;"
    assert session.confirm_ack(13) == b"base-pkt12;"
    assert enc_model.get_cdf() == dec_model.get_cdf()


def test_context_carryover_strict_inorder_buffers_and_drains():
    class _RecordingModel(AdaptiveByteModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.observed_symbols = []
            self.reset_count = 0

        def observe(self, symbol: int) -> None:
            self.observed_symbols.append(symbol)
            super().observe(symbol)

        def reset(self) -> None:
            self.reset_count += 1
            super().reset()

    enc_model = _RecordingModel()
    dec_model = _RecordingModel()
    session = ContextCarryoverSession(
        max_context_bytes=64,
        encoder_model=enc_model,
        decoder_model=dec_model,
        strict_inorder=True,
    )

    session.stage_transmission(1, b"first-")
    session.stage_transmission(2, b"second-")
    session.stage_transmission(3, b"third")

    # Seq 3 ACK arrives before seq 1 and seq 2 -> buffered, not yet committed
    assert session.confirm_ack(3) == b""
    assert session.committed_context == b""
    assert session.buffered_ack_seqs == [3]
    assert session.acked_seqs == []
    assert enc_model.get_cdf() == dec_model.get_cdf()

    # Seq 1 commits immediately, but seq 2 is still pending -> seq 3 stays buffered
    assert session.confirm_ack(1) == b"first-"
    assert session.buffered_ack_seqs == [3]
    assert session.acked_seqs == [1]
    assert enc_model.get_cdf() == dec_model.get_cdf()

    # Rolling back seq 2 unblocks seq 3 -> drains "third" into committed context
    assert session.reject_or_reset(seq_num=2) == b"first-third"
    assert session.buffered_ack_seqs == []
    assert session.acked_seqs == [1, 3]
    assert enc_model.get_cdf() == dec_model.get_cdf()


def test_ack_synchronized_context_model_strict_inorder():
    base = AdaptiveByteModel()
    model = AckSynchronizedContextModel(
        base_model=base,
        max_context_bytes=64,
        strict_inorder=True,
    )

    model.stage_packet(seq_num=1, plaintext_bytes=b"p1-")
    model.stage_packet(seq_num=2, plaintext_bytes=b"p2-")
    model.stage_packet(seq_num=3, plaintext_bytes=b"p3")

    # Out-of-order ACK for seq 3 stays buffered while 1 and 2 are pending
    assert model.on_ack(seq_num=3) == b""
    assert model.session.committed_context == b""
    assert model.session.buffered_ack_seqs == [3]

    # Committing seq 1 appends "p1-" while seq 3 still waits on seq 2
    assert model.on_ack(seq_num=1) == b"p1-"
    assert model.session.buffered_ack_seqs == [3]

    # Rolling back seq 2 drains buffered seq 3
    assert model.on_nack(seq_num=2) == b"p1-p3"
    assert model.session.buffered_ack_seqs == []
    assert model.session.acked_seqs == [1, 3]


def test_llm_predictors_expose_strict_inorder_carryover():
    byte_client = _FakeLogitClient()
    byte_model = LLMPredictiveModel(
        client=byte_client,
        max_context_bytes=64,
        strict_inorder=True,
    )
    assert byte_model.carryover_session.strict_inorder is True

    byte_model.stage_packet(1, b"hdr:")
    byte_model.stage_packet(2, b"body")
    assert byte_model.on_ack(2) == b""
    assert byte_model.carryover_session.buffered_ack_seqs == [2]
    assert byte_model.on_ack(1) == b"hdr:body"
    assert byte_model.carryover_session.committed_context == b"hdr:body"

    tok_client = _FakeLogitClient()
    tok_model = LLMTokenPredictiveModel(
        client=tok_client,
        max_context_bytes=64,
        strict_inorder=True,
    )
    assert tok_model.carryover_session.strict_inorder is True

    tok_model.stage_packet(10, b"a-")
    tok_model.stage_packet(11, b"b-")
    assert tok_model.on_ack(11) == b""
    assert tok_model.on_nack(10) == b"b-"
    assert tok_model.carryover_session.committed_context == b"b-"


def test_llm_predictive_model_over_localhost_port():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        payload = _TELEMETRY_LINE.encode("utf-8") * 6
        for coder in (CODER_ARITHMETIC, CODER_RANS):
            enc = LLMPredictiveModel(host="127.0.0.1", port=port)
            dec = LLMPredictiveModel(host="127.0.0.1", port=port)

            res = simulate_packet_transfer(
                payload,
                encoder_model=enc,
                decoder_model=dec,
                coder=coder,
                drop_rate=0.0,
            )
            assert res["reconstructed_successfully"] is True
            assert res["compressed_payload_bytes"] < len(payload)
            assert res["bits_per_input_byte"] < 2.0
    finally:
        server.shutdown()
        server.server_close()


def test_llm_subword_token_stream_reduces_calls_and_compresses():
    request_count = 0
    lock = threading.Lock()

    class _CountingSubwordHandler(_MockLLMHandler):
        def do_POST(self):
            nonlocal request_count
            with lock:
                request_count += 1
            super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _CountingSubwordHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        payload = _TELEMETRY_LINE.encode("utf-8") * 6  # 234 bytes
        for coder in (CODER_ARITHMETIC, CODER_RANS):
            request_count = 0
            enc = LLMTokenPredictiveModel(host="127.0.0.1", port=port)
            dec = LLMTokenPredictiveModel(host="127.0.0.1", port=port)

            res = simulate_packet_transfer(
                payload,
                encoder_model=enc,
                decoder_model=dec,
                coder=coder,
                is_token_stream=True,
                drop_rate=0.0,
            )
            assert res["reconstructed_successfully"] is True
            assert res["bits_per_input_byte"] < 1.0
            # Multi-byte subword tokens require far fewer HTTP calls than byte-by-byte coding
            assert request_count < len(payload) // 4
    finally:
        server.shutdown()
        server.server_close()


def test_amortize_with_llm_token_stream_side_by_side(tmp_path, capsys):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        prior = tmp_path / "prior.json"
        prior.write_bytes(_TELEMETRY_LINE.encode("utf-8") * 12)
        target = tmp_path / "msg.json"
        target.write_bytes(_TELEMETRY_LINE.encode("utf-8") * 6)

        ret = main(
            [
                "amortize",
                "-t",
                str(target),
                "--prior-file",
                str(prior),
                "--min-count",
                "2",
                "-n",
                "10",
                "--coder",
                "rans",
                "--include-llm",
                "--llm-host",
                "127.0.0.1",
                "--llm-port",
                str(port),
                "--llm-footprint",
                "1024",
            ]
        )
        assert ret == 0
        out = capsys.readouterr().out
        assert "=== Hutter Total-Cost Amortization Report ===" in out
        assert "ngram_pruned_m2" in out
        assert "llm_subword" in out
    finally:
        server.shutdown()
        server.server_close()


def test_cli_channel_with_llm_port(tmp_path, capsys):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        target = tmp_path / "telemetry.json"
        target.write_bytes(_TELEMETRY_LINE.encode("utf-8") * 4)

        ret = main(
            [
                "channel",
                "-t",
                str(target),
                "--model",
                "llm",
                "--token-stream",
                "--llm-host",
                "127.0.0.1",
                "--llm-port",
                str(port),
                "--coder",
                "rans",
            ]
        )
        assert ret == 0
        out = capsys.readouterr().out
        assert "reconstructed_successfully: True" in out
    finally:
        server.shutdown()
        server.server_close()

def test_cli_compact_lorawan_and_system_prompt_flags(tmp_path):
    import json
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    received_prompts = []

    class _MockLLMHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_prompts.append(body.get("prompt", ""))
            # Return deterministic top-K completion_probabilities for /completion
            resp = {
                "completion_probabilities": [
                    {
                        "content": "",
                        "probs": [
                            {"tok_str": '{"node":', "prob": 0.65},
                            {"tok_str": "strat-", "prob": 0.20},
                            {"tok_str": "NOMINAL", "prob": 0.10},
                        ],
                    }
                ]
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        schema_prefix = '{"node":"strat-00","status":"NOMINAL"}\n'
        schema_file = tmp_path / "schema.json"
        schema_file.write_text(schema_prefix, encoding="utf-8")

        target_file = tmp_path / "telemetry.json"
        target_file.write_bytes(b'{"node":"strat-00","status":"NOMINAL"}\n' * 2)

        # 1. Verify channel subcommand with --compact-lorawan, --max-packet-size 53, and --llm-system-prompt
        res_channel = subprocess.run(
            [
                sys.executable,
                "test_file_similarity.py",
                "channel",
                "-t",
                str(target_file),
                "--model",
                "llm",
                "--token-stream",
                "--llm-host",
                "127.0.0.1",
                "--llm-port",
                str(port),
                "--llm-endpoint",
                "/completion",
                "--coder",
                "rans",
                "--max-packet-size",
                "53",
                "--compact-lorawan",
                "--llm-system-prompt",
                schema_prefix,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "reconstructed_successfully: True" in res_channel.stdout
        assert any(p.startswith(schema_prefix) for p in received_prompts)

        # 2. Verify amortize subcommand with --compact-lorawan, --max-packet-size 53, and --llm-system-prompt-file
        received_prompts.clear()
        res_amort = subprocess.run(
            [
                sys.executable,
                "test_file_similarity.py",
                "amortize",
                "-t",
                str(target_file),
                "--repeats",
                "2",
                "--max-packet-size",
                "53",
                "--compact-lorawan",
                "--include-llm",
                "--llm-host",
                "127.0.0.1",
                "--llm-port",
                str(port),
                "--llm-endpoint",
                "/completion",
                "--coder",
                "rans",
                "--llm-system-prompt-file",
                str(schema_file),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Hutter Total-Cost Amortization Report" in res_amort.stdout
        assert "llm_subword" in res_amort.stdout
        assert any(p.startswith(schema_prefix) for p in received_prompts)
    finally:
        server.shutdown()
        server.server_close()
