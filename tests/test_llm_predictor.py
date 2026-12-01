"""
Tests for llm_predictor.py - Network-port LLM PredictiveModel & TokenPredictiveModel over localhost HTTP.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llm_predictor import (
    LLMPredictiveModel,
    LLMTokenPredictiveModel,
    quantize_logprobs_to_freqs,
)
from protocol import (
    CODER_ARITHMETIC,
    CODER_RANS,
    MAX_FREQ,
    simulate_packet_transfer,
)
from test_file_similarity import main

_TELEMETRY_LINE = '{"node":"strat-01","status":"NOMINAL"}\n'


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


def test_quantize_logprobs_to_freqs_invariants():
    freqs = quantize_logprobs_to_freqs({65: -0.1, 66: -2.5, 67: -15.0})
    assert len(freqs) == 256
    assert all(f >= 1 for f in freqs)
    assert sum(freqs) <= MAX_FREQ
    assert freqs[65] > freqs[66] > freqs[67]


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
