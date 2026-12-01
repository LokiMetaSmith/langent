"""
Tests for llm_predictor.py - Network-port LLM PredictiveModel over localhost HTTP.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llm_predictor import LLMPredictiveModel, quantize_logprobs_to_freqs
from protocol import (
    CODER_ARITHMETIC,
    CODER_RANS,
    MAX_FREQ,
    simulate_packet_transfer,
)
from test_file_similarity import main


class _MockLLMHandler(BaseHTTPRequestHandler):
    """Simulates a deterministic local/remote LLM server returning next-token logprobs."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt: str = body.get("prompt", "")

        # Deterministic context-aware predictions
        if prompt.endswith('{"node":"'):
            top = {"strat-01": -0.05, "strat-02": -3.2}
        elif prompt.endswith('status":"'):
            top = {"NOMINAL": -0.02, "WARN": -4.1}
        else:
            # Predict likely ASCII/JSON characters
            top = {'"': -1.2, ":": -1.3, ",": -1.4, "}": -1.5, "\n": -1.6, "s": -1.8}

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
        payload = b'{"node":"strat-01","status":"NOMINAL"}\n' * 6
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
            assert res["bits_per_input_byte"] < 4.5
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
        target.write_bytes(b'{"node":"strat-01","status":"NOMINAL"}\n' * 4)

        ret = main(
            [
                "channel",
                "-t",
                str(target),
                "--model",
                "llm",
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
