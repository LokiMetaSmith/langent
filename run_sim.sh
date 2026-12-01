#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

LLM_HOST="${LLM_HOST:-127.0.0.1}"
LLM_PORT="${LLM_PORT:-8080}"
LLM_MODEL="${LLM_MODEL:-Qwen3.5-9B-Q4_K_M}"
LLM_ENDPOINT="${LLM_ENDPOINT:-/completion}"

echo "============================================================"
echo "1. Running Langent Test Suite (pytest)"
echo "============================================================"
pytest -v

echo ""
echo "============================================================"
echo "2. Running Built-in Strategy Comparison (Structured vs Noise)"
echo "============================================================"
python3 simulation.py

echo ""
echo "============================================================"
echo "3. Running CLI End-to-End Simulations on README.md"
echo "============================================================"
echo "--- [A] Predictive Arithmetic Coding vs. Legacy Entropy Pointers ---"
python3 test_file_similarity.py predict -t README.md --model ngram --compare-legacy

echo ""
echo "--- [B] Predictive Residual Entropy Collapse (R = M ^ M_hat) ---"
python3 test_file_similarity.py xor -t README.md --predictive

echo ""
echo "--- [C] Content-Defined Chunking + Shared Context Cache ---"
python3 test_file_similarity.py cdc -t README.md -c README.md

echo ""
echo "--- [D] Lossy Wireless Channel Simulation (15% Packet Drop) ---"
python3 test_file_similarity.py channel -t README.md --drop-rate 0.15 --seed 42

echo ""
echo "--- [E] rANS Backend & Sliding-Window Keyframe Carryover ---"
python3 test_file_similarity.py channel -t README.md --coder rans --keyframe-interval 3 --drop-rate 0.0

echo ""
echo "--- [F] Reed-Solomon FEC Recovery (50% Packet Corruption, RS nsym=8) ---"
python3 test_file_similarity.py channel -t README.md --coder rans --corruption-rate 0.5 --fec-nsym 8 --seed 42

echo ""
echo "--- [G] Pre-Warmed Base Prior + rANS + Reed-Solomon FEC ---"
python3 test_file_similarity.py channel -t README.md --model ngram --prior-file simulation.py --coder rans --corruption-rate 0.5 --fec-nsym 8 --seed 42

echo ""
echo "--- [H] Hutter Total-Cost Amortization Benchmark (25 Transmissions) ---"
python3 test_file_similarity.py amortize -t README.md --prior-file simulation.py --repeats 25 --coder rans

echo ""
echo "--- [I] Short 256-Byte Telemetry Frames: Pruned NGram vs. zlib ---"
python3 test_file_similarity.py amortize --telemetry-frames --repeats 60 --min-count 2 --coder rans

echo ""
echo "--- [J] LoRaWAN US915 DR1 (53 B MTU) Compact Framing + Reed-Solomon FEC ---"
python3 test_file_similarity.py channel -t README.md --model ngram --prior-file simulation.py \
  --coder rans --max-packet-size 53 --compact-lorawan --corruption-rate 0.5 --fec-nsym 4 --seed 42

echo ""
echo "--- [K] LoRaWAN US915 DR1 (53 B MTU) Hutter Amortization (Compact 2 B Header) ---"
python3 test_file_similarity.py amortize --telemetry-frames --repeats 50 --min-count 2 \
  --max-packet-size 53 --compact-lorawan --coder rans

echo ""
echo "============================================================"
echo "4. Running Live Local LLM Predictor & LoRaWAN DR1 Benchmarks"
echo "============================================================"
if python3 -c "import socket; s=socket.create_connection(('${LLM_HOST}', ${LLM_PORT}), timeout=1.0); s.close()" 2>/dev/null; then
  echo "--- [L] LLM Subword Token Stream Channel Simulation (README.md) ---"
  python3 test_file_similarity.py channel -t README.md --model llm --token-stream \
    --llm-host "$LLM_HOST" --llm-port "$LLM_PORT" --llm-model "$LLM_MODEL" \
    --llm-endpoint "$LLM_ENDPOINT" --coder rans

  echo ""
  echo "--- [M] LoRaWAN US915 DR1 (53 B MTU) Schema-Primed Subword LLM Amortization ---"
  python3 test_file_similarity.py amortize --telemetry-frames --repeats 10 --min-count 2 \
    --max-packet-size 53 --compact-lorawan \
    --include-llm --llm-host "$LLM_HOST" --llm-port "$LLM_PORT" --llm-model "$LLM_MODEL" \
    --llm-endpoint "$LLM_ENDPOINT" --coder rans \
    --llm-system-prompt '{"node":"strat-00","seq":1000,"alt_m":24100.0,"temp_c":-54.2,"batt_v":16.4,"gps_fix":3,"gnss_sats":11,"link":"915MHz","status":"NOMINAL"}'
else
  echo "Skipping [L] & [M]: LLM server not reachable at ${LLM_HOST}:${LLM_PORT}"
fi
