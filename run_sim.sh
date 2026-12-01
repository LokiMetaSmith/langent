#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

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
echo "--- [j] LLM predictor ---"
python3 test_file_similarity.py channel -t README.md --model llm --token-stream --llm-host 127.0.0.1 --llm-port 8080 --llm-endpoint /completion --coder rans
#python3 test_file_similarity.py predict -t README.md --model llm --token-stream --llm-host 100.64.0.12 --llm-port 8000
