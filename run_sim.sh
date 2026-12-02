#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

LLM_HOST="${LLM_HOST:-127.0.0.1}"
LLM_PORT="${LLM_PORT:-8080}"
LLM_MODEL="${LLM_MODEL:-Qwen3.5-9B-Q4_K_M}"
LLM_ENDPOINT="${LLM_ENDPOINT:-/completion}"
LLM_STEP_TIMEOUT="${LLM_STEP_TIMEOUT:-120}"

LORA_REGION="${LORA_REGION:-US915}"
LORA_DR="${LORA_DR:-1}"
LORA_TX_POWER_DBM="${LORA_TX_POWER_DBM:-22}"

EMBED_TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$EMBED_TMP_DIR"
}
trap cleanup EXIT

run_llm_cmd() {
  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground "$LLM_STEP_TIMEOUT" "$@"
  else
    "$@"
  fi
}

echo "============================================================"
echo "1. Running Langent Test Suite (pytest)"
echo "============================================================"
"$PYTHON_BIN" -m pytest -v

echo ""
echo "============================================================"
echo "1b. Exporting & Compiling C99 Embedded Bundle"
echo "============================================================"
"$PYTHON_BIN" -c "
from pathlib import Path
from export_embedded import export_embedded_bundle

corpus = Path('README.md').read_bytes()
written = export_embedded_bundle(
    output_dir=Path('$EMBED_TMP_DIR'),
    prior_corpus=corpus,
    min_count=2,
    symbol_prefix='LANGENT_NGRAM',
)
assert len(written) == 4, f'Expected 4 generated files, got {len(written)}'
"
if command -v gcc >/dev/null 2>&1; then
  gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$EMBED_TMP_DIR" \
    "$EMBED_TMP_DIR"/langent_ngram_table.c "$EMBED_TMP_DIR"/langent_rans.c
  echo "C99 syntax and warning check passed (gcc -std=c99 -Wall -Wextra -Werror)."
else
  echo "Skipping gcc syntax check: gcc not found in PATH."
fi

echo ""
echo "============================================================"
echo "2. Running Built-in Strategy Comparison (Structured vs Noise)"
echo "============================================================"
"$PYTHON_BIN" simulation.py

echo ""
echo "============================================================"
echo "3. Running CLI End-to-End Simulations on README.md"
echo "============================================================"
echo "--- [A] Predictive Arithmetic Coding vs. Legacy Entropy Pointers ---"
"$PYTHON_BIN" test_file_similarity.py predict -t README.md --model ngram --compare-legacy

echo ""
echo "--- [B] Predictive Residual Entropy Collapse (R = M ^ M_hat) ---"
"$PYTHON_BIN" test_file_similarity.py xor -t README.md --predictive

echo ""
echo "--- [C] Content-Defined Chunking + Shared Context Cache ---"
"$PYTHON_BIN" test_file_similarity.py cdc -t README.md -c README.md

echo ""
echo "--- [D] Lossy Wireless Channel Simulation (15% Packet Drop) ---"
"$PYTHON_BIN" test_file_similarity.py channel -t README.md --drop-rate 0.15 --seed 42

echo ""
echo "--- [E] rANS Backend & Sliding-Window Keyframe Carryover ---"
"$PYTHON_BIN" test_file_similarity.py channel -t README.md --coder rans --keyframe-interval 3 --drop-rate 0.0

echo ""
echo "--- [F] Reed-Solomon FEC Recovery (50% Packet Corruption, RS nsym=8) ---"
"$PYTHON_BIN" test_file_similarity.py channel -t README.md --coder rans --corruption-rate 0.5 --fec-nsym 8 --seed 42

echo ""
echo "--- [G] Pre-Warmed Base Prior + rANS + Reed-Solomon FEC ---"
"$PYTHON_BIN" test_file_similarity.py channel -t README.md --model ngram --prior-file simulation.py --coder rans --corruption-rate 0.5 --fec-nsym 8 --seed 42

echo ""
echo "--- [H] Hutter Total-Cost Amortization Benchmark (25 Transmissions) ---"
"$PYTHON_BIN" test_file_similarity.py amortize -t README.md --prior-file simulation.py --repeats 25 --coder rans

echo ""
echo "--- [I] Short 256-Byte Telemetry Frames: Pruned NGram vs. zlib ---"
"$PYTHON_BIN" test_file_similarity.py amortize --telemetry-frames --repeats 60 --min-count 2 --coder rans

echo ""
echo "--- [J] LoRaWAN US915 DR1 (53 B MTU) Compact Framing + Reed-Solomon FEC ---"
"$PYTHON_BIN" test_file_similarity.py channel -t README.md --model ngram --prior-file simulation.py \
  --coder rans --max-packet-size 53 --compact-lorawan --corruption-rate 0.5 --fec-nsym 4 --seed 42

echo ""
echo "--- [K] LoRaWAN US915 DR1 (53 B MTU) Hutter Amortization + SX1262 Profile ---"
"$PYTHON_BIN" test_file_similarity.py amortize --telemetry-frames --repeats 50 --min-count 2 \
  --max-packet-size 53 --compact-lorawan --coder rans \
  --lora-region "$LORA_REGION" --dr "$LORA_DR" --tx-power-dbm "$LORA_TX_POWER_DBM"

echo ""
echo "============================================================"
echo "4. Running Live Local LLM Predictor & LoRaWAN DR1 Benchmarks"
echo "============================================================"
if "$PYTHON_BIN" -c "import socket; s=socket.create_connection(('${LLM_HOST}', ${LLM_PORT}), timeout=1.0); s.close()" 2>/dev/null; then
  echo "--- [L] LLM Subword Token Stream Channel Simulation (README.md) ---"
  run_llm_cmd "$PYTHON_BIN" test_file_similarity.py channel -t README.md --model llm --token-stream \
    --llm-host "$LLM_HOST" --llm-port "$LLM_PORT" --llm-model "$LLM_MODEL" \
    --llm-endpoint "$LLM_ENDPOINT" --coder rans

  echo ""
  echo "--- [M] LoRaWAN US915 DR1 (53 B MTU) Schema-Primed Subword LLM Amortization + SX1262 Profile ---"
  run_llm_cmd "$PYTHON_BIN" test_file_similarity.py amortize --telemetry-frames --repeats 10 --min-count 2 \
    --max-packet-size 53 --compact-lorawan \
    --include-llm --llm-host "$LLM_HOST" --llm-port "$LLM_PORT" --llm-model "$LLM_MODEL" \
    --llm-endpoint "$LLM_ENDPOINT" --coder rans \
    --lora-region "$LORA_REGION" --dr "$LORA_DR" --tx-power-dbm "$LORA_TX_POWER_DBM" \
    --llm-system-prompt '{"node":"strat-00","seq":1000,"alt_m":24100.0,"temp_c":-54.2,"batt_v":16.4,"gps_fix":3,"gnss_sats":11,"link":"915MHz","status":"NOMINAL"}'
else
  echo "Skipping [L] & [M]: LLM server not reachable at ${LLM_HOST}:${LLM_PORT}"
fi
