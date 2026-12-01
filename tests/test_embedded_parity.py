"""
Tests for export_embedded.py - C99 static n-gram table and rANS codec generation
and parity against protocol.py / simulation.py.
"""

import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Sequence

import pytest

from export_embedded import _counts_to_freqs, compile_ngram_c99, export_embedded_bundle, render_rans_c99
from protocol import RANS_PROB_BITS, RANS_PROB_SCALE, RANSDecoder, RANSEncoder, quantize_cdf
from simulation import NGramContextModel

SAMPLE_CORPUS = (
    b'{"node":"strat-00","seq":100,"alt_m":24100.0,"temp_c":-54.2,"batt_v":16.4,"status":"NOMINAL"}\n'
) * 20


class _StaticCDFModel:
    """Deterministic static CDF adapter implementing PredictiveModel for parity tests."""

    def __init__(self, cdf: Sequence[int]) -> None:
        self._cdf = list(cdf)

    @property
    def vocab_size(self) -> int:
        return len(self._cdf) - 1

    def get_cdf(self) -> List[int]:
        return self._cdf

    def observe(self, symbol: int) -> None:
        pass

    def reset(self) -> None:
        pass


def _to_quantized_cdf(weights: Sequence[int]) -> List[int]:
    cdf = [0] * (len(weights) + 1)
    running = 0
    for i, w in enumerate(weights):
        running += int(w)
        cdf[i + 1] = running
    return quantize_cdf(cdf, prob_bits=RANS_PROB_BITS)


def test_compile_ngram_c99_generates_valid_declarations_and_frequencies():
    model = NGramContextModel.from_corpus(SAMPLE_CORPUS, min_count=2)
    h_code, c_code = compile_ngram_c99(model, symbol_prefix="LANGENT_NGRAM")

    assert "LANGENT_NGRAM_NUM_CONTEXTS" in h_code
    assert "langent_ngram_lookup_freqs" in h_code
    assert "langent_ngram_ctx_keys" in c_code
    assert "langent_ngram_ctx_freqs" in c_code

    for match in re.finditer(r"\{([0-9U,\s]+)\}", c_code):
        vals = [int(tok.strip().rstrip("U")) for tok in match.group(1).split(",") if tok.strip()]
        if len(vals) == 256:
            assert sum(vals) == RANS_PROB_SCALE


def test_quantize_cdf_matches_rans_total():
    raw_cdf = list(range(257))
    cdf = quantize_cdf(raw_cdf, prob_bits=RANS_PROB_BITS)
    assert cdf[0] == 0
    assert cdf[-1] == RANS_PROB_SCALE
    assert len(cdf) == 257


def test_multi_byte_c99_rans_and_ngram_parity_with_protocol(tmp_path: Path):
    message = (
        b'{"node":"strat-01","seq":105,"alt_m":24250.5,"temp_c":-53.9,"status":"NOMINAL"}\n'
    )
    model = NGramContextModel.from_corpus(SAMPLE_CORPUS, min_count=2)
    written = export_embedded_bundle(
        output_dir=tmp_path,
        prior_corpus=SAMPLE_CORPUS,
        min_count=2,
        symbol_prefix="LANGENT_NGRAM",
    )
    assert len(written) == 4

    # Verify Python frequency & CDF parity with quantize_cdf across contexts
    raw_contexts = getattr(model, "_counts", {}) or getattr(model, "counts", {}) or {}
    for _ctx, sym_counts in raw_contexts.items():
        if not sym_counts:
            continue
        freqs = _counts_to_freqs(dict(sym_counts), alphabet_size=256, total_scale=RANS_PROB_SCALE)
        cdf = _to_quantized_cdf([sym_counts.get(s, 0) for s in range(256)])
        assert [cdf[i + 1] - cdf[i] for i in range(256)] == freqs
        assert cdf[0] == 0 and cdf[-1] == RANS_PROB_SCALE

    # Encode and decode multi-byte message in Python using static fallback CDF
    fallback_freqs = _counts_to_freqs({}, alphabet_size=256, total_scale=RANS_PROB_SCALE)
    assert len(fallback_freqs) == 256
    assert sum(fallback_freqs) == RANS_PROB_SCALE
    fallback_cdf = _to_quantized_cdf(fallback_freqs)

    py_enc = RANSEncoder(_StaticCDFModel(fallback_cdf))
    for i, b in enumerate(message):
        py_enc.encode_symbol(b)
        s, f = py_enc._steps[-1]
        print(f"[PY ENC] step={i} sym={b} (0x{b:02x}) start={s} freq={f}")
    py_encoded = py_enc.finish()
    print(f"[PY ENC] finish len={len(py_encoded)} hex={py_encoded.hex()}")

    py_dec = RANSDecoder(_StaticCDFModel(fallback_cdf), py_encoded)
    decoded_bytes = []
    for i in range(len(message)):
        pre_x = py_dec.x
        slot = pre_x & (RANS_PROB_SCALE - 1)
        sym = py_dec.decode_symbol()
        s = fallback_cdf[sym]
        f = fallback_cdf[sym + 1] - s
        print(
            f"[PY DEC] step={i} sym={sym} (0x{sym:02x}) slot={slot} "
            f"start={s} freq={f} x_before=0x{pre_x:08x} x_after=0x{py_dec.x:08x}"
        )
        decoded_bytes.append(sym)
    py_decoded = bytes(decoded_bytes)
    assert py_decoded == message

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not installed in test environment")

    harness_c = tmp_path / "parity_multi_byte.c"
    harness_bin = tmp_path / "parity_multi_byte"
    msg_literals = ", ".join(f"{b}U" for b in message)
    expected_literals = ", ".join(f"{b}U" for b in py_encoded)

    harness_c.write_text(
        f"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "langent_ngram_table.h"
#include "langent_rans.h"

int main(void) {{
    const uint8_t msg[] = {{ {msg_literals} }};
    const size_t msg_len = sizeof(msg);
    const uint8_t py_wire[] = {{ {expected_literals} }};
    const size_t py_wire_len = sizeof(py_wire);

    /* Confirm n-gram lookup returns valid normalized frequencies for multi-byte history */
    const uint16_t *freqs = langent_ngram_lookup_freqs(msg, msg_len);
    uint32_t fsum = 0U;
    for (size_t i = 0U; i < LANGENT_NGRAM_ALPHABET_SIZE; ++i) {{
        fsum += (uint32_t)freqs[i];
    }}
    assert(fsum == LANGENT_NGRAM_RANS_SCALE);

    /* Build static fallback CDF and encode message in C99 rANS */
    uint32_t cdf[257];
    langent_build_cdf(langent_ngram_fallback_freqs, cdf);
    assert(cdf[0] == 0U && cdf[256] == LANGENT_RANS_TOTAL);

    langent_rans_enc_t enc;
    uint8_t out_buf[512];
    langent_rans_enc_init(&enc, out_buf, sizeof(out_buf));
    for (size_t i = msg_len; i > 0U; --i) {{
        size_t step_idx = i - 1U;
        uint8_t sym = msg[step_idx];
        uint16_t start = (uint16_t)cdf[sym];
        uint16_t freq = (uint16_t)(cdf[sym + 1U] - cdf[sym]);
        uint32_t before_state = enc.state;
        assert(langent_rans_enc_put(&enc, start, freq) == 0);
        fprintf(
            stderr,
            "[C ENC] rev_step=%zu sym=%u (0x%02x) start=%u freq=%u state_before=0x%08x state_after=0x%08x pos=%zu\\n",
            step_idx,
            (unsigned)sym,
            (unsigned)sym,
            (unsigned)start,
            (unsigned)freq,
            (unsigned)before_state,
            (unsigned)enc.state,
            enc.pos
        );
    }}
    size_t c_len = langent_rans_enc_finish(&enc);
    fprintf(stderr, "[C ENC] finish c_len=%zu py_wire_len=%zu\\n", c_len, py_wire_len);

    if (c_len != py_wire_len) {{
        fprintf(stderr, "length mismatch: c_len=%zu py_wire_len=%zu\\n", c_len, py_wire_len);
    }}
    size_t min_len = c_len < py_wire_len ? c_len : py_wire_len;
    for (size_t i = 0U; i < min_len; ++i) {{
        if (out_buf[i] != py_wire[i]) {{
            fprintf(
                stderr,
                "first diff at idx=%zu: c=0x%02x py=0x%02x (state=0x%08x)\\n",
                i,
                (unsigned)out_buf[i],
                (unsigned)py_wire[i],
                (unsigned)enc.state
            );
            break;
        }}
    }}

    assert(c_len == py_wire_len);
    assert(memcmp(out_buf, py_wire, py_wire_len) == 0);

    /* Decode back in C99 rANS and verify exact byte recovery */
    langent_rans_dec_t dec;
    langent_rans_dec_init(&dec, out_buf, c_len);
    uint8_t decoded[256];
    assert(msg_len <= sizeof(decoded));
    for (size_t i = 0U; i < msg_len; ++i) {{
        uint32_t dec_before = dec.state;
        uint16_t slot = langent_rans_dec_get(&dec);
        uint8_t found = 0U;
        for (uint16_t s = 0U; s < 256U; ++s) {{
            if (slot >= (uint16_t)cdf[s] && slot < (uint16_t)cdf[s + 1U]) {{
                found = (uint8_t)s;
                break;
            }}
        }}
        decoded[i] = found;
        uint16_t start = (uint16_t)cdf[found];
        uint16_t freq = (uint16_t)(cdf[found + 1U] - cdf[found]);
        langent_rans_dec_advance(&dec, start, freq);
        fprintf(
            stderr,
            "[C DEC] step=%zu sym=%u (0x%02x) slot=%u start=%u freq=%u state_before=0x%08x state_after=0x%08x pos=%zu\\n",
            i,
            (unsigned)found,
            (unsigned)found,
            (unsigned)slot,
            (unsigned)start,
            (unsigned)freq,
            (unsigned)dec_before,
            (unsigned)dec.state,
            dec.pos
        );
    }}
    assert(memcmp(decoded, msg, msg_len) == 0);
    return 0;
}}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            str(tmp_path / "langent_ngram_table.c"),
            str(tmp_path / "langent_rans.c"),
            str(harness_c),
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    subprocess.run([str(harness_bin)], check=True)


def test_export_embedded_bundle_and_optional_gcc_compile(tmp_path: Path):
    written = export_embedded_bundle(
        output_dir=tmp_path,
        prior_corpus=SAMPLE_CORPUS,
        min_count=2,
        symbol_prefix="LANGENT_NGRAM",
    )
    assert len(written) == 4
    assert all(p.exists() and p.stat().st_size > 0 for p in written)

    h_rans, c_rans = render_rans_c99()
    assert "langent_rans_enc_init" in h_rans
    assert "langent_rans_dec_advance" in c_rans

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not installed in test environment")

    harness_c = tmp_path / "harness.c"
    harness_bin = tmp_path / "harness"
    harness_c.write_text(
        """
#include <assert.h>
#include <stdint.h>
#include "langent_ngram_table.h"
#include "langent_rans.h"

int main(void) {
    const uint8_t sample[] = "{\\"node\\":\\"strat-00\\",\\"seq\\":101,\\"status\\":\\"NOMINAL\\"}";
    const uint16_t *freqs = langent_ngram_lookup_freqs(sample, 4);
    uint32_t sum = 0U;
    for (size_t i = 0U; i < 256U; ++i) {
        sum += (uint32_t)freqs[i];
    }
    assert(sum == LANGENT_NGRAM_RANS_SCALE);

    uint32_t cdf[257];
    langent_build_cdf(freqs, cdf);
    assert(cdf[0] == 0U);
    assert(cdf[256] == LANGENT_NGRAM_RANS_SCALE);

    langent_rans_enc_t enc;
    uint8_t out_buf[64];
    langent_rans_enc_init(&enc, out_buf, sizeof(out_buf));
    assert(langent_rans_enc_put(&enc, cdf['a'], freqs['a']) == 0);
    size_t nbytes = langent_rans_enc_finish(&enc);
    assert(nbytes > 4U);

    langent_rans_dec_t dec;
    langent_rans_dec_init(&dec, out_buf, nbytes);
    uint16_t slot = langent_rans_dec_get(&dec);
    assert(slot >= cdf['a'] && slot < cdf['a' + 1]);
    langent_rans_dec_advance(&dec, cdf['a'], freqs['a']);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            gcc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            str(tmp_path / "langent_ngram_table.c"),
            str(tmp_path / "langent_rans.c"),
            str(harness_c),
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    subprocess.run([str(harness_bin)], check=True)
