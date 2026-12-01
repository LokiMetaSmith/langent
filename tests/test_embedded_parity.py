"""
Tests for export_embedded.py - C99 static n-gram table and rANS codec generation
and parity against protocol.py / simulation.py.
"""

import shutil
import subprocess
from pathlib import Path
import pytest

from export_embedded import compile_ngram_c99, export_embedded_bundle, render_rans_c99
from protocol import RANS_TOTAL, quantize_cdf
from simulation import NGramContextModel


SAMPLE_CORPUS = (
    b'{"node":"strat-00","seq":100,"alt_m":24100.0,"temp_c":-54.2,"batt_v":16.4,"status":"NOMINAL"}\n'
    * 20
)


def test_compile_ngram_c99_generates_valid_declarations_and_frequencies():
    model = NGramContextModel.from_corpus(SAMPLE_CORPUS, min_count=2)
    h_code, c_code = compile_ngram_c99(model, symbol_prefix="LANGENT_NGRAM")

    assert "LANGENT_NGRAM_NUM_CONTEXTS" in h_code
    assert "langent_ngram_lookup_freqs" in h_code
    assert "langent_ngram_ctx_keys" in c_code
    assert "langent_ngram_ctx_freqs" in c_code

    # Every frequency row must sum to RANS_TOTAL (4096)
    import re

    for match in re.finditer(r"\{([0-9U,\s]+)\}", c_code):
        vals = [int(tok.strip().rstrip("U")) for tok in match.group(1).split(",") if tok.strip()]
        if len(vals) == 256:
            assert sum(vals) == RANS_TOTAL


def test_quantize_cdf_matches_rans_total():
    probs = [1.0 / 256.0] * 256
    cdf = quantize_cdf(probs, total=RANS_TOTAL)
    assert cdf[0] == 0
    assert cdf[-1] == RANS_TOTAL
    assert len(cdf) == 257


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
