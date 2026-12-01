"""
export_embedded.py - Compile a pruned NGramContextModel into static C99 tables
and a standalone integer-only rANS codec for microcontroller targets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from protocol import (
    RANS_L,
    RANS_PROB_BITS,
    RANS_PROB_SCALE,
    quantize_cdf,
)

RANS_BYTE_MASK = 0xFF
RANS_LOWER = RANS_L
RANS_SCALE_BITS = RANS_PROB_BITS
RANS_TOTAL = RANS_PROB_SCALE

from simulation import NGramContextModel


def _context_key_to_bytes(ctx_key: Tuple[int, ...], max_order: int) -> List[int]:
    """Normalize an n-gram context tuple to `max_order` bytes (0-padded on the left)."""
    trimmed = list(ctx_key[-max_order:]) if max_order > 0 else []
    if len(trimmed) < max_order:
        trimmed = [0] * (max_order - len(trimmed)) + trimmed
    return trimmed


def _counts_to_freqs(
    counts: Dict[int, int],
    alphabet_size: int = 256,
    total_scale: int = RANS_TOTAL,
) -> List[int]:
    """
    Convert sparse next-byte counts into integer frequencies summing to `total_scale`
    via `protocol.quantize_cdf` so C99 tables match Python CDF boundaries.
    """
    prob_bits = max(1, (total_scale - 1).bit_length())
    raw_weights = [max(0, int(counts.get(sym, 0))) for sym in range(alphabet_size)]
    if sum(raw_weights) <= 0:
        weights = [1] * alphabet_size
    else:
        weights = [w if w > 0 else 0 for w in raw_weights]

    raw_cdf = [0] * (alphabet_size + 1)
    running = 0
    for i, w in enumerate(weights):
        running += w
        raw_cdf[i + 1] = running

    q_cdf = quantize_cdf(raw_cdf, prob_bits=prob_bits)
    return [q_cdf[i + 1] - q_cdf[i] for i in range(alphabet_size)]


def compile_ngram_c99(
    model: NGramContextModel,
    symbol_prefix: str = "LANGENT_NGRAM",
    total_scale: int = RANS_TOTAL,
) -> Tuple[str, str]:
    """
    Compile an `NGramContextModel` into a C99 header (.h) and source (.c) pair
    containing flat `const` context keys and integer symbol frequencies.
    """
    max_order = max(1, int(getattr(model, "max_order", 4)))
    raw_contexts = getattr(model, "_counts", {}) or getattr(model, "counts", {}) or {}

    sorted_entries: List[Tuple[List[int], List[int]]] = []
    for ctx_key, sym_counts in sorted(
        raw_contexts.items(),
        key=lambda item: _context_key_to_bytes(item[0], max_order),
    ):
        if not sym_counts:
            continue
        ctx_bytes = _context_key_to_bytes(tuple(int(b) & 0xFF for b in ctx_key), max_order)
        freqs = _counts_to_freqs(dict(sym_counts), alphabet_size=256, total_scale=total_scale)
        sorted_entries.append((ctx_bytes, freqs))

    fallback_freqs = _counts_to_freqs({}, alphabet_size=256, total_scale=total_scale)
    num_contexts = len(sorted_entries)
    guard_count = max(1, num_contexts)

    guard_name = f"{symbol_prefix}_TABLE_H"
    ctx_arr = f"{symbol_prefix.lower()}_ctx_keys"
    freq_arr = f"{symbol_prefix.lower()}_ctx_freqs"
    fb_arr = f"{symbol_prefix.lower()}_fallback_freqs"

    header = f"""#ifndef {guard_name}
#define {guard_name}

#include <stddef.h>
#include <stdint.h>

#define {symbol_prefix}_MAX_ORDER {max_order}U
#define {symbol_prefix}_ALPHABET_SIZE 256U
#define {symbol_prefix}_RANS_SCALE {total_scale}U
#define {symbol_prefix}_NUM_CONTEXTS {num_contexts}U

extern const uint8_t {ctx_arr}[{guard_count}U][{symbol_prefix}_MAX_ORDER];
extern const uint16_t {freq_arr}[{guard_count}U][{symbol_prefix}_ALPHABET_SIZE];
extern const uint16_t {fb_arr}[{symbol_prefix}_ALPHABET_SIZE];

const uint16_t *{symbol_prefix.lower()}_lookup_freqs(const uint8_t *history, size_t history_len);

#endif /* {guard_name} */
"""

    ctx_rows: List[str] = []
    freq_rows: List[str] = []
    for ctx_bytes, freqs in sorted_entries:
        ctx_rows.append("    {" + ", ".join(f"{b}U" for b in ctx_bytes) + "}")
        freq_rows.append("    {" + ", ".join(f"{f}U" for f in freqs) + "}")

    if not ctx_rows:
        ctx_rows.append("    {" + ", ".join("0U" for _ in range(max_order)) + "}")
        freq_rows.append("    {" + ", ".join(f"{f}U" for f in fallback_freqs) + "}")

    ctx_rows_str = ",\n".join(ctx_rows)
    freq_rows_str = ",\n".join(freq_rows)
    fallback_str = ", ".join(f"{f}U" for f in fallback_freqs)

    source = f"""#include "{symbol_prefix.lower()}_table.h"
#include <string.h>

const uint8_t {ctx_arr}[{guard_count}U][{symbol_prefix}_MAX_ORDER] = {{
{ctx_rows_str}
}};

const uint16_t {freq_arr}[{guard_count}U][{symbol_prefix}_ALPHABET_SIZE] = {{
{freq_rows_str}
}};

const uint16_t {fb_arr}[{symbol_prefix}_ALPHABET_SIZE] = {{
    {fallback_str}
}};

static int {symbol_prefix.lower()}_find_exact(const uint8_t key[{symbol_prefix}_MAX_ORDER]) {{
    size_t lo = 0U;
    size_t hi = {symbol_prefix}_NUM_CONTEXTS;
    while (lo < hi) {{
        size_t mid = lo + (hi - lo) / 2U;
        int cmp = memcmp({ctx_arr}[mid], key, {symbol_prefix}_MAX_ORDER);
        if (cmp == 0) {{
            return (int)mid;
        }} else if (cmp < 0) {{
            lo = mid + 1U;
        }} else {{
            hi = mid;
        }}
    }}
    return -1;
}}

const uint16_t *{symbol_prefix.lower()}_lookup_freqs(const uint8_t *history, size_t history_len) {{
    if ({symbol_prefix}_NUM_CONTEXTS == 0U || history == NULL || history_len == 0U) {{
        return {fb_arr};
    }}

    size_t max_k = history_len < {symbol_prefix}_MAX_ORDER ? history_len : {symbol_prefix}_MAX_ORDER;
    for (size_t order = max_k; order > 0U; --order) {{
        uint8_t key[{symbol_prefix}_MAX_ORDER];
        memset(key, 0, sizeof(key));
        memcpy(
            key + ({symbol_prefix}_MAX_ORDER - order),
            history + (history_len - order),
            order
        );
        int idx = {symbol_prefix.lower()}_find_exact(key);
        if (idx >= 0) {{
            return {freq_arr}[idx];
        }}
    }}
    return {fb_arr};
}}
"""
    return header, source


def render_rans_c99(
    scale_bits: int = RANS_SCALE_BITS,
    lower_bound: int = RANS_LOWER,
) -> Tuple[str, str]:
    """Generate a standalone, zero-allocation C99 integer rANS encoder/decoder."""
    total = 1 << scale_bits
    header = f"""#ifndef LANGENT_RANS_H
#define LANGENT_RANS_H

#include <stddef.h>
#include <stdint.h>

#define LANGENT_RANS_SCALE_BITS {scale_bits}U
#define LANGENT_RANS_TOTAL {total}U
#define LANGENT_RANS_LOWER {lower_bound}U
#define LANGENT_RANS_BYTE_MASK {RANS_BYTE_MASK}U

typedef struct {{
    uint32_t state;
    uint8_t *out;
    size_t cap;
    size_t pos;
    int overflow;
}} langent_rans_enc_t;

typedef struct {{
    uint32_t state;
    const uint8_t *in;
    size_t len;
    size_t pos;
}} langent_rans_dec_t;

void langent_rans_enc_init(langent_rans_enc_t *enc, uint8_t *out_buf, size_t out_cap);
int langent_rans_enc_put(langent_rans_enc_t *enc, uint16_t start, uint16_t freq);
size_t langent_rans_enc_finish(langent_rans_enc_t *enc);

void langent_rans_dec_init(langent_rans_dec_t *dec, const uint8_t *in_buf, size_t in_len);
uint16_t langent_rans_dec_get(langent_rans_dec_t *dec);
void langent_rans_dec_advance(langent_rans_dec_t *dec, uint16_t start, uint16_t freq);

void langent_build_cdf(const uint16_t freqs[256], uint32_t cdf[257]);

#endif /* LANGENT_RANS_H */
"""

    source = """#include "langent_rans.h"
#include <string.h>

static int _push_byte(langent_rans_enc_t *enc, uint8_t b) {
    if (enc->pos >= enc->cap) {
        enc->overflow = 1;
        return -1;
    }
    enc->out[enc->pos++] = b;
    return 0;
}

static void _reverse_bytes(uint8_t *buf, size_t n) {
    size_t i = 0U;
    size_t j = n > 0U ? n - 1U : 0U;
    while (i < j) {
        uint8_t tmp = buf[i];
        buf[i] = buf[j];
        buf[j] = tmp;
        ++i;
        --j;
    }
}

void langent_rans_enc_init(langent_rans_enc_t *enc, uint8_t *out_buf, size_t out_cap) {
    enc->state = LANGENT_RANS_LOWER;
    enc->out = out_buf;
    enc->cap = out_cap;
    enc->pos = 0U;
    enc->overflow = 0;
}

int langent_rans_enc_put(langent_rans_enc_t *enc, uint16_t start, uint16_t freq) {
    uint32_t x = enc->state;
    uint32_t f = (uint32_t)freq;
    uint32_t s = (uint32_t)start;
    uint32_t x_max = ((LANGENT_RANS_LOWER >> LANGENT_RANS_SCALE_BITS) << 8) * f;

    while (x >= x_max) {
        if (_push_byte(enc, (uint8_t)(x & LANGENT_RANS_BYTE_MASK)) != 0) {
            return -1;
        }
        x >>= 8;
    }

    uint32_t q = x / f;
    uint32_t r = x % f;
    enc->state = (q << LANGENT_RANS_SCALE_BITS) + r + s;
    return 0;
}

size_t langent_rans_enc_finish(langent_rans_enc_t *enc) {
    uint32_t x = enc->state;
    for (int i = 0; i < 4; ++i) {
        if (_push_byte(enc, (uint8_t)(x & LANGENT_RANS_BYTE_MASK)) != 0) {
            return 0U;
        }
        x >>= 8;
    }
    _reverse_bytes(enc->out, enc->pos);
    return enc->pos;
}

void langent_rans_dec_init(langent_rans_dec_t *dec, const uint8_t *in_buf, size_t in_len) {
    dec->in = in_buf;
    dec->len = in_len;
    dec->pos = 0U;
    uint32_t x = 0U;
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (dec->pos < dec->len) ? dec->in[dec->pos++] : 0U;
        x = (x << 8) | (uint32_t)b;
    }
    dec->state = x;
}

uint16_t langent_rans_dec_get(langent_rans_dec_t *dec) {
    return (uint16_t)(dec->state & (LANGENT_RANS_TOTAL - 1U));
}

void langent_rans_dec_advance(langent_rans_dec_t *dec, uint16_t start, uint16_t freq) {
    uint32_t x = dec->state;
    uint32_t mask = LANGENT_RANS_TOTAL - 1U;
    x = ((uint32_t)freq) * (x >> LANGENT_RANS_SCALE_BITS) + (x & mask) - (uint32_t)start;
    while (x < LANGENT_RANS_LOWER) {
        uint8_t b = (dec->pos < dec->len) ? dec->in[dec->pos++] : 0U;
        x = (x << 8) | (uint32_t)b;
    }
    dec->state = x;
}

void langent_build_cdf(const uint16_t freqs[256], uint32_t cdf[257]) {
    uint32_t acc = 0U;
    cdf[0] = 0U;
    for (size_t i = 0U; i < 256U; ++i) {
        acc += (uint32_t)freqs[i];
        cdf[i + 1U] = acc;
    }
}
"""
    return header, source


def export_embedded_bundle(
    output_dir: Path,
    prior_corpus: Optional[bytes] = None,
    min_count: int = 2,
    symbol_prefix: str = "LANGENT_NGRAM",
) -> List[Path]:
    """Write generated C99 n-gram table and rANS codec files into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model = (
        NGramContextModel.from_corpus(prior_corpus, min_count=min_count)
        if prior_corpus
        else NGramContextModel()
    )
    tbl_h, tbl_c = compile_ngram_c99(model, symbol_prefix=symbol_prefix)
    rans_h, rans_c = render_rans_c99()

    prefix_lc = symbol_prefix.lower()
    written = [
        (output_dir / f"{prefix_lc}_table.h", tbl_h),
        (output_dir / f"{prefix_lc}_table.c", tbl_c),
        (output_dir / "langent_rans.h", rans_h),
        (output_dir / "langent_rans.c", rans_c),
    ]
    for path, content in written:
        path.write_text(content, encoding="utf-8")
    return [p for p, _ in written]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile a pruned NGramContextModel into C99 static tables and rANS codec."
    )
    parser.add_argument("--prior-file", default=None, help="Optional corpus file for pre-warming")
    parser.add_argument("--min-count", type=int, default=2, help="Minimum count threshold (default: 2)")
    parser.add_argument("--out-dir", default="embedded", help="Output directory (default: embedded)")
    parser.add_argument("--prefix", default="LANGENT_NGRAM", help="C symbol prefix (default: LANGENT_NGRAM)")
    args = parser.parse_args(argv)

    corpus = Path(args.prior_file).read_bytes() if args.prior_file else None
    files = export_embedded_bundle(
        output_dir=Path(args.out_dir),
        prior_corpus=corpus,
        min_count=args.min_count,
        symbol_prefix=args.prefix,
    )
    for f in files:
        print(f"Wrote {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
