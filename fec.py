"""
fec.py - Reed-Solomon Forward Error Correction over GF(2^8) for Langent.

Pure-Python systematic RS(n, k) block coder (primitive polynomial 0x11D, generator
roots alpha^0..alpha^(nsym-1)). Each 255-byte codeword carries `nsym` parity bytes
and can repair up to `nsym // 2` corrupted bytes at unknown positions.

At the link layer, a serialized `Packet` frame (header + payload + CRC32) is split
into blocks of `255 - nsym` data bytes, each followed by its parity. Minor RF byte
corruptions are therefore repaired *before* CRC32 validation instead of forcing the
whole packet to be dropped.
"""

from typing import List, Tuple

PRIM_POLY = 0x11D
FIELD_SIZE = 256
MAX_CODEWORD = 255


class ReedSolomonError(ValueError):
    """Raised when a codeword contains more errors than the code can repair."""


# ---------------------------------------------------------------------------
# GF(2^8) arithmetic tables
# ---------------------------------------------------------------------------

GF_EXP: List[int] = [0] * 512
GF_LOG: List[int] = [0] * FIELD_SIZE


def _init_tables() -> None:
    x = 1
    for i in range(MAX_CODEWORD):
        GF_EXP[i] = x
        GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= PRIM_POLY
    for i in range(MAX_CODEWORD, 512):
        GF_EXP[i] = GF_EXP[i - MAX_CODEWORD]


_init_tables()


def gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return GF_EXP[GF_LOG[x] + GF_LOG[y]]


def gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if x == 0:
        return 0
    return GF_EXP[(GF_LOG[x] + MAX_CODEWORD - GF_LOG[y]) % MAX_CODEWORD]


def gf_pow(x: int, power: int) -> int:
    return GF_EXP[(GF_LOG[x] * power) % MAX_CODEWORD]


def gf_inverse(x: int) -> int:
    return GF_EXP[MAX_CODEWORD - GF_LOG[x]]


def gf_poly_scale(p: List[int], x: int) -> List[int]:
    return [gf_mul(c, x) for c in p]


def gf_poly_add(p: List[int], q: List[int]) -> List[int]:
    r = [0] * max(len(p), len(q))
    for i, c in enumerate(p):
        r[i + len(r) - len(p)] = c
    for i, c in enumerate(q):
        r[i + len(r) - len(q)] ^= c
    return r


def gf_poly_mul(p: List[int], q: List[int]) -> List[int]:
    r = [0] * (len(p) + len(q) - 1)
    for j, qj in enumerate(q):
        if qj == 0:
            continue
        for i, pi in enumerate(p):
            r[i + j] ^= gf_mul(pi, qj)
    return r


def gf_poly_eval(poly: List[int], x: int) -> int:
    y = poly[0]
    for c in poly[1:]:
        y = gf_mul(y, x) ^ c
    return y


def gf_poly_div(dividend: List[int], divisor: List[int]) -> Tuple[List[int], List[int]]:
    out = list(dividend)
    for i in range(len(dividend) - (len(divisor) - 1)):
        coef = out[i]
        if coef != 0:
            for j in range(1, len(divisor)):
                if divisor[j] != 0:
                    out[i + j] ^= gf_mul(divisor[j], coef)
    sep = -(len(divisor) - 1)
    return out[:sep], out[sep:]


# ---------------------------------------------------------------------------
# Reed-Solomon block coding
# ---------------------------------------------------------------------------

_GEN_CACHE: dict = {}


def rs_generator_poly(nsym: int) -> List[int]:
    if nsym not in _GEN_CACHE:
        g = [1]
        for i in range(nsym):
            g = gf_poly_mul(g, [1, gf_pow(2, i)])
        _GEN_CACHE[nsym] = g
    return _GEN_CACHE[nsym]


def rs_encode_block(msg: bytes, nsym: int) -> bytes:
    """Systematically encode `msg` (len <= 255 - nsym), appending `nsym` parity bytes."""
    if nsym <= 0:
        return bytes(msg)
    if len(msg) + nsym > MAX_CODEWORD:
        raise ValueError(f"Block too long: {len(msg)} + {nsym} > {MAX_CODEWORD}")
    gen = rs_generator_poly(nsym)
    out = list(msg) + [0] * nsym
    for i in range(len(msg)):
        coef = out[i]
        if coef != 0:
            for j in range(1, len(gen)):
                out[i + j] ^= gf_mul(gen[j], coef)
    out[: len(msg)] = msg
    return bytes(out)


def _calc_syndromes(msg: List[int], nsym: int) -> List[int]:
    return [0] + [gf_poly_eval(msg, gf_pow(2, i)) for i in range(nsym)]


def _find_error_locator(synd: List[int], nsym: int) -> List[int]:
    """Berlekamp-Massey error locator polynomial."""
    err_loc = [1]
    old_loc = [1]
    synd_shift = len(synd) - nsym
    for i in range(nsym):
        k = i + synd_shift
        delta = synd[k]
        for j in range(1, len(err_loc)):
            delta ^= gf_mul(err_loc[-(j + 1)], synd[k - j])
        old_loc = old_loc + [0]
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = gf_poly_scale(old_loc, delta)
                old_loc = gf_poly_scale(err_loc, gf_inverse(delta))
                err_loc = new_loc
            err_loc = gf_poly_add(err_loc, gf_poly_scale(old_loc, delta))
    while err_loc and err_loc[0] == 0:
        del err_loc[0]
    if (len(err_loc) - 1) * 2 > nsym:
        raise ReedSolomonError("Too many errors to correct")
    return err_loc


def _find_errors(err_loc_rev: List[int], nmess: int) -> List[int]:
    """Chien search for error positions."""
    errs = len(err_loc_rev) - 1
    err_pos = [
        nmess - 1 - i for i in range(nmess) if gf_poly_eval(err_loc_rev, gf_pow(2, i)) == 0
    ]
    if len(err_pos) != errs:
        raise ReedSolomonError("Chien search could not locate all errors")
    return err_pos


def _correct_errata(msg: List[int], synd: List[int], err_pos: List[int]) -> List[int]:
    """Forney algorithm: compute and apply error magnitudes."""
    coef_pos = [len(msg) - 1 - p for p in err_pos]
    err_loc = [1]
    for p in coef_pos:
        err_loc = gf_poly_mul(err_loc, gf_poly_add([1], [gf_pow(2, p), 0]))

    nsym_loc = len(err_loc) - 1
    _, remainder = gf_poly_div(gf_poly_mul(synd[::-1], err_loc), [1] + [0] * (nsym_loc + 1))
    err_eval = remainder[::-1]

    x_vals = [gf_pow(2, -(MAX_CODEWORD - p)) for p in coef_pos]
    magnitudes = [0] * len(msg)
    for i, xi in enumerate(x_vals):
        xi_inv = gf_inverse(xi)
        loc_prime = 1
        for j, xj in enumerate(x_vals):
            if j != i:
                loc_prime = gf_mul(loc_prime, 1 ^ gf_mul(xi_inv, xj))
        if loc_prime == 0:
            raise ReedSolomonError("Could not compute error magnitude")
        y = gf_mul(xi, gf_poly_eval(err_eval[::-1], xi_inv))
        magnitudes[err_pos[i]] = gf_div(y, loc_prime)
    return gf_poly_add(msg, magnitudes)


def rs_decode_block(codeword: bytes, nsym: int) -> Tuple[bytes, int]:
    """
    Decode and repair a single RS codeword.

    Returns:
        (data_bytes, corrected_byte_count)

    Raises:
        ReedSolomonError if the codeword is unrecoverable.
    """
    if nsym <= 0:
        return bytes(codeword), 0
    if len(codeword) > MAX_CODEWORD or len(codeword) <= nsym:
        raise ReedSolomonError(f"Invalid codeword length {len(codeword)} for nsym={nsym}")

    msg = list(codeword)
    synd = _calc_syndromes(msg, nsym)
    if max(synd) == 0:
        return bytes(msg[:-nsym]), 0

    err_loc = _find_error_locator(synd, nsym)
    err_pos = _find_errors(err_loc[::-1], len(msg))
    msg = _correct_errata(msg, synd, err_pos)
    if max(_calc_syndromes(msg, nsym)) > 0:
        raise ReedSolomonError("Could not correct codeword")
    return bytes(msg[:-nsym]), len(err_pos)


# ---------------------------------------------------------------------------
# Frame-level helpers
# ---------------------------------------------------------------------------


def fec_encode_frame(frame: bytes, nsym: int) -> bytes:
    """Interleave RS parity into a frame in blocks of `255 - nsym` data bytes."""
    if nsym <= 0:
        return bytes(frame)
    if nsym >= MAX_CODEWORD - 1:
        raise ValueError("nsym must be < 254")
    k = MAX_CODEWORD - nsym
    out = bytearray()
    for start in range(0, len(frame), k):
        out.extend(rs_encode_block(frame[start : start + k], nsym))
    return bytes(out)


def fec_decode_frame(data: bytes, nsym: int) -> Tuple[bytes, int]:
    """
    Strip and apply RS parity from an FEC-encoded frame.

    Returns:
        (repaired_frame, total_corrected_bytes)

    Raises:
        ReedSolomonError if any block is unrecoverable or the length is malformed.
    """
    if nsym <= 0:
        return bytes(data), 0
    remainder = len(data) % MAX_CODEWORD
    if remainder != 0 and remainder <= nsym:
        raise ReedSolomonError(f"Malformed FEC frame length {len(data)}")
    out = bytearray()
    corrected = 0
    for start in range(0, len(data), MAX_CODEWORD):
        block, n_fixed = rs_decode_block(data[start : start + MAX_CODEWORD], nsym)
        out.extend(block)
        corrected += n_fixed
    return bytes(out), corrected


def fec_overhead_bytes(frame_len: int, nsym: int) -> int:
    """Number of parity bytes added to a frame of `frame_len` bytes."""
    if nsym <= 0 or frame_len == 0:
        return 0
    k = MAX_CODEWORD - nsym
    return ((frame_len + k - 1) // k) * nsym
