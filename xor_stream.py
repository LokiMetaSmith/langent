"""
xor_stream.py - XOR Stream Cipher, Environmental Divergence, and Predictive Residual Simulator.

Evaluates two contrasting stream-mapping paradigms for Langent:
  1. Legacy Uniform-Entropy XOR (One-Time Pad): Maps data over shared physical or
     PRNG noise C = M ^ E. Demonstrates 1:1 bandwidth overhead (no compression)
     and linear bit-error propagation under receiver environmental divergence.
  2. Predictive Residual Stream (Predictive Processing): Replaces random noise with
     a synchronized deterministic PredictiveModel. XORing reality against the model's
     top prediction (R = M ^ M_hat) collapses stream entropy on structured data,
     which arithmetic coding then compresses below 8 bits/byte.
"""

import math
import random
from typing import Dict, List, Optional, Tuple, Union

from protocol import (
    PredictiveModel,
    arithmetic_decode_bytes,
    arithmetic_encode_bytes,
)
from simulation import OnlineContextModel


# ---------------------------------------------------------------------------
# 1. Core Bitwise & Information-Theoretic Helpers
# ---------------------------------------------------------------------------


def compute_shannon_entropy(data: bytes) -> float:
    """
    Calculate the Shannon entropy of a byte sequence in bits per byte (0 to 8).
    """
    if not data:
        return 0.0

    counts: Dict[int, int] = {}
    for byte in data:
        counts[byte] = counts.get(byte, 0) + 1

    total = len(data)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)

    return round(entropy, 4)


def xor_bytes(data: bytes, pad: bytes) -> bytes:
    """
    Bitwise XOR two byte sequences of equal length.
    """
    if len(data) != len(pad):
        raise ValueError(f"Data length ({len(data)}) must match pad length ({len(pad)})")
    return bytes(a ^ b for a, b in zip(data, pad))


def introduce_environmental_noise(
    data: bytes,
    ber: float,
    seed: Optional[int] = None,
) -> Tuple[bytes, int]:
    """
    Simulate environmental wireless noise divergence across an entropy stream
    by randomly flipping bits with probability `ber` (Bit Error Rate).

    Returns:
        Tuple of (noisy_data, flipped_bit_count).
    """
    if ber <= 0.0:
        return data, 0
    if ber >= 1.0:
        return bytes(~b & 0xFF for b in data), len(data) * 8

    rng = random.Random(seed)
    byte_arr = bytearray(data)
    flipped_bits = 0

    for i in range(len(byte_arr)):
        byte_val = byte_arr[i]
        for bit_pos in range(8):
            if rng.random() < ber:
                byte_val ^= 1 << bit_pos
                flipped_bits += 1
        byte_arr[i] = byte_val

    return bytes(byte_arr), flipped_bits


def calculate_hamming_distance(a: bytes, b: bytes) -> int:
    """
    Calculate total bit-level Hamming distance between two byte sequences.
    """
    if len(a) != len(b):
        raise ValueError("Byte sequences must be of equal length to compute Hamming distance")

    distance = 0
    for byte_a, byte_b in zip(a, b):
        diff = byte_a ^ byte_b
        distance += bin(diff).count("1")

    return distance


# ---------------------------------------------------------------------------
# 2. Legacy Uniform-Entropy XOR (OTP) Simulation
# ---------------------------------------------------------------------------


def run_xor_simulation(
    message: bytes,
    entropy_pad: bytes,
    receiver_ber: float = 0.0,
    noise_seed: Optional[int] = None,
) -> Dict[str, Union[int, float, bool]]:
    """
    Simulate Alice encrypting a message with her copy of the entropy stream,
    and Bob attempting to decrypt it using his copy (subject to environmental divergence).
    """
    msg_len = len(message)
    if len(entropy_pad) < msg_len:
        raise ValueError(
            f"Entropy pad size ({len(entropy_pad)}) is smaller than message ({msg_len}). "
            "A One-Time Pad requires an entropy stream at least as long as the payload."
        )

    alice_pad = entropy_pad[:msg_len]

    # Alice transmits ciphertext C = M ^ E_alice
    ciphertext = xor_bytes(message, alice_pad)

    # Bob's receiver captures environmental entropy, potentially diverged by noise
    bob_pad, pad_bits_diverged = introduce_environmental_noise(
        alice_pad, ber=receiver_ber, seed=noise_seed
    )

    # Bob attempts decryption: M' = C ^ E_bob
    decrypted_message = xor_bytes(ciphertext, bob_pad)

    # Calculate metrics
    message_bit_errors = calculate_hamming_distance(message, decrypted_message)
    total_bits = msg_len * 8
    actual_ber = message_bit_errors / total_bits if total_bits > 0 else 0.0
    is_exact_match = decrypted_message == message

    return {
        "message_size": msg_len,
        "exact_match": is_exact_match,
        "message_entropy": compute_shannon_entropy(message),
        "ciphertext_entropy": compute_shannon_entropy(ciphertext),
        "pad_entropy": compute_shannon_entropy(alice_pad),
        "configured_ber": receiver_ber,
        "pad_bits_diverged": pad_bits_diverged,
        "message_bit_errors": message_bit_errors,
        "measured_ber": round(actual_ber, 6),
    }


# ---------------------------------------------------------------------------
# 3. Predictive Residual Stream (Predictive Processing Inversion)
# ---------------------------------------------------------------------------


def _argmax_symbol(model: PredictiveModel) -> int:
    """Return the highest-probability symbol predicted by `model`'s current CDF."""
    cdf = model.get_cdf()
    best_sym = 0
    best_freq = -1
    for sym in range(len(cdf) - 1):
        freq = cdf[sym + 1] - cdf[sym]
        if freq > best_freq:
            best_freq = freq
            best_sym = sym
    return best_sym


def compute_predictive_residual(
    message: bytes,
    model: Optional[PredictiveModel] = None,
) -> Tuple[bytes, bytes]:
    """
    Generate a prediction stream M_hat from `model` and compute the XOR residual
    R = M ^ M_hat. Accurate predictions yield 0x00 bytes, sharply reducing the
    empirical Shannon entropy of R on structured inputs.

    Returns:
        Tuple of (residual_bytes, predicted_bytes).
    """
    active_model = model if model is not None else OnlineContextModel()
    residual = bytearray(len(message))
    predicted = bytearray(len(message))

    for i, actual_byte in enumerate(message):
        pred_byte = _argmax_symbol(active_model)
        predicted[i] = pred_byte
        residual[i] = actual_byte ^ pred_byte
        active_model.observe(actual_byte)

    return bytes(residual), bytes(predicted)


def reconstruct_from_residual(
    residual: bytes,
    model: Optional[PredictiveModel] = None,
) -> bytes:
    """
    Losslessly reconstruct original message M from XOR residual R using an
    identically synchronized `model`: M_t = R_t ^ M_hat_t, then model.observe(M_t).
    """
    active_model = model if model is not None else OnlineContextModel()
    reconstructed = bytearray(len(residual))

    for i, res_byte in enumerate(residual):
        pred_byte = _argmax_symbol(active_model)
        actual_byte = res_byte ^ pred_byte
        reconstructed[i] = actual_byte
        active_model.observe(actual_byte)

    return bytes(reconstructed)


def run_predictive_residual_simulation(
    message: bytes,
    encoder_model: Optional[PredictiveModel] = None,
    decoder_model: Optional[PredictiveModel] = None,
    state_desync_ber: float = 0.0,
    noise_seed: Optional[int] = None,
) -> Dict[str, Union[int, float, bool]]:
    """
    Simulate predictive residual mapping + arithmetic coding between Alice and Bob.

    Contrasts directly with `run_xor_simulation`:
      - Measures how much `residual_entropy` drops below `message_entropy` when
        XORing against a shared predictor rather than uniform random noise.
      - Packs the message into an arithmetic-coded bitstream using the shared predictor.
      - Optionally injects `state_desync_ber` into the decoded residual stream to show
        how state divergence affects synchronized predictors without per-packet resets.
    """
    enc_model = encoder_model if encoder_model is not None else OnlineContextModel()
    dec_model = decoder_model if decoder_model is not None else OnlineContextModel()

    # 1. Measure raw predictive residual entropy (R = M ^ M_hat)
    enc_model.reset()
    residual, predicted = compute_predictive_residual(message, model=enc_model)
    zero_residual_bytes = sum(1 for b in residual if b == 0)

    # 2. Arithmetic-encode message using the identical predictive model
    enc_model.reset()
    compressed_stream = arithmetic_encode_bytes(message, model=enc_model)

    # 3. Decode on Bob's side
    dec_model.reset()
    decoded_message = arithmetic_decode_bytes(
        compressed_stream, decoded_length=len(message), model=dec_model
    )

    # Optional desynchronization check on residual reconstruction
    if state_desync_ber > 0.0:
        noisy_residual, _ = introduce_environmental_noise(
            residual, ber=state_desync_ber, seed=noise_seed
        )
        dec_model.reset()
        decoded_message = reconstruct_from_residual(noisy_residual, model=dec_model)

    msg_len = len(message)
    bit_errors = calculate_hamming_distance(message, decoded_message)
    total_bits = msg_len * 8
    measured_ber = (bit_errors / total_bits) if total_bits > 0 else 0.0
    bits_per_byte = (len(compressed_stream) * 8.0 / msg_len) if msg_len > 0 else 0.0

    return {
        "message_size": msg_len,
        "compressed_size": len(compressed_stream),
        "bits_per_input_byte": round(bits_per_byte, 4),
        "exact_match": decoded_message == message,
        "message_entropy": compute_shannon_entropy(message),
        "residual_entropy": compute_shannon_entropy(residual),
        "prediction_hit_rate": round(zero_residual_bytes / msg_len, 4) if msg_len > 0 else 0.0,
        "message_bit_errors": bit_errors,
        "measured_ber": round(measured_ber, 6),
    }
