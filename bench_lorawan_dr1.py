import zlib
from llm_predictor import LLMTokenPredictiveModel
from protocol import (
    CODER_RANS,
    Packet,
    fragment_payload,
    rans_encode_bytes,
    reassemble_packets,
    token_encode_bytes,
)
from simulation import NGramContextModel, benchmark_hutter_amortization

# 1. Build 256-byte structured telemetry corpus and frames
prior_lines = [
    f'{{"node":"strat-{i % 4:02d}","seq":{1000 + i},"alt_m":{24100.0 + i * 3.5:.1f},'
    f'"temp_c":{-54.2 + (i % 7) * 0.3:.1f},"batt_v":{16.4 - (i % 5) * 0.1:.1f},'
    f'"gps_fix":3,"gnss_sats":{11 + (i % 4)},"link":"915MHz","status":"NOMINAL"}}\n'.encode("utf-8")
    for i in range(48)
]
prior_corpus = b"".join(prior_lines)

frames = []
for i in range(10):
    rec_a = (
        f'{{"node":"strat-{i % 4:02d}","seq":{2000 + i * 2},"alt_m":{24500.0 + i * 2.1:.1f},'
        f'"temp_c":{-53.8 + (i % 6) * 0.2:.1f},"batt_v":16.2,"gps_fix":3,"gnss_sats":12,'
        f'"link":"915MHz","status":"NOMINAL"}}\n'
    )
    rec_b = (
        f'{{"node":"strat-{(i + 1) % 4:02d}","seq":{2001 + i * 2},"alt_m":{24510.5 + i * 2.1:.1f},'
        f'"temp_c":{-54.0 + (i % 6) * 0.2:.1f},"batt_v":16.1,"gps_fix":3,"gnss_sats":13,'
        f'"link":"915MHz","status":"NOMINAL"}}\n'
    )
    frames.append((rec_a + rec_b).encode("utf-8")[:256])

SCHEMA_PROMPT = prior_lines[0].decode("utf-8")

llm_unprimed = LLMTokenPredictiveModel(
    host="127.0.0.1",
    port=8080,
    endpoint_path="/completion",
)
llm_primed = LLMTokenPredictiveModel(
    host="127.0.0.1",
    port=8080,
    endpoint_path="/completion",
    system_prompt=SCHEMA_PROMPT,
)

# 2. Single-frame LoRaWAN DR1 (53 B MTU) breakdown with compact 2-byte header
sample = frames[0]
pruned_ngram = NGramContextModel.from_corpus(prior_corpus, min_count=2)

pruned_ngram.reset()
ngram_payload = rans_encode_bytes(sample, model=pruned_ngram)
llm_unprimed.reset()
llm_unprimed_payload = token_encode_bytes(sample, model=llm_unprimed, coder=CODER_RANS)
llm_primed.reset()
llm_primed_payload = token_encode_bytes(sample, model=llm_primed, coder=CODER_RANS)
zlib_payload = zlib.compress(sample, level=6)

rows = [
    (
        "raw",
        sample,
        fragment_payload(
            sample,
            max_payload_per_packet=53,
            use_arithmetic_coding=False,
            compact_lorawan=True,
            compress_before_fragment=True,
        ),
        None,
    ),
    (
        "zlib",
        zlib_payload,
        fragment_payload(
            zlib_payload,
            max_payload_per_packet=53,
            use_arithmetic_coding=False,
            compact_lorawan=True,
            compress_before_fragment=True,
        ),
        None,
    ),
    (
        "ngram_pruned_m2",
        ngram_payload,
        fragment_payload(
            sample,
            max_payload_per_packet=53,
            model=pruned_ngram,
            coder=CODER_RANS,
            compact_lorawan=True,
            compress_before_fragment=True,
        ),
        pruned_ngram,
    ),
    (
        "llm_subword",
        llm_unprimed_payload,
        fragment_payload(
            sample,
            max_payload_per_packet=53,
            is_token_stream=True,
            model=llm_unprimed,
            coder=CODER_RANS,
            compact_lorawan=True,
            compress_before_fragment=True,
        ),
        llm_unprimed,
    ),
    (
        "llm_subword_primed",
        llm_primed_payload,
        fragment_payload(
            sample,
            max_payload_per_packet=53,
            is_token_stream=True,
            model=llm_primed,
            coder=CODER_RANS,
            compact_lorawan=True,
            compress_before_fragment=True,
        ),
        llm_primed,
    ),
]

print("=== LoRaWAN US915 DR1 (53 B MTU, Compact 2 B Header) Single-Frame Breakdown ===")
print(f"{'Strategy':<22} {'Payload(B)':>10} {'Wire(B)':>9} {'DR1 Pkts':>10} {'RoundTrip':>11}")

for label, raw_wire, pkts, dec_model in rows:
    serialized = [p.serialize(compact=True) for p in pkts]
    total_wire = sum(len(frame) for frame in serialized)
    assert all(len(frame) <= 53 for frame in serialized), f"{label} exceeded 53 B MTU"

    expected_len = len(zlib_payload) if label == "zlib" else len(sample)
    deserialized = [
        Packet.deserialize(frame, compact=True, decoded_length=(expected_len if i == 0 else None))
        for i, frame in enumerate(serialized)
    ]
    recovered = reassemble_packets(deserialized, model=dec_model, decoded_length=expected_len)
    if label == "zlib":
        recovered = zlib.decompress(recovered)
    ok = recovered == sample
    print(f"{label:<22} {len(raw_wire):>10} {total_wire:>9} {len(pkts):>10} {str(ok):>11}")

# 3. Full 10-frame Hutter amortization at 53-byte MTU with compact_lorawan=True
report = benchmark_hutter_amortization(
    frames,
    prior_corpus=prior_corpus,
    coder=CODER_RANS,
    max_packet_size=53,
    min_count=2,
    extra_models=[
        ("llm_subword", llm_unprimed, 0),
        ("llm_subword_primed", llm_primed, 0),
    ],
    compact_lorawan=True,
)
print("\n=== 10-Frame Hutter Amortization at 53 B MTU (compact_lorawan=True) ===")
for name, m in report["strategies"].items():
    print(
        f"{name:<22} Model={m['model_footprint_bytes']:>6} B | Wire={m['final_wire_bytes']:>5} B | "
        f"Amort={m['amortized_bits_per_byte']:>7.4f} b/B | BE_zlib={m['break_even_vs_zlib']}"
    )
