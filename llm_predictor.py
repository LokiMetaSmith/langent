"""
llm_predictor.py - Network-Port LLM PredictiveModel & TokenPredictiveModel Adapter for Langent.

Connects to a local or remote LLM server over an HTTP network port (supporting
OpenAI-compatible `/v1/completions` and `llama.cpp` `/completion` endpoints)
and converts next-token logprobs into deterministic, bit-exact 16-bit integer
CDFs—either byte-by-byte (`LLMPredictiveModel`) or as variable-length subword BPE
tokens (`LLMTokenPredictiveModel` with `FLAG_TOKEN_STREAM`).

Includes `llama.cpp` KV-cache slot pinning (`LlamaCppSlotConfig`, `KVCacheSlotManager`)
and proof/ACK-synchronized rolling context carryover (`AckSynchronizedContextModel`).
"""

from dataclasses import dataclass
import json
import math
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from protocol import (
    BasePredictiveModel,
    ContextCarryoverSession,
    DEFAULT_MAX_TOTAL,
    DEFAULT_VOCAB_SIZE,
    MAX_FREQ,
    PredictiveModel,
)

DEFAULT_LLM_HOST = "127.0.0.1"
DEFAULT_LLM_PORT = 8080
DEFAULT_TOP_LOGPROBS = 64
DEFAULT_CONTEXT_WINDOW = 512
DEFAULT_TIMEOUT_SEC = 60.0

# Fixed-point integer approximation of 2^(-x / 1024) scaled by 2^16 for x in [0, 1023]
# Used to convert quantized log-probabilities into integer frequencies without float drift.
_LN2_MILLINATS = 710  # round(ln(2) * 1024)
_EXP2_FRAC_LUT: List[int] = [
    round((1 << 16) * (2.0 ** (-i / 1024.0))) for i in range(1024)
]


@dataclass
class LlamaCppSlotConfig:
    """Configuration for pinning LLM requests to a specific `llama.cpp` KV-cache slot."""

    slot_id: int = 0
    cache_prompt: bool = True
    slots_base_url: Optional[str] = None
    request_timeout_s: float = 5.0


class KVCacheSlotManager:
    """
    Pins completion payloads to a dedicated `llama.cpp` KV-cache slot (`id_slot`,
    `cache_prompt`) and invalidates/erases slot state on hard context resets.
    """

    def __init__(self, config: Optional[LlamaCppSlotConfig] = None) -> None:
        self.config = config or LlamaCppSlotConfig()
        self.pinned_prefix_hash: Optional[int] = None
        self.erase_count: int = 0

    def apply_slot_params(
        self, payload: Dict[str, Any], prefix_bytes: bytes = b""
    ) -> Dict[str, Any]:
        """Inject `id_slot` and `cache_prompt` into a completion request payload."""
        enriched = dict(payload)
        enriched["id_slot"] = self.config.slot_id
        enriched["cache_prompt"] = self.config.cache_prompt
        if prefix_bytes:
            self.pinned_prefix_hash = hash(prefix_bytes)
        return enriched

    def erase_slot(self) -> bool:
        """
        Clear local slot prefix state and optionally send
        `POST /slots/{id_slot}?action=erase` when `slots_base_url` is configured.
        """
        self.pinned_prefix_hash = None
        self.erase_count += 1
        if not self.config.slots_base_url:
            return True

        url = (
            f"{self.config.slots_base_url.rstrip('/')}"
            f"/slots/{self.config.slot_id}?action=erase"
        )
        req = urllib.request.Request(url=url, data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except (urllib.error.URLError, TimeoutError, OSError):
            return False


class _LLMSlotAndCarryoverMixin:
    """Shared KV-cache slot pinning and proof/ACK carryover helpers for LLM predictors."""

    def _init_slot_and_carryover(
        self,
        slot_manager: Optional[KVCacheSlotManager] = None,
        slot_config: Optional[LlamaCppSlotConfig] = None,
        carryover_session: Optional[ContextCarryoverSession] = None,
        max_context_bytes: int = 4096,
        strict_inorder: bool = False,
    ) -> None:
        self.slot_manager = slot_manager or KVCacheSlotManager(slot_config)
        self.carryover_session = carryover_session or ContextCarryoverSession(
            max_context_bytes=max_context_bytes,
            encoder_model=self,  # type: ignore[arg-type]
            decoder_model=self,  # type: ignore[arg-type]
            strict_inorder=strict_inorder,
        )
        self._staged_bytes = bytearray()

    def _pin_completion_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.slot_manager.apply_slot_params(
            payload,
            prefix_bytes=self.carryover_session.committed_context,
        )

    def _record_staged_byte(self, symbol: int) -> None:
        self._staged_bytes.append(symbol & 0xFF)

    def _record_staged_bytes(self, data: bytes) -> None:
        self._staged_bytes.extend(data)

    def stage_packet(self, seq_num: int, plaintext_bytes: Optional[bytes] = None) -> bytes:
        """Stage outbound plaintext bytes for `seq_num` until proof/ACK confirmation."""
        chunk = bytes(self._staged_bytes) if plaintext_bytes is None else bytes(plaintext_bytes)
        self._staged_bytes.clear()
        self.carryover_session.stage_transmission(seq_num, chunk)
        return chunk

    def on_ack(self, seq_num: int, confirmed_bytes: Optional[bytes] = None) -> bytes:
        """Commit `seq_num` carryover bytes upon proof/ACK confirmation."""
        return self.carryover_session.confirm_ack(seq_num, confirmed_bytes=confirmed_bytes)

    def on_nack(
        self,
        seq_num: Optional[int] = None,
        clear_history: bool = False,
        erase_slot: bool = False,
    ) -> bytes:
        """Discard unconfirmed bytes and optionally erase the pinned llama.cpp KV slot."""
        snapshot = self.carryover_session.reject_or_reset(
            seq_num=seq_num,
            clear_history=clear_history,
        )
        if erase_slot:
            self.slot_manager.erase_slot()
        return snapshot


class AckSynchronizedContextModel:
    """
    Wraps a byte-level `PredictiveModel` with proof/ACK-synchronized rolling context
    carryover and `KVCacheSlotManager` slot pinning.
    """

    def __init__(
        self,
        base_model: PredictiveModel,
        session: Optional[ContextCarryoverSession] = None,
        slot_manager: Optional[KVCacheSlotManager] = None,
        max_context_bytes: int = 4096,
        strict_inorder: bool = False,
    ) -> None:
        self._base_model = base_model
        self.slot_manager = slot_manager or KVCacheSlotManager()
        self.session = session or ContextCarryoverSession(
            max_context_bytes=max_context_bytes,
            encoder_model=base_model,
            decoder_model=base_model,
            strict_inorder=strict_inorder,
        )
        self._staged_buffer = bytearray()

    @property
    def vocab_size(self) -> int:
        return self._base_model.vocab_size

    def get_cdf(self) -> Sequence[int]:
        return self._base_model.get_cdf()

    def observe(self, symbol: int) -> None:
        self._staged_buffer.append(symbol & 0xFF)
        self._base_model.observe(symbol)

    def observe_bytes(self, data: bytes) -> None:
        self._staged_buffer.extend(data)
        if hasattr(self._base_model, "observe_bytes"):
            self._base_model.observe_bytes(data)  # type: ignore[attr-defined]
            return
        for b in data:
            self._base_model.observe(b)

    def stage_packet(self, seq_num: int, plaintext_bytes: Optional[bytes] = None) -> bytes:
        """Stage outbound plaintext for `seq_num` until proof/ACK arrives."""
        chunk = bytes(self._staged_buffer) if plaintext_bytes is None else bytes(plaintext_bytes)
        self._staged_buffer.clear()
        self.session.stage_transmission(seq_num, chunk)
        return chunk

    def build_completion_request(self, base_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Attach pinned KV-cache slot parameters and committed rolling context."""
        return self.slot_manager.apply_slot_params(
            base_payload,
            prefix_bytes=self.session.committed_context,
        )

    def on_ack(self, seq_num: int, confirmed_bytes: Optional[bytes] = None) -> bytes:
        """Commit rolling context carryover upon receiving proof/ACK for `seq_num`."""
        return self.session.confirm_ack(seq_num, confirmed_bytes=confirmed_bytes)

    def on_nack(
        self,
        seq_num: Optional[int] = None,
        clear_history: bool = False,
        erase_slot: bool = False,
    ) -> bytes:
        """Roll back un-ACKed context and optionally erase the pinned llama.cpp slot."""
        snapshot = self.session.reject_or_reset(seq_num=seq_num, clear_history=clear_history)
        if erase_slot:
            self.slot_manager.erase_slot()
        return snapshot

    def reset(self) -> None:
        self._staged_buffer.clear()
        self._base_model.reset()


def _fixed_exp_neg_millinats(delta_millinats: int) -> int:
    """
    Pure-integer approximation of round(65536 * exp(-delta_millinats / 1024)).
    Guaranteed bit-exact across CPU/GPU platforms.
    """
    if delta_millinats <= 0:
        return 1 << 16
    scaled_bits = (delta_millinats << 10) // _LN2_MILLINATS
    whole_shifts = scaled_bits >> 10
    if whole_shifts >= 16:
        return 1
    frac = scaled_bits & 1023
    return max(1, _EXP2_FRAC_LUT[frac] >> whole_shifts)


def _token_str_to_bytes(tok_str: str) -> bytes:
    """Decode a latin-1 byte-mapped token string back into raw bytes (falling back to UTF-8)."""
    try:
        return tok_str.encode("latin-1")
    except UnicodeEncodeError:
        return tok_str.encode("utf-8")


def quantize_logprobs_to_freqs(
    byte_logprobs: Dict[int, float],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    max_total: int = MAX_FREQ,
) -> List[int]:
    """
    Convert sparse next-byte log-probabilities into a strictly positive integer
    frequency list of length `vocab_size` whose sum is <= `max_total`.
    """
    freqs = [1] * vocab_size
    if not byte_logprobs:
        return freqs

    quantized: Dict[int, int] = {}
    for sym, lp in byte_logprobs.items():
        if 0 <= sym < vocab_size:
            quantized[sym] = int(round(lp * 1024.0))

    if not quantized:
        return freqs

    max_lp = max(quantized.values())
    raw_weights: Dict[int, int] = {
        sym: _fixed_exp_neg_millinats(max_lp - lp_q) for sym, lp_q in quantized.items()
    }

    unseen_count = vocab_size - len(raw_weights)
    budget = max_total - unseen_count
    weight_sum = sum(raw_weights.values())

    if budget > len(raw_weights) and weight_sum > 0:
        for sym, w in raw_weights.items():
            scaled = (w * budget) // weight_sum
            freqs[sym] = max(1, scaled)

    return freqs


def quantize_token_logprobs(
    token_logprobs: Dict[str, float],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    max_total: int = MAX_FREQ,
) -> Tuple[List[bytes], List[int]]:
    """
    Build a deterministic `(tokens, freqs)` table combining top-K multi-byte subwords
    with a complete 256-byte single-byte lossless fallback alphabet.

    Candidates are sorted deterministically by `(-quantized_millinats, token_bytes)`
    so identical logprobs produce bit-exact identical symbol indices across hosts.
    """
    quantized_subwords: Dict[bytes, int] = {}
    for tok_str, lp in token_logprobs.items():
        tok_bytes = _token_str_to_bytes(tok_str)
        if not tok_bytes:
            continue
        lp_q = int(round(lp * 1024.0))
        if tok_bytes not in quantized_subwords or lp_q > quantized_subwords[tok_bytes]:
            quantized_subwords[tok_bytes] = lp_q

    ordered_subwords = sorted(
        quantized_subwords.items(), key=lambda item: (-item[1], item[0])
    )

    tokens: List[bytes] = []
    raw_weights: List[int] = []
    seen = set()

    if ordered_subwords:
        max_lp = ordered_subwords[0][1]
        for tok_bytes, lp_q in ordered_subwords:
            tokens.append(tok_bytes)
            raw_weights.append(_fixed_exp_neg_millinats(max_lp - lp_q))
            seen.add(tok_bytes)

    fallback_count = 0
    for b in range(vocab_size):
        single = bytes([b])
        if single not in seen:
            tokens.append(single)
            raw_weights.append(0)
            fallback_count += 1

    num_subwords = len(ordered_subwords)
    budget = max_total - fallback_count
    weight_sum = sum(raw_weights[:num_subwords])

    freqs: List[int] = [1] * len(tokens)
    if num_subwords > 0 and budget > num_subwords and weight_sum > 0:
        for i in range(num_subwords):
            freqs[i] = max(1, (raw_weights[i] * budget) // weight_sum)

    return tokens, freqs


def _split_utf8_prefix(history: bytes) -> Tuple[str, bytes]:
    """
    Split `history` into (valid_utf8_text, trailing_incomplete_utf8_bytes) so
    multi-byte UTF-8 characters can be predicted byte-by-byte from subword tokens.
    """
    if not history:
        return "", b""

    max_tail = min(3, len(history))
    for tail_len in range(max_tail + 1):
        prefix = history[:-tail_len] if tail_len > 0 else history
        tail = history[-tail_len:] if tail_len > 0 else b""
        try:
            return prefix.decode("utf-8"), tail
        except UnicodeDecodeError:
            continue

    return history.decode("latin-1"), b""


class NetworkLogitClient:
    """
    Lightweight HTTP client querying a local or remote LLM server port for
    next-token logprobs. Supports OpenAI-compatible `/v1/completions` and
    `llama.cpp` `/completion` JSON schemas with KV-cache slot pinning.
    """

    def __init__(
        self,
        host: str = DEFAULT_LLM_HOST,
        port: int = DEFAULT_LLM_PORT,
        model_name: str = "local-model",
        top_k: int = DEFAULT_TOP_LOGPROBS,
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        endpoint_path: str = "/v1/completions",
        slot_manager: Optional[KVCacheSlotManager] = None,
        slot_config: Optional[LlamaCppSlotConfig] = None,
    ):
        self.host = host
        self.port = port
        self.model_name = model_name
        self.top_k = top_k
        self.api_key = api_key
        self.timeout = timeout
        self.endpoint_path = (
            endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
        )
        self.slot_manager = slot_manager or KVCacheSlotManager(slot_config)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}{self.endpoint_path}"

    def _resolve_model_name(self) -> str:
        """Auto-discover the first non-empty loaded model ID from /v1/models."""
        if self.model_name and self.model_name != "local-model":
            return self.model_name
        models_url = f"http://{self.host}:{self.port}/v1/models"
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            candidates = []
            if isinstance(body.get("data"), list):
                candidates.extend(body["data"])
            if isinstance(body.get("models"), list):
                candidates.extend(body["models"])
            for entry in candidates:
                if not isinstance(entry, dict):
                    continue
                for key in ("id", "name", "model"):
                    val = entry.get(key)
                    if isinstance(val, str) and val.strip():
                        self.model_name = val.strip()
                        return self.model_name
        except Exception:
            pass
        self.model_name = "local-model"
        return self.model_name

    def fetch_top_token_logprobs(self, prompt: str) -> Dict[str, float]:
        """
        Query the configured host:port for top-K next-token log-probabilities.
        Returns a mapping of `{latin1_byte_mapped_token: logprob}`.
        """
        if not prompt:
            return {}

        resolved_model = self._resolve_model_name()

        if self.endpoint_path == "/completion":
            payload: Dict[str, Any] = {
                "model": resolved_model,
                "prompt": prompt,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": self.top_k,
                "cache_prompt": True,
            }
        else:
            payload = {
                "model": resolved_model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": self.top_k,
            }

        payload = self.slot_manager.apply_slot_params(
            payload, prefix_bytes=prompt.encode("utf-8", errors="replace")
        )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_detail = exc.read().decode("utf-8", errors="replace").strip()
            raise ConnectionError(
                f"Failed to query LLM logit endpoint at {self.url}: {exc} ({err_detail})"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Failed to query LLM logit endpoint at {self.url}: {exc}"
            ) from exc

        return self._parse_response(body)

    @staticmethod
    def _extract_entries(entries: list) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_bytes = entry.get("bytes")
            if (
                isinstance(raw_bytes, list)
                and all(isinstance(b, int) and 0 <= b <= 255 for b in raw_bytes)
            ):
                tok = bytes(raw_bytes).decode("latin-1")
            else:
                raw_tok = entry.get("token") if "token" in entry else entry.get("tok_str")
                if raw_tok is None:
                    continue
                tok = str(raw_tok).encode("utf-8").decode("latin-1")

            if "logprob" in entry:
                out[tok] = float(entry["logprob"])
            elif "prob" in entry and entry["prob"] > 0:
                out[tok] = math.log(float(entry["prob"]))
        return out

    @classmethod
    def _parse_response(cls, body: dict) -> Dict[str, float]:
        choices = body.get("choices")
        if choices and isinstance(choices, list) and isinstance(choices[0], dict):
            logprobs_obj = choices[0].get("logprobs") or {}
            content_list = logprobs_obj.get("content")
            if (
                content_list
                and isinstance(content_list, list)
                and isinstance(content_list[0], dict)
            ):
                parsed = cls._extract_entries(content_list[0].get("top_logprobs") or [])
                if parsed:
                    return parsed
            top_list = logprobs_obj.get("top_logprobs")
            if top_list and isinstance(top_list, list) and isinstance(top_list[0], dict):
                return {
                    str(tok).encode("utf-8").decode("latin-1"): float(lp)
                    for tok, lp in top_list[0].items()
                }

        comp_probs = body.get("completion_probabilities")
        if comp_probs and isinstance(comp_probs, list) and isinstance(comp_probs[0], dict):
            entries = (
                comp_probs[0].get("top_logprobs") or comp_probs[0].get("probs") or []
            )
            return cls._extract_entries(entries)

        return {}


class LLMPredictiveModel(BasePredictiveModel, _LLMSlotAndCarryoverMixin):
    """
    Deterministic byte-level `PredictiveModel` backed by a local or remote LLM
    server listening on `host:port`, with KV-cache slot pinning and ACK-gated
    rolling context carryover.
    """

    def __init__(
        self,
        host: str = DEFAULT_LLM_HOST,
        port: int = DEFAULT_LLM_PORT,
        model_name: str = "local-model",
        top_k: int = DEFAULT_TOP_LOGPROBS,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        endpoint_path: str = "/v1/completions",
        system_prompt: str = "",
        footprint_bytes: int = 0,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_total: int = MAX_FREQ,
        client: Optional[NetworkLogitClient] = None,
        slot_manager: Optional[KVCacheSlotManager] = None,
        slot_config: Optional[LlamaCppSlotConfig] = None,
        carryover_session: Optional[ContextCarryoverSession] = None,
        max_context_bytes: int = 4096,
        strict_inorder: bool = False,
    ):
        super().__init__(
            vocab_size=vocab_size,
            step_weight=1,
            max_total=min(max_total, MAX_FREQ),
        )
        self._max_total = min(max_total, MAX_FREQ)
        self._context_window = max(1, context_window)
        self._system_prompt = system_prompt
        self._footprint_bytes = footprint_bytes
        self._history = bytearray()
        self._cdf_cache: Dict[bytes, List[int]] = {}
        self._init_slot_and_carryover(
            slot_manager=slot_manager,
            slot_config=slot_config,
            carryover_session=carryover_session,
            max_context_bytes=max_context_bytes,
            strict_inorder=strict_inorder,
        )
        self.client = client or NetworkLogitClient(
            host=host,
            port=port,
            model_name=model_name,
            top_k=top_k,
            api_key=api_key,
            timeout=timeout,
            endpoint_path=endpoint_path,
            slot_manager=self.slot_manager,
        )

    def model_footprint_bytes(self) -> int:
        return self._footprint_bytes

    def _project_tokens_to_byte_logprobs(
        self, token_logprobs: Dict[str, float], utf8_tail: bytes
    ) -> Dict[int, float]:
        """
        Project subword token logprobs onto the next single byte (`0..255`),
        matching any in-progress multi-byte UTF-8 sequence (`utf8_tail`).
        """
        byte_lps: Dict[int, float] = {}
        tail_len = len(utf8_tail)

        for tok_str, lp in token_logprobs.items():
            tok_bytes = _token_str_to_bytes(tok_str)
            if len(tok_bytes) <= tail_len:
                continue
            if tail_len > 0 and not tok_bytes.startswith(utf8_tail):
                continue
            next_byte = tok_bytes[tail_len]
            if next_byte not in byte_lps or lp > byte_lps[next_byte]:
                byte_lps[next_byte] = lp

        return byte_lps

    def get_cdf(self) -> List[int]:
        ctx_key = bytes(self._history[-self._context_window :])
        cached = self._cdf_cache.get(ctx_key)
        if cached is not None:
            return cached

        prompt_body, utf8_tail = _split_utf8_prefix(ctx_key)
        full_prompt = f"{self._system_prompt}{prompt_body}"
        token_logprobs = self.client.fetch_top_token_logprobs(full_prompt)
        byte_logprobs = self._project_tokens_to_byte_logprobs(token_logprobs, utf8_tail)
        freqs = quantize_logprobs_to_freqs(
            byte_logprobs, vocab_size=self._vocab_size, max_total=self._max_total
        )
        cdf = self._freqs_to_cdf(freqs)

        if len(self._cdf_cache) >= 4096:
            self._cdf_cache.clear()
        self._cdf_cache[ctx_key] = cdf
        return cdf

    def observe(self, symbol: int) -> None:
        self._record_staged_byte(symbol)
        self._history.append(symbol)
        if len(self._history) > self._context_window:
            del self._history[0]

    def reset(self) -> None:
        self._staged_bytes.clear()
        self._history.clear()
        self._cdf_cache.clear()

class LLMTokenPredictiveModel(BasePredictiveModel, _LLMSlotAndCarryoverMixin):
    """
    Subword BPE token-level `TokenPredictiveModel` backed by a local or remote LLM
    network port (`FLAG_TOKEN_STREAM`), with KV-cache slot pinning and ACK-gated
    rolling context carryover.
    """

    def __init__(
        self,
        host: str = DEFAULT_LLM_HOST,
        port: int = DEFAULT_LLM_PORT,
        model_name: str = "local-model",
        top_k: int = DEFAULT_TOP_LOGPROBS,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        endpoint_path: str = "/v1/completions",
        system_prompt: str = "",
        footprint_bytes: int = 0,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_total: int = MAX_FREQ,
        client: Optional[NetworkLogitClient] = None,
        slot_manager: Optional[KVCacheSlotManager] = None,
        slot_config: Optional[LlamaCppSlotConfig] = None,
        carryover_session: Optional[ContextCarryoverSession] = None,
        max_context_bytes: int = 4096,
        strict_inorder: bool = False,
    ):
        super().__init__(
            vocab_size=vocab_size,
            step_weight=1,
            max_total=min(max_total, MAX_FREQ),
        )
        self._max_total = min(max_total, MAX_FREQ)
        self._context_window = max(1, context_window)
        self._system_prompt = system_prompt
        self._footprint_bytes = footprint_bytes
        self._history = bytearray()
        self._table_cache: Dict[bytes, Tuple[List[bytes], List[int]]] = {}
        self._init_slot_and_carryover(
            slot_manager=slot_manager,
            slot_config=slot_config,
            carryover_session=carryover_session,
            max_context_bytes=max_context_bytes,
            strict_inorder=strict_inorder,
        )
        self.client = client or NetworkLogitClient(
            host=host,
            port=port,
            model_name=model_name,
            top_k=top_k,
            api_key=api_key,
            timeout=timeout,
            endpoint_path=endpoint_path,
            slot_manager=self.slot_manager,
        )

    def model_footprint_bytes(self) -> int:
        return self._footprint_bytes

    def get_token_table(self) -> Tuple[List[bytes], List[int]]:
        ctx_key = bytes(self._history[-self._context_window :])
        cached = self._table_cache.get(ctx_key)
        if cached is not None:
            return cached

        prompt_body, _ = _split_utf8_prefix(ctx_key)
        full_prompt = f"{self._system_prompt}{prompt_body}"
        token_logprobs = self.client.fetch_top_token_logprobs(full_prompt)
        tokens, freqs = quantize_token_logprobs(
            token_logprobs, vocab_size=self._vocab_size, max_total=self._max_total
        )

        cdf = [0] * (len(freqs) + 1)
        running = 0
        for i, f in enumerate(freqs):
            running += f
            cdf[i + 1] = running

        if len(self._table_cache) >= 4096:
            self._table_cache.clear()
        result = (tokens, cdf)
        self._table_cache[ctx_key] = result
        return result

    def get_cdf(self) -> List[int]:
        _, cdf = self.get_token_table()
        return cdf

    def observe(self, symbol: int) -> None:
        self._record_staged_byte(symbol)
        self._history.append(symbol)
        if len(self._history) > self._context_window:
            del self._history[0]

    def observe_bytes(self, token_bytes: bytes) -> None:
        self._record_staged_bytes(token_bytes)
        self._history.extend(token_bytes)
        if len(self._history) > self._context_window:
            del self._history[: len(self._history) - self._context_window]

    def reset(self) -> None:
        self._staged_bytes.clear()
        self._history.clear()
        self._table_cache.clear()
