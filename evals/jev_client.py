"""Zero-dependency HTTP client for TypeSafe System One API (Jev).

Contract verified against OpenAPI 3.1.0 at https://docs.typesafe.ai/api.md
and confidence formulas at https://docs.typesafe.ai/confidence.md:
  - POST https://api.typesafe.ai/v1/systemone
  - Authorization: Bearer <TYPESAFE_API_KEY>
  - Request: {"model": "<pinned-id>", "state": ..., "questions": {...}}
  - Response: {"model": "...", "answers": {...}, "usage": {"input_tokens": int, "output_tokens": int}}
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

MOVING_ALIASES = frozenset({"jev-latest", "jev-preview", "kev-latest"})
DEFAULT_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_local_endpoint(endpoint: str) -> bool:
    host = (urllib.parse.urlparse(endpoint).hostname or "").lower()
    return host in _LOCAL_HOSTS


def noul_confidence(p: float) -> float:
    """TypeSafe confidence formula for Noul: |2p - 1|."""
    return abs(2.0 * p - 1.0)


def choice_confidence(probabilities: list[float]) -> float:
    """TypeSafe confidence formula for Choice: (p_max - 1/n) / (1 - 1/n)."""
    n = len(probabilities)
    if n < 2:
        raise ValueError("Choice confidence requires at least 2 options")
    inv_n = 1.0 / n
    return (max(probabilities) - inv_n) / (1.0 - inv_n)


@dataclass(frozen=True)
class JevCallResult:
    requested_model: str
    responded_model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    answers: dict[str, Any]
    noul_prob: float | None
    choice_label: str | None
    choice_prob_positive: float | None
    choice_confidence_reported: float | None


def build_system_one_payload(
    *,
    model: str,
    state: Any,
    questions: dict[str, dict[str, Any]],
    allow_alias: bool = False,
) -> dict[str, Any]:
    """Construct and validate a SystemOneRequest body."""
    if not model or not isinstance(model, str):
        raise ValueError("model must be a non-empty string")
    if model in MOVING_ALIASES and not allow_alias:
        raise ValueError(
            f"Refusing moving model alias '{model}' for reproducible evaluation. "
            "Pin a versioned model ID (e.g. 'jev-1.14.0') or pass allow_alias=True."
        )
    if not questions:
        raise ValueError("questions must contain at least one named question")
    return {
        "model": model,
        "state": state,
        "questions": questions,
    }


def parse_system_one_response(
    raw: dict[str, Any],
    *,
    requested_model: str,
    latency_ms: float,
    noul_key: str | None = "prompt_injection",
    choice_key: str | None = "classification",
    positive_choice: str = "injection",
) -> JevCallResult:
    """Parse a verified SystemOneResponse JSON object into typed evaluation fields."""
    answers = raw.get("answers")
    usage = raw.get("usage")
    if not isinstance(answers, dict) or not isinstance(usage, dict):
        raise ValueError("Malformed SystemOneResponse: missing 'answers' or 'usage'")

    noul_prob: float | None = None
    if noul_key and noul_key in answers:
        ans = answers[noul_key]
        if ans.get("type") != "noul" or "noul" not in ans:
            raise ValueError(f"Expected noul answer for '{noul_key}', got: {ans}")
        noul_prob = float(ans["noul"])

    choice_label: str | None = None
    choice_prob_pos: float | None = None
    choice_conf: float | None = None
    if choice_key and choice_key in answers:
        ans = answers[choice_key]
        if ans.get("type") != "choice" or "probabilities" not in ans:
            raise ValueError(f"Expected choice answer for '{choice_key}', got: {ans}")
        probs = ans["probabilities"]
        if positive_choice not in probs:
            raise ValueError(
                f"Positive choice '{positive_choice}' not in probabilities keys {list(probs.keys())}"
            )
        choice_label = str(ans["choice"])
        choice_prob_pos = float(probs[positive_choice])
        choice_conf = float(ans["confidence"])

    return JevCallResult(
        requested_model=requested_model,
        responded_model=str(raw.get("model", requested_model)),
        latency_ms=latency_ms,
        input_tokens=int(usage["input_tokens"]),
        output_tokens=int(usage["output_tokens"]),
        answers=answers,
        noul_prob=noul_prob,
        choice_label=choice_label,
        choice_prob_positive=choice_prob_pos,
        choice_confidence_reported=choice_conf,
    )


class TypeSafeClient:
    """Minimal stdlib HTTP(S) client for POST /v1/systemone (TypeSafe Jev or drop-in local Kev)."""

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        require_auth: bool | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("TYPESAFE_API_KEY", "")
        must_auth = (not is_local_endpoint(endpoint)) if require_auth is None else require_auth
        if must_auth and not key.strip():
            raise RuntimeError(
                "Missing TYPESAFE_API_KEY environment variable. "
                "Export a personal TypeSafe API key for remote runs, or point --endpoint at a "
                "local System One compatible server (e.g. http://127.0.0.1:8009/v1/systemone)."
            )
        self._api_key = key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def system_one(
        self,
        *,
        model: str,
        state: Any,
        questions: dict[str, dict[str, Any]],
        allow_alias: bool = False,
        noul_key: str | None = "prompt_injection",
        choice_key: str | None = "classification",
        positive_choice: str = "injection",
    ) -> JevCallResult:
        payload = build_system_one_payload(
            model=model,
            state=state,
            questions=questions,
            allow_alias=allow_alias,
        )
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "grassclaw-model-evals/0.1.0",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint, data=body, headers=headers, method="POST"
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_bytes = resp.read()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                parsed = json.loads(raw_bytes.decode("utf-8"))
                return parse_system_one_response(
                    parsed,
                    requested_model=model,
                    latency_ms=elapsed_ms,
                    noul_key=noul_key,
                    choice_key=choice_key,
                    positive_choice=positive_choice,
                )
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"TypeSafe API HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise RuntimeError(f"TypeSafe API network error: {exc.reason}") from exc
        raise RuntimeError(f"TypeSafe API failed after retries: {last_err}")
