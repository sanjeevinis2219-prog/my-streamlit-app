"""All contact with the Groq API lives in this module.

Design notes
------------
* Reviews are classified in small batches (default 8) to cut down on the
  number of API round-trips for a 100+ row file, while still respecting
  the "never paste the whole CSV into a prompt" constraint: each batch
  only carries the review_id and the (PII-scrubbed) review_text it needs.
* The model is asked for strict JSON. Every item in the response is
  re-validated against the exact label set and the fixed aspect
  vocabulary. Anything that fails validation is NOT patched locally --
  it is dropped back into a retry queue and re-requested, first as a
  smaller batch and then, if it still fails, one review at a time.
* A review that still cannot be resolved after the retry budget is
  surfaced to the caller as "unresolved" rather than silently assigned a
  guessed label. The UI marks these rows "Unparsed".
* True API-level failures (network, auth, rate limit) are kept separate
  from "the model's JSON didn't validate" -- they're collected and
  returned so the UI can show a specific, honest error instead of
  quietly lumping them in with ordinary retries.

Streamlit and the Groq SDK are both optional imports here, guarded with
small shims. That isn't needed for the deployed app (both are real
dependencies there, see requirements.txt) -- it exists so this module,
and the validation/batching logic in it, can be unit-tested in an
environment that doesn't have either package installed. See tests/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

try:
    import streamlit as st
except ImportError:  # pragma: no cover - exercised only in streamlit-less test runs
    class _SecretsShim(dict):
        pass

    class _StreamlitShim:
        secrets = _SecretsShim()

        @staticmethod
        def cache_resource(*_args, **_kwargs):
            def _decorator(fn):
                return fn

            return _decorator

    st = _StreamlitShim()  # type: ignore[assignment]

try:
    from groq import Groq
except ImportError:  # pragma: no cover - exercised only in groq-less test runs
    Groq = None  # get_client() is monkeypatched in tests that hit this path

SENTIMENTS = ("Positive", "Neutral", "Negative")
ASPECTS = ("price", "quality", "delivery", "packaging", "service")

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def _secret(name: str, default: Optional[str] = None) -> Optional[str]:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.getenv(name, default)


def get_model_name() -> str:
    return _secret("GROQ_MODEL", DEFAULT_MODEL)


@st.cache_resource(show_spinner=False)
def get_client():
    """Build (and cache) the Groq client from whichever of st.secrets /
    .env actually has the key. Returns None if no key is configured --
    callers turn that into a clear "not configured" message rather than
    letting the SDK raise its own, less friendly error."""
    api_key = _secret("GROQ_API_KEY")
    if not api_key or Groq is None:
        return None
    return Groq(api_key=api_key)


def load_prompt(filename: str) -> str:
    return (_PROMPT_DIR / filename).read_text(encoding="utf-8")


def _validate_item(item: Optional[dict]) -> Optional[dict]:
    """Return a cleaned copy of *item* if it exactly matches the required
    schema, otherwise None. This is the one gate every model reply has to
    pass through -- nothing downstream ever sees an out-of-vocabulary
    label."""
    if not item:
        return None
    sentiment = item.get("sentiment")
    if sentiment not in SENTIMENTS:
        return None
    aspects_out = []
    for a in item.get("aspects", []) or []:
        if not isinstance(a, dict):
            return None
        aspect = a.get("aspect")
        a_sentiment = a.get("sentiment")
        if aspect not in ASPECTS or a_sentiment not in SENTIMENTS:
            return None
        aspects_out.append({"aspect": aspect, "sentiment": a_sentiment})
    return {
        "sentiment": sentiment,
        "reason": str(item.get("reason", ""))[:200],
        "aspects": aspects_out,
    }


def _request_batch(client, model: str, rows: list[dict], prompt_version: str = "v2") -> dict:
    """Call the model once for a batch of rows. Returns {review_id: raw_item}.

    Raises whatever the SDK raises on a genuine API failure (auth,
    network, rate limit) -- the caller distinguishes that from "the JSON
    didn't parse", which is handled here and returns {} instead.
    """
    system_prompt = load_prompt("classify_system.md")
    user_template = "classify_user.md" if prompt_version == "v2" else "archive/classify_user_v1.md"
    user_prompt = load_prompt(user_template).format(
        aspect_list=", ".join(ASPECTS),
        sentiment_list=", ".join(SENTIMENTS),
        batch_json=json.dumps(rows, ensure_ascii=False),
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = response.choices[0].message.content

    try:
        data = json.loads(raw)
        results = data.get("results", [])
    except (json.JSONDecodeError, AttributeError, TypeError):
        return {}

    out = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        rid = item.get("review_id")
        if rid is None:
            continue
        out[str(rid)] = item
    return out


def classify_reviews(
    rows: list[dict],
    batch_size: int = 8,
    max_retries: int = 2,
    prompt_version: str = "v2",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[dict, list[str], list[str]]:
    """Classify a list of {"review_id": ..., "review_text": ...} dicts.

    Returns (results, unresolved_ids, api_errors):
      * results: review_id -> {sentiment, reason, aspects}
      * unresolved_ids: ids that never produced a schema-valid label,
        even after shrinking the batch size and retrying -- the caller
        marks these "Unparsed" rather than guessing.
      * api_errors: deduplicated messages from genuine API-level failures
        (as opposed to ordinary invalid-JSON retries).
    """
    client = get_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not configured (checked st.secrets and the environment).")
    model = get_model_name()

    pending = list(rows)
    results: dict[str, dict] = {}
    errors: list[str] = []
    done = 0

    for attempt in range(max_retries + 1):
        if not pending:
            break
        # Shrink the batch on each retry so one malformed review can't
        # keep knocking its whole batch back into the queue.
        size = batch_size if attempt == 0 else max(1, batch_size // (2 ** attempt))
        next_pending: list[dict] = []

        for i in range(0, len(pending), size):
            chunk = pending[i : i + size]
            try:
                raw_map = _request_batch(client, model, chunk, prompt_version)
            except Exception as exc:  # genuine API failure, not a validation failure
                errors.append(f"{type(exc).__name__}: {exc}")
                raw_map = {}

            for row in chunk:
                rid = row["review_id"]
                validated = _validate_item(raw_map.get(rid))
                if validated is not None:
                    results[rid] = validated
                    done += 1
                    if progress_callback:
                        progress_callback(done, len(rows))
                else:
                    next_pending.append(row)

        pending = next_pending

    unresolved = [row["review_id"] for row in pending]

    seen: set[str] = set()
    deduped_errors = []
    for e in errors:
        if e not in seen:
            seen.add(e)
            deduped_errors.append(e)

    return results, unresolved, deduped_errors


def summarise_complaints(product: str, negative_reviews: list[str]) -> list[str]:
    """Ask the model for the top 3 complaints among a product's negative
    reviews. *negative_reviews* must already be PII-scrubbed and already
    filtered to one product by pandas -- this function never sees the
    full dataset, only the handful of rows it actually needs."""
    if not negative_reviews:
        return []
    client = get_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not configured (checked st.secrets and the environment).")
    model = get_model_name()

    system_prompt = load_prompt("complaint_system.md")
    user_prompt = load_prompt("complaint_user.md").format(
        product=product,
        reviews_json=json.dumps(negative_reviews, ensure_ascii=False),
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = response.choices[0].message.content
    try:
        data = json.loads(raw)
        complaints = data.get("top_complaints", [])
    except (json.JSONDecodeError, AttributeError, TypeError):
        return []
    if not isinstance(complaints, list):
        return []
    return [str(c) for c in complaints][:3]
