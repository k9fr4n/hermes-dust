"""Disk cache of the last live Dust model catalog (stdlib only).

The picker serves the workspace's live catalog, but a failed fetch falls back
to the hardcoded ``FALLBACK_MODELS`` — ids that go stale as Dust evolves, and
a stale pick dies later with HTTP 400 ``model_disabled``. This cache keeps the
last successfully fetched id list on disk so a failed fetch re-serves fresh-ish
ids instead; the hardcoded list remains only for the never-fetched (pre-login)
case. It also backs the send-time check that rejects a stale selection with a
clear error instead of a Dust 400.
"""

from __future__ import annotations

import json
import os
import time

CACHE_FILENAME = "dust_models_cache.json"

# A cached catalog older than this never blocks a send: the workspace may have
# gained models since, and the server (via the model_disabled translation in
# ``http.dust_json``) stays the source of truth. Freshness only gates the
# client-side refusal, never the picker fallback.
MAX_AGE_S = 24 * 3600


def cache_path(home: str | None = None) -> str:
    """Where the cached id list lives (honours ``HERMES_HOME``)."""
    base = home or os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes")
    return os.path.join(base, CACHE_FILENAME)


def save_cached_models(model_ids: list[str], home: str | None = None) -> bool:
    """Persist a live id list; False when there is nothing worth keeping."""
    ids = [m for m in model_ids if isinstance(m, str) and m]
    if not ids:
        return False
    try:
        with open(cache_path(home), "w", encoding="utf-8") as handle:
            json.dump({"at": time.time(), "models": sorted(set(ids))}, handle)
    except Exception:
        return False
    return True


def load_cached_models(
    home: str | None = None, max_age_s: float | None = MAX_AGE_S
) -> tuple[list[str], float] | None:
    """Return ``(ids, fetched_at)`` or None when absent, corrupt or too old."""
    try:
        with open(cache_path(home), encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    models = payload.get("models")
    at = payload.get("at")
    if not isinstance(models, list) or not isinstance(at, (int, float)):
        return None
    ids = sorted({m for m in models if isinstance(m, str) and m})
    if not ids:
        return None
    if max_age_s is not None and time.time() - float(at) > max_age_s:
        return None
    return ids, float(at)


def check_model_allowed(model_id: str, cached_ids: list[str]) -> None:
    """Refuse a selection the cached catalog does not know.

    Raises ``ValueError`` naming the model and the fix (re-pick from the live
    picker). Callers only invoke this with a *fresh* cache; a stale or missing
    cache never blocks — the send goes out and Dust answers authoritatively.
    """
    if model_id in cached_ids:
        return
    raise ValueError(
        f"{model_id} is not in this workspace's Dust model catalog. "
        "Pick a model from the dust provider (`hermes model`, then `hermes model --refresh` "
        "if the list looks old) instead of reusing a stored id."
    )
