"""Pod routing: one Dust pod per Hermes profile + usage category.

Naming contract (locked with the user)::

    hermes-<profil>-sessions            interactive / CLI / desktop turns
    hermes-<profil>-telegram           gateway Telegram turns
    hermes-<profil>-cronjobs-<jobid>   one pod per scheduled task

Why the profile matters: Hermes isolates profiles by ``HERMES_HOME``
(``~/.hermes`` for ``default``, ``~/.hermes/profiles/<name>`` otherwise,
``/opt/data`` in the official Docker image). Without it, two profiles
running the same category would still share one pod.

Why one pod per cron job (not one shared ``cronjobs`` pod): a scheduled
task owns its conversations end to end; sharing a pod means its
``hs-bash/`` listing, helper sync and cleanup are coupled to every other
job's. Cron jobs are bounded (dozens at most), unlike conversations
(unbounded), so per-job pods stay manageable where per-conversation pods
would not.

Profile resolution order (first hit wins):

1. Explicit ``DustClientConfig.profile`` (unit tests, manual wiring).
2. ``HERMES_DUST_PROFILE`` environment override.
3. Bound Hermes profile home (multiplex gateway serves several profiles
   in one process — ``HERMES_HOME`` alone would then lie).
4. ``HERMES_HOME`` path parsing (``.../profiles/<name>`` → ``<name>``).
5. ``"default"`` fallback — never empty, never guessing.

Category resolution order (per turn, from the OpenAI-facade ``extra``):

1. ``HERMES_DUST_CATEGORY`` environment override (``sessions``,
   ``telegram``, ``cronjobs`` … anything sane is accepted and sanitized).
2. ``cron_<jobid>[_<timestamp>]`` session id → ``cronjobs`` + job id
   (Hermes cron fires use ``cron_<job_id>_<YYYYMMDD_HHMMSS>``).
3. Telegram markers (platform/chat hints in ``extra``) → ``telegram``.
4. ``sessions`` fallback.

A full ``HERMES_DUST_POD`` environment value bypasses everything (manual
pinning for debugging or single-purpose hosts).
"""

from __future__ import annotations

import os
import re
from typing import Any

CRON_SESSION_RE = re.compile(r"^cron_(.+?)(?:_\d{8}_\d{6})?$", re.IGNORECASE)

# Gateway messaging sessions (Telegram and cie) get timestamp ids like
# ``20261203_124742_774eb558`` — no platform marker inside, but the shape
# is distinct from ``local-…`` desktop/CLI sessions and ``cron_…`` fires.
# Observed in the gateway session store (state.db).
GATEWAY_SESSION_RE = re.compile(r"^\d{8}_\d{6}_[0-9a-f]+$", re.IGNORECASE)

_FALLBACK_PROFILE = "default"

# A pod name travels through URLs and the Dust UI: keep it to lowercase
# letters, digits and dashes.
_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def sanitize_segment(value: str, fallback: str = "") -> str:
    """Lowercase slug for one pod-name segment (profile, category, job id)."""
    slug = _SANITIZE_RE.sub("-", (value or "").strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:40] or fallback


def _explicit_env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _bound_profile_home() -> str:
    """Profile home bound by the Hermes core, if it exposes one.

    The multiplex gateway resolves provider plugins per profile home
    (``providers.bound_profile_resolver``); reading only ``HERMES_HOME``
    would then attribute every turn to whichever profile happened to
    start the process. Anything unknown here is a miss, never an error.
    """
    try:
        from providers import bound_profile_resolver  # type: ignore
    except Exception:
        return ""
    try:
        resolver = bound_profile_resolver()
        bound = resolver() if callable(resolver) else resolver
    except Exception:
        return ""
    for candidate in (bound if isinstance(bound, (list, tuple)) else (bound,)):
        if isinstance(candidate, str) and candidate:
            return candidate
        for attr in ("home", "hermes_home", "path", "directory"):
            try:
                value = getattr(candidate, attr, "")
            except Exception:
                continue
            if isinstance(value, str) and value:
                return value
    return ""


def _profile_from_home(home: str) -> str:
    """``.../profiles/<name>[...]`` → ``<name>``, anything else → ``""``."""
    if not home:
        return ""
    normalized = home.replace("\\", "/").rstrip("/")
    if "/profiles/" in normalized:
        name = normalized.split("/profiles/", 1)[-1].split("/")[0]
        return sanitize_segment(name)
    return ""


def get_hermes_profile(explicit: str = "") -> str:
    """Resolve the Hermes profile name (never empty)."""
    if explicit and explicit.strip():
        return sanitize_segment(explicit, _FALLBACK_PROFILE)
    override = _explicit_env("HERMES_DUST_PROFILE")
    if override:
        return sanitize_segment(override, _FALLBACK_PROFILE)
    # Optional explicit profile env used by some Hermes setups.
    for name in ("HERMES_PROFILE", "HERMES_ACTIVE_PROFILE"):
        value = _explicit_env(name)
        if value:
            return sanitize_segment(value, _FALLBACK_PROFILE)
    # A cron fire runs under its job's profile (multiplex scheduler serves
    # several profiles in one process, so the process home would lie).
    execution = cron_execution()
    if execution is not None:
        try:
            profile = sanitize_segment(str(getattr(execution, "profile", "") or ""))
        except Exception:
            profile = ""
        if profile:
            return profile
    name = _profile_from_home(_bound_profile_home())
    if name:
        return name
    name = _profile_from_home(_explicit_env("HERMES_HOME"))
    if name:
        return name
    return _FALLBACK_PROFILE


def extract_session_id(extra: Any) -> str:
    """Best-effort session id from the facade ``extra`` kwargs.

    The Hermes transport drops ``session_id`` before calling the client, so
    our own profile hook echoes it back as ``extra_body.dust_session_id``
    (see ``DustProfile.build_extra_body``) — that key is read first.
    """
    if not isinstance(extra, dict):
        return ""
    for key in ("session_id", "sessionId", "session-id"):
        value = extra.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    body = extra.get("extra_body")
    if isinstance(body, dict):
        for key in ("dust_session_id", "session_id", "sessionId", "session-id"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    metadata = extra.get("metadata")
    if isinstance(metadata, dict):
        for key in ("session_id", "sessionId"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def extract_cron_job_id(session_id: str) -> str:
    """``cron_<jobid>[_<timestamp>]`` → sanitized ``<jobid>``, else ``""``."""
    if not session_id:
        return ""
    match = CRON_SESSION_RE.match(session_id.strip())
    if not match:
        return ""
    return sanitize_segment(match.group(1))


def cron_execution() -> Any | None:
    """The bound cron fire for this turn, if any.

    ``cron.execution_identity.current_cron_execution()`` is bound by the
    scheduler for every fire (ticker, manual run, dashboard) and follows the
    agent onto its threads via ``copy_context`` — unlike the session id,
    which stays a plain ``local-…`` id with ``platform=cron``. Returns the
    ``CronExecution`` (``job_id``, ``job_name``, ``profile`` …) or ``None``.
    """
    try:
        from cron.execution_identity import current_cron_execution
        return current_cron_execution()
    except Exception:
        return None


def cron_job_from_context(session_id: str, extra: Any = None) -> str:
    """Cron job id for this turn, else ``""``.

    Hermes fires cron jobs inside ``local-…`` agent sessions (``platform=cron``),
    so the session id itself carries no job marker. But the firing scheduler
    binds its admission ``(authority, session_id, job_id, execution_id)`` in a
    ``ContextVar`` (``gateway.session_cron.current_execution``) visible on the
    request path — the same mechanism the core prompt-cache scope uses. Only
    trusted when the bound session matches this turn's (same guard as core).
    ``extra_body.dust_cron_job_id`` (echoed by our profile hook) wins when
    present, so the answer does not depend on which thread reads it.
    """
    if isinstance(extra, dict):
        body = extra.get("extra_body")
        if isinstance(body, dict):
            echoed = body.get("dust_cron_job_id")
            if isinstance(echoed, str) and sanitize_segment(echoed):
                return sanitize_segment(echoed)
    execution = cron_execution()
    if execution is not None:
        try:
            job_id = sanitize_segment(str(getattr(execution, "job_id", "") or ""))
        except Exception:
            job_id = ""
        if job_id:
            return job_id
    if not session_id:
        return ""
    try:
        from gateway.session_cron import current_execution
        execution = current_execution()
    except Exception:
        return ""
    try:
        if execution is not None and str(execution[1]) == str(session_id):
            return sanitize_segment(str(execution[2] or ""))
    except Exception:
        return ""
    return ""


def _telegram_markers(extra: Any) -> bool:
    """Whether the facade ``extra`` carries Telegram hints."""
    if not isinstance(extra, dict):
        return False
    haystacks: list[str] = []
    for key in ("platform", "channel", "source", "origin", "gateway"):
        value = extra.get(key)
        if isinstance(value, str):
            haystacks.append(value)
    body = extra.get("extra_body")
    if isinstance(body, dict):
        for key in ("platform", "channel", "source", "session_id", "sessionId"):
            value = body.get(key)
            if isinstance(value, str):
                haystacks.append(value)
    haystacks.append(extract_session_id(extra))
    return any("telegram" in part.lower() for part in haystacks if part)


def detect_category(extra: Any) -> tuple[str, str]:
    """Return ``(category, job_id)`` for one turn.

    ``job_id`` is only set for ``cronjobs`` with an identifiable job.
    Gateway messaging sessions (``YYYYMMDD_HHMMSS_hex``) map to
    ``telegram`` — today the only messaging platform on this gateway.
    """
    override = sanitize_segment(_explicit_env("HERMES_DUST_CATEGORY"))
    if override:
        return override, ""
    session_id = extract_session_id(extra)
    job_id = cron_job_from_context(session_id, extra) or extract_cron_job_id(session_id)
    if job_id:
        return "cronjobs", job_id
    if _telegram_markers(extra):
        return "telegram", ""
    if session_id and GATEWAY_SESSION_RE.match(session_id.strip()):
        return "telegram", ""
    return "sessions", ""


def resolve_pod_name(
    profile: str = "",
    category: str = "",
    job_id: str = "",
    explicit_pod: str = "",
) -> str:
    """Full pod name for one profile + category (+ cron job id).

    ``HERMES_DUST_POD`` wins over every argument (manual pinning).
    """
    pinned = _explicit_env("HERMES_DUST_POD") or (explicit_pod or "").strip()
    if pinned:
        return pinned
    prof = sanitize_segment(profile, _FALLBACK_PROFILE)
    cat = sanitize_segment(category, "sessions")
    name = f"hermes-{prof}-{cat}"
    job = sanitize_segment(job_id)
    if cat == "cronjobs" and job:
        name = f"{name}-{job}"
    return name[:64]
