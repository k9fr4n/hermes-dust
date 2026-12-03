"""HTTP transport for Dust's workspace API.

Ported from opencode-dust ``src/dust/http.ts``. Uses only the standard
library so the plugin has no runtime dependencies. The ``fetch`` callable is
injected (default: a thin urllib wrapper) so tests never touch the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal
import json
import logging
import urllib.request

logger = logging.getLogger(__name__)

# User agent Dust requires before it accepts a "cli" message origin.
# isUserMessageContextValid gates that origin on authMethod == "oauth" and
# userAgent == "Dust CLI". A different value does not downgrade the origin —
# Dust rejects the whole message with HTTP 400 — so this exact value is part
# of the origin contract, not decoration.
_USER_AGENT = "Dust CLI"

# What this client actually is, kept alongside the required user agent.
_CLIENT_ID = "hermes-dust"

# This plugin's version, reported alongside the client id.
CLIENT_VERSION = "0.1.0"

DustFailureKind = Literal[
    "unauthorized", "forbidden", "gone", "rate-limited", "client", "server"
]


class DustApiError(Exception):
    """A Dust response that was not a success, classified and attributed.

    ``body`` carries the structured Dust payload (``{"error": {...}}``) so the
    host can classify on the error code, not just the message: Hermes reads
    ``exc.body`` for its ``model_not_found``/``rate_limit``/``billing`` verdicts.
    Dust's ``model_disabled`` (model retired or not enabled for the workspace)
    is translated to ``model_not_found`` there — the host copy for it ("Model
    'X' isn't available … pick another with /model") is exactly right, while
    the raw 400 would read as a malformed request.
    """

    def __init__(
        self,
        status: int,
        kind: DustFailureKind,
        code: str | None,
        message: str,
        body: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.code = code
        self.body = body


#: Dust error types that mean "this model id cannot serve here", translated to
#: the ``model_not_found`` code the host classifies (and recovers) correctly.
_MODEL_UNAVAILABLE_TYPES = frozenset({"model_disabled", "model_not_found", "model_not_available"})


def classify_status(status: int) -> DustFailureKind:
    """Classify an HTTP status.

    403 is deliberately not "gone": Dust answers 403 when a workspace lacks
    a feature flag the request needs, a permanent configuration fact about a
    resource that still exists.
    """
    if status == 401:
        return "unauthorized"
    if status == 403:
        return "forbidden"
    if status in (404, 410):
        return "gone"
    if status == 429:
        return "rate-limited"
    return "server" if status >= 500 else "client"


def dust_auth_headers(access_token: str) -> dict[str, str]:
    """Headers every Dust request carries."""
    return {
        "Authorization": f"Bearer {access_token}",
        "User-Agent": _USER_AGENT,
        # The Dust CLI sends its version under this name; keeping it means
        # the required user agent above does not hide which client is calling.
        "X-Dust-CLI-Version": CLIENT_VERSION,
        "X-Dust-Client": _CLIENT_ID,
    }


@dataclass
class DustRequestContext:
    """Authenticated identity of one Dust API caller."""

    base: str
    access_token: str | Callable[[bool], str]
    timeout_ms: float | None = 30_000
    fetch: Callable[..., Any] | None = None


def resolve_token(source: str | Callable[[bool], str], refresh: bool = False) -> str:
    """Resolve the bearer token for one request."""
    return source(refresh) if callable(source) else source


def _default_fetch(
    url: str, method: str, headers: dict[str, str], body: bytes | None, timeout_s: float | None
) -> Any:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    return urllib.request.urlopen(request, timeout=timeout_s)


class _ResponseView:
    """Minimal adapter over urllib responses and test doubles."""

    def __init__(self, response: Any) -> None:
        self._response = response

    @property
    def status(self) -> int:
        status = getattr(self._response, "status", None)
        if status is None:
            status = self._response.getcode()
        return int(status)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def read_raw(self) -> bytes:
        """Read the body exactly once; empty when unreadable."""
        try:
            raw = self._response.read()
        except Exception:
            return b""
        if raw is None:
            return b""
        if isinstance(raw, bytes):
            return raw
        return str(raw).encode("utf-8")

    def json(self) -> Any:
        raw = self.read_raw()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw) if raw else {}


def _decode_body_bytes(data: bytes) -> Any | None:
    """Decode an error body as JSON; None when absent or not JSON."""
    if not data:
        return None
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else str(data)
    except Exception:
        return None
    if not text.strip():
        return None
    try:
        return json.loads(text)
    except Exception:
        # Plain-text rejection (proxy, WAF): keep the text so the caller
        # can surface it instead of a bare "request failed".
        return {"error": {"type": "http_error", "message": text.strip()[:2000]}}


def _http_error_body(exc: BaseException) -> bytes:
    """Extract the response body carried by an HTTP error.

    ``urllib`` raises ``HTTPError`` for every 4xx/5xx: the JSON Dust
    returns (``{"error": {"type": ..., "message": ...}}``) stays on the
    exception and is lost unless read here. Test doubles may expose the
    same payload as ``body``/``data`` instead of a ``read()`` stream.
    """
    for attr in ("read",):
        getter = getattr(exc, attr, None)
        if callable(getter):
            try:
                data = getter()
            except Exception:
                continue
            if data is None:
                continue
            if isinstance(data, bytes):
                if data:
                    return data
            elif isinstance(data, str):
                if data:
                    return data.encode("utf-8")
    for attr in ("body", "data", "response_body"):
        value = getattr(exc, attr, None)
        if isinstance(value, bytes) and value:
            return value
        if isinstance(value, str) and value:
            return value.encode("utf-8")
        if isinstance(value, dict):
            try:
                return json.dumps(value).encode("utf-8")
            except Exception:
                continue
    return b""


@dataclass
class DustResponse:
    status: int
    body: Any = field(default=None)
    raw: Any = field(default=None)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


def _request_parts(
    context: DustRequestContext,
    path: str,
    method: str,
    body: Any,
    raw_body: bool,
    headers: dict[str, str] | None,
    token: str,
) -> tuple[str, dict[str, str], bytes | None]:
    """URL, headers and payload for one Dust call."""
    request_headers = {**dust_auth_headers(token), **(headers or {})}
    payload: bytes | None = None
    if body is not None:
        if raw_body:
            payload = body if isinstance(body, bytes) else str(body).encode("utf-8")
        else:
            request_headers.setdefault("Content-Type", "application/json")
            payload = json.dumps(body).encode("utf-8")
    return f"{context.base}/{path}", request_headers, payload


def _fetch_timeout_s(context: DustRequestContext) -> float | None:
    return context.timeout_ms / 1000 if context.timeout_ms else None


def dust_fetch(
    context: DustRequestContext,
    path: str,
    method: str = "GET",
    body: Any = None,
    raw_body: bool = False,
    headers: dict[str, str] | None = None,
) -> DustResponse:
    """Perform one Dust API call without inspecting the response.

    A 401 is retried once against a freshly minted token when the context
    can mint one. Dust's tokens expire on a fifteen-minute clock no caller
    can align a turn to, so the alternative is a turn dying at an arbitrary
    point in its own generation.
    """
    fetch = context.fetch or _default_fetch
    timeout_s = _fetch_timeout_s(context)

    def send(token: str) -> DustResponse:
        url, request_headers, payload = _request_parts(context, path, method, body, raw_body, headers, token)
        try:
            response = fetch(url, method=method, headers=request_headers, body=payload, timeout_s=timeout_s)
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(exc, "status", None)
            if status is None:
                raise
            # urllib raises HTTPError for 4xx/5xx: the Dust JSON stays on
            # the exception. Without reading it every 400 logs as a bare
            # "request failed" and Hermes can only classify a generic
            # format_error ("Dust rejected this request").
            decoded = _decode_body_bytes(_http_error_body(exc))
            return DustResponse(status=int(status), body=decoded, raw=exc)
        if isinstance(response, DustResponse):
            return response
        view = _ResponseView(response)
        status = view.status
        raw = view.read_raw()
        if view.ok:
            try:
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                decoded = json.loads(text) if text.strip() else {}
            except Exception:
                decoded = None
        else:
            decoded = _decode_body_bytes(raw)
        return DustResponse(status=status, body=decoded, raw=response)

    response = send(resolve_token(context.access_token))
    if response.status != 401 or not callable(context.access_token):
        return response
    return send(resolve_token(context.access_token, True))


def dust_bytes(
    context: DustRequestContext,
    path: str,
    method: str = "GET",
    body: Any = None,
    raw_body: bool = False,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    """Perform one Dust API call and return its raw body bytes.

    Unlike :func:`dust_fetch`, the stream is read exactly once and never
    parsed as JSON, so text/plain routes (pod files) come back intact. A 401
    is retried once like everywhere else.
    """
    fetch = context.fetch or _default_fetch
    timeout_s = _fetch_timeout_s(context)

    def send(token: str) -> tuple[int, bytes]:
        url, request_headers, payload = _request_parts(context, path, method, body, raw_body, headers, token)
        try:
            response = fetch(url, method=method, headers=request_headers, body=payload, timeout_s=timeout_s)
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(exc, "status", None)
            if status is None:
                raise
            return int(status), _http_error_body(exc)
        if isinstance(response, DustResponse):
            raw_body_value = response.body
            if isinstance(raw_body_value, bytes):
                return response.status, raw_body_value
            if isinstance(raw_body_value, str):
                return response.status, raw_body_value.encode("utf-8")
            getcode = getattr(response.raw, "getcode", None)
            if callable(getcode):
                try:
                    return int(getcode()), response.raw.read() or b""
                except Exception:
                    return response.status, b""
            return response.status, b""
        status = response.status if getattr(response, "status", None) is not None else response.getcode()
        try:
            data = response.read()
        except Exception:
            data = b""
        if isinstance(data, str):
            data = data.encode("utf-8")
        return int(status), data or b""

    status, data = send(resolve_token(context.access_token))
    if status != 401 or not callable(context.access_token):
        return status, data
    return send(resolve_token(context.access_token, True))


def _error_detail(body: Any) -> tuple[str | None, str]:
    """Extract (type, message) from a Dust error body, whatever its shape."""
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("type") or ""
            code = error.get("type") or error.get("code")
            return (str(code) if code else None, str(message) if message else "")
        if isinstance(error, str) and error:
            return (error, error)
        # Some proxies answer {"message": ...} without the "error" envelope.
        message = body.get("message")
        if isinstance(message, str) and message:
            code = body.get("type") or body.get("code")
            return (str(code) if code else None, message)
    if isinstance(body, str) and body.strip():
        return (None, body.strip()[:2000])
    return (None, "")


def _transport_hint(exc: Any) -> str:
    """Short transport diagnostics when Dust answers with an empty body.

    Plugin ``logger`` output never reaches ``docker logs`` (only the exception
    message surfaces via the traceback + conversation_loop summary), so the
    exception type and a few response headers ride the message itself.
    """
    if exc is None:
        return ""
    name = type(exc).__name__
    headers = getattr(exc, "headers", None) or getattr(exc, "hdrs", None)
    interesting = ("content-length", "content-type", "server", "cf-ray", "x-dust-request-id", "dust-request-id")
    picked: list[str] = []
    if headers is not None and hasattr(headers, "items"):
        try:
            items = {str(k).lower(): str(v) for k, v in headers.items()}
        except Exception:
            items = {}
        for key in interesting:
            if key in items:
                picked.append(f"{key}={items[key][:60]}")
    elif headers is not None:
        try:
            picked.append(str(headers)[:200])
        except Exception:
            pass
    hint = "empty-body"
    if picked:
        hint += " " + " ".join(picked)
    return f" [{name}: {hint}]"


def dust_json(
    context: DustRequestContext,
    path: str,
    method: str = "GET",
    body: Any = None,
    raw_body: bool = False,
    headers: dict[str, str] | None = None,
) -> Any:
    """Perform one Dust API call and decode its JSON body."""
    response = dust_fetch(context, path, method=method, body=body, raw_body=raw_body, headers=headers)
    if not response.ok:
        code, detail = _error_detail(response.body)
        if code is None and isinstance(response.body, dict):
            error = response.body.get("error") or {}
            raw_code = error.get("type") if isinstance(error, dict) else None
            code = str(raw_code) if raw_code else None
        try:
            payload_size = len(json.dumps(body)) if body is not None else 0
        except Exception:
            payload_size = -1
        preview = ""
        if isinstance(body, dict):
            try:
                message = (body.get("message") or {})
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content.strip():
                    preview = content.strip()[:500]
            except Exception:
                preview = ""
        logger.warning(
            "dust: %s %s -> %s kind=%s code=%s detail=%s payload_bytes=%s preview=%s",
            method,
            path,
            response.status,
            classify_status(response.status),
            code or "-",
            (detail or "request failed")[:2000],
            payload_size,
            preview[:500],
        )
        label = f" [{code}]" if code else ""
        transport = ""
        if not detail:
            transport = _transport_hint(response.raw)
        exc_body: Any | None = response.body
        exc_code = code
        if isinstance(exc_body, dict):
            error = exc_body.get("error")
            if isinstance(error, dict) and error.get("type") in _MODEL_UNAVAILABLE_TYPES:
                # Report the host-readable code while keeping Dust's own type
                # and message intact for the logs.
                exc_body = {**exc_body, "error": {**error, "code": "model_not_found"}}
                exc_code = "model_not_found"
        raise DustApiError(
            response.status,
            classify_status(response.status),
            exc_code,
            f"Dust {path} failed with {response.status}{label}: {detail or 'request failed'}{transport}",
            body=exc_body,
        )
    return response.body
