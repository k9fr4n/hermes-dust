"""Unit tests for hermes_dust.http error-body preservation — no network, stdlib only."""

import json
import unittest

from hermes_dust.http import (
    DustApiError,
    DustRequestContext,
    _decode_body_bytes,
    _http_error_body,
    dust_bytes,
    dust_fetch,
    dust_json,
)


class FakeHttpError(Exception):
    """Minimal urllib HTTPError double: status in .code, body via .read()."""

    def __init__(self, code: int, payload: bytes | str | dict) -> None:
        super().__init__(f"HTTP Error {code}")
        self.code = code
        if isinstance(payload, dict):
            self._payload = json.dumps(payload).encode("utf-8")
        elif isinstance(payload, str):
            self._payload = payload.encode("utf-8")
        else:
            self._payload = payload

    def read(self, *args: object) -> bytes:
        return self._payload


def _context(fetch) -> DustRequestContext:  # type: ignore[no-untyped-def]
    return DustRequestContext(base="https://x", access_token="t", fetch=fetch)


class TestHttpErrorBody(unittest.TestCase):
    def test_http_error_body_read(self) -> None:
        exc = FakeHttpError(400, {"error": {"type": "invalid_request_error", "message": "bad content"}})
        self.assertIn(b"bad content", _http_error_body(exc))

    def test_decode_body_bytes_json(self) -> None:
        body = _decode_body_bytes(b'{"error":{"type":"t","message":"m"}}')
        assert isinstance(body, dict)
        self.assertEqual(body["error"]["message"], "m")

    def test_decode_body_bytes_plain_text(self) -> None:
        body = _decode_body_bytes(b"upstream blocked")
        assert isinstance(body, dict)
        self.assertIn("upstream blocked", body["error"]["message"])

    def test_dust_fetch_preserves_400_json(self) -> None:
        payload = {"error": {"type": "invalid_request_error", "message": "must have non-empty content"}}

        def fetch(url: str, method: str = "GET", headers=None, body=None, timeout_s=None):  # type: ignore[no-untyped-def]
            raise FakeHttpError(400, payload)

        response = dust_fetch(_context(fetch), "assistant/conversations", method="POST", body={"a": 1})
        self.assertEqual(response.status, 400)
        assert isinstance(response.body, dict)
        self.assertEqual(response.body["error"]["message"], "must have non-empty content")

    def test_dust_json_surfaces_detail_and_code(self) -> None:
        payload = {"error": {"type": "invalid_request_error", "message": "must have non-empty content"}}

        def fetch(url: str, method: str = "GET", headers=None, body=None, timeout_s=None):  # type: ignore[no-untyped-def]
            raise FakeHttpError(400, payload)

        with self.assertRaises(DustApiError) as caught:
            dust_json(
                _context(fetch),
                "assistant/conversations",
                method="POST",
                body={"message": {"content": "x"}},
            )
        err = caught.exception
        self.assertEqual(err.status, 400)
        self.assertEqual(err.kind, "client")
        self.assertEqual(err.code, "invalid_request_error")
        self.assertIn("must have non-empty content", str(err))
        # Hermes classifier keys on the message: no more bare "request failed".
        self.assertNotEqual(str(err), "Dust assistant/conversations failed with 400: request failed")

    def test_dust_bytes_preserves_400_body(self) -> None:
        def fetch(url: str, method: str = "GET", headers=None, body=None, timeout_s=None):  # type: ignore[no-untyped-def]
            raise FakeHttpError(400, b"plain rejection")

        status, data = dust_bytes(_context(fetch), "some/file.txt")
        self.assertEqual(status, 400)
        self.assertEqual(data, b"plain rejection")

    def test_dust_json_empty_body_carries_transport_hint(self) -> None:
        class BareError(Exception):
            code = 400

            def __init__(self) -> None:
                super().__init__("HTTP Error 400: Bad Request")
                self.headers = {"Content-Length": "0", "Server": "cloudflare"}

            def read(self, *args: object) -> bytes:
                return b""

        def fetch(url: str, method: str = "GET", headers=None, body=None, timeout_s=None):  # type: ignore[no-untyped-def]
            raise BareError()

        with self.assertRaises(DustApiError) as caught:
            dust_json(_context(fetch), "assistant/conversations", method="POST", body={"a": 1})
        message = str(caught.exception)
        self.assertIn("failed with 400", message)
        self.assertIn("BareError", message)
        self.assertIn("empty-body", message)

    def test_empty_content_refused_before_network(self) -> None:
        from hermes_dust.conversations import DustTurn, create_conversation, post_message

        calls = []

        def boom(path: str, method: str = "GET", body: object = None) -> object:  # type: ignore[no-untyped-def]
            calls.append(path)
            raise AssertionError("must not call network with empty content")

        with self.assertRaises(ValueError):
            create_conversation(boom, DustTurn(agent_s_id="dust", content="   "))
        with self.assertRaises(ValueError):
            post_message(boom, "conv1", DustTurn(agent_s_id="dust", content=""))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
