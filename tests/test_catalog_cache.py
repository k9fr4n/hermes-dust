"""Unit tests for catalog cache, send-time check and model_disabled translation."""

import json
import os
import tempfile
import time
import unittest

from hermes_dust.catalog_cache import (
    MAX_AGE_S,
    check_model_allowed,
    load_cached_models,
    save_cached_models,
)


def _home() -> str:
    return tempfile.mkdtemp(prefix="hermes-dust-cache-")


class TestCatalogCache(unittest.TestCase):
    def test_roundtrip(self) -> None:
        home = _home()
        self.assertTrue(save_cached_models(["b:id2", "a:id1", "a:id1"], home=home))
        cached = load_cached_models(home=home)
        assert cached is not None
        ids, at = cached
        self.assertEqual(ids, ["a:id1", "b:id2"])
        self.assertLessEqual(time.time() - at, 60)

    def test_empty_not_saved(self) -> None:
        home = _home()
        self.assertFalse(save_cached_models([], home=home))
        self.assertIsNone(load_cached_models(home=home))

    def test_corrupt_ignored(self) -> None:
        home = _home()
        with open(os.path.join(home, "dust_models_cache.json"), "w", encoding="utf-8") as handle:
            handle.write("not json{{{")
        self.assertIsNone(load_cached_models(home=home))

    def test_stale_ignored_by_default_but_readable_without_limit(self) -> None:
        home = _home()
        save_cached_models(["a:id1"], home=home)
        path = os.path.join(home, "dust_models_cache.json")
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["at"] = time.time() - MAX_AGE_S - 1
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        self.assertIsNone(load_cached_models(home=home))
        cached = load_cached_models(home=home, max_age_s=None)
        assert cached is not None
        self.assertEqual(cached[0], ["a:id1"])

    def test_check_model_allowed(self) -> None:
        check_model_allowed("a:id1", ["a:id1", "b:id2"])
        with self.assertRaises(ValueError) as caught:
            check_model_allowed("a:stale", ["a:id1"])
        self.assertIn("a:stale", str(caught.exception))
        self.assertIn("hermes model", str(caught.exception))


class TestModelDisabledTranslation(unittest.TestCase):
    def test_model_disabled_becomes_model_not_found(self) -> None:
        from hermes_dust.http import DustApiError, DustRequestContext, dust_json

        payload = {
            "error": {
                "type": "model_disabled",
                "message": "The selected model (anthropic/claude-sonnet-5) is not authorized for this workspace.",
            }
        }

        class Gone(Exception):
            code = 400

            def read(self, *args: object) -> bytes:
                return json.dumps(payload).encode("utf-8")

        def fetch(url: str, method: str = "GET", headers=None, body=None, timeout_s=None):  # type: ignore[no-untyped-def]
            raise Gone()  # type: ignore[misc]

        context = DustRequestContext(base="https://x", access_token="t", fetch=fetch)
        with self.assertRaises(DustApiError) as caught:
            dust_json(context, "assistant/conversations", method="POST", body={"a": 1})
        err = caught.exception
        self.assertEqual(err.status, 400)
        self.assertEqual(err.code, "model_not_found")
        assert isinstance(err.body, dict)
        self.assertEqual(err.body["error"]["code"], "model_not_found")
        # Dust's own wording stays for the logs.
        self.assertEqual(err.body["error"]["type"], "model_disabled")
        self.assertIn("not authorized", str(err))

    def test_other_errors_untouched(self) -> None:
        from hermes_dust.http import DustApiError, DustRequestContext, dust_json

        payload = {"error": {"type": "invalid_request_error", "message": "bad content"}}

        class Bad(Exception):
            code = 400

            def read(self, *args: object) -> bytes:
                return json.dumps(payload).encode("utf-8")

        def fetch(url: str, method: str = "GET", headers=None, body=None, timeout_s=None):  # type: ignore[no-untyped-def]
            raise Bad()  # type: ignore[misc]

        context = DustRequestContext(base="https://x", access_token="t", fetch=fetch)
        with self.assertRaises(DustApiError) as caught:
            dust_json(context, "assistant/conversations", method="POST", body={"a": 1})
        err = caught.exception
        self.assertEqual(err.code, "invalid_request_error")
        assert isinstance(err.body, dict)
        self.assertNotIn("code", err.body["error"])


if __name__ == "__main__":
    unittest.main()
