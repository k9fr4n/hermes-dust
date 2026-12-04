"""Regression test: renamed tool ids must not fork a new Dust conversation.

Hermes renames a tool call id when it sees the same id twice
(``hermes-step1-0-1`` -> ``hermes-step1-0-1_d2``). The old all-or-nothing
follow-up match dropped the whole batch on a renamed id, so every turn
created a fresh Dust conversation (hundreds of junk ``Cell NA Tickets…``
conversations for one Hermes session).
"""

import io
import json
import unittest

from hermes_dust.client import DustClient, DustClientConfig
from tests.test_bridge_session import FakePod
from tests.test_client_bridge import (
    BRIDGE_TOOLS,
    agent_conversation,
    first_turn_batches,
    resume_batches,
)


class RenamedBridgeClient(DustClient):
    """Fake client that hands out a new Dust conversation per create."""

    def __init__(self, pod: FakePod, batches: list[bytes]) -> None:
        super().__init__(
            config=DustClientConfig(access_token="token", region="us-central1", workspace_id="w1"),
        )
        self.sleep = lambda seconds: None  # type: ignore[method-assign]
        self._fake_pod = pod
        self._batches = list(batches)
        self.creates = 0

    def _dust_json(self, path: str, method: str = "GET", body=None):  # type: ignore[override]
        path = path.split("?", 1)[0]
        if path == "assistant/conversations" and method == "POST":
            self.creates += 1
            conv = f"conv{self.creates}"
            return {"conversation": {"sId": conv, "content": [[{"type": "user_message", "sId": "u1"}]]}}
        if path.startswith("assistant/conversations/conv"):
            return agent_conversation()
        if path.endswith("validate-action"):
            return {}
        if path.endswith("/cancel"):
            return {}
        raise AssertionError(f"unexpected route {method} {path}")

    def _pod_ops(self, pod_name=None):  # type: ignore[override]
        return {**self._fake_pod.ops(), "space_id": "space1"}

    def _open_sse_response(self, path):  # type: ignore[override]
        return io.BytesIO(self._batches.pop(0))


class TestRenamedFollowUp(unittest.TestCase):
    def test_renamed_tool_id_resumes_same_turn(self) -> None:
        pod = FakePod(
            {
                "hs-bash/conv1/step1.json": (
                    json.dumps({"calls": [{"tool": "read_file", "arguments": {"path": "a.ts"}}]}),
                    1,
                )
            }
        )
        client = RenamedBridgeClient(pod, first_turn_batches())
        first = client.complete_turn(
            messages=[{"role": "user", "content": "hi"}],
            model="dust/anthropic:claude-x",
            extra={"tools": BRIDGE_TOOLS},
        )
        self.assertEqual(first.choices[0].finish_reason, "tool_calls")
        turn = client._turns["conv1"]
        assert turn.session is not None
        pending = turn.session.pending_tool_ids()
        self.assertEqual(len(pending), 1)
        tool_call_id = next(iter(pending))

        # The host renames the id it already saw; the outcome must still land.
        client._batches.extend(resume_batches())
        second = client.complete_turn(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "working "},
                {"role": "tool", "tool_call_id": f"{tool_call_id}_d2", "content": "file contents"},
            ],
            model="dust/anthropic:claude-x",
            extra={"tools": BRIDGE_TOOLS},
        )
        self.assertEqual(second.choices[0].finish_reason, "stop")
        # No second Dust conversation was opened for the renamed follow-up.
        self.assertEqual(sorted(client._turns), ["conv1"])
        self.assertEqual(client.creates, 1)
        out = pod.files.get("hs-bash/conv1/step1.out")
        self.assertIsNotNone(out)
        assert out is not None
        self.assertIn("file contents", out[0])


if __name__ == "__main__":
    unittest.main()
