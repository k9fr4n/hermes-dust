"""Unit tests for pod routing: hermes-<profile>-<category>[-<jobid>]."""

import os
import unittest

from hermes_dust import pod_routing as routing


class TestPodRouting(unittest.TestCase):
    def setUp(self) -> None:
        self._env = dict(os.environ)
        for key in ("HERMES_DUST_POD", "HERMES_DUST_PROFILE", "HERMES_DUST_CATEGORY", "HERMES_HOME", "HERMES_PROFILE"):
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env)

    def test_naming_contract(self) -> None:
        self.assertEqual(routing.resolve_pod_name("default", "sessions"), "hermes-default-sessions")
        self.assertEqual(routing.resolve_pod_name("default", "telegram"), "hermes-default-telegram")
        self.assertEqual(
            routing.resolve_pod_name("default", "cronjobs", "veille"),
            "hermes-default-cronjobs-veille",
        )

    def test_cron_job_id_extraction(self) -> None:
        self.assertEqual(routing.extract_cron_job_id("cron_veille_20261128_083000"), "veille")
        self.assertEqual(routing.extract_cron_job_id("cron_my-job"), "my-job")
        self.assertEqual(routing.extract_cron_job_id("plain-session"), "")

    def test_detect_category(self) -> None:
        category, job = routing.detect_category({"extra_body": {"session_id": "cron_veille_20261128_083000"}})
        self.assertEqual((category, job), ("cronjobs", "veille"))
        category, _ = routing.detect_category({"platform": "telegram"})
        self.assertEqual(category, "telegram")
        category, job = routing.detect_category({})
        self.assertEqual((category, job), ("sessions", ""))

    def test_detect_category_via_echoed_session_id(self) -> None:
        # The transport drops session_id; our profile hook echoes it back as
        # extra_body.dust_session_id (DustProfile.build_extra_body).
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "cron_veille_20261128_083000"}})
        self.assertEqual((category, job), ("cronjobs", "veille"))
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "20261203_124742_774eb558"}})
        self.assertEqual((category, job), ("telegram", ""))
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "local-8507423febe7f12e7"}})
        self.assertEqual((category, job), ("sessions", ""))

    def test_profile_from_hermes_home(self) -> None:
        os.environ["HERMES_HOME"] = "/home/u/.hermes/profiles/coder"
        self.assertEqual(routing.get_hermes_profile(), "coder")
        os.environ["HERMES_HOME"] = "/home/u/.hermes"
        self.assertEqual(routing.get_hermes_profile(), "default")
        os.environ["HERMES_DUST_PROFILE"] = "Taff"
        self.assertEqual(routing.get_hermes_profile(), "taff")

    def test_full_pod_override_wins(self) -> None:
        os.environ["HERMES_DUST_POD"] = "hermes-pinned"
        self.assertEqual(routing.resolve_pod_name("default", "telegram"), "hermes-pinned")

    def test_cron_job_from_ticker_identity(self) -> None:
        import sys
        import types
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class CronExecution:
            job_id: str
            job_name: str
            execution_id: str
            source: str
            scheduled_instant: object
            started_at: object
            profile: str

        cron_pkg = types.ModuleType("cron")
        identity = types.ModuleType("cron.execution_identity")
        identity.current_cron_execution = lambda: CronExecution(
            job_id="95181a9541e3", job_name="Oeil CELL NA", execution_id="e1",
            source="builtin", scheduled_instant=None, started_at=None, profile="default",
        )
        cron_pkg.execution_identity = identity
        sys.modules["cron"] = cron_pkg
        sys.modules["cron.execution_identity"] = identity
        self.addCleanup(lambda: (sys.modules.pop("cron", None), sys.modules.pop("cron.execution_identity", None)))
        # The ticker fire hides in a local-* session: identity carries the job.
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "local-4f49e5b4"}})
        self.assertEqual((category, job), ("cronjobs", "95181a9541e3"))
        self.assertEqual(routing.get_hermes_profile(), "default")
        # Outside a fire: no job, no leak.
        identity.current_cron_execution = lambda: None
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "local-4f49e5b4"}})
        self.assertEqual((category, job), ("sessions", ""))

    def test_cron_job_from_scheduler_context(self) -> None:
        import sys
        import types

        gateway = types.ModuleType("gateway")
        session_cron = types.ModuleType("gateway.session_cron")
        session_cron.current_execution = lambda: (None, "local-abc123", "Oeil CELL NA", "ex1")
        gateway.session_cron = session_cron
        sys.modules["gateway"] = gateway
        sys.modules["gateway.session_cron"] = session_cron
        self.addCleanup(lambda: (sys.modules.pop("gateway", None), sys.modules.pop("gateway.session_cron", None)))
        # A cron fire hides inside a local-* session: the bound admission carries the job id.
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "local-abc123"}})
        self.assertEqual((category, job), ("cronjobs", "oeil-cell-na"))
        # Bound admission for another session must not leak into this turn.
        category, job = routing.detect_category({"extra_body": {"dust_session_id": "local-other"}})
        self.assertEqual((category, job), ("sessions", ""))
        # Echoed job id wins without needing the live context.
        session_cron.current_execution = lambda: None
        category, job = routing.detect_category(
            {"extra_body": {"dust_session_id": "local-abc123", "dust_cron_job_id": "Veille"}}
        )
        self.assertEqual((category, job), ("cronjobs", "veille"))

    def test_sanitize(self) -> None:
        self.assertEqual(routing.sanitize_segment("Veille Quotidienne!"), "veille-quotidienne")
        self.assertEqual(routing.resolve_pod_name("Default", "Sessions"), "hermes-default-sessions")


if __name__ == "__main__":
    unittest.main()
