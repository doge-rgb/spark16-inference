"""Offline launch checks with a synthetic provider and no client process."""
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import TestCase
from unittest.mock import patch

import daily_client as client


class DailyClient(TestCase):
    def test_portable(self):
        opts = client.parse(["provider", "group/model-a"])
        config = client.overlay(opts)
        self.assertEqual(set(config), {"providers", "model"})
        self.assertEqual(config["model"], {"providerID": "provider", "model": "group/model-a"})
        self.assertEqual(config["providers"], {"provider": {"models": {"group/model-a": {
            "limit": {"context": 131072, "output": 16384},
            "body": {"temperature": 0, "seed": 31, "reasoning_effort": "medium"},
        }}}})
        self.assertEqual(client.command(opts), ["opencode", "--standalone"])

    def test_d4_scopes(self):
        opts = client.parse(["--d4", "provider", "model"])
        bodies = [client.overlay(opts)["providers"]["provider"]["models"]["model"]["body"]
                  for _ in range(2)]
        for body in bodies:
            self.assertRegex(body["cache_salt"], r"^c16-[0-9a-f]{32}$")
            self.assertEqual(body["extra_key"], "trial/both6")
            self.assertEqual(body["reasoning_effort"], "medium")
        self.assertNotEqual(bodies[0]["cache_salt"], bodies[1]["cache_salt"])
        self.assertNotIn("cache_salt", client.profile()["body"])

    def test_explicit_benchmark(self):
        for d4 in ([], ["--d4"]):
            args = ["--benchmark", *d4, "provider", "model", "run"]
            config = client.overlay(client.parse(args))
            body = config["providers"]["provider"]["models"]["model"]["body"]
            self.assertEqual(body["reasoning_effort"], "none")
            self.assertEqual("extra_key" in body, bool(d4))
            with redirect_stdout(io.StringIO()) as output:
                client.main(["--dry-run", *args])
            summary = json.loads(output.getvalue())
            self.assertTrue(summary["benchmark"])
            self.assertEqual(summary["body"]["reasoning_effort"], "none")
            self.assertNotIn("cache_salt", summary["body"])

    def test_run_and_environment(self):
        with patch.dict(os.environ, {"KEEP": "1"}, clear=True), \
                patch("daily_client.subprocess.run") as check, \
                patch("daily_client.os.execvpe") as launch:
            check.return_value.stdout = b"v2.5.1\n"
            client.main(["--d4", "provider", "model", "run", "--archived", "--format", "json"])
            self.assertEqual(check.call_args.args[0], ["opencode", "--version"])
            binary, argv, env = launch.call_args.args
            self.assertEqual(binary, "opencode")
            self.assertEqual(argv, ["opencode", "run", "--standalone", "-m", "provider/model",
                                    "--archived", "--format", "json"])
            self.assertNotIn(client.OVERLAY, os.environ)
            self.assertEqual(env["KEEP"], "1")
            self.assertIn("providers", json.loads(env[client.OVERLAY]))

    def test_prefixed_version(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("daily_client.subprocess.run") as check, \
                patch("daily_client.os.execvpe") as launch:
            check.return_value.stdout = b"opencode v2.5.1\n"
            client.main(["provider", "model"])
            launch.assert_called_once()

    def test_no_overrides_or_permission_changes(self):
        with redirect_stderr(io.StringIO()) as errors:
            for extra in (["--model", "override"], ["-m", "override"], ["--server=override"],
                          ["--auto"], ["--", "--model=override"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    client.parse(["provider", "model", "run", *extra])
            for aliases in (["a/b", "c"], ["a", "c#variant"], ["a", "c/../b"]):
                with self.assertRaises(SystemExit):
                    client.parse(aliases)
            self.assertNotIn("override", errors.getvalue())

    def test_refuse_existing_overlay_and_unknown_version(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("daily_client.subprocess.run") as check, \
                patch("daily_client.os.execvpe") as launch:
            with patch.dict(os.environ, {client.OVERLAY: "{}"}), self.assertRaises(SystemExit):
                client.main(["provider", "model"])
            check.assert_not_called()
            check.return_value.stdout = b"unmatched"
            with self.assertRaises(SystemExit):
                client.main(["provider", "model"])
            launch.assert_not_called()

    def test_dry_run_redacts_caller_data(self):
        with redirect_stdout(io.StringIO()) as output, \
                patch("daily_client.subprocess.run") as check, \
                patch("daily_client.os.execvpe") as launch:
            client.main(["--dry-run", "--d4", "alias-p", "alias-m", "run", "placeholder"])
            check.assert_not_called()
            launch.assert_not_called()
            data = json.loads(output.getvalue())
            self.assertTrue(data["d4"])
            self.assertFalse(data["benchmark"])
            self.assertEqual(data["body"]["reasoning_effort"], "medium")
            self.assertEqual(data["opencode"], "2.5.1")
            for text in ("alias-p", "alias-m", "placeholder", "cache_salt"):
                self.assertNotIn(text, output.getvalue())
