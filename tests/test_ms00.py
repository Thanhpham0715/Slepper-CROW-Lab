"""CPU tests for validation, evidence preservation and diagnostic failure paths."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.utils.environment import collect_environment, git_info
from src.utils.manifest import build_manifest, sha256_file, write_json_new
from src.utils.schema import Check, LabConfig, Status, load_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.data = asdict(load_config(ROOT / "configs/ms00.json"))

    def test_config_roundtrip(self):
        self.assertEqual(LabConfig(**self.data).milestone, "MS00")

    def test_training_and_other_milestones_rejected(self):
        for changes in ({"training_enabled": True}, {"milestone": "MS01"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                LabConfig(**(self.data | changes))

    def test_bad_values_rejected(self):
        for changes in ({"seed": True}, {"seed": -1}, {"schema_version": 2},
                        {"microbatch_proposed": 3}, {"max_length_proposed": 0},
                        {"model_revision": "main"}, {"upstream_revision": "unknown"},
                        {"dataset_ids": []}, {"model_id": ""}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                LabConfig(**(self.data | changes))

    def test_unknown_field_rejected(self):
        with self.assertRaises(TypeError):
            LabConfig(**(self.data | {"train": True}))


class EvidenceTests(unittest.TestCase):
    def test_pass_requires_evidence(self):
        with self.assertRaises(ValueError):
            Check("gpu", Status.PASS, "diagnose")

    def test_pass_cannot_have_error(self):
        with self.assertRaises(ValueError):
            Check("gpu", Status.PASS, "diagnose", ["log"], error="failure")

    def test_fail_and_blocked_require_explanation(self):
        for status in (Status.FAIL, Status.BLOCKED):
            with self.subTest(status=status), self.assertRaises(ValueError):
                Check("gpu", status, "diagnose")

    def test_unknown_status_rejected(self):
        with self.assertRaises(ValueError):
            Check("gpu", "SAFE", "diagnose")

    def test_status_json(self):
        result = Check("cpu", Status.PASS, "unittest", ["log"]).to_dict()
        self.assertEqual(json.loads(json.dumps(result))["status"], "PASS")

    def test_write_once_and_utf8(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested/evidence.json"
            write_json_new(path, {"note": "kiểm thử"})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_json_new(path, {"changed": True})
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(json.loads(before)["note"], "kiểm thử")

    def test_nonfinite_json_rejected_without_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            with self.assertRaises(ValueError):
                write_json_new(path, {"loss": float("nan")})
            self.assertFalse(path.exists())

    def test_checksum_and_missing_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact"
            path.write_bytes(b"abc")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"abc").hexdigest())
            with self.assertRaises(FileNotFoundError):
                sha256_file(path.parent / "missing")

    def test_manifest_records_unknown_revisions_and_no_metrics(self):
        cfg = load_config(ROOT / "configs/ms00.json")
        manifest = build_manifest(cfg, {}, [], None)
        self.assertEqual(manifest["status"], "NOT_RUN")
        self.assertEqual(manifest["metrics"], {})
        self.assertIsNone(manifest["model_revision"])
        self.assertTrue(all(x is None for x in manifest["dataset_revisions"].values()))
        self.assertNotEqual(manifest["run_id"], build_manifest(cfg, {}, [], None)["run_id"])

    def test_manifest_bad_git_sha(self):
        with self.assertRaises(ValueError):
            build_manifest(load_config(ROOT / "configs/ms00.json"), {}, [], "main")

    def test_manifest_config_digest_changes(self):
        cfg = load_config(ROOT / "configs/ms00.json")
        other = LabConfig(**(asdict(cfg) | {"seed": cfg.seed + 1}))
        self.assertNotEqual(build_manifest(cfg, {}, [], None)["config_sha256"],
                            build_manifest(other, {}, [], None)["config_sha256"])


class EnvironmentTests(unittest.TestCase):
    def test_git_unavailable(self):
        with patch("src.utils.environment.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(git_info("."), {"sha": None, "dirty": None})

    def test_git_clean_and_dirty(self):
        for changes, expected in (("", False), ("?? file", True)):
            with patch("src.utils.environment.subprocess.run", side_effect=[
                subprocess.CompletedProcess([], 0, "a" * 40),
                subprocess.CompletedProcess([], 0, changes)]):
                self.assertEqual(git_info(".")["dirty"], expected)

    def test_git_timeout(self):
        with patch("src.utils.environment.subprocess.run", side_effect=subprocess.TimeoutExpired("git", 10)):
            self.assertIsNone(git_info(".")["sha"])

    def test_diagnostics_when_torch_missing(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", {"torch": None}):
            result = collect_environment(folder)
        self.assertEqual(result["cuda"]["status"], "BLOCKED")
        self.assertEqual(result["cuda"]["smoke_test_status"], "NOT_RUN")
        self.assertIn("error", result["cuda"])
        self.assertGreater(result["disk"]["total_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
