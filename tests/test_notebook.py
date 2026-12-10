"""Validate notebook code and execute its offline path without a GPU claim."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.nb = json.loads((ROOT / "notebooks/00_setup.ipynb").read_text(encoding="utf-8"))

    def test_format_and_source_integrity(self):
        self.assertEqual(self.nb["nbformat"], 4)
        source = (ROOT / "src/utils/environment.py").read_text(encoding="utf-8")
        self.assertEqual(self.nb["metadata"]["ms00_diagnostics_source_sha256"],
                         hashlib.sha256(source.encode()).hexdigest())
        embedded = next(c for c in self.nb["cells"] if c["id"] == "diagnostics-module")
        self.assertEqual("".join(embedded["source"]), source.split('\nif __name__ == "__main__":')[0] + "\n")
        for cell in self.nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_execute_local_no_drive_path(self):
        original = Path.cwd()
        namespace = {"__name__": "notebook"}
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                with contextlib.redirect_stdout(io.StringIO()):
                    for cell in self.nb["cells"]:
                        if cell["cell_type"] == "code":
                            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
                reports = list(Path("results/compatibility").glob("ms00-setup-*.json"))
                self.assertEqual(len(reports), 1)
                report = json.loads(reports[0].read_text(encoding="utf-8"))
                self.assertEqual(report["training_status"], "NOT_RUN")
                self.assertEqual(report["drive"]["status"], "NOT_RUN")
                self.assertEqual(report["cuda"]["smoke_test_status"], "NOT_RUN")
                self.assertIsNone(report["git"]["sha"])
            finally:
                os.chdir(original)
