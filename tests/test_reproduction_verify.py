"""Tests for formal reproduction CLI and post-run verification."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from wdn_ld import paths
from wdn_ld.experiments import __main__ as experiments_cli
from wdn_ld.experiments.RFLOMA import reproduction, reproduction_verify


PAPER_TEX_PATH = (
    Path(__file__).resolve().parents[1]
    / "leak_detection/documentation/manuscript/asce_jwrpm/latex_source/manuscript.tex"
)


def _paper_event_rows(tex_path):
    text = Path(tex_path).read_text(encoding="utf-8")
    return [
        [cell.strip() for cell in line.strip().strip(chr(92)).split("&")]
        for line in text.splitlines()
        if re.match(r"^\s*p\d+\s*&\s*201[89]-\d+-\d+ ", line) and line.count("&") == 5
    ]


class ReproductionCliTests(unittest.TestCase):
    def test_reproduce_forwards_options(self):
        result = {
            "run_root": Path("root"),
            "run_id": "trial",
            "summary_path": Path("summary.csv"),
            "scores": {"baseline": {"S": 1.0}},
        }
        with patch.object(reproduction, "run_reproduction", return_value=result) as run:
            experiments_cli.main([
                "reproduce", "--mse-backend", "sklearn", "--ucrt", "ucrt.dll",
                "--export-pressure-csv",
            ])
        run.assert_called_once_with(
            mse_backend="sklearn", runtime_path=Path("ucrt.dll"),
            export_pressure_csv=True,
        )

    def test_verify_cli_exits_nonzero_on_failed_audit(self):
        summary = {"passed": False, "errors": ["bad"], "cases": {}}
        with patch.object(reproduction_verify, "verify_reproduction", return_value=summary) as verify:
            with self.assertRaises(SystemExit) as context:
                experiments_cli.main(["verify-reproduction", "--reference-models", "models"])
        self.assertEqual(context.exception.code, 1)
        verify.assert_called_once_with(
            targets_path=None, reference_models=Path("models"), write_report=True
        )


class ReproductionVerifyTests(unittest.TestCase):
    def test_verify_reports_missing_outputs_without_touching_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with patch.multiple(paths, RUN_ROOT=root, RUN_ID="verify-trial"):
                summary = reproduction_verify.verify_reproduction(write_report=False)
        self.assertFalse(summary["passed"])
        self.assertTrue(any("Missing active score file" in error for error in summary["errors"]))

    def test_paper_event_table_parser_returns_66_rows(self):
        if not PAPER_TEX_PATH.is_file():
            self.skipTest("paper LaTeX source is not present")
        expected = json.loads(reproduction_verify.REFERENCE.read_text(encoding="utf-8"))
        self.assertEqual(_paper_event_rows(PAPER_TEX_PATH), expected["events"])


if __name__ == "__main__":
    unittest.main()
