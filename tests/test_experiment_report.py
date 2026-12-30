"""Tests for report table assembly and the report command sources."""

import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from wdn_ld.experiments import __main__ as experiments_cli
from wdn_ld.experiments.RFLOMA import experiment_report
from wdn_ld.experiments.RFLOMA.experiment_cases import CASES


def score(index):
    return {
        "S": float(index * 100),
        "tp": index,
        "total": 33,
        "fp": index % 3,
        "cost_r": 500.0 * (index + 1),
    }


class WriteTablesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _run(self, names):
        scores = {name: score(i) for i, name in enumerate(names)}
        with patch.object(
            experiment_report, "detection_result_output",
            side_effect=lambda filename: self.root / filename,
        ):
            with patch("sys.stdout", new_callable=StringIO) as output:
                path = experiment_report.write_tables(scores)
        return path, output.getvalue()

    def test_table_generation_for_selected_case_subsets(self):
        all_names = list(CASES)
        cases = [
            (["baseline"], 1, False, False, True),
            (["no-dhfc-correction", "no-baseline-rectification", "no-fuzzy-inference", "baseline"],
             4, True, False, True),
            (["baseline", "transfer"], 2, False, True, True),
            (all_names, 7, True, True, False),
            (["no-dhfc-correction", "no-baseline-rectification", "baseline"], 3, False, False, True),
        ]
        for names, rows, has_ablation, has_transform, warns in cases:
            with self.subTest(names=names):
                for filename in ("ablation.csv", "transform.csv", "experiment_summary.csv"):
                    path = self.root / filename
                    if path.exists():
                        path.unlink()
                path, stdout = self._run(names)
                self.assertEqual(path, self.root / "experiment_summary.csv")
                summary = pd.read_csv(path)
                self.assertEqual(len(summary), rows)
                self.assertEqual((self.root / "ablation.csv").exists(), has_ablation)
                self.assertEqual((self.root / "transform.csv").exists(), has_transform)
                self.assertEqual("Skipping" in stdout, warns)


    def test_legacy_ablation_scores_map_to_canonical_names_and_labels(self):
        path, _ = self._run(["no-correction", "no-removal", "no-fis", "baseline"])
        summary = pd.read_csv(path)
        self.assertEqual(
            summary["case"].tolist(),
            ["no-dhfc-correction", "no-baseline-rectification", "no-fuzzy-inference", "baseline"],
        )
        ablation = pd.read_csv(self.root / "ablation.csv")
        self.assertEqual(
            list(ablation.columns),
            ["No DHFC correction", "No baseline rectification", "No fuzzy inference (CUSUM)", "RFLOMA"],
        )


class ReportCliTests(unittest.TestCase):
    def test_direct_report_reads_historical_or_current_scores(self):
        fake_scores = {"baseline": score(1)}
        with patch.object(experiment_report, "read_scores", return_value=fake_scores) as read_scores, \
             patch.object(experiment_report, "write_tables", return_value="summary.csv") as write_tables, \
             patch("wdn_ld.paths.historical_outputs", return_value=Path("historical")) as historical, \
             patch("wdn_ld.paths.output_directory", return_value=Path("current")) as current:
            experiments_cli.main(["report", "--case", "baseline"])
            read_scores.assert_called_once_with(["baseline"], Path("historical"))
            historical.assert_called_once()
            current.assert_not_called()
            write_tables.assert_called_once_with(fake_scores)
        with patch.object(experiment_report, "read_scores", return_value=fake_scores) as read_scores, \
             patch.object(experiment_report, "write_tables", return_value="summary.csv"), \
             patch("wdn_ld.paths.output_directory", return_value=Path("current")) as current:
            experiments_cli.main(["report", "--run", "--case", "baseline"])
            read_scores.assert_called_once_with(["baseline"], Path("current"))
            current.assert_called_once()

    def test_report_from_csv_rescores_and_saves(self):
        result = ("AB", "C", {"S": 1.0, "tp": 1, "total": 1, "fp": 0})
        with tempfile.TemporaryDirectory() as temp, \
             patch("wdn_ld.experiments.RFLOMA.evaluation.rescore_case", return_value=result) as rescore, \
             patch("wdn_ld.experiments.RFLOMA.evaluation.save_case_score") as save, \
             patch.object(experiment_report, "write_tables", return_value="summary.csv") as write_tables:
            experiments_cli.main(["report", "--from-csv", temp, "--case", "baseline"])
        rescore.assert_called_once_with(CASES["baseline"], Path(temp), from_csv=True)
        save.assert_called_once_with(CASES["baseline"], result)
        write_tables.assert_called_once_with({"baseline": result[-1]})

    def test_report_from_localization_reads_current_or_historical_source(self):
        result = ("AB", "C", {"S": 1.0, "tp": 1, "total": 1, "fp": 0})
        with patch("wdn_ld.experiments.RFLOMA.evaluation.rescore_case", return_value=result) as rescore, \
             patch("wdn_ld.experiments.RFLOMA.evaluation.save_case_score") as save, \
             patch.object(experiment_report, "write_tables", return_value="summary.csv"), \
             patch("wdn_ld.paths.historical_outputs", return_value=Path("historical")) as historical:
            experiments_cli.main(["report", "--from-localization", "--case", "baseline"])
            rescore.assert_called_once_with(CASES["baseline"], Path("historical"), from_csv=False)
            save.assert_called_once_with(CASES["baseline"], result)
        with patch("wdn_ld.experiments.RFLOMA.evaluation.rescore_case", return_value=result) as rescore, \
             patch("wdn_ld.experiments.RFLOMA.evaluation.save_case_score"), \
             patch.object(experiment_report, "write_tables", return_value="summary.csv"), \
             patch("wdn_ld.paths.output_directory", return_value=Path("current")) as current:
            experiments_cli.main(["report", "--from-localization", "--run", "--case", "baseline"])
            rescore.assert_called_once_with(CASES["baseline"], Path("current"), from_csv=False)
            current.assert_called_once()

    def test_report_accepts_legacy_case_alias_and_normalizes_it(self):
        fake_scores = {"no-fuzzy-inference": score(1)}
        with patch.object(experiment_report, "read_scores", return_value=fake_scores) as read_scores, \
             patch.object(experiment_report, "write_tables", return_value="summary.csv") as write_tables, \
             patch("wdn_ld.paths.historical_outputs", return_value=Path("historical")):
            experiments_cli.main(["report", "--case", "no-fis"])
            read_scores.assert_called_once_with(["no-fuzzy-inference"], Path("historical"))
            write_tables.assert_called_once_with(fake_scores)

    def test_read_scores_falls_back_to_legacy_score_filename(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            score_value = score(2)
            pd.to_pickle((None, None, score_value), root / "no_fis_leak_detection_ABC.pickle")
            scores = experiment_report.read_scores(["no-fuzzy-inference"], root)
        self.assertEqual(scores, {"no-fuzzy-inference": score_value})

    def test_read_scores_prefers_canonical_file_over_legacy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old_score, new_score = score(1), score(2)
            pd.to_pickle((None, None, old_score), root / "no_fis_leak_detection_ABC.pickle")
            pd.to_pickle((None, None, new_score), root / "no_fuzzy_inference_leak_detection_ABC.pickle")
            scores = experiment_report.read_scores(["no-fuzzy-inference"], root)
        self.assertEqual(scores, {"no-fuzzy-inference": new_score})

    def test_report_source_options_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(SystemExit):
                experiments_cli.main(["report", "--from-csv", temp, "--run"])
            with self.assertRaises(SystemExit):
                experiments_cli.main(["report", "--from-csv", temp, "--from-localization"])


if __name__ == "__main__":
    unittest.main()
