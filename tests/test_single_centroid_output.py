"""Tests for RFLOMA single-centroid CSV output and detection-field join."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from wdn_ld import paths
from wdn_ld.experiments.RFLOMA.experiment_cases import CASES
from wdn_ld.experiments.RFLOMA.experiment import (
    LOCATION_COLUMNS,
    assemble_single_centroid_table,
    write_single_centroid_locations,
)


class SingleCentroidOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.out = self.root / "out"
        env = patch.multiple(paths, REPOSITORY=self.root, RUN_ROOT=self.out, RUN_ID="trial")
        env.start()
        self.addCleanup(env.stop)
        self.alarms = pd.DataFrame({
            "alarm_time": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "sensors": [["s1"], ["s1"], ["s1"]],
            "latest_leak_start_time": pd.to_datetime(["2019-12-25", "2019-12-30", "2020-01-01"]),
        })
        self.positions = pd.DataFrame({
            "time": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "x_center": [10.5, 30.5],
            "y_center": [20.5, 40.5],
        })

    def test_assemble_joins_by_alarm_time_and_skips_unlocalized_day(self):
        table = assemble_single_centroid_table(self.positions, self.alarms)
        self.assertEqual(list(table.columns), LOCATION_COLUMNS)
        self.assertEqual(len(table), 2)
        self.assertEqual(list(table["alarm_time"]), list(pd.to_datetime(["2020-01-01", "2020-01-03"])))
        self.assertEqual(
            list(table["latest_leak_start_time"]),
            list(pd.to_datetime(["2019-12-25", "2020-01-01"])),
        )
        self.assertAlmostEqual(table.loc[1, "x_center"], 30.5)

    def test_assemble_rejects_missing_or_duplicate_alarm_times(self):
        missing = self.alarms.iloc[:2]
        with self.assertRaises(ValueError):
            assemble_single_centroid_table(self.positions, missing)
        duplicate = pd.concat([self.alarms, self.alarms.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            assemble_single_centroid_table(self.positions, duplicate)
        with self.assertRaises(ValueError):
            assemble_single_centroid_table(self.positions, self.alarms[["alarm_time"]])

    def test_write_outputs_under_results_and_leaves_old_files_untouched(self):
        case = SimpleNamespace(case_token="")
        detection = {
            "AB": SimpleNamespace(alarm_records=self.alarms),
            "C": SimpleNamespace(alarm_records=self.alarms.iloc[0:0].copy()),
        }
        old_file = paths.localization_result_output("leak_location_AB.pickle")
        old_file.parent.mkdir(parents=True, exist_ok=True)
        old_file.write_bytes(b"old detail")
        written = write_single_centroid_locations(
            case, detection, {"AB": self.positions, "C": self.positions.iloc[0:0]}
        )
        self.assertEqual(
            written["AB"],
            self.out / "leak_localization/results/single_centroid_locations_AB.csv",
        )
        frame = pd.read_csv(written["AB"], parse_dates=["alarm_time", "latest_leak_start_time"])
        self.assertEqual(list(frame.columns), LOCATION_COLUMNS)
        self.assertEqual(len(frame), 2)
        self.assertEqual(old_file.read_bytes(), b"old detail")
        self.assertEqual(
            written["C"].read_text(encoding="utf-8").strip(),
            "alarm_time,latest_leak_start_time,x_center,y_center",
        )
        self.assertFalse((self.root / "experimental_results").exists())

    def test_write_uses_case_token_and_custom_run_root(self):
        case = SimpleNamespace(case_token="no_fuzzy_inference")
        detection = {"AB": SimpleNamespace(alarm_records=self.alarms)}
        written = write_single_centroid_locations(
            case, detection, {"AB": self.positions}
        )
        self.assertEqual(
            written["AB"].name, "single_centroid_locations_no_fuzzy_inference_AB.csv"
        )
        self.assertEqual(CASES["no-fuzzy-inference"].locations_file("AB"), written["AB"].name)
        self.assertEqual(CASES["baseline"].locations_file("C"), "single_centroid_locations_C.csv")
        self.assertTrue(
            str(written["AB"]).startswith(str(self.out / "leak_localization" / "results"))
        )

    def test_invalid_coordinates_fail_before_writing(self):
        case = SimpleNamespace(case_token="")
        bad = self.positions.copy()
        bad.loc[0, "x_center"] = np.nan
        with self.assertRaises(ValueError):
            write_single_centroid_locations(
                case,
                {"AB": SimpleNamespace(alarm_records=self.alarms)},
                {"AB": bad},
            )
        self.assertFalse(paths.single_centroid_locations_output("AB").exists())


if __name__ == "__main__":
    unittest.main()
