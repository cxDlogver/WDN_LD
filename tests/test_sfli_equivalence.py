"""Compare the refactored SFLI detector with frozen legacy outputs."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from wdn_ld.experiments.RFLOMA.ablation_studies.detectors import run_no_noise_tolerance
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    detect_leakage,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sfli_baseline" / "legacy_equivalence.pkl.gz"

COLUMN_MAP = {
    "origin_data": "reference_pressure_diff",
    "diff_1": "diff_1d",
    "diff_4": "diff_4d",
    "diff_7": "diff_7d",
    "State": "state",
    "Leak": "leak_score",
    "End": "end_score",
    "Noise": "noise_score",
    "leak_cum": "accumulated_leak_pressure",
    "leak_days": "leak_days",
    "leak_flag": "leak_start_flag",
    "model_correction": "baseline_feedback_flag",
    "detection_flag": "alarm_flag",
}
FLAG_COLUMNS = {"leak_flag", "model_correction", "detection_flag"}


def legacy_summary(fis_result):
    leak_records, detect_records = [], []
    for sensor, frame in fis_result.items():
        if not isinstance(frame.index, pd.DatetimeIndex):
            continue
        if "leak_flag" in frame.columns:
            leak_records.extend((t, sensor) for t in frame.index[frame["leak_flag"] == True])
        if "detection_flag" in frame.columns:
            detect_records.extend((t, sensor) for t in frame.index[frame["detection_flag"] == True])
    leak_df = pd.DataFrame(leak_records, columns=["leak_start_time", "sensor"])
    detect_df = pd.DataFrame(detect_records, columns=["alarm_time", "sensor"])
    if leak_df.empty:
        leak_table = pd.DataFrame(columns=["leak_start_time", "sensors"])
    else:
        leak_table = (
            leak_df.groupby("leak_start_time")["sensor"].apply(list)
            .reset_index().rename(columns={"sensor": "sensors"})
            .sort_values("leak_start_time").reset_index(drop=True)
        )
    if detect_df.empty:
        alarm_table = pd.DataFrame(columns=["alarm_time", "sensors"])
    else:
        alarm_table = (
            detect_df.groupby("alarm_time")["sensor"].apply(list)
            .reset_index().rename(columns={"sensor": "sensors"})
            .sort_values("alarm_time").reset_index(drop=True)
        )
    sensor_leak = {}
    for _, row in leak_table.iterrows():
        for sensor in row["sensors"]:
            sensor_leak.setdefault(sensor, []).append(row["leak_start_time"])
    latest = []
    for _, row in alarm_table.iterrows():
        candidates = []
        for sensor in row["sensors"]:
            valid = [t for t in sensor_leak.get(sensor, []) if t <= row["alarm_time"]]
            if valid:
                candidates.append(max(valid))
        latest.append(max(candidates) if candidates else pd.NaT)
    alarm_table["latest_leak_start_time"] = latest
    return leak_table, alarm_table


class SFLIEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = pd.read_pickle(FIXTURE)
        cls.results = {
            name: detect_leakage(
                case["input"],
                zone=case["zone"],
                params=cls._params(case),
                sensors=case["sensors"],
                return_details=True,
            )
            for name, case in cls.cases.items()
        }

    @staticmethod
    def _params(case):
        params = dict(case["params"])
        if not case["tolerate_noise"]:
            params["tolerate_noise"] = False
        return params

    def _assert_matches_legacy(self, case, result):
        old_fis, old_work, old_det, old_corr = case["output"]
        details = result.details
        pd.testing.assert_frame_equal(
            details.working_pressure_diff, old_work, check_names=False, check_freq=False
        )
        pd.testing.assert_frame_equal(
            result.detection_pressure_diff, old_det, check_names=False, check_freq=False
        )
        pd.testing.assert_frame_equal(
            details.baseline_offset, old_corr, check_names=False, check_freq=False,
            check_dtype=False,
        )

        for sensor, old_frame in old_fis.items():
            new_frame = details.sensor_detection_records[sensor]
            self.assertTrue(old_frame.index.equals(new_frame.index))
            self.assertEqual(set(new_frame.columns), set(COLUMN_MAP.values()))
            for old_col, new_col in COLUMN_MAP.items():
                a = old_frame[old_col]
                b = new_frame[new_col]
                if old_col in FLAG_COLUMNS:
                    np.testing.assert_array_equal(
                        a.fillna(False).astype(bool).to_numpy(),
                        b.fillna(False).astype(bool).to_numpy(),
                    )
                elif old_col == "State":
                    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
                else:
                    np.testing.assert_allclose(
                        pd.to_numeric(a).to_numpy(),
                        pd.to_numeric(b).to_numpy(),
                        rtol=0, atol=0, equal_nan=True,
                    )

        old_leaks, old_alarms = legacy_summary(old_fis)
        self.assertTrue(old_leaks.equals(result.leak_start_records))
        self.assertTrue(old_alarms.equals(result.alarm_records))

        alarm_times = list(result.alarm_records["alarm_time"]) if not result.alarm_records.empty else []
        if alarm_times:
            np.testing.assert_allclose(
                result.alarm_pressure_diff.to_numpy(),
                result.detection_pressure_diff.loc[alarm_times, case["sensors"]].to_numpy(),
                rtol=0, atol=0,
            )
            self.assertEqual(list(result.alarm_pressure_diff.columns), list(case["sensors"]))
        else:
            self.assertTrue(result.alarm_pressure_diff.empty)

    def test_all_frozen_cases_match_legacy_outputs(self):
        for name, case in self.cases.items():
            with self.subTest(case=name):
                self._assert_matches_legacy(case, self.results[name])

    def test_fixture_covers_all_feedback_types(self):
        expected = {
            "ab_sample": {"Leak", "End"},
            "c_sample": {"Leak", "Neg"},
            "zero_series": set(),
        }
        for name, types in expected.items():
            found = set(self.results[name].details.baseline_feedback_records["feedback_type"])
            self.assertEqual(found, types)

    def test_details_toggle_does_not_change_results(self):
        case = self.cases["c_sample"]
        params = self._params(case)
        plain = detect_leakage(case["input"], zone="C", params=params, sensors=case["sensors"])
        detailed = self.results["c_sample"]
        self.assertIsNone(plain.details)
        self.assertIsNotNone(detailed.details)
        pd.testing.assert_frame_equal(plain.detection_pressure_diff, detailed.detection_pressure_diff)
        pd.testing.assert_frame_equal(plain.alarm_pressure_diff, detailed.alarm_pressure_diff)
        self.assertTrue(plain.leak_start_records.equals(detailed.leak_start_records))
        self.assertTrue(plain.alarm_records.equals(detailed.alarm_records))
        self.assertEqual(plain.sfli_params, detailed.sfli_params)

    def test_no_noise_tolerance_matches_legacy_and_variant(self):
        case = self.cases["ab_no_state"]
        result = self.results["ab_no_state"]
        self._assert_matches_legacy(case, result)
        variant = run_no_noise_tolerance(case["input"], zone="AB", params=case["params"], sensors=case["sensors"])
        pd.testing.assert_frame_equal(variant.detection_pressure_diff, result.detection_pressure_diff)
        self.assertTrue(variant.alarm_records.equals(result.alarm_records))
        self.assertFalse(variant.sfli_params["tolerate_noise"])


if __name__ == "__main__":
    unittest.main()
