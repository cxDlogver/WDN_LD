"""Unit tests for SFLI parameters, feedback, results and storage protocol."""

import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld import paths
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.baseline_feedback import (
    apply_baseline_feedback,
)
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    SFLI_DEFAULTS,
    LeakageDetectionDetails,
    LeakageDetectionResult,
    detect_leakage,
    init_sfli_params,
    leakage_result_to_dict,
    resolve_sfli_params,
)


class SFLIParameterTests(unittest.TestCase):
    def test_defaults_and_independent_copies(self):
        for zone, expected in SFLI_DEFAULTS.items():
            params = init_sfli_params(zone)
            self.assertEqual(params, expected)
            params["leak_thresh"] = 999
            self.assertEqual(init_sfli_params(zone), expected)

    def test_resolve_overrides_without_mutating_defaults(self):
        base = init_sfli_params("AB")
        resolved = resolve_sfli_params("AB", {"leak_thresh": 0.5, "tolerate_noise": False})
        self.assertEqual(resolved["leak_thresh"], 0.5)
        self.assertFalse(resolved["tolerate_noise"])
        self.assertEqual(init_sfli_params("AB"), base)
        self.assertIsNot(resolved, init_sfli_params("AB"))

    def test_unknown_zone_and_keys(self):
        with self.assertRaises(ValueError):
            init_sfli_params("D")
        with self.assertRaises(ValueError):
            resolve_sfli_params("D")
        with self.assertRaises(ValueError):
            detect_leakage(pd.DataFrame(), zone="D")
        with self.assertRaises(KeyError):
            resolve_sfli_params("AB", {"max_leak": 5})
        with self.assertRaises(KeyError):
            resolve_sfli_params("C", {"unknown": 1})

    def test_invalid_threshold_values(self):
        for key in ("leak_thresh", "th_diff1", "th_diff4", "th_diff7"):
            for value in (0, -0.1, np.nan, np.inf, True, "0.2", None):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        resolve_sfli_params("AB", {key: value})

    def test_boolean_and_day_validation(self):
        for value in (1, 0, "yes", None):
            with self.assertRaises(ValueError):
                resolve_sfli_params("AB", {"tolerate_noise": value})
        resolved = resolve_sfli_params("AB", {"tolerate_noise": np.bool_(False)})
        self.assertFalse(resolved["tolerate_noise"])
        for key in ("noise_tolerance_days", "min_leak_days_for_noise"):
            for value in (-1, 1.5, True, "3", None):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        resolve_sfli_params("AB", {key: value})
        boundary = resolve_sfli_params("AB", {"noise_tolerance_days": 0, "min_leak_days_for_noise": 0})
        self.assertEqual(boundary["noise_tolerance_days"], 0)
        self.assertEqual(boundary["min_leak_days_for_noise"], 0)

    def test_detect_leakage_validates_input(self):
        with self.assertRaises(TypeError):
            detect_leakage([1, 2, 3], zone="AB")
        with self.assertRaises(TypeError):
            detect_leakage(pd.DataFrame({"n1": [1.0]}), zone="C")


class BaselineFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2020-01-01", periods=4, freq="D")
        self.working = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0], "b": [5.0, 6.0, 7.0, 8.0], "c": [9.0, 9.0, 9.0, 9.0]},
            index=self.index,
        )
        self.offset = pd.DataFrame(0.0, index=self.index, columns=self.working.columns)

    def test_leak_and_end_shift_all_days_from_feedback_time(self):
        for feedback_type in ("Leak", "End"):
            with self.subTest(feedback_type=feedback_type):
                working = self.working.copy()
                offset = self.offset.copy()
                values = apply_baseline_feedback(
                    working, offset, ["a", "b"], self.index[2], feedback_type
                )
                pd.testing.assert_series_equal(
                    values, pd.Series({"a": 3.0, "b": 7.0}, name="baseline_feedback_value")
                )
                np.testing.assert_allclose(working["a"], [-2.0, -1.0, 0.0, 1.0])
                np.testing.assert_allclose(working["b"], [-2.0, -1.0, 0.0, 1.0])
                np.testing.assert_allclose(working["c"], [9.0, 9.0, 9.0, 9.0])
                np.testing.assert_allclose(offset.loc[self.index[2]:, "a"], [3.0, 3.0])
                np.testing.assert_allclose(offset.loc[:self.index[1], "a"], [0.0, 0.0])
                np.testing.assert_allclose(offset.loc[self.index[2]:, "b"], [7.0, 7.0])
                np.testing.assert_allclose(offset["c"], [0.0] * 4)

    def test_negative_feedback_uses_minimum_negative_value(self):
        working = self.working.copy()
        working.loc[self.index[2], ["a", "b"]] = [-2.0, 1.0]
        offset = self.offset.copy()
        values = apply_baseline_feedback(working, offset, ["a", "b"], self.index[2], "Neg")
        pd.testing.assert_series_equal(
            values, pd.Series({"a": -2.0, "b": -2.0}, name="baseline_feedback_value")
        )
        np.testing.assert_allclose(working["a"], [1.0 + 2.0, 2.0 + 2.0, 0.0, 4.0 + 2.0])
        np.testing.assert_allclose(working["b"], [7.0, 8.0, 3.0, 10.0])
        np.testing.assert_allclose(offset.loc[self.index[2]:, ["a", "b"]], [[-2.0, -2.0], [-2.0, -2.0]])

    def test_negative_feedback_without_negative_pressure_is_noop(self):
        working = self.working.copy()
        offset = self.offset.copy()
        values = apply_baseline_feedback(working, offset, ["a", "b"], self.index[2], "Neg")
        pd.testing.assert_series_equal(
            values, pd.Series({"a": 0.0, "b": 0.0}, name="baseline_feedback_value")
        )
        pd.testing.assert_frame_equal(working, self.working)
        pd.testing.assert_frame_equal(offset, self.offset)

    def test_invalid_feedback_type(self):
        with self.assertRaises(ValueError):
            apply_baseline_feedback(self.working, self.offset, ["a"], self.index[0], "Other")


class ResultProtocolTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2020-01-01", periods=8, freq="D")
        values = np.zeros((8, len(DMA_C_sensors)))
        values[3:, :] = np.array([1.0, 2.0, 4.0, 8.0, 12.0])[:, None]
        self.pressure = pd.DataFrame(values, index=index, columns=DMA_C_sensors)

    def test_result_schema_and_detail_columns(self):
        result = detect_leakage(self.pressure, zone="C", return_details=True)
        self.assertEqual(result.zone, "C")
        self.assertEqual(result.sfli_params, SFLI_DEFAULTS["C"])
        self.assertIsInstance(result, LeakageDetectionResult)
        self.assertIsInstance(result.details, LeakageDetectionDetails)
        expected_columns = [
            "reference_pressure_diff", "diff_1d", "diff_4d", "diff_7d", "state",
            "leak_score", "end_score", "noise_score", "accumulated_leak_pressure",
            "leak_days", "leak_start_flag", "baseline_feedback_flag", "alarm_flag",
        ]
        self.assertEqual(list(result.details.sensor_detection_records), list(DMA_C_sensors))
        for frame in result.details.sensor_detection_records.values():
            self.assertEqual(set(frame.columns), set(expected_columns))
            self.assertNotIn("neg_cum", frame.columns)
            self.assertFalse(frame["alarm_flag"].fillna(False).astype(bool).all())
        inference = result.details.fuzzy_inference_records
        rules = result.details.fuzzy_rule_scores
        self.assertEqual(list(inference), list(DMA_C_sensors))
        self.assertEqual(len(rules["n1"].columns), 27)
        self.assertEqual(list(rules["n1"].columns), [f"rule_{i:02d}" for i in range(1, 28)])
        for frame in inference.values():
            self.assertEqual(len(frame), len(self.pressure))
            for column in (
                "reference_pressure_diff", "diff_1d", "diff_4d", "diff_7d",
                "TH_DIFF1", "TH_DIFF4", "TH_DIFF7",
                "mu_diff1_ND", "mu_diff1_Z", "mu_diff1_PD",
                "mu_diff4_ND", "mu_diff4_Z", "mu_diff4_PD",
                "mu_diff7_ND", "mu_diff7_Z", "mu_diff7_PD", "fuzzy_state",
            ):
                self.assertIn(column, frame.columns)
            np.testing.assert_allclose(frame["TH_DIFF1"], 1.0 * (frame["reference_pressure_diff"] + 0.1))
            self.assertTrue(frame["fuzzy_state"].isin(["Leak", "End", "Noise"]).all())
        feedback = result.details.baseline_feedback_records
        self.assertEqual(list(feedback.columns), [
            "feedback_time", "feedback_start_time", "feedback_type",
            "sensor", "baseline_feedback_value",
        ])

    def test_alarm_pressure_uses_detection_snapshot(self):
        result = detect_leakage(self.pressure, zone="C")
        if result.alarm_records.empty:
            self.assertTrue(result.alarm_pressure_diff.empty)
            self.assertEqual(list(result.alarm_pressure_diff.columns), list(DMA_C_sensors))
        else:
            times = list(result.alarm_records["alarm_time"])
            pd.testing.assert_frame_equal(
                result.alarm_pressure_diff,
                result.detection_pressure_diff.loc[times, list(DMA_C_sensors)].astype(float),
            )

    def test_serialization_roundtrip_and_optional_details(self):
        result = detect_leakage(self.pressure, zone="C", return_details=True)
        payload = leakage_result_to_dict(
            result, network="ideal", period="2018_2019", variant="full",
        )
        self.assertIs(type(payload), dict)
        self.assertEqual(
            set(payload),
            {"zone", "network", "period", "variant", "sfli_params",
             "leak_start_records", "alarm_records", "detection_pressure_diff",
             "alarm_pressure_diff"},
        )
        self.assertNotIn("details", payload)
        restored = pickle.loads(pickle.dumps(payload))
        self.assertTrue(restored["leak_start_records"].equals(result.leak_start_records))
        pd.testing.assert_frame_equal(
            restored["detection_pressure_diff"], result.detection_pressure_diff
        )
        detailed = leakage_result_to_dict(
            result, network="ideal", period="2018_2019", variant="full", include_details=True,
        )
        self.assertIn("details", detailed)
        self.assertEqual(
            set(detailed["details"]),
            {"daily_pressure_diff", "working_pressure_diff", "baseline_offset",
             "sensor_detection_records", "fuzzy_inference_records", "fuzzy_rule_scores",
             "baseline_feedback_records"},
        )


class LeakageDetectionPathsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.out = self.root / "out"
        env = patch.multiple(paths, REPOSITORY=self.root, RUN_ROOT=self.out, RUN_ID="trial")
        env.start()
        self.addCleanup(env.stop)

    def test_filename_validation(self):
        self.assertEqual(
            paths.leakage_detection_filename("ideal", "2018_2019", "full", "AB"),
            "leak_detection_ideal_2018_2019_full_AB.pickle",
        )
        self.assertEqual(
            paths.leakage_detection_filename("real", "2018", "no-fuzzy-inference", "C"),
            "leak_detection_real_2018_no-fuzzy-inference_C.pickle",
        )
        self.assertEqual(
            paths.leakage_detection_filename("real", "2018", "no-fis", "C"),
            "leak_detection_real_2018_no-fuzzy-inference_C.pickle",
        )
        for args in (
            ("other", "2018", "full", "AB"),
            ("ideal", "2020", "full", "AB"),
            ("ideal", "2018", "unknown", "AB"),
            ("ideal", "2018", "full", "D"),
        ):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    paths.leakage_detection_filename(*args)

    def test_output_and_read_without_history_fallback(self):
        target = paths.leakage_detection_output("ideal", "2018_2019", "full", "AB")
        self.assertEqual(
            target,
            self.out / "leak_detection/results/leak_detection_ideal_2018_2019_full_AB.pickle",
        )
        self.assertFalse(paths.leakage_detection_input("ideal", "2018_2019", "full", "AB").exists())
        paths.save_pickle(target, {"zone": "AB"})
        self.assertEqual(paths.leakage_detection_input("ideal", "2018_2019", "full", "AB"), target)
        with self.assertRaises(ValueError):
            paths.prepared_output("leak_detection_ideal_2018_unknown_AB.pickle")

    def test_input_falls_back_to_legacy_variant_filename(self):
        legacy = paths.prepared_output("leak_detection_real_2018_no-fis_C.pickle")
        paths.save_pickle(legacy, {"variant": "no-fis"})
        canonical = paths.leakage_detection_filename(
            "real", "2018", "no-fuzzy-inference", "C"
        )
        self.assertFalse(
            paths.prepared_input(canonical).is_file()
        )
        self.assertEqual(
            paths.leakage_detection_input("real", "2018", "no-fuzzy-inference", "C"),
            legacy,
        )


if __name__ == "__main__":
    unittest.main()
