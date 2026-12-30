"""Unit tests for single-centroid localization interfaces."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from wdn_ld.leak_localization.methods.single_centroid import (
    DEFAULT_SINGLE_CENTROID_PARAMS,
    PipeResponseMatcher,
    compute_leakage_center_single,
    localize_zone,
    localize_zone_details,
    resolve_single_centroid_params,
    run_single_centroid,
)
from wdn_ld.leak_localization.methods.single_centroid.workflow import iter_alarm_matches


class SingleCentroidParameterTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        params = resolve_single_centroid_params()
        self.assertEqual(params, DEFAULT_SINGLE_CENTROID_PARAMS)
        custom = resolve_single_centroid_params({"k": 3, "delta_d": 100.0})
        self.assertEqual(custom["k"], 3)
        self.assertEqual(custom["delta_d"], 100.0)
        self.assertEqual(DEFAULT_SINGLE_CENTROID_PARAMS["k"], 10)

    def test_invalid_overrides(self):
        for overrides in (
            {"unknown": 1},
            {"n_s": 0},
            {"k": 1.5},
            {"tau_s": 1.5},
            {"eta_c": 0},
            {"eps": -1},
            {"delta_d": np.nan},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises((KeyError, ValueError)):
                    resolve_single_centroid_params(overrides)


class PipeResponseMatcherTests(unittest.TestCase):
    def setUp(self):
        self.template = pd.DataFrame(
            {"p1": [1.0, 0.0, 0.0], "p2": [0.0, 0.8, 0.2]},
            index=["s1", "s2", "s3"],
        )

    def test_matcher_accepts_loaded_template_and_keeps_rules(self):
        matcher = PipeResponseMatcher(self.template, k=2)
        pi, hard, soft = matcher.match(pd.Series({"s1": 1.0, "s2": 0.0, "s3": 0.0}))
        self.assertAlmostEqual(soft["p1"], 1.0)
        self.assertEqual(hard["p1"], 1.0)
        self.assertEqual(hard["p2"], 0.0)
        self.assertAlmostEqual(pi.sum(), 1.0)
        self.assertGreater(pi["p1"], pi["p2"])

    def test_empty_or_nonfinite_template_rejected(self):
        with self.assertRaises(TypeError):
            PipeResponseMatcher("not a frame")
        with self.assertRaises(ValueError):
            PipeResponseMatcher(pd.DataFrame())
        bad = self.template.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            PipeResponseMatcher(bad)

    def test_no_common_sensors_raises(self):
        matcher = PipeResponseMatcher(self.template)
        with self.assertRaises(ValueError):
            matcher.match(pd.Series({"missing": 1.0}))


class LeakageCenterSingleTests(unittest.TestCase):
    def setUp(self):
        self.coords = pd.DataFrame(
            {"x": [0.0, 600.0, 600.1], "y": [0.0, 0.0, 0.0]},
            index=["p1", "p2", "p3"],
        )

    def test_first_single_weight_above_limit_falls_back_to_top_pipe(self):
        center, pipes = compute_leakage_center_single(
            pd.Series({"p1": 0.06, "p2": 0.04}), self.coords
        )
        self.assertEqual(pipes, ["p1"])
        np.testing.assert_allclose(center, [0.0, 0.0])

    def test_gathering_boundary_at_300_metres_includes_pipe(self):
        center, pipes = compute_leakage_center_single(
            pd.Series({"p1": 0.02, "p2": 0.02}), self.coords
        )
        self.assertEqual(pipes, ["p1", "p2"])
        np.testing.assert_allclose(center, [300.0, 0.0])

    def test_gathering_above_300_metres_skips_pipe(self):
        center, pipes = compute_leakage_center_single(
            pd.Series({"p1": 0.02, "p3": 0.02}), self.coords
        )
        self.assertEqual(pipes, ["p1"])
        np.testing.assert_allclose(center, [0.0, 0.0])

    def test_zero_weights_or_no_common_pipes_return_none(self):
        self.assertEqual(
            compute_leakage_center_single(pd.Series({"p1": 0.0}), self.coords),
            (None, []),
        )
        self.assertEqual(
            compute_leakage_center_single(pd.Series({"other": 0.1}), self.coords),
            (None, []),
        )


class SingleCentroidWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.template = pd.DataFrame(
            {"p1": [1.0, 0.0, 0.0], "p2": [0.0, 1.0, 0.0]},
            index=["s1", "s2", "s3"],
        )
        self.coords = pd.DataFrame(
            {"x": [0.0, 100.0], "y": [0.0, 0.0]},
            index=["p1", "p2"],
        )
        self.alarms = pd.DataFrame(
            {"s1": [1.0, 0.0], "s2": [0.0, 0.0], "s3": [0.0, 0.0]},
            index=pd.to_datetime(["2020-01-01", "2020-01-02"]),
        )

    def test_localize_zone_skips_unlocalized_days(self):
        matcher = PipeResponseMatcher(self.template)
        params = resolve_single_centroid_params()
        frame = localize_zone(self.alarms, self.coords, matcher, params)
        self.assertEqual(list(frame.columns), ["time", "x_center", "y_center"])
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["time"], pd.Timestamp("2020-01-01"))
        self.assertAlmostEqual(frame.iloc[0]["x_center"], 0.0)

    def test_localize_zone_empty_input_keeps_columns(self):
        matcher = PipeResponseMatcher(self.template)
        params = resolve_single_centroid_params()
        empty = self.alarms.iloc[0:0]
        frame = localize_zone(empty, self.coords, matcher, params)
        self.assertEqual(list(frame.columns), ["time", "x_center", "y_center"])
        self.assertTrue(frame.empty)

    def test_localize_zone_details_matches_positions_and_pipe_day_layout(self):
        matcher = PipeResponseMatcher(self.template)
        params = resolve_single_centroid_params()
        probabilities, centroids = localize_zone_details(
            self.alarms, self.coords, matcher, params
        )
        self.assertEqual(list(probabilities.index), ["p1", "p2"])
        self.assertEqual(list(probabilities.columns), list(self.alarms.index))
        self.assertEqual(len(probabilities), 2)
        self.assertAlmostEqual(float(probabilities.loc["p1"].sum()), 1.0, places=6)
        self.assertEqual(list(centroids.columns), ["x_center", "y_center", "pipes"])
        self.assertEqual(len(centroids), 1)
        self.assertEqual(centroids.loc[pd.Timestamp("2020-01-01"), "pipes"], ["p1"])
        positions = localize_zone(self.alarms, self.coords, matcher, params)
        self.assertAlmostEqual(
            float(centroids.loc[pd.Timestamp("2020-01-01"), "x_center"]),
            float(positions.iloc[0]["x_center"]),
        )
        yielded = list(iter_alarm_matches(self.alarms, self.coords, matcher, params))
        self.assertEqual(len(yielded), 2)
        self.assertIsNone(yielded[1][2])

    def test_run_single_centroid_preserves_empty_zone_and_initializes_once(self):
        with patch(
            "wdn_ld.leak_localization.methods.single_centroid.workflow.PipeResponseMatcher",
            wraps=PipeResponseMatcher,
        ) as matcher_cls:
            result = run_single_centroid(
                {"AB": self.alarms, "C": self.alarms.iloc[0:0]},
                self.template,
                self.coords,
            )
            self.assertEqual(matcher_cls.call_count, 1)
        self.assertEqual(set(result), {"AB", "C"})
        self.assertEqual(len(result["AB"]), 1)
        self.assertTrue(result["C"].empty)
        self.assertEqual(list(result["C"].columns), ["time", "x_center", "y_center"])


if __name__ == "__main__":
    unittest.main()
