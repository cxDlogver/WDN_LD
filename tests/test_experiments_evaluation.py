"""Tests for shared evaluation primitives and RFLOMA evaluation adapters."""

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from wdn_ld.experiments.RFLOMA import evaluation as rfloma_evaluation
from wdn_ld.experiments.RFLOMA.experiment_cases import CASES
from wdn_ld.experiments.evaluation.economic_score import calculate_economic_value
from wdn_ld.experiments.evaluation.event_matching import generate_detection_correction
from wdn_ld.experiments.evaluation.spatial_validation import (
    get_leakage_center,
    validate_multi_centers,
)


def leak_info_frame():
    return pd.DataFrame({
        "linkID": ["p1", "p2"],
        "startTime": pd.to_datetime(["2020-01-01", "2020-01-01"]),
        "endTime": pd.to_datetime(["2020-01-05", "2020-01-05"]),
        "x": [0.0, 600.0],
        "y": [0.0, 0.0],
    })


def coords_frame():
    return pd.DataFrame({"x": [0.0, 600.0, 300.0], "y": [0.0, 0.0, 0.0]},
                        index=["p1", "p2", "p3"])


def demands_frame():
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    return pd.DataFrame({"p1": [1.0] * len(dates), "p2": [1.0] * len(dates)}, index=dates)


def centers_row(time="2020-01-01", pipes=("p1",), distances=(0.0,), x=0.0, y=0.0):
    return pd.DataFrame([{
        "time": pd.Timestamp(time),
        "x_center": x,
        "y_center": y,
        "distance": list(distances),
        "pipe": list(pipes),
        "min_pipe": pipes[0],
        "p1": 0.0 if "p1" in pipes else np.inf,
        "p2": 0.0 if "p2" in pipes else np.inf,
    }])


class SpatialValidationTests(unittest.TestCase):
    def test_single_centroid_distance_uses_strict_less_than(self):
        center_df = pd.DataFrame({"x_center": [300.0], "y_center": [0.0]},
                                 index=pd.DatetimeIndex(["2020-01-01"], name="time"))
        result = get_leakage_center(center_df, coords_frame(), leak_info_frame(), distance_thresh=300.0)
        self.assertEqual(result.iloc[0]["pipe"], [])
        self.assertEqual(result.iloc[0]["p1"], 300.0)

    def test_multi_center_validation_keeps_boundary_and_center_id(self):
        centers = pd.DataFrame([{"time": pd.Timestamp("2020-01-01"), "center_id": 7,
                                 "x_center": 300.0, "y_center": 0.0}])
        result = validate_multi_centers(centers, leak_info_frame(), threshold=300.0)
        self.assertEqual(int(result.iloc[0]["center_id"]), 7)
        self.assertEqual(result.iloc[0]["pipe"], ["p1", "p2"])

    def test_event_matching_returns_unclaimed_events(self):
        centers_ab = centers_row(pipes=("p1",), distances=(0.0,))
        corrections, remaining = generate_detection_correction(centers_ab, leak_info_frame())
        self.assertEqual(len(corrections), 1)
        self.assertEqual(corrections.iloc[0]["pipe"], "p1")
        self.assertEqual(remaining["linkID"].tolist(), ["p2"])

    def test_economic_score_uses_repair_cost_per_center_row(self):
        centers = centers_row(pipes=("p1",), distances=(0.0,))
        corrections, _ = generate_detection_correction(centers, leak_info_frame())
        score = calculate_economic_value(corrections, centers, leak_info_frame(), demands_frame())
        self.assertEqual(score["tp"], 1)
        self.assertEqual(score["fp"], 0)
        self.assertEqual(score["total"], 2)
        self.assertEqual(score["cost_r"], 500.0)
        self.assertAlmostEqual(score["S"], score["cost_w"] - 500.0)


class LocationCsvTests(unittest.TestCase):
    def test_read_locations_csv_returns_three_columns_and_allows_empty_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "single_centroid_locations_AB.csv"
            path.write_text(
                "alarm_time,latest_leak_start_time,x_center,y_center\n"
                "2020-01-01,,10.5,20.5\n",
                encoding="utf-8",
            )
            frame = rfloma_evaluation.read_locations_csv(path)
            empty = Path(temp) / "single_centroid_locations_C.csv"
            empty.write_text(
                "alarm_time,latest_leak_start_time,x_center,y_center\n",
                encoding="utf-8",
            )
            empty_frame = rfloma_evaluation.read_locations_csv(empty)
        self.assertEqual(list(frame.columns), ["time", "x_center", "y_center"])
        self.assertEqual(frame.iloc[0]["x_center"], 10.5)
        self.assertEqual(len(empty_frame), 0)
        self.assertEqual(list(empty_frame.columns), ["time", "x_center", "y_center"])

    def test_read_locations_csv_validates_contract(self):
        cases = {
            "columns": "alarm_time,x_center,y_center,latest_leak_start_time\n",
            "duplicate": "alarm_time,latest_leak_start_time,x_center,y_center\n"
                         "2020-01-01,,1,2\n2020-01-01,,3,4\n",
            "decreasing": "alarm_time,latest_leak_start_time,x_center,y_center\n"
                          "2020-01-02,,1,2\n2020-01-01,,3,4\n",
            "nonfinite": "alarm_time,latest_leak_start_time,x_center,y_center\n"
                         "2020-01-01,,nan,2\n",
        }
        with tempfile.TemporaryDirectory() as temp:
            for name, content in cases.items():
                with self.subTest(name=name):
                    path = Path(temp) / f"{name}.csv"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rfloma_evaluation.read_locations_csv(path)
            with self.assertRaises(FileNotFoundError):
                rfloma_evaluation.read_locations_csv(Path(temp) / "missing.csv")

    def test_read_location_table_restores_time_and_rejects_missing_fields(self):
        centers = centers_row().drop(columns=["p2"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "detail.pickle"
            with path.open("wb") as stream:
                pickle.dump((None, None, centers, None, None), stream)
            table = rfloma_evaluation.read_location_table(path)
            self.assertIn("time", table.columns)
            self.assertTrue(table.index.equals(pd.RangeIndex(len(table))))

            indexed = centers.set_index("time")
            with path.open("wb") as stream:
                pickle.dump((None, None, indexed, None, None), stream)
            table = rfloma_evaluation.read_location_table(path)
            self.assertIn("time", table.columns)

            bad = centers_row().drop(columns=["p1"])
            with path.open("wb") as stream:
                pickle.dump((None, None, bad, None, None), stream)
            with self.assertRaises(ValueError):
                rfloma_evaluation.read_location_table(path)


class EvaluateLocationsTests(unittest.TestCase):
    def setUp(self):
        self.case = SimpleNamespace(
            model_path="model.inp", events={}, demand_file="leak_demands.csv",
            score_file="leak_detection_ABC.pickle",
        )
        self.evaluation = (
            coords_frame(),
            leak_info_frame().assign(x=[0.0, 600.0], y=[0.0, 0.0]),
            demands_frame(),
        )
        self.locations = {
            "AB": pd.DataFrame({"time": pd.to_datetime(["2020-01-01"]),
                                "x_center": [0.0], "y_center": [0.0]}),
            "C": pd.DataFrame({"time": pd.to_datetime(["2020-01-02"]),
                               "x_center": [600.0], "y_center": [0.0]}),
        }

    def test_memory_and_csv_locations_produce_same_result(self):
        with patch.object(rfloma_evaluation, "evaluation_inputs", return_value=self.evaluation):
            memory_result = rfloma_evaluation.evaluate_locations(self.case, self.locations)
        with tempfile.TemporaryDirectory() as temp:
            csv_locations = {}
            for zone, frame in self.locations.items():
                path = Path(temp) / self.case.locations_file(zone) if hasattr(self.case, "locations_file") else Path(temp) / f"single_centroid_locations_{zone}.csv"
                frame.rename(columns={"time": "alarm_time"}).assign(
                    latest_leak_start_time=pd.NaT
                )[["alarm_time", "latest_leak_start_time", "x_center", "y_center"]].to_csv(path, index=False)
                csv_locations[zone] = rfloma_evaluation.read_locations_csv(path)
            with patch.object(rfloma_evaluation, "evaluation_inputs", return_value=self.evaluation):
                csv_result = rfloma_evaluation.evaluate_locations(self.case, csv_locations)
        self.assertEqual(memory_result[-1], csv_result[-1])
        pd.testing.assert_frame_equal(memory_result[0], csv_result[0])
        pd.testing.assert_frame_equal(memory_result[1], csv_result[1])

    def test_missing_zone_raises_and_empty_zones_are_allowed(self):
        with self.assertRaises(ValueError):
            rfloma_evaluation.evaluate_locations(self.case, {"AB": self.locations["AB"]})
        empty = pd.DataFrame({"time": pd.Series(dtype="datetime64[ns]"),
                              "x_center": pd.Series(dtype=float),
                              "y_center": pd.Series(dtype=float)})
        with patch.object(rfloma_evaluation, "evaluation_inputs", return_value=self.evaluation):
            result = rfloma_evaluation.evaluate_locations(self.case, {"AB": empty, "C": empty})
        self.assertEqual(result[-1]["tp"], 0)
        self.assertEqual(result[-1]["total"], 2)

    def test_rescore_case_from_csv_and_legacy(self):
        case = CASES["baseline"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for zone, frame in self.locations.items():
                frame = frame.rename(columns={"time": "alarm_time"}).assign(
                    latest_leak_start_time=pd.NaT
                )[["alarm_time", "latest_leak_start_time", "x_center", "y_center"]]
                frame.to_csv(root / case.locations_file(zone), index=False)
                centers = centers_row(time="2020-01-01", pipes=("p1",), distances=(0.0,))
                if zone == "C":
                    centers = centers_row(time="2020-01-02", pipes=("p2",), distances=(0.0,), x=600.0)
                with (root / case.location_file(zone)).open("wb") as stream:
                    pickle.dump((None, None, centers, None, None), stream)
            with patch.object(rfloma_evaluation, "evaluation_inputs", return_value=(coords_frame(), leak_info_frame(), demands_frame())):
                csv_result = rfloma_evaluation.rescore_case(case, root, from_csv=True)
                legacy_result = rfloma_evaluation.rescore_case(case, root, from_csv=False)
            self.assertEqual(csv_result[-1]["tp"], 2)
            self.assertEqual(legacy_result[-1]["tp"], 2)
            missing_dir = root / "missing"
            with patch.object(rfloma_evaluation, "evaluation_inputs", return_value=self.evaluation):
                with self.assertRaises(FileNotFoundError) as context:
                    rfloma_evaluation.rescore_case(case, missing_dir, from_csv=True)
            self.assertIn("AB", str(context.exception))

    def test_save_case_score_writes_tuple(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "score.pickle"
            result = (None, None, {"S": 1.0})
            with patch.object(rfloma_evaluation, "detection_result_output", return_value=target):
                saved = rfloma_evaluation.save_case_score(self.case, result)
            self.assertEqual(saved, target)
            with target.open("rb") as stream:
                self.assertEqual(pickle.load(stream), result)


if __name__ == "__main__":
    unittest.main()
