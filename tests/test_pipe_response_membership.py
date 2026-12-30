"""Tests for pipe-response membership construction and its offline build entry."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from wdn_ld.experiments.RFLOMA.offline import reproduce_pipe_response_membership as reproduce
from wdn_ld.leak_localization.methods.pipe_response_membership import (
    build_pipe_response_membership,
)


class MembershipBuildTests(unittest.TestCase):
    def setUp(self):
        self.sensors = ["s1", "s2"]
        self.pipes = ["p1", "p2"]
        self.expected = [("p1", "incipient"), ("p1", "abrupt"), ("p2", "incipient")]
        times = pd.date_range("2020-01-01", periods=2, freq="5min")
        self.responses = [
            ("p1", "incipient", pd.DataFrame({"s1": [1.0, 3.0], "s2": [0.0, 0.0]}, index=times)),
            ("p1", "abrupt", pd.DataFrame({"s1": [2.0, 2.0], "s2": [0.0, 0.0]}, index=times)),
            ("p2", "incipient", pd.DataFrame({"s1": [0.0, 0.0], "s2": [4.0, 2.0]}, index=times)),
        ]

    def test_build_sums_scenarios_by_pipe_and_normalizes_columns(self):
        template = build_pipe_response_membership(
            self.responses, self.sensors, self.pipes, self.expected
        )
        self.assertEqual(template.shape, (2, 2))
        self.assertEqual(list(template.index), self.sensors)
        self.assertEqual(list(template.columns), self.pipes)
        np.testing.assert_allclose(template.sum(axis=0).to_numpy(), [1.0, 1.0])
        self.assertAlmostEqual(template.loc["s1", "p1"], 1.0, delta=1e-5)
        self.assertAlmostEqual(template.loc["s2", "p2"], 1.0, delta=1e-5)

    def test_invalid_inputs_raise(self):
        cases = [
            (self.responses[:2], self.expected),
            (self.responses + [self.responses[0]], self.expected),
            (self.responses + [("other", "incipient", self.responses[0][2])], self.expected),
            ([("p1", "incipient", pd.DataFrame({"s1": [np.nan], "s2": [0.0]}))], self.expected),
        ]
        for responses, expected in cases:
            with self.subTest(responses=len(responses)):
                with self.assertRaises(ValueError):
                    build_pipe_response_membership(responses, self.sensors, self.pipes, expected)
        with self.assertRaises(ValueError):
            build_pipe_response_membership(
                self.responses, ["s1", "s1"], self.pipes, self.expected
            )
        with self.assertRaises(ValueError):
            build_pipe_response_membership(
                self.responses, self.sensors, self.pipes, self.expected + [("p1", "incipient")]
            )


class ReproduceBuildCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config_root = self.root / "config"
        self.config_root.mkdir()
        pd.DataFrame({"pipe": ["p1", "p1"], "type": ["incipient", "abrupt"]}).to_csv(
            self.config_root / "single_leak_cases.csv", index=False
        )
        self.times = pd.date_range("2020-01-01", periods=3, freq="5min")
        base = pd.DataFrame({"s1": [10.0, 10.0, 10.0], "s2": [9.0, 9.0, 9.0]}, index=self.times)
        flows = pd.DataFrame({"PUMP_1": [5.0, 5.0, 5.0]}, index=self.times)
        self.no_leak = pd.read_pickle(self._write_pickle("no_leak.pickle", {
            "Pressures (m)": base.reset_index().rename(columns={"index": "Timestamp"}),
            "Flows (m3_h)": flows.reset_index().rename(columns={"index": "Timestamp"}),
        }))
        self.samples = self.root / "single_leak"
        for kind in ("incipient", "abrupt"):
            directory = self.samples / f"p1_{kind}"
            directory.mkdir(parents=True)
            pd.to_pickle({
                "Pressures (m)": base.sub({"s1": 1.0, "s2": 0.5}).reset_index().rename(
                    columns={"index": "Timestamp"}
                ),
                "Flows (m3_h)": flows.reset_index().rename(columns={"index": "Timestamp"}),
            }, directory / "Measurements.pickle")
        self.run_root = self.root / "run"
        self.run_root.mkdir()
        pd.to_pickle(
            pd.DataFrame({"p1": [1.0, 0.0]}, index=["s1", "s2"]),
            self.root / "reference.pickle",
        )

    def _write_pickle(self, name, payload):
        path = self.root / name
        pd.to_pickle(payload, path)
        return path

    def test_build_writes_candidate_and_rejects_existing_run_id(self):
        class FakeNetwork:
            pipe_name_list = ["p1"]

        prepared_paths = {
            "no_leak_dataset_2018.pickle": self.root / "no_leak.pickle",
        }
        with patch.object(reproduce, "CONFIG_ROOT", self.config_root), \
             patch.object(reproduce, "SENSORS", ["s1", "s2"]), \
             patch.object(reproduce, "RUN_ROOT", self.run_root), \
             patch.object(reproduce, "simulation_input", return_value=self.samples), \
             patch.object(reproduce, "prepared_input", side_effect=lambda name: prepared_paths[name]), \
             patch.object(reproduce, "network_path", return_value=self.root / "model.inp"), \
             patch.object(reproduce.wntr.network, "WaterNetworkModel", return_value=FakeNetwork()), \
             patch.object(reproduce, "_load_models", return_value=({"s1": object(), "s2": object()}, {"s1": "ab", "s2": "ab"})), \
             patch.object(
                 reproduce,
                 "predict_pump_response",
                 side_effect=lambda model, pressure, flow, y=None, w=0, q=48: pd.Series(0.0, index=pressure.index),
             ):
            result = reproduce.build("trial", compare=self.root / "reference.pickle")
            self.assertEqual(result["shape"], (2, 1))
            artifact = self.run_root / "experiments/RFLOMA/reproduction/trial/pipe_response_membership.pickle"
            self.assertTrue(artifact.is_file())
            self.assertTrue((artifact.parent / "comparison.csv").is_file())
            manifest = json.loads((artifact.parent / "input_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["sample_count"], 2)
            params = json.loads((artifact.parent / "parameters.json").read_text(encoding="utf-8"))
            self.assertEqual(params["q"], 48)
            self.assertEqual(params["w"], 0)
            with self.assertRaises(FileExistsError):
                reproduce.build("trial")

    def test_existing_output_fails_before_reading_config(self):
        artifact = self.run_root / "experiments/RFLOMA/reproduction/trial/pipe_response_membership.pickle"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"existing")
        with patch.object(reproduce, "RUN_ROOT", self.run_root), \
             patch.object(reproduce.pd, "read_csv", side_effect=AssertionError("must not read config")):
            with self.assertRaises(FileExistsError):
                reproduce.build("trial")

    def test_legacy_module_forwards_main(self):
        from wdn_ld.experiments.RFLOMA import reproduce_pipe_response_membership as legacy
        from wdn_ld.experiments.RFLOMA.offline import reproduce_pipe_response_membership as offline

        self.assertIs(legacy.main, offline.main)

    def test_missing_sample_reports_path(self):
        (self.samples / "p1_abrupt" / "Measurements.pickle").unlink()
        prepared_paths = {"no_leak_dataset_2018.pickle": self.root / "no_leak.pickle"}
        with patch.object(reproduce, "CONFIG_ROOT", self.config_root), \
             patch.object(reproduce, "RUN_ROOT", self.run_root), \
             patch.object(reproduce, "simulation_input", return_value=self.samples), \
             patch.object(reproduce, "prepared_input", side_effect=lambda name: prepared_paths[name]), \
             patch.object(reproduce, "network_path", return_value=self.root / "model.inp"):
            with self.assertRaises(FileNotFoundError):
                reproduce.build("trial2")


if __name__ == "__main__":
    unittest.main()
