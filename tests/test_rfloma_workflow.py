"""Tests for the shared RFLOMA monitoring workflow and experiment dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from wdn_ld.experiments.RFLOMA import experiment, rfloma_workflow


class RflomaWorkflowTests(unittest.TestCase):
    def test_detect_full_forwards_options(self):
        with patch.object(rfloma_workflow, "run_leakage_detection", return_value={"AB": "x"}) as run:
            result = rfloma_workflow.detect_full(
                "ideal", "2018_2019",
                detection_params={"AB": {"leak_thresh": 1}},
                rebuild_pressure=True,
                save_results=False,
            )
        run.assert_called_once_with(
            "ideal", "2018_2019",
            sfli_params_by_zone={"AB": {"leak_thresh": 1}},
            save_results=False,
            rebuild_pressure=True,
        )
        self.assertEqual(result, {"AB": "x"})

    def test_localize_detections_reads_template_and_coords(self):
        detection = {
            "AB": SimpleNamespace(alarm_pressure_diff="pressure_A"),
            "C": SimpleNamespace(alarm_pressure_diff="pressure_C"),
        }
        with patch.object(rfloma_workflow, "prepared_input", return_value="template.pickle"), \
             patch.object(rfloma_workflow.pd, "read_pickle", return_value="template") as read_pickle, \
             patch.object(rfloma_workflow.wntr.network, "WaterNetworkModel", return_value="wn") as model, \
             patch.object(rfloma_workflow, "get_coordinate", return_value="coords"), \
             patch.object(rfloma_workflow, "run_single_centroid", return_value={"AB": "loc"}) as run:
            result = rfloma_workflow.localize_detections(
                detection, "model.inp", localization_params={"k": 3}
            )
        read_pickle.assert_called_once_with("template.pickle")
        model.assert_called_once_with("model.inp")
        run.assert_called_once_with(
            alarm_pressure_by_zone={"AB": "pressure_A", "C": "pressure_C"},
            sensor_template="template",
            pipe_coords="coords",
            params={"k": 3},
        )
        self.assertEqual(result, {"AB": "loc"})

    def test_run_rfloma_selects_default_model_and_returns_both_results(self):
        with patch.object(rfloma_workflow, "detect_full", return_value="det") as detect, \
             patch.object(rfloma_workflow, "localize_detections", return_value="loc") as localize, \
             patch.object(rfloma_workflow, "network_path", return_value="MODEL") as network_path:
            result = rfloma_workflow.run_rfloma(
                "ideal", "2018_2019",
                detection_params={"AB": {"k": 1}},
                localization_params={"k": 2},
                save_results=True,
                rebuild_pressure=True,
            )
        network_path.assert_called_once_with("L-TOWN_v2_Model.inp")
        detect.assert_called_once_with(
            "ideal", "2018_2019",
            detection_params={"AB": {"k": 1}},
            rebuild_pressure=True,
            save_results=True,
        )
        localize.assert_called_once_with("det", model_path="MODEL", localization_params={"k": 2})
        self.assertEqual(result, ("det", "loc"))

    def test_run_rfloma_real_network_and_explicit_model_path(self):
        with patch.object(rfloma_workflow, "detect_full", return_value="det"), \
             patch.object(rfloma_workflow, "localize_detections", return_value="loc") as localize, \
             patch.object(rfloma_workflow, "network_path", return_value="REAL_MODEL") as network_path:
            rfloma_workflow.run_rfloma("real", "2019")
        network_path.assert_called_once_with("L-TOWN_v2_Real.inp")
        localize.assert_called_once_with("det", model_path="REAL_MODEL", localization_params=None)

        with patch.object(rfloma_workflow, "detect_full", return_value="det"), \
             patch.object(rfloma_workflow, "localize_detections", return_value="loc") as localize, \
             patch.object(rfloma_workflow, "network_path") as network_path:
            rfloma_workflow.run_rfloma("ideal", "2019", model_path="EXPLICIT.inp")
        network_path.assert_not_called()
        localize.assert_called_once_with("det", model_path="EXPLICIT.inp", localization_params=None)


class RflomaExperimentDispatchTests(unittest.TestCase):
    def test_run_case_full_skips_detect_case_and_scores_once(self):
        case = experiment.CASES["baseline"]
        detection = {"AB": "dA"}
        locations = {"AB": "pA", "C": "pC"}
        result_value = ("table_AB", "table_C", {"S": 1.0})
        with patch.object(experiment, "run_rfloma", return_value=(detection, locations)) as run_rfloma, \
             patch.object(experiment, "detect_case") as detect_case, \
             patch.object(experiment, "localize_detections") as localize_detections, \
             patch.object(experiment, "write_single_centroid_locations", return_value={"AB": "f"}) as write, \
             patch.object(experiment, "evaluate_locations", return_value=result_value) as evaluate, \
             patch.object(experiment, "save_case_score", return_value="score.pickle") as save:
            result = experiment.run_case("baseline")
        run_rfloma.assert_called_once_with(
            "ideal", "2018_2019", model_path=case.model_path, save_results=True
        )
        detect_case.assert_not_called()
        localize_detections.assert_not_called()
        write.assert_called_once_with(case, detection, locations)
        evaluate.assert_called_once_with(case, locations)
        save.assert_called_once_with(case, result_value)
        self.assertEqual(result, result_value)

    def test_run_case_variant_detects_then_localizes(self):
        case = experiment.CASES["no-baseline-rectification"]
        detection = {"AB": "dA"}
        locations = {"AB": "pA", "C": "pC"}
        with patch.object(experiment, "run_rfloma") as run_rfloma, \
             patch.object(experiment, "detect_case", return_value=detection) as detect_case, \
             patch.object(experiment, "localize_detections", return_value=locations) as localize, \
             patch.object(experiment, "write_single_centroid_locations") as write, \
             patch.object(experiment, "evaluate_locations", return_value=("a", "b", {"S": 1})) as evaluate, \
             patch.object(experiment, "save_case_score", return_value="score.pickle"):
            experiment.run_case("no-removal")
        run_rfloma.assert_not_called()
        detect_case.assert_called_once_with("no-baseline-rectification")
        localize.assert_called_once_with(detection, model_path=case.model_path)
        write.assert_called_once()
        evaluate.assert_called_once()

    def test_specialized_entrypoints_delegate(self):
        def fake_run_case(name):
            return ("AB", "C", {"case": name})

        with patch.object(experiment, "run_case", side_effect=fake_run_case) as run:
            self.assertEqual(experiment.run_baseline()[2]["case"], "baseline")
            self.assertEqual(experiment.run_transfer()[2]["case"], "transfer")
            self.assertEqual(experiment.run_benchmark()[2]["case"], "2019")
            calls = [call.args[0] for call in run.call_args_list]
            self.assertEqual(calls, ["baseline", "transfer", "2019"])

        with patch.object(experiment, "run_case", side_effect=fake_run_case) as run:
            scores = experiment.run_ablation()
            calls = [call.args[0] for call in run.call_args_list]
            self.assertEqual(
                calls,
                [
                    "no-dhfc-correction",
                    "no-baseline-rectification",
                    "no-fuzzy-inference",
                    "baseline",
                ],
            )
            self.assertEqual(set(scores), set(calls))

    def test_load_historical_alarm_pressure_reads_index_two(self):
        import pickle
        import tempfile
        from pathlib import Path

        import pandas as pd

        case = experiment.CASES["baseline"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame = pd.DataFrame({"n54": [1.0]},
                                 index=pd.DatetimeIndex(["2020-01-01"]))
            for zone in ("AB", "C"):
                with (root / f"leak_identification_{zone}.pickle").open("wb") as stream:
                    pickle.dump(({"a": 1}, pd.DataFrame(), frame, pd.DataFrame()), stream)
            pressures = experiment.load_historical_alarm_pressure(case, root)
        self.assertEqual(set(pressures), {"AB", "C"})
        self.assertTrue(pressures["AB"].equals(frame))

    def test_load_historical_alarm_pressure_reports_missing_file(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError) as context:
                experiment.load_historical_alarm_pressure(experiment.CASES["baseline"], Path(temp))
        self.assertIn("AB", str(context.exception))


if __name__ == "__main__":
    unittest.main()
