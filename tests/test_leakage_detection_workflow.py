"""Tests for the complete detection workflow, variants and downstream reads."""

import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.leak_detection.methods import __main__ as cli
from wdn_ld import paths
from wdn_ld.experiments.RFLOMA.ablation_studies import detectors, workflow as ablation_workflow
from wdn_ld.experiments.RFLOMA.ablation_studies.detectors import detect_variant
from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction import pressure_correction_workflow as dhfc
from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection
from wdn_ld.experiments.RFLOMA import evaluation as localization_workflow
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    detect_leakage,
)


def synthetic_pressure(days=10):
    index = pd.date_range("2020-01-01", periods=days, freq="D")
    columns = list(DMA_AB_sensors) + list(DMA_C_sensors)
    values = np.arange(days, dtype=float)[:, None] * np.ones((1, len(columns)))
    values[:, :3] *= 2.0
    return pd.DataFrame(values, index=index, columns=columns)


class IsolatedPathsTestCase(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.out = self.root / "out"
        env = patch.multiple(
            paths, REPOSITORY=self.root, RUN_ROOT=self.out, RUN_ID="trial",
            DATA_ROOT=self.root / "data",
        )
        env.start()
        self.addCleanup(env.stop)


class PreparePressureFeaturesTests(IsolatedPathsTestCase):
    def _write_fake_annual(self, network, year, status):
        index = pd.DatetimeIndex([f"{year}-01-01"])
        frame = pd.DataFrame({"n1": [float(year)]}, index=index)
        target = paths.prepared_output(paths.pressure_filename(network, year, status))
        pd.to_pickle(frame, target)
        return frame

    def _write_all_annual(self):
        for network in ("ideal", "real"):
            for year in (2018, 2019):
                for status in ("raw", "corrected"):
                    self._write_fake_annual(network, year, status)

    def test_reuses_existing_annual_and_combines(self):
        self._write_all_annual()
        with patch.object(
            dhfc, "generate_pressure_features", side_effect=AssertionError("must not rebuild")
        ):
            annual = dhfc.prepare_pressure_features("ideal", "2018")
            self.assertEqual(list(annual["n1"]), [2018.0])
            combined = dhfc.prepare_pressure_features("ideal", "2018_2019")
        self.assertEqual(list(combined["n1"]), [2018.0, 2019.0])
        combined_path = paths.prepared_output(paths.pressure_filename("ideal", None, "corrected"))
        self.assertTrue(combined_path.is_file())

    def test_missing_annual_triggers_generation_and_recombine(self):
        self._write_all_annual()
        missing = paths.prepared_output(paths.pressure_filename("ideal", 2019, "corrected"))
        missing.unlink()
        calls = []

        def fake_generate(network="ideal", year=2018, **kwargs):
            calls.append((network, year))
            self._write_fake_annual(network, year, "raw")
            self._write_fake_annual(network, year, "corrected")
            return None

        with patch.object(dhfc, "generate_pressure_features", side_effect=fake_generate):
            combined = dhfc.prepare_pressure_features("ideal", "2018_2019")
        self.assertEqual(calls, [("ideal", 2019)])
        self.assertEqual(list(combined["n1"]), [2018.0, 2019.0])

    def test_rebuild_flag_regenerates_both_years(self):
        self._write_all_annual()
        calls = []

        def fake_generate(network="ideal", year=2018, **kwargs):
            calls.append((network, year))
            self._write_fake_annual(network, year, "raw")
            self._write_fake_annual(network, year, "corrected")

        with patch.object(dhfc, "generate_pressure_features", side_effect=fake_generate):
            dhfc.prepare_pressure_features("ideal", "2018_2019", rebuild=True)
        self.assertEqual(calls, [("ideal", 2018), ("ideal", 2019)])

    def test_rebuilt_combined_reads_active_output_not_repository_fallback(self):
        self._write_all_annual()
        for status in ("raw", "corrected"):
            stale = (
                paths.REPOSITORY
                / "leak_detection/results"
                / paths.pressure_filename("ideal", None, status)
            )
            stale.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(
                pd.DataFrame({"n1": [999.0]}, index=pd.DatetimeIndex(["2018-01-01"])),
                stale,
            )

        def fake_generate(network="ideal", year=2018, **kwargs):
            self._write_fake_annual(network, year, "raw")
            self._write_fake_annual(network, year, "corrected")

        with patch.object(dhfc, "generate_pressure_features", side_effect=fake_generate):
            combined = dhfc.prepare_pressure_features("ideal", "2018_2019", rebuild=True)
        self.assertEqual(list(combined["n1"]), [2018.0, 2019.0])

    def test_invalid_scenario_arguments(self):
        with self.assertRaises(ValueError):
            dhfc.prepare_pressure_features("other", "2018")
        with self.assertRaises(ValueError):
            dhfc.prepare_pressure_features("ideal", "2020")

    def test_prediction_uses_prediction_warmup_not_training_warmup(self):
        warmups = []
        index = pd.date_range("2020-01-01", periods=3, freq="D")
        raw = pd.DataFrame({"n1": [0.0, 1.0, 2.0], "n54": [0.0, 1.0, 2.0]}, index=index)
        flow = pd.Series([0.0, 1.0, 2.0], index=index)

        def fake_predict(model, pressure, pump_flow, **kwargs):
            warmups.append(kwargs.get("warmup"))
            return pd.Series(0.0, index=pressure.index)

        with patch.object(dhfc, "predict_pump_response", side_effect=fake_predict):
            corrected, _, _ = dhfc._predict_correction({"n1": object(), "n54": object()}, raw, flow)
        self.assertEqual(warmups, [0, 0])
        pd.testing.assert_frame_equal(corrected, raw)

    def test_run_forwards_retrain_and_workbook_options(self):
        with patch.object(dhfc, "prepare_pump_models") as prepare, \
                patch.object(dhfc, "generate_pressure_features") as generate, \
                patch.object(dhfc, "combine_pressure_features", return_value=["combined"]) as combine:
            result = dhfc.run(
                retrain_models=True,
                refresh_measurements=True,
                mse_backend="sklearn",
                runtime_path="ucrt.dll",
                export_pressure_csv=True,
            )
        self.assertEqual(result, ["combined"])
        self.assertEqual([call.kwargs["zone"] for call in prepare.call_args_list], ["AB", "C"])
        for call in prepare.call_args_list:
            self.assertTrue(call.kwargs["retrain"])
            self.assertTrue(call.kwargs["refresh_measurements"])
            self.assertEqual(call.kwargs["mse_backend"], "sklearn")
            self.assertEqual(call.kwargs["runtime_path"], "ucrt.dll")
        self.assertEqual(len(generate.call_args_list), 4)
        for call in generate.call_args_list:
            self.assertTrue(call.kwargs["refresh_measurements"])
        combine.assert_called_once_with(export_pressure_csv=True)


class LeakageDetectionWorkflowTests(IsolatedPathsTestCase):
    def test_saves_zone_results_and_applies_zone_overrides(self):
        pressure = synthetic_pressure()
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.prepare_pressure_features",
            return_value=pressure,
        ) as prepare:
            results = run_leakage_detection(
                "ideal", "2018_2019",
                sfli_params_by_zone={"AB": {"leak_thresh": 0.5}},
            )
        prepare.assert_called_once_with("ideal", "2018_2019", rebuild=False)
        self.assertEqual(list(results), ["AB", "C"])
        self.assertEqual(results["AB"].sfli_params["leak_thresh"], 0.5)
        self.assertEqual(results["AB"].sfli_params["th_diff1"], 0.25)
        self.assertEqual(results["C"].sfli_params["leak_thresh"], 0.8)
        for zone in ("AB", "C"):
            target = paths.leakage_detection_output("ideal", "2018_2019", "full", zone)
            self.assertTrue(target.is_file())
            payload = pd.read_pickle(target)
            self.assertEqual(payload["zone"], zone)
            self.assertEqual(payload["network"], "ideal")
            self.assertEqual(payload["period"], "2018_2019")
            self.assertEqual(payload["variant"], "full")
            self.assertEqual(payload["sfli_params"], results[zone].sfli_params)
            self.assertNotIn("details", payload)
            pd.testing.assert_frame_equal(
                payload["alarm_pressure_diff"], results[zone].alarm_pressure_diff
            )

    def test_save_false_and_details_toggle(self):
        pressure = synthetic_pressure()
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.prepare_pressure_features",
            return_value=pressure,
        ):
            plain = run_leakage_detection("ideal", "2018_2019", save_results=False)
        for zone in ("AB", "C"):
            self.assertFalse(
                paths.leakage_detection_output("ideal", "2018_2019", "full", zone).exists()
            )
            self.assertIsNone(plain[zone].details)
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.prepare_pressure_features",
            return_value=pressure,
        ):
            detailed = run_leakage_detection(
                "ideal", "2018_2019", return_details=True, rebuild_pressure=True,
            )
        for zone in ("AB", "C"):
            self.assertIsNotNone(detailed[zone].details)
            pd.testing.assert_frame_equal(
                plain[zone].detection_pressure_diff, detailed[zone].detection_pressure_diff
            )
            self.assertTrue(plain[zone].alarm_records.equals(detailed[zone].alarm_records))
        payload = pd.read_pickle(
            paths.leakage_detection_output("ideal", "2018_2019", "full", "AB")
        )
        self.assertIn("details", payload)

    def test_unknown_zone_override_is_rejected(self):
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.prepare_pressure_features",
            return_value=synthetic_pressure(),
        ):
            with self.assertRaises(ValueError):
                run_leakage_detection("ideal", "2018", sfli_params_by_zone={"D": {}})

    def test_rebuild_pressure_flag_forwarded(self):
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.prepare_pressure_features",
            return_value=synthetic_pressure(),
        ) as prepare:
            run_leakage_detection("ideal", "2019", save_results=False, rebuild_pressure=True)
        prepare.assert_called_once_with("ideal", "2019", rebuild=True)


class CommandLineTests(unittest.TestCase):
    def test_detect_command_forwards_options(self):
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.run_leakage_detection"
        ) as run:
            cli.main(["detect", "--network", "real", "--period", "2019", "--no-save"])
            run.assert_called_once_with(
                "real", "2019", return_details=False, save_results=False,
                rebuild_pressure=False,
            )
            run.reset_mock()
            cli.main([
                "detect", "--return-details", "--rebuild-pressure",
                "--network", "ideal", "--period", "2018_2019",
            ])
            run.assert_called_once_with(
                "ideal", "2018_2019", return_details=True, save_results=True,
                rebuild_pressure=True,
            )

    def test_dhfc_command_forwards_workbook_and_backend_options(self):
        with patch.object(dhfc, "run") as run, \
                patch("wdn_ld.datasets.data_preprocessing.leakage_truth.merge_leakage_demands"):
            cli.main([
                "dhfc", "--from-workbooks", "--retrain-models",
                "--mse-backend", "sklearn", "--ucrt", "ucrt.dll",
            ])
        run.assert_called_once_with(
            export_pressure_csv=False,
            retrain_models=True,
            refresh_measurements=True,
            mse_backend="sklearn",
            runtime_path=Path("ucrt.dll"),
        )

    def test_sfli_command_with_network_period_and_case(self):
        with patch(
            "wdn_ld.leak_detection.methods.leakage_detection_workflow.run_leakage_detection"
        ) as run:
            cli.main(["sfli", "--network", "real", "--period", "2018"])
            run.assert_called_once_with("real", "2018")
        with patch("wdn_ld.experiments.RFLOMA.experiment.detect_case") as detect_case:
            cli.main(["sfli", "baseline"])
            detect_case.assert_called_once_with("baseline")
        with patch("wdn_ld.experiments.RFLOMA.experiment.detect_case") as detect_case:
            cli.main(["sfli", "no-fuzzy-inference"])
            detect_case.assert_called_once_with("no-fuzzy-inference")
        with patch("wdn_ld.experiments.RFLOMA.experiment.detect_case") as detect_case:
            cli.main(["sfli", "no-fis"])
            detect_case.assert_called_once_with("no-fuzzy-inference")


class AblationVariantTests(IsolatedPathsTestCase):
    def setUp(self):
        super().setUp()
        self.pressure = synthetic_pressure()

    def test_full_and_no_baseline_rectification_share_detection_and_differ_in_alarm_pressure(self):
        full = detect_variant(self.pressure, zone="C", variant="full")
        no_rectification = detect_variant(
            self.pressure, zone="C", variant="no-baseline-rectification"
        )
        pd.testing.assert_frame_equal(
            full.detection_pressure_diff, no_rectification.detection_pressure_diff
        )
        self.assertTrue(full.leak_start_records.equals(no_rectification.leak_start_records))
        self.assertTrue(full.alarm_records.equals(no_rectification.alarm_records))
        daily = self.pressure.resample("D").mean()
        times = list(no_rectification.alarm_records["alarm_time"])
        pd.testing.assert_frame_equal(
            no_rectification.alarm_pressure_diff,
            daily.loc[times, list(DMA_C_sensors)].astype(float),
        )

    def test_legacy_variants_match_canonical_variants(self):
        for old_name, new_name in (
            ("no-correction", "no-dhfc-correction"),
            ("no-removal", "no-baseline-rectification"),
            ("no-fis", "no-fuzzy-inference"),
            ("no-state", "no-noise-tolerance"),
        ):
            with self.subTest(old_name=old_name):
                old = detect_variant(self.pressure, zone="C", variant=old_name)
                new = detect_variant(self.pressure, zone="C", variant=new_name)
                pd.testing.assert_frame_equal(
                    old.detection_pressure_diff, new.detection_pressure_diff
                )
                pd.testing.assert_frame_equal(
                    old.alarm_pressure_diff, new.alarm_pressure_diff
                )
                self.assertTrue(old.alarm_records.equals(new.alarm_records))

    def test_no_noise_tolerance_disables_noise_tolerance(self):
        result = detect_variant(self.pressure, zone="AB", variant="no-noise-tolerance")
        self.assertFalse(result.sfli_params["tolerate_noise"])
        expected = detect_leakage(
            self.pressure, zone="AB", params={"tolerate_noise": False},
        )
        pd.testing.assert_frame_equal(result.detection_pressure_diff, expected.detection_pressure_diff)
        self.assertTrue(result.alarm_records.equals(expected.alarm_records))

    def test_no_fuzzy_inference_runs_cusum_and_returns_result_protocol(self):
        result = detectors.run_no_fuzzy_inference(self.pressure, zone="C")
        self.assertEqual(result.zone, "C")
        self.assertEqual(set(result.alarm_pressure_diff.index), set(result.alarm_records["alarm_time"]))
        self.assertTrue(result.leak_start_records.empty)
        self.assertEqual(
            list(result.leak_start_records.columns), ["leak_start_time", "sensors"]
        )
        self.assertTrue(result.alarm_records["latest_leak_start_time"].isna().all())
        daily = self.pressure.resample("D").mean()
        times = list(result.alarm_records["alarm_time"])
        pd.testing.assert_frame_equal(
            result.alarm_pressure_diff, daily.loc[times, list(DMA_C_sensors)].astype(float)
        )
        zero = pd.DataFrame(
            0.0, index=pd.date_range("2020-01-01", periods=5, freq="D"),
            columns=list(DMA_C_sensors),
        )
        empty = detectors.run_no_fuzzy_inference(zero, zone="C")
        self.assertTrue(empty.alarm_records.empty)
        self.assertTrue(empty.alarm_pressure_diff.empty)

    def test_no_fuzzy_inference_zero_series_has_no_alarms(self):
        zero = pd.DataFrame(
            0.0, index=pd.date_range("2020-01-01", periods=5, freq="D"),
            columns=list(DMA_C_sensors),
        )
        result = detectors.run_no_fuzzy_inference(zero, zone="C")
        self.assertTrue(result.alarm_records.empty)
        self.assertEqual(
            list(result.alarm_pressure_diff.columns), list(DMA_C_sensors)
        )

    def test_invalid_variant(self):
        with self.assertRaises(ValueError):
            detect_variant(self.pressure, zone="C", variant="other")

    def test_no_dhfc_correction_uses_raw_pressure_file(self):
        raw_target = paths.prepared_output(paths.pressure_filename("ideal", "2018_2019", "raw"))
        corrected_target = paths.prepared_output(paths.pressure_filename("ideal", "2018_2019", "corrected"))
        raw_pressure = self.pressure.copy()
        raw_pressure["n1"] = raw_pressure["n1"] + 100.0
        pd.to_pickle(raw_pressure, raw_target)
        pd.to_pickle(self.pressure, corrected_target)
        with patch.object(
            ablation_workflow, "prepare_pressure_features", side_effect=AssertionError("reuse raw")
        ):
            results = ablation_workflow.run_detection_variant(
                "ideal", "2018_2019", "no-dhfc-correction", save_results=True,
            )
        payload = pd.read_pickle(
            paths.leakage_detection_output("ideal", "2018_2019", "no-dhfc-correction", "C")
        )
        self.assertEqual(payload["variant"], "no-dhfc-correction")
        self.assertEqual(list(payload["detection_pressure_diff"].columns), list(self.pressure.columns))
        self.assertAlmostEqual(
            float(payload["detection_pressure_diff"]["n1"].iloc[0]), 100.0
        )
        self.assertEqual(list(results), ["AB", "C"])

    def test_legacy_variant_alias_writes_canonical_detection_file(self):
        with patch.object(ablation_workflow, "prepare_pressure_features", return_value=self.pressure):
            results = ablation_workflow.run_detection_variant(
                "ideal", "2018_2019", "no-fis", save_results=True,
            )
        canonical = paths.leakage_detection_output(
            "ideal", "2018_2019", "no-fuzzy-inference", "C"
        )
        legacy = paths.prepared_output("leak_detection_ideal_2018_2019_no-fis_C.pickle")
        self.assertTrue(canonical.is_file())
        self.assertFalse(legacy.exists())
        self.assertEqual(list(results), ["AB", "C"])
        self.assertEqual(pd.read_pickle(canonical)["variant"], "no-fuzzy-inference")

    def test_full_variant_delegates_to_workflow(self):
        with patch.object(ablation_workflow, "run_leakage_detection", return_value={"AB": "x"}) as run:
            result = ablation_workflow.run_detection_variant(
                "ideal", "2018", "full", sfli_params_by_zone={"AB": {}}, rebuild_pressure=True,
            )
        self.assertEqual(result, {"AB": "x"})
        run.assert_called_once_with(
            "ideal", "2018", sfli_params_by_zone={"AB": {}}, return_details=False,
            save_results=True, rebuild_pressure=True,
        )


class LocalizationCaseReadTests(IsolatedPathsTestCase):
    def _write_detection(self, variant="full"):
        frames = {}
        for zone in ("AB", "C"):
            frame = pd.DataFrame(
                {"n1": [1.0, 2.0]},
                index=pd.DatetimeIndex(["2020-01-02", "2020-01-03"]),
            )
            frames[zone] = frame
            payload = {"zone": zone, "variant": variant, "alarm_pressure_diff": frame}
            path = paths.leakage_detection_output("ideal", "2018_2019", variant, zone)
            paths.save_pickle(path, payload)
        return frames

    def test_evaluate_case_reads_alarm_pressure_from_unified_result(self):
        frames = self._write_detection()
        received = []

        def fake_evaluate_zone(alarm_pressure, evaluation, variant):
            received.append((alarm_pressure.copy(), variant))
            return (pd.DataFrame(), pd.DataFrame(), "centers", pd.DataFrame(), "score")

        with patch.object(localization_workflow, "evaluation_inputs", return_value=(None, "events", "demands")), \
             patch.object(localization_workflow, "evaluate_zone", side_effect=fake_evaluate_zone), \
             patch.object(localization_workflow, "score_zones", return_value=("tables", "total")):
            result = localization_workflow.evaluate_case("baseline")
        self.assertEqual(result, ("tables", "total"))
        self.assertEqual(len(received), 2)
        for (alarm_pressure, variant), zone in zip(received, ("AB", "C")):
            self.assertEqual(variant, "full")
            pd.testing.assert_frame_equal(alarm_pressure, frames[zone])

    def test_rescore_case_from_csv_falls_back_to_legacy_filename_only_in_explicit_dir(self):
        with TemporaryDirectory() as temp:
            source = Path(temp)
            for zone in ("AB", "C"):
                frame = pd.DataFrame({
                    "alarm_time": ["2020-01-02"],
                    "latest_leak_start_time": ["2020-01-01"],
                    "x_center": [1.0],
                    "y_center": [2.0],
                })
                frame.to_csv(
                    source / f"single_centroid_locations_no_fis_{zone}.csv",
                    index=False,
                )
            with patch.object(
                localization_workflow, "evaluate_locations", return_value=("tables", "total")
            ) as evaluate:
                result = localization_workflow.rescore_case(
                    localization_workflow.CASES["no-fuzzy-inference"], source, from_csv=True
                )
        self.assertEqual(result, ("tables", "total"))
        evaluate.assert_called_once()

    def test_evaluate_case_requires_current_run_results(self):
        with patch.object(localization_workflow, "evaluation_inputs") as inputs:
            with self.assertRaises(FileNotFoundError):
                localization_workflow.evaluate_case("baseline")
        inputs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
