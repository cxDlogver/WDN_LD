"""Tests for RFLOMA paper reproduction audit and pump model training split."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests import rfloma_history as reproduction_audit
from wdn_ld.experiments.RFLOMA.experiment_cases import CASES, LEGACY_CASE_ALIASES, resolve_case_name
from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction import pump_response_model


ROOT = Path(__file__).resolve().parent


class ReproductionAuditTests(unittest.TestCase):
    def test_target_manifest_contains_paper_six_groups(self):
        targets = json.loads(
            (ROOT.parent / "experiments/RFLOMA/reproduction_targets.json").read_text(encoding="utf-8")
        )
        expected = {
            "baseline": (73, 33, 3, 665707.8915670229),
            "no-dhfc-correction": (196, 25, 68, 412376.3048306495),
            "no-baseline-rectification": (74, 16, 2, 298607.5712992153),
            "no-fuzzy-inference": (178, 17, 6, 265526.6458015939),
            "no-noise-tolerance": (69, 33, 3, 665789.7423499726),
            "transfer": (74, 32, 7, 613835.7757736382),
            "2019": (45, 23, 3, 452013.92169246357),
        }
        for name, (positions, tp, fp, score) in expected.items():
            with self.subTest(case=name):
                item = targets["cases"][name]
                self.assertEqual((item["positions"], item["tp"], item["fp"]), (positions, tp, fp))
                self.assertAlmostEqual(item["economic_score_eur"], score, places=6)
        self.assertEqual(targets["legacy_case_aliases"], LEGACY_CASE_ALIASES)
        self.assertEqual(
            targets["totals"],
            {"alarm_days": 736, "positions": 709, "paper_event_rows": 66},
        )

    def test_legacy_case_aliases_resolve_to_canonical_names(self):
        expected_prefixes = {
            "no-dhfc-correction": ("no_dhfc_correction_", "no_cor_"),
            "no-baseline-rectification": ("no_baseline_rectification_", "no_re_"),
            "no-fuzzy-inference": ("no_fuzzy_inference_", "no_fis_"),
            "no-noise-tolerance": ("no_noise_tolerance_", "no_state_"),
        }
        for legacy, canonical in LEGACY_CASE_ALIASES.items():
            with self.subTest(legacy=legacy):
                self.assertEqual(resolve_case_name(legacy), canonical)
                self.assertEqual(resolve_case_name(canonical), canonical)
                case = CASES[canonical]
                self.assertEqual((case.prefix, case.legacy_prefix), expected_prefixes[canonical])
                self.assertEqual(case.variant, canonical)
        self.assertEqual(resolve_case_name("baseline"), "baseline")
        with self.assertRaises(KeyError):
            resolve_case_name("unknown")

    def test_load_historical_handoff_uses_legacy_prefix(self):
        import pickle
        import tempfile

        case = CASES["no-fuzzy-inference"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame = pd.DataFrame({"n54": [1.0]}, index=pd.DatetimeIndex(["2020-01-01"]))
            with (root / "no_fis_leak_identification_AB.pickle").open("wb") as stream:
                pickle.dump(({"n54": "state"}, frame, frame, frame), stream)
            handoff = reproduction_audit.load_historical_handoff(case, root, "AB")
        self.assertEqual(handoff["states"], {"n54": "state"})
        self.assertTrue(handoff["alarm_pressure"].equals(frame))

    def test_historical_ablation_audit_accepts_new_and_legacy_names(self):
        handoff_dir = ROOT.parent / "leak_detection/results/historical/detection_to_localization"
        if not (handoff_dir / "no_cor_leak_identification_AB.pickle").is_file():
            self.skipTest("historical ablation handoff archive is not present")
        canonical = reproduction_audit.run_historical_audit("no-dhfc-correction", handoff_dir)
        legacy = reproduction_audit.run_historical_audit("no-correction", handoff_dir)
        self.assertEqual(canonical["case"], "no-dhfc-correction")
        self.assertEqual(legacy["case"], "no-dhfc-correction")
        self.assertEqual(canonical["zones"], legacy["zones"])

    def test_reconstruct_daily_input_from_origin_data(self):
        index = pd.date_range("2020-01-01", periods=3, freq="D")
        states = {
            "s1": pd.DataFrame(
                {"origin_data": [0.0, 0.0, 1.0]},
                index=index,
            )
        }
        handoff = {"states": states}
        reconstructed = reproduction_audit.reconstruct_daily_input(handoff, ["s1"])
        self.assertEqual(reconstructed["s1"].iloc[0], 0.0)
        self.assertEqual(reconstructed["s1"].iloc[1], 1.0)
        self.assertTrue(np.isnan(reconstructed["s1"].iloc[2]))

    def test_compare_daily_tables_reports_first_and_max_diff(self):
        index = pd.date_range("2020-01-01", periods=2, freq="D")
        expected = pd.DataFrame({"s1": [1.0, 2.0]}, index=index)
        actual = pd.DataFrame({"s1": [1.0, 2.5]}, index=index)
        report = reproduction_audit.compare_daily_tables(expected, actual, atol=1e-9)
        self.assertFalse(report["within_atol"])
        self.assertAlmostEqual(report["max_abs_diff"], 0.5)
        self.assertEqual(report["first_diff_date"], "2020-01-02")

    def test_historical_handoff_audit_smoke(self):
        handoff_dir = ROOT.parent / "leak_detection/results/historical/detection_to_localization"
        if not (handoff_dir / "leak_identification_AB.pickle").is_file():
            self.skipTest("historical handoff archive is not present")
        report = reproduction_audit.run_historical_audit("baseline", handoff_dir)
        self.assertEqual(report["zones"]["AB"]["alarm_count"], 57)
        self.assertEqual(report["zones"]["C"]["alarm_count"], 17)
        self.assertEqual(report["zones"]["AB"]["daily_input_shape"], [730, 30])
        self.assertEqual(report["zones"]["C"]["daily_input_shape"], [730, 3])

    def test_compare_score_records(self):
        report = reproduction_audit.compare_score_records(
            {"tp": 33, "fp": 3, "total": 33, "S": 665707.891567},
            {"tp": 33, "fp": 2, "total": 33, "S": 654183.815599},
        )
        self.assertFalse(report["matches"])
        self.assertEqual(report["diffs"]["fp"], -1.0)


class PumpTrainingSplitTests(unittest.TestCase):
    def test_historical_warmup_discards_extra_leading_rows(self):
        index = pd.date_range("2020-01-01", periods=200, freq="15min")
        pressure = pd.Series(np.arange(200, dtype=float), index=index)
        pump_flow = pd.Series(np.arange(200, dtype=float), index=index)
        _, _, default_index = pump_response_model._build_features(
            pressure, pump_flow, q=48
        )
        _, _, legacy_index = pump_response_model._build_features(
            pressure, pump_flow, q=48, warmup=96
        )
        self.assertEqual(len(default_index), 200 - 47)
        self.assertEqual(len(legacy_index), 200 - 96)
        self.assertEqual(pd.Timestamp(legacy_index[0]), index[96])

    def test_train_pump_models_forwards_zone_recipe(self):
        recorded = []

        def fake_train(pressure, pump_flow, **kwargs):
            recorded.append((kwargs["size"], kwargs["warmup"]))
            return object()

        details = {"models": {}}
        with patch.object(pump_response_model, "_difference_inputs", return_value={
            "pump_flow_diff": pd.Series([1.0]),
            "pressure_diff": pd.DataFrame({"s1": [1.0]}),
        }), patch.object(pump_response_model, "_train_pump_model", side_effect=fake_train), \
             patch.object(pump_response_model, "evaluate_pump_response", return_value=details):
            pump_response_model.train_pump_models({}, {}, ["s1"], size=0.7, warmup=0)
            pump_response_model.train_pump_models({}, {}, ["s1"], size=1.0, warmup=96)
        self.assertEqual(recorded, [(0.7, 0), (1.0, 96)])


if __name__ == "__main__":
    unittest.main()
