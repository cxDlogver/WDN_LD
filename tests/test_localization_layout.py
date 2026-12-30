"""Exercise the localization layout without project data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from wdn_ld import paths
from wdn_ld.leak_localization.methods.sensitivity import generate_sensitivity


class LocalizationLayoutTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.out = self.root / "experiment"
        self.data = self.root / "external-data"
        env = patch.multiple(paths, REPOSITORY=self.root, RUN_ROOT=self.out,
                             DATA_ROOT=self.data, RUN_ID="trial")
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.assertFalse(list(self.root.rglob("analysis_inputs")))

    def test_shared_localization_files_and_output_root_precedence(self):
        for directory, names in (
            ("leak_localization/results", (
                "pipe_response_membership.pickle", "Sensitivity_Matrix.pickle", "sensor_max.pickle",
                "pipe_clusters.csv", "cluster_sensitivity_vectors.csv",
            )),
            ("leak_localization/cache", (
                "pipe_leak_pressures.pickle", "pipe_leak_demands.pickle",
                "multiple_leak_pressures.pickle", "multiple_leak_demands.pickle",
            )),
        ):
            for name in names:
                with self.subTest(name=name):
                    target = self.out / directory / name
                    self.assertEqual(paths.prepared_input(name), target)
                    self.assertFalse(target.exists())
                    original = self.root / directory / name
                    original.parent.mkdir(parents=True, exist_ok=True)
                    original.touch()
                    self.assertEqual(paths.prepared_input(name), original)
                    self.assertEqual(paths.prepared_output(name), target)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.touch()
                    with patch.object(paths, "RUN_ID", "another"):
                        self.assertEqual(paths.prepared_input(name), target)
                        self.assertEqual(paths.prepared_output(name), target)
        self.assertEqual(paths.input_directory(paths.LOCALIZATION, "daily_trials"),
                         self.out / "leak_localization/cache/daily_trials/trial")

    def test_template_aliases_and_legacy_results_precedence(self):
        self.assertEqual(
            paths.prepared_input("sensor_sort.pickle"),
            paths.prepared_input("pipe_response_membership.pickle"),
        )
        legacy = self.root / "experimental_results/leak_localization/sensor_sort.pickle"
        legacy.parent.mkdir(parents=True)
        legacy.touch()
        self.assertEqual(paths.prepared_input("sensor_sort.pickle"), legacy)
        # A run-root legacy copy takes precedence over the repository copy.
        run_legacy = self.out / "experimental_results/leak_localization/pipe_response_membership.pickle"
        run_legacy.parent.mkdir(parents=True)
        run_legacy.touch()
        self.assertEqual(paths.prepared_input("pipe_response_membership.pickle"), run_legacy)
        # The new run-root location wins over both legacy copies.
        target = self.out / "leak_localization/results/pipe_response_membership.pickle"
        target.parent.mkdir(parents=True)
        target.touch()
        self.assertEqual(paths.prepared_input("pipe_response_membership.pickle"), target)
        # Within the repository root the new name wins over the old name.
        repo_new = self.root / "leak_localization/results/pipe_response_membership.pickle"
        repo_new.parent.mkdir(parents=True)
        repo_new.touch()
        run_legacy.unlink()
        target.unlink()
        self.assertEqual(paths.prepared_input("sensor_sort.pickle"), repo_new)

    def test_fixed_tables_and_archives_are_read_only(self):
        for name, folder in (
            ("pump_response_trials/data/res.pickle", "history/leak_detection"),
            ("pipe_values_fix", "history/leak_localization/historical_estimates"),
            ("cluster_sensitivity_vectors_raw.csv", "history/leak_localization/pipe_clustering"),
            ("cluster_sensitivity_vectors_cosine.csv", "history/leak_localization/pipe_clustering"),
        ):
            self.assertEqual(paths.prepared_input(name), self.data / folder / name)
            with self.assertRaises(ValueError):
                paths.prepared_output(name)
        self.assertFalse(self.data.exists())
        for filename in ("../sensor_sort.pickle", "other/sensor_max.pickle", "unknown.pickle"):
            with self.assertRaises(ValueError):
                paths.prepared_output(filename)

    def test_do_not_combine_two_cache_roots(self):
        self.assertIsNone(paths.localization_cache_pair("multiple"))
        paths.prepared_output("multiple_leak_pressures.pickle").touch()
        with self.assertRaises(FileNotFoundError):
            paths.localization_cache_pair("multiple")
        other = self.root / "leak_localization/cache/multiple_leak_demands.pickle"
        other.parent.mkdir(parents=True)
        other.touch()
        with self.assertRaises(FileNotFoundError):
            paths.localization_cache_pair("multiple")

    def test_single_leak_rebuild_writes_matrix_and_reuses_cache(self):
        times = pd.date_range("2018-01-01", periods=2, freq="5min")
        reference = pd.DataFrame({"n54": [10., 10.], "n105": [9., 9.]}, index=times)
        pd.to_pickle({"Pressures (m)": reference}, paths.prepared_output("no_leak_dataset_2018.pickle"))
        for pipe, drop in (("p1", [3., 1.]), ("p2", [1., 4.])):
            sample = paths.simulation_output(f"single_leak/{pipe}_incipient")
            pd.to_pickle({
                "Pressures (m)": (reference - drop).rename_axis("Timestamp").reset_index(),
                "LeakDemands (L_h)": pd.DataFrame({"Timestamp": times, "p1": [1., 2.]}),
            }, sample / "Measurements.pickle")
        matrix, maxima = generate_sensitivity()
        self.assertEqual(matrix.shape, (33, 2))
        self.assertEqual(maxima["n54"], "p1")
        self.assertEqual(maxima["n105"], "p2")
        self.assertEqual(paths.localization_cache_pair("pipe")[0].parent,
                         self.out / "leak_localization/cache")
        with patch("wdn_ld.leak_localization.methods.sensitivity.simulation_input",
                   side_effect=AssertionError("Cached pair must be reused")):
            rebuilt, _ = generate_sensitivity()
        pd.testing.assert_frame_equal(rebuilt, matrix)
        pd.testing.assert_frame_equal(pd.read_pickle(paths.prepared_input("Sensitivity_Matrix.pickle")), matrix)
        self.assertFalse(paths.prepared_input("pipe_response_membership.pickle").exists())

    def test_handoff_figure_and_single_centroid_result_paths(self):
        handoff = paths.handoff_input("foo.pickle")
        self.assertEqual(
            handoff,
            self.root / "leak_detection/results/historical/detection_to_localization/foo.pickle",
        )
        with self.assertRaises(ValueError):
            paths.handoff_input("../foo.pickle")

        self.assertEqual(
            paths.figure_directory(),
            self.out / "experiments/figure",
        )
        self.assertTrue(paths.figure_directory().is_dir())
        self.assertEqual(
            paths.figure_path("preview_12_13/example.png"),
            self.out / "experiments/figure/preview_12_13/example.png",
        )
        self.assertEqual(
            paths.single_centroid_locations_filename("AB"),
            "single_centroid_locations_AB.csv",
        )
        self.assertEqual(
            paths.single_centroid_locations_filename("C", "no_fuzzy_inference"),
            "single_centroid_locations_no_fuzzy_inference_C.csv",
        )
        with self.assertRaises(ValueError):
            paths.single_centroid_locations_filename("AB", "../evil")
        output = paths.single_centroid_locations_output("AB")
        self.assertEqual(
            output,
            self.out / "leak_localization/results/single_centroid_locations_AB.csv",
        )
        self.assertEqual(paths.single_centroid_locations_input("AB"), output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("alarm_time,latest_leak_start_time,x_center,y_center\n", encoding="utf-8")
        self.assertEqual(paths.single_centroid_locations_input("AB"), output)

        explicit = self.root / "explicit-results"
        explicit.mkdir()
        explicit_ab = explicit / "single_centroid_locations_AB.csv"
        explicit_ab.write_text("alarm_time,latest_leak_start_time,x_center,y_center\n", encoding="utf-8")
        self.assertEqual(
            paths.single_centroid_locations_input("AB", source_dir=explicit), explicit_ab
        )
        explicit_c = paths.single_centroid_locations_input("C", source_dir=explicit)
        self.assertEqual(explicit_c, explicit / "single_centroid_locations_C.csv")
        self.assertFalse(explicit_c.exists())
        self.assertNotEqual(explicit_c.parent, output.parent)

        legacy_dir = self.root / "legacy-explicit"
        legacy_dir.mkdir()
        legacy_c = legacy_dir / "single_centroid_locations_no_fis_C.csv"
        legacy_c.write_text("alarm_time,latest_leak_start_time,x_center,y_center\n", encoding="utf-8")
        self.assertEqual(
            paths.single_centroid_locations_input(
                "C", "no_fuzzy_inference", source_dir=legacy_dir, fallback_tokens=("no_fis",)
            ),
            legacy_c,
        )


if __name__ == "__main__":
    unittest.main()
