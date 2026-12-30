"""Contracts for the single RFLOMA paper entry point."""
import ast
import json
from pathlib import Path
import unittest

import pandas as pd

from wdn_ld.experiments.RFLOMA import paper_tables, reproduction_verify
from wdn_ld.experiments.RFLOMA.ablation_studies.detectors import run_no_fuzzy_inference


class PaperExperimentTests(unittest.TestCase):
    def test_notebook_is_clean_and_executable(self):
        folder = Path(paper_tables.__file__).parent
        notebook = json.loads((folder / "experiment.ipynb").read_text(encoding="utf-8"))
        self.assertEqual([p.name for p in folder.glob("*.ipynb")], ["experiment.ipynb"])
        sources = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                text = "".join(cell["source"])
                ast.parse(text)
                sources.append(text)
                self.assertFalse(cell["outputs"])
        source = "\n".join(sources)
        self.assertEqual(source.count("run_reproduction("), 1)
        self.assertIn("verify_reproduction(", source)
        self.assertNotIn("load_historical_alarm_pressure", source)

    def test_first_zone_hit_and_billable_hit_are_distinct(self):
        def hit(date):
            return pd.DataFrame([{
                "time": pd.Timestamp(date), "x_center": 101., "y_center": 202.,
                "p31": 10., "p455": 300.,
            }])
        table = paper_tables.event_table(
            [(p, "2018-01-01", "2019-12-31") for p in ("p31", "p455")],
            {"AB": hit("2018-07-31"), "C": hit("2018-07-20")},
        ).set_index("pipe")
        self.assertEqual(table.loc["p31", "zone"], "C")
        self.assertEqual(table.loc["p31", "score_zone"], "AB")
        self.assertEqual(table.loc["p31", "detection_time"], pd.Timestamp("2018-07-20 23:59"))
        self.assertEqual(table.loc["p31", "score_date"], pd.Timestamp("2018-07-31"))
        self.assertTrue(pd.isna(table.loc["p455", "detection_time"]))

    def test_reference_is_complete_without_untracked_files(self):
        ref = json.loads(reproduction_verify.REFERENCE.read_text(encoding="utf-8"))
        zones = [z for case in ref["cases"].values() for z in case.values()]
        self.assertEqual(len(zones), 14)
        self.assertEqual(sum(len(z["dates"]) for z in zones), 736)
        self.assertEqual(sum(len(z["positions"]) for z in zones), 709)
        self.assertEqual(len(ref["events"]), 66)
        self.assertEqual(len(pd.read_csv(paper_tables.DATA / "comparison_methods.csv")), 19)
        self.assertEqual(pd.read_csv(paper_tables.DATA / "pipe_response_membership.csv",
                                     index_col=0).shape, (33, 905))
        self.assertTrue((paper_tables.DATA / "SFLI_frame.pdf").read_bytes().startswith(b"%PDF"))

    def test_cusum_details_do_not_change_alarms(self):
        data = pd.DataFrame({"n613": [0., .2, .5, .15, .1, .8]},
                            index=pd.date_range("2018-01-01", periods=6))
        plain = run_no_fuzzy_inference(data, sensors=["n613"])
        with_state = run_no_fuzzy_inference(data, sensors=["n613"], return_details=True)
        pd.testing.assert_frame_equal(plain.alarm_pressure_diff, with_state.alarm_pressure_diff)
        states = with_state.details.sensor_detection_records["n613"]
        self.assertEqual(len(states), len(data))
        self.assertIn("accumulated_leak_pressure", states)
