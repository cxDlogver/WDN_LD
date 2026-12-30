"""Build event tables from the current run, keeping display and scoring dates separate."""

from pathlib import Path

import pandas as pd

from wdn_ld import paths
from wdn_ld.experiments.evaluation.spatial_validation import get_leakage_center
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    LeakageDetectionResult,
)

from .evaluation import evaluation_inputs, read_locations_csv
from .experiment_cases import CASES, ZONES

DATA = Path(__file__).with_name("data")


def detection_data(name, zone):
    """Read only this run's output, never a historical handoff."""
    case = CASES[name]
    return pd.read_pickle(paths.RUN_ROOT / paths.DETECTION_RESULTS / case.detection_file(zone))


def load_detections(name):
    return {
        zone: LeakageDetectionResult(**{
            key: value for key, value in detection_data(name, zone).items()
            if key in LeakageDetectionResult.__dataclass_fields__ and key != "details"
        })
        for zone in ZONES
    }


def matched_centers(name):
    case = CASES[name]
    coords, events, _ = evaluation_inputs(case.model_path, case.events, case.demand_file)
    tables = {}
    for zone in ZONES:
        source = paths.RUN_ROOT / paths.LOCALIZATION_RESULTS / case.locations_file(zone)
        centers = read_locations_csv(source).set_index("time")[["x_center", "y_center"]]
        tables[zone] = get_leakage_center(centers, coords, events)
    return tables


def event_table(events, tables):
    """Use earliest eligible centroid for display and AB-first order for scoring."""
    rows = []
    for pipe, start, end in events:
        hits = {}
        for zone in ZONES:
            frame = tables[zone]
            eligible = frame.loc[frame[pipe] < 300].sort_values("time")
            if not eligible.empty:
                hits[zone] = eligible.iloc[0]
        display_zone = min(hits, key=lambda z: hits[z]["time"], default=None)
        scoring_zone = next(iter(hits), None)
        first = hits.get(display_zone)
        detected = first is not None
        stamp = pd.Timestamp(first["time"]) if detected else pd.NaT
        rows.append({
            "pipe": pipe, "start_time": pd.Timestamp(start), "end_time": pd.Timestamp(end),
            "zone": display_zone, "detection_time": stamp + pd.Timedelta(hours=23, minutes=59),
            "x_center": float(first["x_center"]) if detected else None,
            "y_center": float(first["y_center"]) if detected else None,
            "distance_m": float(first[pipe]) if detected else None,
            **{f"{z}_date": hits[z]["time"] if z in hits else pd.NaT for z in ZONES},
            "score_zone": scoring_zone,
            "score_date": hits[scoring_zone]["time"] if detected else pd.NaT,
            "note": ("未检出" if not detected else
                     "跨区首报较早，评分按 AB 优先" if scoring_zone != display_zone else ""),
        })
    return pd.DataFrame(rows).sort_values("start_time", ignore_index=True)


def paper_events(name):
    tables = matched_centers(name)
    result = event_table(CASES[name].events, tables)
    dest = paths.output_directory(paths.DETECTION, "rfloma", "paper")
    filename = {"baseline": "detection_table.csv", "transfer": "detection_table_real.csv",
                "2019": "detection_table_2019.csv"}[name]
    result.to_csv(dest / filename, index=False, encoding="utf-8-sig")
    return result, tables


def comparison_table(real_events):
    """Join the published methods by pipe ID, preserving non-detections."""
    reference = pd.read_csv(DATA / "comparison_methods.csv")
    result = reference.merge(
        real_events[["pipe", "detection_time", "distance_m"]], on="pipe",
        how="left", validate="one_to_one", indicator=True,
    )
    if len(result) != 19 or not result["_merge"].eq("both").all():
        raise ValueError("Incomplete common-event comparison")
    result = result[["pipe", "type", "distance_m", "detection_time",
                     "multilayer_m", "multilayer_time", "cnn_m", "cnn_time"]]
    result.to_csv(paths.output_directory(paths.DETECTION, "rfloma", "paper") /
                  "common_events.csv", index=False, encoding="utf-8-sig")
    return result
