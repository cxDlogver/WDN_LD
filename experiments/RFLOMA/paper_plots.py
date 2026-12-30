"""Paper figures from measurement workbooks and the seven current RFLOMA cases."""

import shutil

import matplotlib.pyplot as plt
import pandas as pd
import wntr

from wdn_ld import paths
from wdn_ld.datasets.data_preprocessing.measurements import read_dataset, time_indexed
from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.experiments.plot_style import save_chart, with_chart_style
from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pressure_correction_workflow import (
    predict_pressure_measurements,
)
from wdn_ld.leak_localization.methods.geometry import get_coordinate
from wdn_ld.leak_localization.methods.single_centroid import (
    PipeResponseMatcher, localize_zone_details, resolve_single_centroid_params,
)

from .ablation_studies.detectors import detect_variant
from .experiment_cases import CASES
from .paper_tables import DATA, detection_data, event_table
from wdn_ld.experiments.evaluation.spatial_validation import get_leakage_center
from .visualization import experiment_results as plots
from .visualization import leakage_localization as maps
from .visualization.leakage_identification import plot_pressure_with_states


def paper_dir():
    return paths.figure_directory("paper")


def save_paper(fig, name):
    return save_chart(fig, paper_dir(), name)


def network_figure():
    shutil.copyfile(DATA / "SFLI_frame.pdf", paper_dir() / "SFLI_frame.pdf")
    wn = wntr.network.WaterNetworkModel(str(CASES["baseline"].model_path))
    pipes = [event[0] for event in CASES["baseline"].events]
    return maps.plot_network(wn, pipes, DMA_AB_sensors + DMA_C_sensors)


def pressure_figure():
    def series(status):
        name = f"pressure_diff_ideal_2019_{status}.pickle"
        return pd.read_pickle(paths.prepared_input(name))["n114"]
    return plots.plot_ablation_pressure_comparison(series("raw"), series("corrected"))


def _annual(name, sheet):
    dataset = pd.read_pickle(paths.prepared_input(f"{name}.pickle"))
    return time_indexed(dataset[sheet])


def transfer_figure():
    return plots.plot_real_pressure(
        _annual("real_dataset_2019", "Pressures (m)")["n114"],
        _annual("leak_dataset_2019", "Pressures (m)")["n114"],
    )


def timeline(events, year):
    demand = _annual(f"leak_dataset_{year}", "LeakDemands (L_h)")
    demand.columns = [c.split("_")[0] for c in demand]
    return plots.plot_detection_time(demand, events, year)


def sfli_figure(sensor="n613"):
    def records(case):
        return detection_data(case, "AB")["details"]["sensor_detection_records"]
    pressure = pd.read_pickle(paths.prepared_input(CASES["baseline"].pressure_file))
    return plot_pressure_with_states(
        pressure, records("baseline"), records("no-fuzzy-inference"), sensor,
    )


@with_chart_style
def masking_figures():
    """Compare feedback and unrectified localization on the same second-leak alarm."""
    name = "strong_weak_leak_masking"
    data = read_dataset(paths.simulation_input(name).parent, name, refresh=True)
    pressure, *_ = predict_pressure_measurements(data)
    demand = time_indexed(data["LeakDemands (L_h)"]).copy()
    demand.columns = [c.split("_")[0] for c in demand]
    events = [
        ("p461", "2018-01-15 00:00", "2018-04-30 23:55"),
        ("p427", "2018-01-20 00:00", "2018-04-30 23:55"),
    ]
    wn = wntr.network.WaterNetworkModel(str(CASES["baseline"].model_path))
    coords = get_coordinate(wn)
    truth = pd.DataFrame(events, columns=["linkID", "startTime", "endTime"]).join(coords, on="linkID")
    truth["startTime"] = pd.to_datetime(truth["startTime"])
    truth["endTime"] = pd.to_datetime(truth["endTime"])
    params = resolve_single_centroid_params()
    template = pd.read_pickle(paths.prepared_input("pipe_response_membership.pickle"))
    matcher = PipeResponseMatcher(template, k=params["k"])
    variants = {}
    for variant in ("full", "no-baseline-rectification"):
        alarms = detect_variant(pressure, zone="AB", variant=variant).alarm_pressure_diff
        weights, centers = localize_zone_details(alarms, coords, matcher, params)
        table = get_leakage_center(centers[["x_center", "y_center"]].astype(float), coords, truth)
        variants[variant] = weights, table
    corrected = variants["full"][1]
    empty = corrected.iloc[:0]
    dates = event_table(events, {"AB": corrected, "C": empty})
    day = dates.loc[dates["pipe"].eq("p427"), "detection_time"].iloc[0].normalize()
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    figures = {"DHFC-rectificated": fig}
    for ax, (variant, filename, title) in zip(axes, [
        ("no-baseline-rectification", "pipe_leak_location", "(a) Without baseline rectification"),
        ("full", "pipe_leak_location2", "(b) With baseline rectification"),
    ]):
        weights, table = variants[variant]
        matches = event_table(events, {"AB": table, "C": empty})
        maps.plot_leak_and_detection_with_distance(
            ax, demand, table, matches.dropna(subset=["detection_time"]), coords, 2018, title,
        )
        figures[filename] = maps.plot_pipe_detection("p427", weights, day, table, wn=wn)
    return figures
