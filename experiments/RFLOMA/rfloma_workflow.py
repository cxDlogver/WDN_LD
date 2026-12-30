"""Reusable RFLOMA monitoring workflow without truth or experiment scoring."""

import pandas as pd
import wntr

from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection
from wdn_ld.leak_localization.methods.geometry import get_coordinate
from wdn_ld.leak_localization.methods.single_centroid import run_single_centroid
from wdn_ld.paths import network_path, prepared_input


def detect_full(network, period, *, detection_params=None, rebuild_pressure=False, save_results=True):
    """Run full DHFC + SFLI detection for the AB and C zones."""
    return run_leakage_detection(
        network,
        period,
        sfli_params_by_zone=detection_params,
        save_results=save_results,
        rebuild_pressure=rebuild_pressure,
    )


def localize_detections(detection_results, model_path, *, localization_params=None):
    """Localize alarm pressure tables from detection results for each zone."""
    alarm_pressure_by_zone = {
        zone: result.alarm_pressure_diff for zone, result in detection_results.items()
    }
    sensor_template = pd.read_pickle(prepared_input("pipe_response_membership.pickle"))
    coords = get_coordinate(wntr.network.WaterNetworkModel(str(model_path)))
    return run_single_centroid(
        alarm_pressure_by_zone=alarm_pressure_by_zone,
        sensor_template=sensor_template,
        pipe_coords=coords,
        params=localization_params,
    )


def run_rfloma(
    network,
    period,
    *,
    model_path=None,
    detection_params=None,
    localization_params=None,
    save_results=False,
    rebuild_pressure=False,
):
    """Run detection and single-centroid localization without truth evaluation."""
    if model_path is None:
        model_name = "L-TOWN_v2_Real.inp" if network == "real" else "L-TOWN_v2_Model.inp"
        model_path = network_path(model_name)
    detection_results = detect_full(
        network,
        period,
        detection_params=detection_params,
        rebuild_pressure=rebuild_pressure,
        save_results=save_results,
    )
    locations = localize_detections(
        detection_results,
        model_path=model_path,
        localization_params=localization_params,
    )
    return detection_results, locations
