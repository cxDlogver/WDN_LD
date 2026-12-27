"""Run the complete DHFC and SFLI leakage detection workflow for both zones."""

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pressure_correction_workflow import (
    prepare_pressure_features,
)
from wdn_ld.leak_detection.methods.paths import leakage_detection_output, save_pickle
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    detect_leakage,
    leakage_result_to_dict,
)

ZONES = ("AB", "C")
ZONE_SENSORS = {"AB": DMA_AB_sensors, "C": DMA_C_sensors}


def run_leakage_detection(
    network="ideal",
    period="2018_2019",
    *,
    sfli_params_by_zone=None,
    return_details=False,
    save_results=True,
    rebuild_pressure=False,
):
    """Prepare pressure differences and run SFLI for the AB and C zones."""
    pressure = prepare_pressure_features(network, period, rebuild=rebuild_pressure)
    overrides = sfli_params_by_zone or {}
    unknown = set(overrides) - set(ZONES)
    if unknown:
        raise ValueError(f"Unknown SFLI zones: {sorted(unknown)}")
    results = {}
    for zone in ZONES:
        result = detect_leakage(
            pressure,
            zone=zone,
            params=overrides.get(zone),
            sensors=ZONE_SENSORS[zone],
            return_details=return_details,
        )
        results[zone] = result
        if save_results:
            payload = leakage_result_to_dict(
                result,
                network=network,
                period=period,
                variant="full",
                include_details=return_details,
            )
            save_pickle(leakage_detection_output(network, period, "full", zone), payload)
    return results
