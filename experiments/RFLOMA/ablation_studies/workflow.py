import pandas as pd

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.experiments.RFLOMA.ablation_studies.detectors import detect_variant
from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pressure_correction_workflow import (
    prepare_pressure_features,
)
from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection
from wdn_ld.paths import (
    LEAKAGE_DETECTION_VARIANTS,
    leakage_detection_filename,
    leakage_detection_output,
    prepared_input,
    pressure_filename,
    resolve_detection_variant,
    save_pickle,
)
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    leakage_result_to_dict,
)

ZONES = ("AB", "C")
ZONE_SENSORS = {"AB": DMA_AB_sensors, "C": DMA_C_sensors}


def _load_variant_pressure(network, period, variant, rebuild_pressure):
    variant = resolve_detection_variant(variant)
    if variant == "no-dhfc-correction":
        raw = prepared_input(pressure_filename(network, period, "raw"))
        if rebuild_pressure or not raw.is_file():
            prepare_pressure_features(network, period, rebuild=rebuild_pressure)
        return pd.read_pickle(prepared_input(pressure_filename(network, period, "raw")))
    return prepare_pressure_features(network, period, rebuild=rebuild_pressure)


def run_detection_variant(
    network="ideal",
    period="2018_2019",
    variant="full",
    *,
    sfli_params_by_zone=None,
    save_results=True,
    rebuild_pressure=False,
    return_details=False,
):
    """Produce and optionally save detection results for one experiment variant."""
    variant = resolve_detection_variant(variant)
    if variant not in LEAKAGE_DETECTION_VARIANTS:
        raise ValueError(f"Unknown leakage detection variant: {variant}")
    leakage_detection_filename(network, period, variant, "AB")
    if variant == "full":
        return run_leakage_detection(
            network,
            period,
            sfli_params_by_zone=sfli_params_by_zone,
            return_details=return_details,
            save_results=save_results,
            rebuild_pressure=rebuild_pressure,
        )

    overrides = sfli_params_by_zone or {}
    unknown = set(overrides) - set(ZONES)
    if unknown:
        raise ValueError(f"Unknown SFLI zones: {sorted(unknown)}")
    pressure = _load_variant_pressure(network, period, variant, rebuild_pressure)
    results = {}
    for zone in ZONES:
        result = detect_variant(
            pressure,
            zone=zone,
            variant=variant,
            params=overrides.get(zone),
            sensors=ZONE_SENSORS[zone],
            return_details=return_details,
        )
        results[zone] = result
        if save_results:
            payload = leakage_result_to_dict(
                result, network=network, period=period, variant=variant,
                include_details=return_details,
            )
            save_pickle(leakage_detection_output(network, period, variant, zone), payload)
    return results
