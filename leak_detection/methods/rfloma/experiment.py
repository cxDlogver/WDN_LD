"""Coordinate the RFLOMA identification and localization evaluation stages."""

import argparse
import pickle

from wdn_ld.leak_detection.methods.ablation_studies.design import ABLATION_LABELS
from wdn_ld.leak_detection.methods.ablation_studies.detectors import detect_variant
from wdn_ld.leak_detection.methods.ablation_studies.workflow import run_detection_variant
from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection
from wdn_ld.leak_detection.methods.localization_evaluation.workflow import (
    evaluate_case,
    evaluate_zone,
    evaluation_inputs,
)
from wdn_ld.leak_detection.methods.paths import (
    DETECTION,
    localization_result_output,
    output_directory,
)
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    leakage_result_to_dict,
)

from .cases import CASES
from .report import write_tables


def run_scenario(
    DMA, fix_pressure, inp_file, leak_data,
    detection_name="detection", leak_location_file="leak_location",
    *, variant="full",
):
    """Run a custom single-zone scenario, such as the DHFC figure notebook case."""
    result = detect_variant(fix_pressure, zone=DMA, variant=variant)
    payload = leakage_result_to_dict(
        result, network="ideal", period="2018_2019", variant=variant,
    )
    scenario_dir = output_directory(DETECTION, "scenario_results")
    with (scenario_dir / f"{detection_name}_{DMA}.pickle").open("wb") as stream:
        pickle.dump(payload, stream)
    evaluation = evaluation_inputs(inp_file, leak_data, "leak_demands.csv")
    detail = evaluate_zone(result.alarm_pressure_diff, evaluation, variant)
    with localization_result_output(f"{leak_location_file}_{DMA}.pickle").open("wb") as stream:
        pickle.dump(detail, stream)
    return result


def detect_case(name):
    """Run the detection stage for one configured experiment case."""
    case = CASES[name]
    if case.variant == "full":
        return run_leakage_detection(case.network, case.period, save_results=True)
    return run_detection_variant(
        case.network, case.period, case.variant, save_results=True,
    )


def run_case(name):
    detect_case(name)
    return evaluate_case(name)


def run_experiments(selection):
    if selection in CASES:
        run_case(selection)
        return
    names = ABLATION_LABELS if selection == "ablation" else CASES
    write_tables({name: run_case(name)[-1] for name in names})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*CASES, "ablation", "all"), nargs="?", default="2019")
    run_experiments(parser.parse_args(argv).case)


if __name__ == "__main__":
    main()
