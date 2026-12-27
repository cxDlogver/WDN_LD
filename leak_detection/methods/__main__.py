"""Unified command line for the water distribution network experiments."""

import argparse
from importlib import import_module
import sys

from wdn_ld.leak_detection.methods.rfloma.cases import CASES


DELEGATED_STAGES = {
    "report": ("wdn_ld.leak_detection.methods.rfloma.report", "Rebuild RFLOMA scores and comparison tables."),
    "generate-annual": ("wdn_ld.datasets.l_town.scenario_generation.simulation.generate_annual", "Generate annual L-Town hydraulic scenarios."),
    "simulate": ("wdn_ld.datasets.l_town.scenario_generation.simulation.single_leak", "Generate L-Town single-leak scenarios."),
    "simulate-multiple": ("wdn_ld.datasets.l_town.scenario_generation.simulation.multiple_leak", "Generate multiple-leak scenarios."),
    "sarll": ("wdn_ld.leak_localization.methods.sarll.experiment", "Run the SARLL concurrent localization experiment."),
    "sarll-report": ("wdn_ld.leak_localization.methods.sarll.report", "Rebuild the SARLL localization report."),
}


def _assemble(args):
    from wdn_ld.datasets.data_preprocessing.leakage_truth import merge_leakage_demands
    from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pressure_correction_workflow import (
        combine_pressure_features,
    )

    combine_pressure_features(export_pressure_csv=args.export_pressure_csv)
    merge_leakage_demands()


def _correct_pressure(args):
    from wdn_ld.datasets.data_preprocessing.leakage_truth import merge_leakage_demands
    from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pressure_correction_workflow import run

    run(export_pressure_csv=args.export_pressure_csv)
    merge_leakage_demands()


def _identify(args):
    if args.network or args.period:
        from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection

        run_leakage_detection(args.network or "ideal", args.period or "2018_2019")
        return
    from wdn_ld.leak_detection.methods.rfloma.experiment import detect_case

    for name in CASES if args.case == "all" else (args.case,):
        detect_case(name)


def _detect(args):
    from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection

    run_leakage_detection(
        args.network,
        args.period,
        return_details=args.return_details,
        save_results=not args.no_save,
        rebuild_pressure=args.rebuild_pressure,
    )


def _evaluate(args):
    from wdn_ld.leak_detection.methods.localization_evaluation.workflow import evaluate_case
    from wdn_ld.leak_detection.methods.rfloma.report import write_tables

    if args.case == "all":
        write_tables({name: evaluate_case(name)[-1] for name in CASES})
    else:
        evaluate_case(args.case)


def _run(args):
    from wdn_ld.leak_detection.methods.rfloma.experiment import run_experiments

    run_experiments(args.case)


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in DELEGATED_STAGES:
        module, _ = DELEGATED_STAGES[arguments[0]]
        import_module(module).main(arguments[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)

    for name, help_text, handler in (
        ("prepare", "Assemble benchmark pressure and leakage truth.", _assemble),
        ("dhfc", "Rebuild annual DHFC features and assemble the benchmark inputs.", _correct_pressure),
    ):
        stage = stages.add_parser(name, help=help_text, description=help_text)
        stage.add_argument("--export-pressure-csv", action="store_true",
                           help="Write the four derived pressure tables as CSV.")
        stage.set_defaults(handler=handler)

    sfli = stages.add_parser(
        "sfli", help="Identify daily leakage alarms and save unified zone results.",
        description="Identify daily leakage alarms and save unified zone results.",
    )
    sfli.add_argument("case", nargs="?", default="baseline", choices=(*CASES, "all"))
    sfli.add_argument("--network", choices=("ideal", "real"), default=None,
                      help="Run formal detection for this network instead of a case.")
    sfli.add_argument("--period", choices=("2018", "2019", "2018_2019"), default=None,
                      help="Run formal detection for this period instead of a case.")
    sfli.set_defaults(handler=_identify)

    detect = stages.add_parser(
        "detect", help="Run the complete DHFC and SFLI detection workflow.",
        description="Run the complete DHFC and SFLI detection workflow.",
    )
    detect.add_argument("--network", choices=("ideal", "real"), default="ideal")
    detect.add_argument("--period", choices=("2018", "2019", "2018_2019"), default="2018_2019")
    detect.add_argument("--no-save", action="store_true", help="Skip saving detection results.")
    detect.add_argument("--return-details", action="store_true", help="Return and save process details.")
    detect.add_argument("--rebuild-pressure", action="store_true",
                        help="Regenerate DHFC pressure features before detection.")
    detect.set_defaults(handler=_detect)

    for name, help_text, handler in (
        ("localization-evaluation", "Evaluate alarms saved under the same run ID.", _evaluate),
        ("run", "Run identification and spatial evaluation end to end.", _run),
    ):
        stage = stages.add_parser(name, help=help_text, description=help_text)
        choices = (*CASES, "all", "ablation") if name == "run" else (*CASES, "all")
        stage.add_argument("case", nargs="?", default="baseline", choices=choices)
        stage.set_defaults(handler=handler)

    ablation = stages.add_parser("ablation", help="Run the four published ablation cases.")
    ablation.set_defaults(case="ablation", handler=_run)

    for name, (_, help_text) in DELEGATED_STAGES.items():
        stages.add_parser(name, help=help_text)

    args = parser.parse_args(arguments)
    args.handler(args)


if __name__ == "__main__":
    main()
