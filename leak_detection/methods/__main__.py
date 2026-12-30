"""Unified command line for the water distribution network experiments."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

from wdn_ld.experiments.RFLOMA.experiment_cases import CASES, LEGACY_CASE_ALIASES, resolve_case_name


EXPERIMENT_COMMANDS = {
    "run": "Run identification, single-centroid localization and scoring end to end.",
    "ablation": "Run the four published ablation cases.",
    "localization-evaluation": "Evaluate alarms saved under the same run ID.",
    "report": "Rebuild RFLOMA scores and comparison tables.",
    "reproduce": "Retrain DHFC from measurement workbooks and run all seven cases.",
    "verify-reproduction": "Audit the current run against paper and historical oracles.",
    "sarll": "Run the SARLL concurrent localization experiment.",
    "sarll-report": "Rebuild the SARLL localization report.",
}

DELEGATED_STAGES = {
    "generate-annual": ("wdn_ld.datasets.l_town.scenario_generation.simulation.generate_annual", "Generate annual L-Town hydraulic scenarios."),
    "simulate": ("wdn_ld.datasets.l_town.scenario_generation.simulation.single_leak", "Generate L-Town single-leak scenarios."),
    "simulate-multiple": ("wdn_ld.datasets.l_town.scenario_generation.simulation.multiple_leak", "Generate multiple-leak scenarios."),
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

    run(
        export_pressure_csv=args.export_pressure_csv,
        retrain_models=args.retrain_models,
        refresh_measurements=args.from_workbooks,
        mse_backend=args.mse_backend,
        runtime_path=args.ucrt,
    )
    merge_leakage_demands()


def _identify(args):
    if args.network or args.period:
        from wdn_ld.leak_detection.methods.leakage_detection_workflow import run_leakage_detection

        run_leakage_detection(args.network or "ideal", args.period or "2018_2019")
        return
    from wdn_ld.experiments.RFLOMA.experiment import detect_case

    names = CASES if args.case == "all" else (resolve_case_name(args.case),)
    for name in names:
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


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in EXPERIMENT_COMMANDS:
        import_module("wdn_ld.experiments.__main__").main(arguments)
        return
    if arguments and arguments[0] in DELEGATED_STAGES:
        module, _ = DELEGATED_STAGES[arguments[0]]
        import_module(module).main(arguments[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)

    prepare = stages.add_parser(
        "prepare", help="Assemble benchmark pressure and leakage truth.",
        description="Assemble benchmark pressure and leakage truth.",
    )
    prepare.add_argument("--export-pressure-csv", action="store_true",
                         help="Write the four derived pressure tables as CSV.")
    prepare.set_defaults(handler=_assemble)

    dhfc = stages.add_parser(
        "dhfc", help="Rebuild annual DHFC features and assemble the benchmark inputs.",
        description="Rebuild annual DHFC features and assemble the benchmark inputs.",
    )
    dhfc.add_argument("--export-pressure-csv", action="store_true",
                      help="Write the four derived pressure tables as CSV.")
    dhfc.add_argument("--from-workbooks", action="store_true",
                      help="Read measurement workbooks into the active run root instead of cached data.")
    dhfc.add_argument("--retrain-models", action="store_true",
                      help="Ignore existing pump models and retrain all zone models.")
    dhfc.add_argument("--mse-backend", choices=("paper", "sklearn"), default="paper",
                      help="Training squared-error backend; paper is the validated default.")
    dhfc.add_argument("--ucrt", type=Path, default=None,
                      help="Path to the validated x64 SDK ucrtbase.dll.")
    dhfc.set_defaults(handler=_correct_pressure)

    sfli = stages.add_parser(
        "sfli", help="Identify daily leakage alarms and save unified zone results.",
        description="Identify daily leakage alarms and save unified zone results.",
    )
    sfli.add_argument("case", nargs="?", default="baseline",
                      choices=(*CASES, *LEGACY_CASE_ALIASES, "all"))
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

    for name in EXPERIMENT_COMMANDS:
        stages.add_parser(name, help=EXPERIMENT_COMMANDS[name])
    for name, (_, help_text) in DELEGATED_STAGES.items():
        stages.add_parser(name, help=help_text)

    args = parser.parse_args(arguments)
    args.handler(args)


if __name__ == "__main__":
    main()
