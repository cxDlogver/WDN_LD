"""Command line for RFLOMA and SARLL experiments."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

from wdn_ld.experiments.RFLOMA.experiment_cases import CASES, LEGACY_CASE_ALIASES, resolve_case_name


DELEGATED_STAGES = {
    "sarll": "wdn_ld.experiments.SARLL.experiment",
    "sarll-report": "wdn_ld.experiments.SARLL.report",
}

STAGE_HELP = {
    "run": "Run identification, single-centroid localization and scoring end to end.",
    "ablation": "Run the four published ablation cases.",
    "localization-evaluation": "Evaluate alarms saved under the same run ID.",
    "report": "Rebuild RFLOMA score and comparison tables.",
    "reproduce": "Retrain DHFC from measurement workbooks and run all seven cases.",
    "verify-reproduction": "Audit the current run against paper and historical oracles.",
    "sarll": "Run the SARLL concurrent localization experiment.",
    "sarll-report": "Rebuild the SARLL localization report.",
}


def _run(args):
    from wdn_ld.experiments.RFLOMA.experiment import run_experiments

    run_experiments(args.case)


def _evaluate(args):
    from wdn_ld.experiments.RFLOMA.evaluation import evaluate_case
    from wdn_ld.experiments.RFLOMA.experiment_report import write_tables

    if args.case == "all":
        write_tables({name: evaluate_case(name)[-1] for name in CASES})
    else:
        evaluate_case(resolve_case_name(args.case))


def _report(args):
    from wdn_ld.experiments.RFLOMA.evaluation import rescore_case, save_case_score
    from wdn_ld.experiments.RFLOMA.experiment_report import read_scores, write_tables
    from wdn_ld.paths import DETECTION, LOCALIZATION, historical_outputs, output_directory

    names = [resolve_case_name(name) for name in (args.case or list(CASES))]
    scores = {}
    if args.from_csv is not None:
        for name in names:
            case = CASES[name]
            result = rescore_case(case, args.from_csv, from_csv=True)
            save_case_score(case, result)
            scores[name] = result[-1]
    elif args.from_localization:
        source = (
            output_directory(LOCALIZATION, "rfloma", create=False)
            if args.run
            else historical_outputs(LOCALIZATION, "rfloma")
        )
        for name in names:
            case = CASES[name]
            result = rescore_case(case, source, from_csv=False)
            save_case_score(case, result)
            scores[name] = result[-1]
    else:
        source = (
            output_directory(DETECTION, "rfloma", create=False)
            if args.run
            else historical_outputs(DETECTION, "rfloma")
        )
        scores = read_scores(names, source)
    print(write_tables(scores))


def _reproduce(args):
    from wdn_ld.experiments.RFLOMA.reproduction import run_reproduction

    result = run_reproduction(
        mse_backend=args.mse_backend,
        runtime_path=args.ucrt,
        export_pressure_csv=args.export_pressure_csv,
    )
    print(json.dumps({
        "run_root": str(result["run_root"]),
        "run_id": result["run_id"],
        "summary_path": str(result["summary_path"]),
        "scores": result["scores"],
    }, ensure_ascii=False, indent=2, default=str))


def _verify_reproduction(args):
    from wdn_ld.experiments.RFLOMA.reproduction_verify import verify_reproduction

    summary = verify_reproduction(
        targets_path=args.targets,
        reference_models=args.reference_models,
        write_report=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    if not summary["passed"]:
        raise SystemExit(1)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in DELEGATED_STAGES:
        module = DELEGATED_STAGES[arguments[0]]
        import_module(module).main(arguments[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    case_choices = (*CASES, *LEGACY_CASE_ALIASES)
    for name in ("run", "ablation", "localization-evaluation"):
        stage = stages.add_parser(name, help=STAGE_HELP[name], description=STAGE_HELP[name])
        if name == "run":
            stage.add_argument("case", nargs="?", default="baseline",
                               choices=(*case_choices, "all", "ablation"))
            stage.set_defaults(handler=_run)
        elif name == "ablation":
            stage.set_defaults(case="ablation", handler=_run)
        else:
            stage.add_argument("case", nargs="?", default="baseline",
                               choices=(*case_choices, "all"))
            stage.set_defaults(handler=_evaluate)
    report = stages.add_parser("report", help=STAGE_HELP["report"], description=STAGE_HELP["report"])
    report.add_argument("--run", action="store_true", help="Read only the current WDN_RUN_ID.")
    source_group = report.add_mutually_exclusive_group()
    source_group.add_argument(
        "--from-localization", action="store_true", help="Rescore saved AB/C legacy centroids."
    )
    source_group.add_argument(
        "--from-csv", type=Path, default=None, metavar="DIR",
        help="Rescore four-column localization CSV files from this directory.",
    )
    report.add_argument("--case", nargs="+", choices=case_choices,
                        help="Select canonical or legacy case names. By default read all seven.")
    report.set_defaults(handler=_report)

    reproduce = stages.add_parser(
        "reproduce", help=STAGE_HELP["reproduce"], description=STAGE_HELP["reproduce"]
    )
    reproduce.add_argument("--mse-backend", choices=("paper", "sklearn"), default="paper",
                           help="Training squared-error backend; paper is the validated default.")
    reproduce.add_argument("--ucrt", type=Path, default=None,
                           help="Path to the validated x64 SDK ucrtbase.dll.")
    reproduce.add_argument("--export-pressure-csv", action="store_true",
                           help="Also write the four combined pressure tables as CSV.")
    reproduce.set_defaults(handler=_reproduce)

    verify = stages.add_parser(
        "verify-reproduction", help=STAGE_HELP["verify-reproduction"],
        description=STAGE_HELP["verify-reproduction"],
    )
    verify.add_argument("--reference-models", type=Path, default=None,
                        help="Optional directory containing original PUMP_AB_model/PUMP_C_model pickles.")
    verify.add_argument("--targets", type=Path, default=None,
                        help="Optional formal reproduction target manifest.")
    verify.set_defaults(handler=_verify_reproduction)
    for name in ("sarll", "sarll-report"):
        stages.add_parser(name, help=STAGE_HELP[name])
    args = parser.parse_args(arguments)
    if args.stage == "report" and args.from_csv is not None and args.run:
        parser.error("--from-csv cannot be combined with --run")
    args.handler(args)


if __name__ == "__main__":
    main()
