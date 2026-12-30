import pickle
from pathlib import Path

import pandas as pd

from wdn_ld.experiments.RFLOMA.ablation_studies.design import ABLATION_LABELS
from wdn_ld.experiments.RFLOMA.experiment_cases import CASES, resolve_case_name
from wdn_ld.paths import detection_result_output


TRANSFER_LABELS = {"baseline": "Ideal Model", "transfer": "Real Model"}


def write_tables(scores):
    scores = {resolve_case_name(name): score for name, score in scores.items()}
    keys = set(scores)

    def write_pair_table(filename, labels):
        missing = [name for name in labels if name not in scores]
        if not missing:
            columns = {}
            for name, label in labels.items():
                score = scores[name]
                columns[label] = [score["S"], score["tp"] / score["total"], score["fp"]]
            pd.DataFrame(columns).to_csv(detection_result_output(filename), index=False)
            return True
        if keys & set(labels):
            print(f"Skipping {filename}: missing cases {', '.join(missing)}", flush=True)
        return False

    write_pair_table("ablation.csv", ABLATION_LABELS)
    write_pair_table("transform.csv", TRANSFER_LABELS)

    rows = [
        {
            "case": name,
            "tp": score["tp"],
            "total": score["total"],
            "tpr": score["tp"] / score["total"],
            "fp": score["fp"],
            "billable_alarms": int(score["cost_r"] / 500),
            "economic_score_eur": score["S"],
        }
        for name, score in scores.items()
    ]
    path = detection_result_output("experiment_summary.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def read_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def read_scores(names, source):
    """Read combined score tuples, falling back read-only to legacy score filenames."""
    source = Path(source)
    scores = {}
    for name in names:
        canonical = resolve_case_name(name)
        case = CASES[canonical]
        candidates = [case.score_file]
        if case.legacy_score_file != case.score_file:
            candidates.append(case.legacy_score_file)
        path = next((source / filename for filename in candidates if (source / filename).is_file()), None)
        if path is None:
            path = source / candidates[0]
        scores[canonical] = read_pickle(path)[-1]
    return scores
