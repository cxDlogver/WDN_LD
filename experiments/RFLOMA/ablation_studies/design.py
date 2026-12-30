ABLATION_CASE_NAMES = (
    "no-dhfc-correction",
    "no-baseline-rectification",
    "no-fuzzy-inference",
    "baseline",
)

ABLATION_LABELS = {
    "no-dhfc-correction": "No DHFC correction",
    "no-baseline-rectification": "No baseline rectification",
    "no-fuzzy-inference": "No fuzzy inference (CUSUM)",
    "baseline": "RFLOMA",
}

CASE_DISPLAY_LABELS = {
    **ABLATION_LABELS,
    "no-noise-tolerance": "No noise tolerance",
    "transfer": "Real Model",
    "2019": "2019 benchmark",
}
