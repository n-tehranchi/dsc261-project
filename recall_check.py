"""
DSC 261 synthetic cohort project: drug recall for the id_only memorization check.

For each id_only run, a trial counts as recalled when a real intervention name
(placebo and generic terms excluded) appears in the model's recalled_drugs
answer. Chance level is the same match rate computed against the other
sampled trials' interventions, since common drugs (e.g. pembrolizumab) can
match by luck. See exploratory_plan.md, Exploratory 3.

Usage:
    python recall_check.py --run results/run_a results/run_b ...
Prints one line per run and writes recall_<tag>.csv (one row per trial) next
to each run's marginals_<tag>.csv.
"""

import argparse
import glob
import os
import re

import pandas as pd

# Words in intervention names that don't identify a drug
GENERIC = {"placebo", "matching", "investigator", "investigators", "choice", "treatment",
           "therapy", "standard", "care", "best", "supportive", "chemotherapy", "radiotherapy",
           "radiation", "stereotactic", "body", "intravenous", "oral", "tablet", "tablets",
           "capsule", "injection", "control", "observation", "combination", "dose", "plus",
           "physician", "physicians", "regimen", "based", "platinum", "doublet",
           "platinum-containing", "salvage", "comparator", "antibody", "engineered", "human",
           "recombinant", "subcutaneous", "co-formulated", "liposomal", "pegylated",
           "hydrochloride", "analysis", "laboratory", "biomarker"}
MIN_LEN = 5  # shorter tokens (e.g. "arm", "sbrt") are too generic or ambiguous to count


def drug_tokens(interventions):
    """'Pembrolizumab (biological); Placebo (drug)' -> {'pembrolizumab'}."""
    names = [re.sub(r"\s*\([^()]*\)\s*$", "", x.strip()) for x in str(interventions).split(";")]
    words = set(re.findall(r"[a-z][a-z0-9-]+", " ".join(names).lower()))
    return {w for w in words if len(w) >= MIN_LEN and w not in GENERIC}


def matches(answer, tokens):
    answer = str(answer).lower()
    return any(re.search(rf"\b{re.escape(t)}\b", answer) for t in tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="id_only run folder(s)")
    ap.add_argument("--data-dir", default=".")
    a = ap.parse_args()

    allq = pd.read_csv(os.path.join(a.data_dir, "qualifying_trials.csv")).set_index("nct_id")
    for run in a.run:
        for path in sorted(glob.glob(os.path.join(run, "marginals_*_id_only_seed*.csv"))):
            m = pd.read_csv(path)
            tokens = {nct: drug_tokens(allq.loc[nct, "interventions"]) for nct in m.nct_id}
            rows = []
            for r in m.itertuples():
                others = [matches(r.recalled_drugs, tokens[o]) for o in m.nct_id if o != r.nct_id]
                rows.append({"nct_id": r.nct_id, "real_drugs": "; ".join(sorted(tokens[r.nct_id])),
                             "recalled_title": r.recalled_title, "recalled_drugs": r.recalled_drugs,
                             "unknown": str(r.recalled_drugs).strip().lower() == "unknown",
                             "recalled": matches(r.recalled_drugs, tokens[r.nct_id]),
                             "chance": sum(others) / len(others)})
            out = pd.DataFrame(rows)
            tag = os.path.basename(path)[len("marginals_"):-len(".csv")]
            out.to_csv(os.path.join(os.path.dirname(path), f"recall_{tag}.csv"), index=False)
            print(f"{tag}: drugs recalled for {int(out.recalled.sum())}/{len(out)} trials "
                  f"(chance {out.chance.sum():.2f}); answered \"unknown\" for "
                  f"{int(out.unknown.sum())}/{len(out)}")


if __name__ == "__main__":
    main()
