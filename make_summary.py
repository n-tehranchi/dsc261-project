"""
DSC 261 synthetic cohort project: write a readable results summary for the team.

Reads the score tables made by score_cohort.py and writes one Markdown file
(GitHub renders it as tables):
    results/scores_summary.csv            main table: every planned run
    results/run_*/scores_summary.csv      runs scored on their own (replicates)

Usage:
    python score_cohort.py --run ...      # first, to refresh the scores
    python make_summary.py                # writes results/SUMMARY.md
"""

import argparse
import glob
import os
import re

import pandas as pd

METRICS = ["err_age", "err_age_sd", "err_female", "err_white", "err_black",
           "err_asian", "err_other", "err_unknown", "race_tvd", "err_age_smd", "sex_tvd"]
METRIC_NAMES = {"err_age": "Age mean (yrs)", "err_age_sd": "Age SD (yrs)",
                "err_female": "% female", "err_white": "% White", "err_black": "% Black",
                "err_asian": "% Asian", "err_other": "% Other", "err_unknown": "% Unknown",
                "race_tvd": "Race TVD", "err_age_smd": "Age SMD", "sex_tvd": "Sex TVD"}
UNSIGNED = ("race_tvd", "sex_tvd")  # TVDs have no direction
CLAIM_TRIALS = 16  # trials that must pass all three tests (score_cohort.py)
PROMPT_NOTES = {
    "oracle": "Floor: cohorts sampled from each trial's real numbers",
    "loo": "Baseline to beat: average of the other 19 trials",
    "blind": "Registry description only (primary)",
    "conditioned": "Blind + the real numbers (\"match these\")",
    "reworded": "Same information as blind, instructions reworded",
    "blind_locations": "Blind + the trial's site countries (exploratory)",
    "blind_marginals": "Blind, but the model gives summary numbers; patients sampled in code (exploratory)",
    "id_only": "Memorization check: only the NCT ID, summary numbers as in blind_marginals (exploratory)",
}
LABEL = re.compile(r"^(?P<model>.+)_(?P<prompt>blind_locations|blind_marginals|blind|conditioned|reworded|id_only)"
                   r"_seed(?P<seed>\d+)$")


def parse(method):
    """(prompt, model, seed) from a score_cohort.py method label."""
    m = LABEL.match(method)
    if not m:
        return method, "", ""
    return m["prompt"], m["model"].replace("_", ":", 1), m["seed"]  # llama3.1_8b -> llama3.1:8b


def md_table(df):
    """DataFrame to a GitHub Markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def fmt(x, signed=False):
    if pd.isna(x):
        return ""
    return f"{x:+.1f}" if signed else f"{x:.2f}"


def method_cols(summ):
    """Row labels grouped by prompt (PROMPT_NOTES order), then model and seed."""
    out = []
    for method in summ.method.drop_duplicates():
        prompt, model, seed = parse(method)
        out.append({"method": method, "Prompt": prompt, "Model": model, "Seed": seed,
                    "_order": (list(PROMPT_NOTES).index(prompt) if prompt in PROMPT_NOTES
                               else len(PROMPT_NOTES), model, int(seed) if seed else 0)})
    return pd.DataFrame(out).sort_values("_order", kind="stable")


def headline(summ, trials):
    """One row per method: race TVD, wins on it, and the non-race errors."""
    wide = summ.pivot(index="method", columns="metric", values="mean_abs")
    wins = summ.pivot(index="method", columns="metric", values="trials_beating_loo")
    rows = []
    for _, r in method_cols(summ).iterrows():
        m = r.method
        w = wins.loc[m, "race_tvd"]
        rows.append({"Prompt": r.Prompt, "Model": r.Model, "Seed": r.Seed,
                     "Race TVD": fmt(wide.loc[m, "race_tvd"]),
                     f"Beats LOO on race (of {trials})": "" if pd.isna(w) else int(w),
                     "Age mean (yrs)": fmt(wide.loc[m, "err_age"]),
                     "% female": fmt(wide.loc[m, "err_female"]),
                     "What it is": PROMPT_NOTES.get(r.Prompt, "")})
    return pd.DataFrame(rows)


def trust_claim(summ, trials):
    """One row per method: trials passing each of the proposal's tests, and the verdict."""
    wide = summ.pivot(index="method", columns="metric", values="trials_passing")
    valid = summ.pivot(index="method", columns="metric", values="mean_abs")
    pct = lambda m, col: fmt(valid.loc[m, col]) if col in valid.columns else ""
    rows = []
    for _, r in method_cols(summ).iterrows():
        oracle = r.Prompt == "oracle"  # expected counts over random draws, not whole trials
        count = (lambda v: f"{v:.1f}") if oracle else (lambda v: int(v))
        n_all = wide.loc[r.method, "passes"]
        rows.append({"Prompt": r.Prompt, "Model": r.Model, "Seed": r.Seed,
                     "Age \\|SMD\\| < 0.10": count(wide.loc[r.method, "err_age_smd"]),
                     "Sex TVD < 0.10": count(wide.loc[r.method, "sex_tvd"]),
                     "Race TVD < 0.10": count(wide.loc[r.method, "race_tvd"]),
                     f"All three (of {trials})": count(n_all),
                     f"Claim met (>= {CLAIM_TRIALS})": "" if oracle else
                     ("yes" if n_all >= CLAIM_TRIALS else "no"),
                     "Out of range (%)": pct(r.method, "pct_out_of_range"),
                     "Duplicates (%)": pct(r.method, "pct_duplicate")})
    return pd.DataFrame(rows)


def by_metric(summ, value, signed=False, llm_only=False):
    metrics = [m for m in METRICS if not (signed and m in UNSIGNED)]
    wide = summ.pivot(index="method", columns="metric", values=value)
    rows = []
    for _, r in method_cols(summ).iterrows():
        if llm_only and r.Prompt in ("oracle", "loo"):
            continue
        row = {"Prompt": r.Prompt, "Seed": r.Seed}
        for m in metrics:
            v = wide.loc[r.method, m] if m in wide.columns else float("nan")
            row[METRIC_NAMES[m]] = ("" if pd.isna(v) else int(v)) if value == "trials_beating_loo" else fmt(v, signed)
        rows.append(row)
    return pd.DataFrame(rows)


def replicates(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "run_*", "scores_summary.csv"))):
        s = pd.read_csv(path)
        s = s[~s.method.isin(["oracle", "loo"])]
        for method in s.method.drop_duplicates():
            x = s[s.method == method].set_index("metric")
            prompt, model, seed = parse(method)
            rows.append({"Folder": os.path.relpath(os.path.dirname(path), results_dir),
                         "Prompt": prompt, "Model": model, "Seed": seed,
                         "Race TVD": fmt(x.loc["race_tvd", "mean_abs"]),
                         "Beats LOO on race": int(x.loc["race_tvd", "trials_beating_loo"]),
                         "Pass all three": int(x.loc["passes", "trials_passing"]),
                         "Out of range (%)": fmt(x.loc["pct_out_of_range", "mean_abs"]),
                         "Duplicates (%)": fmt(x.loc["pct_duplicate", "mean_abs"]),
                         "Age mean (yrs)": fmt(x.loc["err_age", "mean_abs"]),
                         "% female": fmt(x.loc["err_female", "mean_abs"])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: <results>/SUMMARY.md")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "SUMMARY.md")

    summ = pd.read_csv(os.path.join(a.results, "scores_summary.csv"))
    trials = int(summ.trials.max())

    parts = [
        "# Results summary",
        "",
        "_Generated by `make_summary.py` from `results/scores_summary.csv`. "
        "Don't edit by hand: rerun `score_cohort.py`, then `make_summary.py`._",
        "",
        "## How to read this",
        "",
        f"- Every number is a **mean absolute error over {trials} sampled trials**, "
        "generated cohort minus the trial's real baseline table. **Lower is better.**",
        "- Age in years; sex and race in percentage points. Race is shares of *all* "
        "patients, with Unknown kept as its own category.",
        "- **Race TVD** (total variation distance) sums up the whole race mix: 0 = identical, 100 = no overlap.",
        "- **LOO** (leave-one-out) guesses each trial with the average of the other trials. "
        "A useful model should beat it. **Oracle** is the noise floor that no model should be expected to beat.",
        "- \"Beats LOO\" counts the trials where the run's error is lower than LOO's.",
        "- **Age SMD** is the age difference in pooled SDs; **Sex TVD** is the same as the % female error.",
        "",
        "## Trust claim (proposal)",
        "",
        "The proposal's claim: the model's cohort matches the trial's baseline table, with "
        "|SMD| < 0.10 for age and TVD < 0.10 for sex and race (10 points on the scale used "
        f"elsewhere here), in at least {CLAIM_TRIALS} of {trials} trials. Each cell counts the "
        "trials that pass; a trial with no generated patients counts as a fail. Oracle counts "
        "are expected values over random draws, so they show how often even a perfect model "
        "would pass.",
        "",
        "Validation, alongside: **Out of range** is the % of generated patients outside the "
        "trial's registered eligibility (age below the minimum or above the maximum, or a sex "
        "the trial doesn't enrol); the free-text criteria can't be checked because patients only "
        "have age, sex and race. **Duplicates** is the % of patients identical in age, sex and race "
        "to an earlier patient of the same trial. With only three fields many repeats are normal: "
        "the oracle's rate is what real patients would give, so a rate well *below* it means a "
        "cohort spread more evenly than real ones. Both are means over trials; LOO has no patients.",
        "",
        md_table(trust_claim(summ, trials)),
        "",
        "## Headline",
        "",
        md_table(headline(summ, trials)),
        "",
        "## Mean absolute error, every metric",
        "",
        md_table(by_metric(summ, "mean_abs")),
        "",
        f"## Trials (of {trials}) beating leave-one-out",
        "",
        md_table(by_metric(summ, "trials_beating_loo", llm_only=True)),
        "",
        "## Direction of error (mean signed)",
        "",
        "Positive = the model over-predicts (e.g. +20 on % White = 20 points too many White patients).",
        "",
        md_table(by_metric(summ, "mean_signed", signed=True, llm_only=True)),
    ]

    reps = replicates(a.results)
    if not reps.empty:
        parts += [
            "",
            "## Replicates (scored separately)",
            "",
            "Repeat runs of configurations already in the main table, scored on their own in "
            "their folder's `scores_summary.csv` and not included above.",
            "",
            md_table(reps),
        ]

    with open(out, "w") as f:
        f.write("\n".join(parts) + "\n")
    print(f"Wrote {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
