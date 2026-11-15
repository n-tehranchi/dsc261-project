"""
DSC 261 synthetic cohort project: score generated cohorts against reference lines.

Both reference lines use only the 20 sampled trials:
    loo     leave-one-out: predict each trial with the average of the other 19
            sampled trials' real demographics. The LLM should beat this.
    oracle  sampling floor: draw n_baseline patients from each trial's real
            distribution (age ~ Normal(real mean, real SD), rounded to whole
            years; sex and race from the real proportions) many times and score
            the draws. No model can be expected to beat this on average.

Every method is scored the same way against each trial's real baseline table:
    err_age      mean age, generated minus real (years)
    err_age_sd   age SD, generated minus real (years)
    err_female   % female, generated minus real (percentage points)
    err_<race>   share of known-race patients, generated minus real (points)
    race_tvd     total variation distance over White/Black/Asian/Other shares
                 (Unknown excluded, as in pilot.py); 0 = identical, 100 = disjoint
Generated % Unknown race is reported separately as pct_unknown.

Usage:
    python score_cohort.py                              # loo + oracle only
    python score_cohort.py --run results/run_5          # plus every patients_*.csv there
    python score_cohort.py --run results/run_a results/run_b   # several runs in one table
Outputs (in --run when one folder is given, else results/):
    scores_trials.csv    one row per method x trial (signed err_* and abs_*)
    scores_summary.csv   one row per method x metric (mean absolute error)
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

RACES = ["white", "black", "asian", "other"]  # compared on known-race shares
METRICS = ["age", "age_sd", "female"] + RACES


def real_targets(df):
    """Real demographics per trial, race as % of known-race participants."""
    out = pd.DataFrame({"nct_id": df.nct_id, "n": df.n_baseline.astype(int),
                        "age": df.age_mean, "age_sd": df.age_sd,
                        "female": 100 * df.n_female / df.n_baseline})
    known = df[[f"race_{r}" for r in RACES]].sum(axis=1)
    for r in RACES:
        out[r] = 100 * df[f"race_{r}"] / known
    out["pct_unknown"] = 100 * df.race_unknown / df.n_baseline
    return out.set_index("nct_id")


def describe_cohort(g):
    """Same quantities as real_targets, from patient rows."""
    known = g[g.race != "Unknown"]
    d = {"n": len(g), "age": g.age.mean(), "age_sd": g.age.std(ddof=1),
         "female": 100 * (g.sex == "Female").mean(),
         "pct_unknown": 100 * (g.race == "Unknown").mean()}
    for r in RACES:
        d[r] = 100 * (known.race.str.lower() == r).mean() if len(known) else np.nan
    return d


def errors(pred, real):
    e = {f"err_{m}": pred[m] - real[m] for m in METRICS}
    e["race_tvd"] = 0.5 * sum(abs(e[f"err_{r}"]) for r in RACES)
    return e


def loo_rows(real):
    rows = []
    for nct in real.index:
        guess = real.drop(index=nct)[METRICS].mean()
        rows.append({"method": "loo", "nct_id": nct, **errors(guess, real.loc[nct])})
    return rows


def oracle_rows(real, raw, draws, rng):
    """Expected absolute error of a cohort drawn from the real distribution."""
    rows = []
    for nct, t in real.iterrows():
        n = int(t.n)
        race_p = raw.loc[nct, [f"race_{r}" for r in RACES] + ["race_unknown"]].to_numpy(float)
        race_p = race_p / race_p.sum()
        ages = np.clip(np.rint(rng.normal(t.age, t.age_sd, size=(draws, n))), 0, None)
        female = rng.binomial(n, t.female / 100, size=draws)
        race = rng.multinomial(n, race_p, size=draws)
        known = race[:, :4].sum(axis=1)
        sim = {"age": ages.mean(axis=1), "age_sd": ages.std(axis=1, ddof=1),
               "female": 100 * female / n}
        for i, r in enumerate(RACES):
            sim[r] = np.where(known > 0, 100 * race[:, i] / np.maximum(known, 1), np.nan)
        e = {f"abs_{m}": np.nanmean(np.abs(sim[m] - t[m])) for m in METRICS}
        e["race_tvd"] = np.nanmean(0.5 * sum(np.abs(sim[r] - t[r]) for r in RACES))
        rows.append({"method": "oracle", "nct_id": nct, **e})
    return rows


def llm_rows(path, real):
    label = os.path.basename(path)[len("patients_"):-len(".csv")]
    pts = pd.read_csv(path)
    rows = []
    for nct, g in pts.groupby("nct_id", sort=False):
        if nct not in real.index:
            continue
        d = describe_cohort(g)
        rows.append({"method": label, "nct_id": nct, "rows": d["n"],
                     "pct_unknown": d["pct_unknown"], **errors(d, real.loc[nct])})
    missing = set(real.index) - set(pts.nct_id)
    if missing:
        print(f"WARNING {label}: no patients for {len(missing)} trial(s): {', '.join(sorted(missing))}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", default=[], help="run folder(s) with patients_*.csv (optional)")
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--oracle-draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=261, help="seed for the oracle draws")
    a = ap.parse_args()

    allq = pd.read_csv(os.path.join(a.data_dir, "qualifying_trials.csv"))
    with open(os.path.join(a.data_dir, "sample_20_nct_ids.txt")) as f:
        sample_ids = [x.strip() for x in f if x.strip()]
    raw = allq.set_index("nct_id").loc[sample_ids]
    real = real_targets(raw.reset_index())

    rows = loo_rows(real) + oracle_rows(real, raw, a.oracle_draws, np.random.default_rng(a.seed))
    files = []
    for run in a.run:
        found = sorted(glob.glob(os.path.join(run, "patients_*.csv")))
        if not found:
            print(f"WARNING: no patients_*.csv in {run}")
        files += found
    for path in files:
        rows += llm_rows(path, real)

    scores = pd.DataFrame(rows)
    for m in METRICS:  # oracle rows already hold abs_*; fill it from err_* for the rest
        if f"err_{m}" in scores:
            scores[f"abs_{m}"] = scores[f"abs_{m}"].fillna(scores[f"err_{m}"].abs())
    cols = (["method", "nct_id"] + [c for c in ["rows", "pct_unknown"] if c in scores]
            + [f"err_{m}" for m in METRICS] + [f"abs_{m}" for m in METRICS] + ["race_tvd"])
    scores = scores[cols]

    out_dir = a.run[0] if len(a.run) == 1 else "results"
    os.makedirs(out_dir, exist_ok=True)
    scores.round(3).to_csv(os.path.join(out_dir, "scores_trials.csv"), index=False)

    # ---- Summary: mean over trials, per method ----
    order = ["oracle", "loo"] + [os.path.basename(p)[len("patients_"):-len(".csv")] for p in files]
    # Compare like with like: only trials that every scored cohort has patients for
    common = set(sample_ids)
    for method in order[2:]:
        common &= set(scores.nct_id[scores.method == method])
    if len(common) < len(sample_ids):
        print(f"NOTE: summary uses the {len(common)} trial(s) every cohort covers, not all "
              f"{len(sample_ids)}; scores_trials.csv has every trial.\n")
    scores_c = scores[scores.nct_id.isin(common)]
    loo = scores_c[scores_c.method == "loo"].set_index("nct_id")
    summ = []
    for method in order:
        s = scores_c[scores_c.method == method].set_index("nct_id")
        for m in METRICS + ["race_tvd"]:
            col = m if m == "race_tvd" else f"abs_{m}"
            row = {"method": method, "metric": m if m == "race_tvd" else f"err_{m}",
                   "mean_abs": s[col].mean(), "trials": int(s[col].notna().sum())}
            if method not in ("oracle", "loo"):
                row["mean_signed"] = s[f"err_{m}"].mean() if m != "race_tvd" else np.nan
                row["trials_beating_loo"] = int((s[col] < loo.loc[s.index, col]).sum())
            summ.append(row)
    summ = pd.DataFrame(summ)
    summ.round(2).to_csv(os.path.join(out_dir, "scores_summary.csv"), index=False)

    print(f"Mean absolute error over {len(common)} sampled trials (lower is better).")
    print("Ages in years; sex and race in percentage points; race on known-race shares.")
    print(summ.pivot(index="metric", columns="method", values="mean_abs")[order]
          .reindex([f"err_{m}" for m in METRICS] + ["race_tvd"]).round(2).to_string())
    if files:
        print(f"\nTrials (of {len(common)}) where the LLM beat leave-one-out:")
        print(summ[summ.method.isin(order[2:])]
              .pivot(index="metric", columns="method", values="trials_beating_loo")[order[2:]]
              .reindex([f"err_{m}" for m in METRICS] + ["race_tvd"]).astype(int).to_string())
    print(f"\nFiles saved in: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
