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
    err_<race>   share of all patients, generated minus real (points), for
                 White/Black/Asian/Other/Unknown; Unknown is kept as its own
                 category, not dropped and rescaled
    race_tvd     total variation distance over those five shares;
                 0 = identical, 100 = disjoint
    age_smd      standardized mean difference in age, generated minus real,
                 over the pooled SD sqrt((SD_gen^2 + SD_real^2) / 2)
    sex_tvd      total variation distance for sex; with two categories this
                 is just |err_female|

Trust claim (from the proposal): a cohort matches a trial when |age_smd| < 0.10,
sex_tvd < 0.10 and race_tvd < 0.10 (10 points on the 0-100 scale used here); the
claim holds for a run that matches at least 16 of the 20 trials. pass_age,
pass_sex and pass_race flag each test and passes flags all three (for the oracle
they are the share of draws that pass, so its counts are expected counts). A
trial with no generated patients counts as a fail.

Validation (from the proposal), on every generated patient, as % of the trial's rows:
    pct_out_of_range  outside the trial's registered eligibility: age below the
                      minimum or above the maximum age, or a sex the trial does not
                      enrol (pct_out_age and pct_out_sex split it). The free-text
                      criteria (histology, prior therapy, ...) can't be checked:
                      patients only have age, sex and race
    pct_duplicate     identical (age, sex, race) to an earlier row of the same trial.
                      With three fields some repeats are expected even from real
                      data; the oracle's rate is that expectation
LOO has no patients, so it has no validation rates.

Usage:
    python score_cohort.py                              # loo + oracle only
    python score_cohort.py --run results/run_5          # plus every patients_*.csv there
    python score_cohort.py --run results/run_a results/run_b   # several runs in one table
Outputs (in --run when one folder is given, else results/):
    scores_trials.csv    one row per method x trial (signed err_*, abs_*, TVDs, pass flags, validation)
    scores_summary.csv   one row per method x metric (mean absolute error, trials passing)
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

RACES = ["white", "black", "asian", "other", "unknown"]  # shares of all participants
METRICS = ["age", "age_sd", "female"] + RACES
SMD_MAX = 0.10       # |age SMD| must be below this
TVD_MAX = 10.0       # sex and race TVD must be below this (points, i.e. 0.10)
CLAIM_TRIALS = 16    # trials (of 20) that must match for the claim to hold
PASS_COLS = ["pass_age", "pass_sex", "pass_race", "passes"]
VALID_COLS = ["pct_out_age", "pct_out_sex", "pct_out_of_range", "pct_duplicate"]
SEXES = ["Female", "Male"]


def age_years(s):
    """'18 Years' / '6 Months' / '91 Days' -> years as float; missing -> None (as in cohort.py)."""
    if not isinstance(s, str) or not s.strip():
        return None
    num, unit = s.split()[0], s.split()[-1].lower()
    per_year = {"year": 1, "month": 12, "week": 52.1775, "day": 365.25,
                "hour": 8766, "minute": 525960}
    return float(num) / next(v for k, v in per_year.items() if unit.startswith(k))


def eligibility(raw):
    """Per trial: (min age, max age, allowed sexes) from the registry fields."""
    allowed = {"FEMALE": {"Female"}, "MALE": {"Male"}}
    return {nct: (age_years(t.elig_min_age), age_years(t.elig_max_age),
                  allowed.get(str(t.elig_sex).upper(), set(SEXES)))
            for nct, t in raw.iterrows()}


def out_of_age(age, lo, hi):
    """Same rule as cohort.py: below floor(min age) or above max age (works on arrays)."""
    out = np.zeros(np.shape(age), dtype=bool)
    if lo is not None:
        out |= age < np.floor(lo)
    if hi is not None:
        out |= age > hi
    return out


def validation(g, elig):
    """Out-of-range and duplicate rates (% of rows) for one trial's patients."""
    lo, hi, sexes = elig
    bad_age = out_of_age(g.age.to_numpy(), lo, hi)
    bad_sex = ~g.sex.isin(sexes).to_numpy()
    return {"pct_out_age": 100 * bad_age.mean(), "pct_out_sex": 100 * bad_sex.mean(),
            "pct_out_of_range": 100 * (bad_age | bad_sex).mean(),
            "pct_duplicate": 100 * g.duplicated(["age", "sex", "race"]).mean()}


def real_targets(df):
    """Real demographics per trial, race as % of all participants."""
    out = pd.DataFrame({"nct_id": df.nct_id, "n": df.n_baseline.astype(int),
                        "age": df.age_mean, "age_sd": df.age_sd,
                        "female": 100 * df.n_female / df.n_baseline})
    total = df[[f"race_{r}" for r in RACES]].sum(axis=1)  # equals n_baseline here
    for r in RACES:
        out[r] = 100 * df[f"race_{r}"].to_numpy() / total.to_numpy()
    return out.set_index("nct_id")


def describe_cohort(g):
    """Same quantities as real_targets, from patient rows."""
    d = {"n": len(g), "age": g.age.mean(), "age_sd": g.age.std(ddof=1),
         "female": 100 * (g.sex == "Female").mean()}
    for r in RACES:
        d[r] = 100 * (g.race.str.lower() == r).mean()
    return d


def age_smd(age, age_sd, real):
    return (age - real.age) / np.sqrt((age_sd ** 2 + real.age_sd ** 2) / 2)


def pass_flags(smd, sex_tvd, race_tvd):
    """The proposal's three tests and their conjunction (works on arrays too)."""
    p = {"pass_age": np.abs(smd) < SMD_MAX, "pass_sex": sex_tvd < TVD_MAX,
         "pass_race": race_tvd < TVD_MAX}
    p["passes"] = p["pass_age"] & p["pass_sex"] & p["pass_race"]
    return p


def errors(pred, real):
    e = {f"err_{m}": pred[m] - real[m] for m in METRICS}
    e["err_age_smd"] = age_smd(pred["age"], pred["age_sd"], real)
    e["sex_tvd"] = abs(e["err_female"])
    e["race_tvd"] = 0.5 * sum(abs(e[f"err_{r}"]) for r in RACES)
    return {**e, **pass_flags(e["err_age_smd"], e["sex_tvd"], e["race_tvd"])}


def loo_rows(real):
    rows = []
    for nct in real.index:
        guess = real.drop(index=nct)[METRICS].mean()
        rows.append({"method": "loo", "nct_id": nct, **errors(guess, real.loc[nct])})
    return rows


def oracle_validation(t, race_p, elig, draws, rng):
    """Expected validation rates for patient-level draws from the real distribution."""
    n, (lo, hi, sexes) = int(t.n), elig
    ages = np.clip(np.rint(rng.normal(t.age, t.age_sd, size=(draws, n))), 0, None)
    female = rng.random((draws, n)) < t.female / 100
    race = rng.choice(len(RACES), size=(draws, n), p=race_p)
    bad_age = out_of_age(ages, lo, hi)
    bad_sex = ~np.where(female, "Female" in sexes, "Male" in sexes)
    key = np.sort(ages * 10 + female * 5 + race, axis=1)  # one number per (age, sex, race)
    distinct = 1 + (np.diff(key, axis=1) != 0).sum(axis=1)
    return {"pct_out_age": 100 * bad_age.mean(), "pct_out_sex": 100 * bad_sex.mean(),
            "pct_out_of_range": 100 * (bad_age | bad_sex).mean(),
            "pct_duplicate": 100 * np.mean((n - distinct) / n)}


def oracle_rows(real, raw, elig, draws, rng, rng_valid):
    """Expected absolute error of a cohort drawn from the real distribution."""
    rows = []
    for nct, t in real.iterrows():
        n = int(t.n)
        race_p = raw.loc[nct, [f"race_{r}" for r in RACES]].to_numpy(float)
        race_p = race_p / race_p.sum()
        ages = np.clip(np.rint(rng.normal(t.age, t.age_sd, size=(draws, n))), 0, None)
        female = rng.binomial(n, t.female / 100, size=draws)
        race = rng.multinomial(n, race_p, size=draws)
        sim = {"age": ages.mean(axis=1), "age_sd": ages.std(axis=1, ddof=1),
               "female": 100 * female / n}
        for i, r in enumerate(RACES):
            sim[r] = 100 * race[:, i] / n
        e = {f"abs_{m}": np.mean(np.abs(sim[m] - t[m])) for m in METRICS}
        smd = age_smd(sim["age"], sim["age_sd"], t)
        sex_tvd = np.abs(sim["female"] - t.female)
        race_tvd = 0.5 * sum(np.abs(sim[r] - t[r]) for r in RACES)
        e.update({"abs_age_smd": np.mean(np.abs(smd)), "sex_tvd": sex_tvd.mean(),
                  "race_tvd": race_tvd.mean()})
        e.update({k: v.mean() for k, v in pass_flags(smd, sex_tvd, race_tvd).items()})
        e.update(oracle_validation(t, race_p, elig[nct], draws, rng_valid))
        rows.append({"method": "oracle", "nct_id": nct, **e})
    return rows


def llm_rows(path, real, elig):
    label = os.path.basename(path)[len("patients_"):-len(".csv")]
    pts = pd.read_csv(path)
    rows = []
    for nct, g in pts.groupby("nct_id", sort=False):
        if nct not in real.index:
            continue
        d = describe_cohort(g)
        rows.append({"method": label, "nct_id": nct, "rows": d["n"], **errors(d, real.loc[nct]),
                     **validation(g, elig[nct])})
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

    elig = eligibility(raw)
    # A separate stream for the validation draws keeps the error draws as before
    rows = loo_rows(real) + oracle_rows(real, raw, elig, a.oracle_draws, np.random.default_rng(a.seed),
                                        np.random.default_rng([a.seed, 1]))
    files = []
    for run in a.run:
        found = sorted(glob.glob(os.path.join(run, "patients_*.csv")))
        if not found:
            print(f"WARNING: no patients_*.csv in {run}")
        files += found
    for path in files:
        rows += llm_rows(path, real, elig)

    scores = pd.DataFrame(rows)
    for m in METRICS + ["age_smd"]:  # oracle rows already hold abs_*; fill it from err_* for the rest
        if f"err_{m}" in scores:
            scores[f"abs_{m}"] = scores[f"abs_{m}"].fillna(scores[f"err_{m}"].abs())
    scores[PASS_COLS] = scores[PASS_COLS].astype(float)  # 1/0, or a share of draws for the oracle
    cols = (["method", "nct_id"] + (["rows"] if "rows" in scores else [])
            + [f"err_{m}" for m in METRICS + ["age_smd"]] + [f"abs_{m}" for m in METRICS + ["age_smd"]]
            + ["sex_tvd", "race_tvd"] + PASS_COLS + VALID_COLS)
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
    # metric name in the summary -> (abs column, signed column, pass column)
    summ_metrics = {f"err_{m}": (f"abs_{m}", f"err_{m}", None) for m in METRICS}
    summ_metrics.update({"race_tvd": ("race_tvd", None, "pass_race"),
                         "err_age_smd": ("abs_age_smd", "err_age_smd", "pass_age"),
                         "sex_tvd": ("sex_tvd", None, "pass_sex")})
    summ = []
    for method in order:
        s = scores_c[scores_c.method == method].set_index("nct_id")
        # The claim counts passes out of every sampled trial; a missing trial is a fail
        s_all = scores[scores.method == method]
        for metric, (col, signed, pcol) in summ_metrics.items():
            row = {"method": method, "metric": metric,
                   "mean_abs": s[col].mean(), "trials": int(s[col].notna().sum())}
            if method not in ("oracle", "loo"):
                row["mean_signed"] = s[signed].mean() if signed else np.nan
                row["trials_beating_loo"] = int((s[col] < loo.loc[s.index, col]).sum())
            if pcol:
                row["trials_passing"] = s_all[pcol].sum()
            summ.append(row)
        summ.append({"method": method, "metric": "passes", "trials": len(sample_ids),
                     "trials_passing": s_all["passes"].sum()})
        for col in VALID_COLS:  # mean over trials of the % of rows; none for LOO
            if s[col].notna().any():
                summ.append({"method": method, "metric": col, "mean_abs": s[col].mean(),
                             "trials": int(s[col].notna().sum())})
    summ = pd.DataFrame(summ)
    summ.round(2).to_csv(os.path.join(out_dir, "scores_summary.csv"), index=False)

    print(f"Mean absolute error over {len(common)} sampled trials (lower is better).")
    print("Ages in years; sex and race in percentage points; race as shares of all patients.")
    print(summ.pivot(index="metric", columns="method", values="mean_abs")[order]
          .reindex([f"err_{m}" for m in METRICS] + ["race_tvd"]).round(2).to_string())
    claim = summ[summ.metric.isin(["err_age_smd", "sex_tvd", "race_tvd", "passes"])]
    print(f"\nTrust claim: trials (of {len(sample_ids)}) passing |age SMD| < {SMD_MAX}, "
          f"sex TVD < {TVD_MAX:g} and race TVD < {TVD_MAX:g} points; the claim needs "
          f"{CLAIM_TRIALS} on all three (oracle: expected counts).")
    print(claim.pivot(index="metric", columns="method", values="trials_passing")[order]
          .reindex(["err_age_smd", "sex_tvd", "race_tvd", "passes"]).round(1).to_string())
    print("\nValidation: % of generated patients, mean over trials (oracle: expected; LOO has no patients).")
    print(summ[summ.metric.isin(VALID_COLS)].pivot(index="metric", columns="method", values="mean_abs")
          .reindex(index=VALID_COLS, columns=[m for m in order if m != "loo"]).round(2).to_string())
    if files:
        print(f"\nTrials (of {len(common)}) where the LLM beat leave-one-out:")
        print(summ[summ.method.isin(order[2:])]
              .pivot(index="metric", columns="method", values="trials_beating_loo")[order[2:]]
              .reindex([f"err_{m}" for m in METRICS] + ["err_age_smd", "sex_tvd", "race_tvd"])
              .astype(int).to_string())
    print(f"\nFiles saved in: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
