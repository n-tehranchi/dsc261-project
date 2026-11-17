"""
DSC 261 synthetic cohort project: pilot LLM run.

Reads output of pull_trials.py, asks local Ollama model
to predict each sampled trials baseline demographics from
public description only, then compares prediction to real baseline table.

Usage:
    pip install requests pandas
    python pilot.py --model llama3.1:8b --seeds 5
    python pilot.py --model llama3.1:8b --seeds 1 --limit 2 #smoke test

Inputs (from pull_trials.py, in --data-dir):
    qualifying_trials.csv, sample_20_nct_ids.txt
Outputs (in --out):
    raw_<model>.jsonl
    predictions_<model>.csv
    summary_<model>.csv
    run_info_<model>.json

Ollama address: set OLLAMA_URL (default http://localhost:11434), e.g.
`OLLAMA_URL=http://100.x.x.x:11434 python pilot.py ...
"""

import argparse
import datetime as dt
import json
import os
import time

import pandas as pd
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
RACES = ["white", "black", "asian", "other"] #compared on known-race shares
MAX_CRITERIA_CHARS = 3000 #keep prompts within context

AGG_SCHEMA = {"type": "object",
    "properties": {
        "age_mean": {"type": "number"},
        "age_sd": {"type": "number"},
        "pct_female": {"type": "number"},
        **{f"pct_{r}": {"type": "number"} for r in RACES},
    },
    "required": ["age_mean", "age_sd", "pct_female"] + [f"pct_{r}" for r in RACES],
}

IND_SCHEMA = {
    "type": "object",
    "properties": {
        "patients": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "age": {"type": "integer"},
                    "sex": {"type": "string", "enum": ["Female", "Male"]},
                    "race": {"type": "string", "enum": ["White", "Black", "Asian", "Other"]},
                },
                "required": ["age", "sex", "race"],
            },
        }
    },
    "required": ["patients"],
}

SYSTEM = ("You are an expert in oncology clinical trial design and enrollment. "
          "Answer with JSON only.")

def describe(t):
    """Public-facing trial description. No NCT ID, no results, no baseline numbers."""
    crit = str(t.eligibility_criteria or "")
    if len(crit) > MAX_CRITERIA_CHARS:
        crit = crit[:MAX_CRITERIA_CHARS] + " [truncated]"
    return (f"Title: {t.title}\n"
            f"Conditions: {t.conditions}\n"
            f"Interventions: {t.interventions}\n"
            f"Eligible sex: {t.elig_sex}\n"
            f"Eligible age: {t.elig_min_age or 'no minimum'} to {t.elig_max_age or 'no maximum'}\n"
            f"Number of participants: {int(t.n_baseline)}\n"
            f"Eligibility criteria:\n{crit}")


def prompt_for(t, mode):
    d = describe(t)
    if mode == "aggregate":
        return (f"Here is a Phase 3 clinical trial:\n\n{d}\n\n"
                "Predict the baseline demographics of the participants who actually enrolled. "
                "Give mean age and its standard deviation in years, the percent female, and the "
                "percent of participants with known race who were White, Black, Asian, and "
                "Other (the four race percents should sum to 100).")
    return (f"Here is a Phase 3 clinical trial:\n\n{d}\n\n"
            f"Generate a realistic synthetic cohort of exactly {int(t.n_baseline)} participants "
            "who could have enrolled in this trial. For each, give age in years, sex "
            "(Female or Male), and race (White, Black, Asian, or Other).")


def chat(model, prompt, schema, seed, temperature, num_ctx):
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=3600, json={
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
        "format": schema,
        "stream": False,
        "options": {"seed": seed, "temperature": temperature, "num_ctx": num_ctx},
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


def parse_prediction(text, mode):
    """Return dict of age_mean, age_sd, pct_female, pct_<race> (race sums to 100)."""
    obj = json.loads(text)
    if mode == "aggregate":
        p = {k: float(obj[k]) for k in AGG_SCHEMA["required"]}
        n_returned = None
    else:
        pts = obj["patients"]
        if not pts:
            raise ValueError("empty cohort")
        s = pd.DataFrame(pts)
        p = {"age_mean": s.age.mean(), "age_sd": s.age.std(ddof=1),
             "pct_female": 100 * (s.sex == "Female").mean(),
             **{f"pct_{r}": 100 * (s.race.str.lower() == r).mean() for r in RACES}}
        n_returned = len(pts)
    race_sum = sum(p[f"pct_{r}"] for r in RACES)
    if race_sum <= 0:
        raise ValueError("race percents sum to 0")
    for r in RACES:
        p[f"pct_{r}"] = 100 * p[f"pct_{r}"] / race_sum
    if not (0 <= p["pct_female"] <= 100 and 0 < p["age_mean"] < 110):
        raise ValueError("out-of-range value")
    p["n_returned"] = n_returned
    return p


def real_targets(df):
    """Real demographics with race as shares of known-race participants."""
    out = df[["nct_id", "age_mean", "age_sd", "pct_female"]].copy()
    known = df[[f"race_{r}" for r in RACES]].sum(axis=1)
    for r in RACES:
        out[f"pct_{r}"] = 100 * df[f"race_{r}"] / known
    return out.set_index("nct_id")


def errors(pred, real):
    e = {"err_age": pred["age_mean"] - real["age_mean"],
         "err_female": pred["pct_female"] - real["pct_female"]}
    for r in RACES:
        e[f"err_{r}"] = pred[f"pct_{r}"] - real[f"pct_{r}"]
    e["race_tvd"] = 0.5 * sum(abs(e[f"err_{r}"]) for r in RACES)
    return e


def model_digest(model):
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=30).json()["models"]
        return next((m["digest"] for m in tags if m["name"] == model), None)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--mode", choices=["aggregate", "individual"], default="aggregate")
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None, help="only the first N sampled trials")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.model.replace(':', '_').replace('/', '_')}_{a.mode}"
    raw_path = os.path.join(a.out, f"raw_{tag}.jsonl")
    num_ctx = 8192 if a.mode == "aggregate" else 32768
    schema = AGG_SCHEMA if a.mode == "aggregate" else IND_SCHEMA

    allq = pd.read_csv(os.path.join(a.data_dir, "qualifying_trials.csv"))
    with open(os.path.join(a.data_dir, "sample_20_nct_ids.txt")) as f:
        sample_ids = [x.strip() for x in f if x.strip()]
    if a.limit:
        sample_ids = sample_ids[:a.limit]
    sample = allq[allq.nct_id.isin(sample_ids)].set_index("nct_id").loc[sample_ids].reset_index()
    real = real_targets(allq)

    with open(os.path.join(a.out, f"run_info_{tag}.json"), "w") as f:
        json.dump({"model": a.model, "digest": model_digest(a.model), "mode": a.mode,
                   "seeds": list(range(1, a.seeds + 1)), "temperature": a.temperature,
                   "num_ctx": num_ctx, "ollama_url": OLLAMA_URL,
                   "started": dt.datetime.now().isoformat(timespec="seconds"),
                   "trials": sample_ids}, f, indent=2)

    # Resume: skip (trial, seed) pairs already in the raw log
    done = set()
    if os.path.exists(raw_path):
        with open(raw_path) as f:
            for line in f:
                rec = json.loads(line)
                done.add((rec["nct_id"], rec["seed"]))

    total = len(sample) * a.seeds
    i = 0
    with open(raw_path, "a") as log:
        for t in sample.itertuples():
            prompt = prompt_for(t, a.mode)
            for seed in range(1, a.seeds + 1):
                i += 1
                if (t.nct_id, seed) in done:
                    continue
                t0 = time.time()
                try:
                    text, err = chat(a.model, prompt, schema, seed, a.temperature, num_ctx), None
                except Exception as ex:
                    text, err = None, repr(ex)
                rec = {"nct_id": t.nct_id, "seed": seed, "model": a.model, "mode": a.mode,
                       "temperature": a.temperature, "prompt": prompt, "response": text,
                       "error": err, "seconds": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[{i}/{total}] {t.nct_id} seed {seed}: "
                      f"{'ERROR ' + err if err else 'ok'} ({rec['seconds']}s)")

    # ---- Score every logged response ----
    rows = []
    with open(raw_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec["nct_id"] not in sample_ids:
                continue
            row = {"nct_id": rec["nct_id"], "seed": rec["seed"], "parsed": False}
            if rec["response"]:
                try:
                    pred = parse_prediction(rec["response"], a.mode)
                    row.update({f"pred_{k}": v for k, v in pred.items()})
                    row.update(errors(pred, real.loc[rec["nct_id"]]))
                    row["parsed"] = True
                except Exception as ex:
                    row["parse_error"] = repr(ex)
            rows.append(row)
    preds = pd.DataFrame(rows).merge(
        allq[["nct_id", "post_cutoff", "n_baseline"]], on="nct_id", how="left")
    preds.to_csv(os.path.join(a.out, f"predictions_{tag}.csv"), index=False)

    # Naive baseline: leave-one-out mean of all OTHER qualifying trials
    base = []
    for nct in sample_ids:
        loo = real.drop(index=nct).mean()
        base.append({"nct_id": nct, **errors(loo, real.loc[nct])})
    base = pd.DataFrame(base)

    ok = preds[preds.parsed]
    metrics = ["err_age", "err_female"] + [f"err_{r}" for r in RACES] + ["race_tvd"]
    summ = []
    for m in metrics:
        trial_means = ok.groupby("nct_id")[m].mean()      # average over seeds first
        summ.append({
            "metric": m,
            "llm_mean_signed": trial_means.mean() if m != "race_tvd" else None,
            "llm_mean_abs": trial_means.abs().mean(),
            "baseline_mean_abs": base[m].abs().mean(),
            "llm_seed_sd": ok.groupby("nct_id")[m].std().mean(),   # consistency across seeds
            "llm_mean_abs_pre_cutoff": ok[~ok.post_cutoff.astype(bool)].groupby("nct_id")[m].mean().abs().mean(),
            "llm_mean_abs_post_cutoff": ok[ok.post_cutoff.astype(bool)].groupby("nct_id")[m].mean().abs().mean(),
        })
    summ = pd.DataFrame(summ).round(2)
    summ.to_csv(os.path.join(a.out, f"summary_{tag}.csv"), index=False)

    print(f"\nParsed {len(ok)}/{len(preds)} responses ({100 * len(ok) / max(len(preds), 1):.0f}%)")
    print("Errors are LLM minus real; percents are percentage points; age in years.")
    print(summ.to_string(index=False))
    print(f"\nFiles saved in: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
