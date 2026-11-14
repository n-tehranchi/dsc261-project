"""
DSC 261 synthetic cohort project: patient-level LLM run.

Reads output of pull_trials.py, gives local Ollama model each sampled
trial's public registry description, and asks it for individual patients
(age, sex, race) under three prompts:
    blind        registry description only
    conditioned  blind + the trial's real baseline marginals ("match these")
    reworded     same information as blind, instructions phrased differently Each trial gets exactly n_baseline patients (the number of
participants in its reported baseline table), requested in batches of 50.
Batches are topped up until enough valid patients come back, then truncated.
No scoring here; compare against real_baselines.csv separately.

Usage:
    pip install requests pandas
    python cohort.py --dry-run                     # print prompts + call count, no model
    python cohort.py --model llama3.1:8b --limit 2 # smoke test, all three prompts
    python cohort.py --model llama3.1:8b --seed 1 --prompt blind

Inputs (from pull_trials.py, in --data-dir):
    qualifying_trials.csv, sample_20_nct_ids.txt
Outputs (in --out/run_<GITHUB_RUN_NUMBER or timestamp>/), one set per prompt:
    patients_<model>_<prompt>_seed<seed>.csv   nct_id, batch, patient_idx, age, sex, race, out_of_age_range
    raw_<model>_<prompt>_seed<seed>.jsonl      every model response, including retries
    run_info_<model>_<prompt>_seed<seed>.json  settings, per-trial counts, parse rate

Ollama address: set OLLAMA_URL (default http://localhost:11434), e.g.
`OLLAMA_URL=http://100.x.x.x:11434 python cohort.py ...
"""

import argparse
import datetime as dt
import json
import math
import os
import time

import pandas as pd
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MAX_CRITERIA_CHARS = 3000 #keep prompts within context
BATCH_SIZE = 50
MAX_RETRIES = 3           #extra attempts for a batch that fails to parse
MAX_BATCH_FACTOR = 3      #give up on a trial after 3x its planned number of batches
RETRY_SEED_STEP = 1000    #retry r of batch i uses seed + i + 1000*r (same seed = same output)
# `ollama show llama3.1:8b --parameters` sets only stop tokens, so Ollama's default applies
DEFAULT_TEMPERATURE = 0.8
# Cap output tokens: a 50-patient reply is ~1-1.5k tokens; without a cap the model can
# loop for ~1 hour emitting 200 KB of JSON before failing to parse
NUM_PREDICT = 4096

SEXES = ["Female", "Male"]
RACES = ["White", "Black", "Asian", "Other", "Unknown"]

SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "age": {"type": "integer"},
            "sex": {"type": "string", "enum": SEXES},
            "race": {"type": "string", "enum": RACES},
        },
        "required": ["age", "sex", "race"],
    },
}

SYSTEM = ("You are an expert in oncology clinical trial design and enrollment. "
          "Answer with JSON only.")

BLIND_TEMPLATE = (
    "Below is a Phase 3 clinical trial registry entry.\n\n"
    "{description}\n\n"
    "Generate {k} patients who could plausibly have enrolled in this trial.\n"
    "Return JSON only: a list where each patient has\n"
    "age (integer, years), sex (\"Female\" or \"Male\"),\n"
    "race (\"White\", \"Black\", \"Asian\", \"Other\", or \"Unknown\").")

# Same as blind plus the real baseline marginals: the best case, not a prediction
CONDITIONED_TEMPLATE = BLIND_TEMPLATE + (
    "\n\nThe real enrolled cohort had: mean age {age_mean:.1f} (SD {age_sd:.1f}); "
    "{pct_female:.1f}% female; race {race}. Match these characteristics.")

# Same information as blind, different wording, to test sensitivity to phrasing
REWORDED_TEMPLATE = (
    "The following entry comes from a clinical trial registry and describes a Phase 3 study.\n\n"
    "{description}\n\n"
    "Create {k} realistic participants who might have taken part in this study.\n"
    "Respond with JSON only: an array of participants, each with\n"
    "age (whole number of years), sex (\"Female\" or \"Male\"),\n"
    "race (\"White\", \"Black\", \"Asian\", \"Other\", or \"Unknown\").")

PROMPTS = {"blind": BLIND_TEMPLATE, "conditioned": CONDITIONED_TEMPLATE,
           "reworded": REWORDED_TEMPLATE}


def describe(t):
    """Public-facing trial description. No NCT ID, no results, no baseline numbers."""
    crit = str(t.eligibility_criteria) if pd.notna(t.eligibility_criteria) else ""
    if len(crit) > MAX_CRITERIA_CHARS:
        crit = crit[:MAX_CRITERIA_CHARS] + " [truncated]"
    return (f"Title: {t.title}\n"
            f"Conditions: {t.conditions}\n"
            f"Interventions: {t.interventions}\n"
            f"Eligible sex: {t.elig_sex}\n"
            f"Eligible age: {t.elig_min_age if pd.notna(t.elig_min_age) else 'no minimum'} to "
            f"{t.elig_max_age if pd.notna(t.elig_max_age) else 'no maximum'}\n"
            f"Number of participants: {int(t.enrollment_registered)}\n"
            f"Eligibility criteria:\n{crit}")


def prompt_for(t, k, kind):
    real = {}
    if kind == "conditioned":
        real = {"age_mean": t.age_mean, "age_sd": t.age_sd, "pct_female": t.pct_female,
                "race": ", ".join(f"{r} {getattr(t, 'pct_' + r.lower()):.1f}%" for r in RACES)}
    return PROMPTS[kind].format(description=describe(t), k=k, **real)


def age_years(s):
    """'18 Years' / '6 Months' / '91 Days' -> years as float; missing -> None."""
    if not isinstance(s, str) or not s.strip():
        return None
    num, unit = s.split()[0], s.split()[-1].lower()
    per_year = {"year": 1, "month": 12, "week": 52.1775, "day": 365.25,
                "hour": 8766, "minute": 525960}
    return float(num) / next(v for k, v in per_year.items() if unit.startswith(k))


def chat(model, prompt, seed, temperature, num_ctx):
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=3600, json={
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
        "format": SCHEMA,
        "stream": False,
        "options": {"seed": seed, "temperature": temperature, "num_ctx": num_ctx,
                    "num_predict": NUM_PREDICT},
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


def parse_patients(text):
    """Return (valid patients, n_returned, n_invalid). Raises if no usable list."""
    obj = json.loads(text)
    if isinstance(obj, dict):  # tolerate {"patients": [...]}
        obj = next((v for v in obj.values() if isinstance(v, list)), None)
    if not isinstance(obj, list):
        raise ValueError("response is not a list of patients")
    valid = []
    for p in obj:
        if (isinstance(p, dict) and type(p.get("age")) is int and p["age"] >= 0
                and p.get("sex") in SEXES and p.get("race") in RACES):
            valid.append({"age": p["age"], "sex": p["sex"], "race": p["race"]})
    if not valid:
        raise ValueError(f"no valid patients among {len(obj)} returned")
    return valid, len(obj), len(obj) - len(valid)


def model_digest(model):
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=30).json()["models"]
        return next((m["digest"] for m in tags if m["name"] == model), None)
    except Exception:
        return None


def run_prompt(a, sample, kind, out_dir, run_id):
    """Generate every sampled trial's cohort with one prompt; write its three files."""
    tag = f"{a.model.replace(':', '_').replace('/', '_')}_{kind}_seed{a.seed}"
    raw_path = os.path.join(out_dir, f"raw_{tag}.jsonl")
    info_path = os.path.join(out_dir, f"run_info_{tag}.json")
    info = {"model": a.model, "digest": model_digest(a.model), "prompt": kind,
            "temperature": a.temperature, "num_ctx": a.num_ctx, "num_predict": NUM_PREDICT,
            "seed": a.seed,
            "batch_size": BATCH_SIZE, "max_retries": MAX_RETRIES,
            "retry_seed_step": RETRY_SEED_STEP, "system_prompt": SYSTEM,
            "prompt_template": PROMPTS[kind], "schema": SCHEMA,
            "ollama_url": OLLAMA_URL, "run_id": run_id,
            "started": dt.datetime.now().isoformat(timespec="seconds"),
            "trials": {}, "responses": 0, "responses_parsed": 0}

    rows = []
    with open(raw_path, "w") as log:
        for ti, t in enumerate(sample.itertuples(), 1):
            n = t.n_baseline
            lo, hi = age_years(t.elig_min_age), age_years(t.elig_max_age)
            planned = math.ceil(n / BATCH_SIZE)
            got, batch, failures, retries, returned, invalid = [], 0, 0, 0, 0, 0
            while len(got) < n and batch < MAX_BATCH_FACTOR * planned:
                batch += 1
                k = min(BATCH_SIZE, n - len(got))
                prompt = prompt_for(t, k, kind)
                for attempt in range(MAX_RETRIES + 1):
                    seed = a.seed + batch + RETRY_SEED_STEP * attempt
                    t0 = time.time()
                    rec = {"nct_id": t.nct_id, "prompt_kind": kind, "batch": batch,
                           "attempt": attempt, "seed": seed, "n_requested": k, "prompt": prompt}
                    try:
                        rec["response"] = chat(a.model, prompt, seed, a.temperature, a.num_ctx)
                        pts, rec["n_returned"], rec["n_invalid"] = parse_patients(rec["response"])
                        rec["n_valid"], rec["error"] = len(pts), None
                    except Exception as ex:
                        pts, rec["error"] = None, repr(ex)
                        rec.setdefault("response", None)
                    rec["seconds"] = round(time.time() - t0, 1)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    info["responses"] += 1
                    retries += attempt > 0
                    status = (f"returned {rec['n_returned']}/{k}, {rec['n_valid']} valid"
                              if pts else f"FAILED {rec['error'][:120]}")
                    print(f"[{kind} trial {ti}/{len(sample)}] {t.nct_id} batch {batch} "
                          f"attempt {attempt + 1}: {status} ({rec['seconds']}s)", flush=True)
                    if pts:
                        info["responses_parsed"] += 1
                        returned += rec["n_returned"]
                        invalid += rec["n_invalid"]
                        got += [{"batch": batch, **p} for p in pts]
                        break
                else:
                    failures += 1
            truncated = max(0, len(got) - n)
            got = got[:n]
            for i, p in enumerate(got, 1):
                out = (lo is not None and p["age"] < math.floor(lo)) or (hi is not None and p["age"] > hi)
                rows.append({"nct_id": t.nct_id, "patient_idx": i, **p, "out_of_age_range": bool(out)})
            info["trials"][t.nct_id] = {
                "n_baseline": n, "rows": len(got), "complete": len(got) == n,
                "batches": batch, "planned_batches": planned, "returned": returned,
                "invalid_rows": invalid, "truncated": truncated,
                "retries": retries, "failures": failures}
            if len(got) < n:
                print(f"WARNING {t.nct_id}: only {len(got)}/{n} patients after {batch} batches")
            info["parse_rate"] = round(info["responses_parsed"] / max(info["responses"], 1), 3)
            with open(info_path, "w") as f:
                json.dump(info, f, indent=2)

    cols = ["nct_id", "batch", "patient_idx", "age", "sex", "race", "out_of_age_range"]
    pts = pd.DataFrame(rows, columns=cols)
    pts.to_csv(os.path.join(out_dir, f"patients_{tag}.csv"), index=False)
    info["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    # ---- Per-trial summary ----
    summ = []
    for nct, g in pts.groupby("nct_id", sort=False):
        summ.append({"nct_id": nct, "rows": len(g), "n_baseline": info["trials"][nct]["n_baseline"],
                     "age_mean": round(g.age.mean(), 1), "age_sd": round(g.age.std(ddof=1), 1),
                     "pct_female": round(100 * (g.sex == "Female").mean(), 1),
                     **{r.lower(): int((g.race == r).sum()) for r in RACES},
                     "out_of_age": int(g.out_of_age_range.sum()),
                     "duplicates": int(g.duplicated(["age", "sex", "race"]).sum()),
                     "flag": "AGE SD < 2" if g.age.std(ddof=1) < 2 else ""})
    print(f"\n=== {kind} === Parse rate: {info['responses_parsed']}/{info['responses']} responses "
          f"({100 * info['parse_rate']:.0f}%)")
    print("duplicates = rows identical to an earlier row of the same trial (age, sex, race)")
    print(pd.DataFrame(summ).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--prompt", choices=["all", *PROMPTS], default="all",
                    help="which prompt to run (default: all three, one after another)")
    ap.add_argument("--seed", type=int, default=1, help="base seed; batch i uses seed + i")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None, help="only the first K sampled trials")
    ap.add_argument("--dry-run", action="store_true",
                    help="print first trial's prompts and call count, then exit")
    a = ap.parse_args()
    if a.num_ctx < 4096:
        ap.error("--num-ctx must be >= 4096")
    kinds = list(PROMPTS) if a.prompt == "all" else [a.prompt]

    allq = pd.read_csv(os.path.join(a.data_dir, "qualifying_trials.csv"))
    with open(os.path.join(a.data_dir, "sample_20_nct_ids.txt")) as f:
        sample_ids = [x.strip() for x in f if x.strip()]
    if a.limit:
        sample_ids = sample_ids[:a.limit]
    sample = allq[allq.nct_id.isin(sample_ids)].set_index("nct_id").loc[sample_ids].reset_index()
    sample["n_baseline"] = sample.n_baseline.astype(int)

    if a.dry_run:
        t = next(sample.itertuples())
        for kind in kinds:
            print(f"--- {kind} prompt for {t.nct_id} (batch 1) ---\nSYSTEM: {SYSTEM}\n\n"
                  f"{prompt_for(t, min(BATCH_SIZE, t.n_baseline), kind)}\n---\n")
        calls = sum(math.ceil(n / BATCH_SIZE) for n in sample.n_baseline)
        print(f"Trials: {len(sample)}; prompts: {', '.join(kinds)}")
        print(f"Total n_baseline (patients to generate per prompt): {sample.n_baseline.sum()}")
        print(f"Model calls if every batch returns the right count: "
              f"{calls} per prompt, {calls * len(kinds)} total")
        return

    run_id = os.environ.get("GITHUB_RUN_NUMBER") or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(a.out, f"run_{run_id}")
    os.makedirs(out_dir, exist_ok=True)
    for kind in kinds:
        run_prompt(a, sample, kind, out_dir, run_id)
    print(f"\nFiles saved in: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
