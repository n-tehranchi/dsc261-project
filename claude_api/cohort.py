"""
DSC 261 synthetic cohort project: patient-level LLM run, Claude API version.

Copy of ../cohort.py that calls Claude (default claude-sonnet-5-5) through the
Anthropic API instead of a local Ollama model. Prompts, system prompt, batching,
validation and output files are the same as the Ollama version. Differences:
    - no temperature: Sonnet 5.5 rejects non-default sampling values, so the API
      default is used (the Ollama runs used 0.8)
    - no seed: the Claude API has none, so --seed only labels the run and the
      seed numbers recorded per batch, and seeds numpy for blind_marginals
    - thinking off ({"type": "between_tools"}), closest to the Ollama setup
    - JSON schema via structured outputs; the patient list is wrapped in an
      object ({"patients": [...]}) because structured outputs need an object root
    - output capped at MAX_TOKENS, matching the Ollama num_predict cap
    - run_info records the served model and token usage; raw_*.jsonl has request IDs

Reads output of pull_trials.py, gives Claude each sampled
trial's public registry description, and asks it for individual patients
(age, sex, race) under three prompts:
    blind        registry description only
    conditioned  blind + the trial's real baseline marginals ("match these")
    reworded     same information as blind, instructions phrased differently
Each trial gets exactly n_baseline patients (the number of
participants in its reported baseline table), requested in batches of 50.
Batches are topped up until enough valid patients come back, then truncated.
No scoring here; score with score_cohort.py.

Two exploratory prompts (see exploratory_plan.md), not part of --prompt all:
    blind_locations  blind + one line listing the trial's site countries
                     (from trial_locations.csv, made by pull_locations.py)
    blind_marginals  blind description, but one call per trial asks for summary
                     numbers (age mean/SD, % female, % per race); patients are
                     then sampled from those numbers in code with numpy
    id_only          memorization check: only the trial's NCT ID; same summary
                     numbers as blind_marginals, plus the title and drugs as recalled

Usage (needs ANTHROPIC_API_KEY):
    pip install anthropic pandas numpy
    python cohort.py --dry-run                     # print prompts + call count, no API calls
    python cohort.py --limit 2 --prompt blind      # smoke test
    python cohort.py --seed 1 --prompt blind
    python cohort.py --dry-run --prompt blind_marginals

Inputs (from pull_trials.py, in --data-dir):
    qualifying_trials.csv, sample_20_nct_ids.txt
    trial_locations.csv (blind_locations only)
Outputs (in --out/run_<GITHUB_RUN_NUMBER> or run_<timestamp>_<prompt>_seed<seed>/), one set per prompt:
    patients_<model>_<prompt>_seed<seed>.csv   nct_id, batch, patient_idx, age, sex, race, out_of_age_range
    raw_<model>_<prompt>_seed<seed>.jsonl      every model response, including retries
    run_info_<model>_<prompt>_seed<seed>.json  settings, per-trial counts, parse rate
    marginals_<model>_<prompt>_seed<seed>.csv  blind_marginals/id_only: the model's numbers per trial
"""

import argparse
import datetime as dt
import json
import math
import os
import time

import anthropic
import numpy as np
import pandas as pd

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_CRITERIA_CHARS = 3000 #keep prompts within context
BATCH_SIZE = 50
MAX_RETRIES = 3           #extra attempts for a batch that fails to parse
MAX_BATCH_FACTOR = 3      #give up on a trial after 3x its planned number of batches
RETRY_SEED_STEP = 1000    #recorded seed numbers only; the Claude API takes no seed
# Same cap as the Ollama runs' num_predict; a 50-patient reply is ~1-1.5k tokens
MAX_TOKENS = 4096
THINKING = {"type": "between_tools"}  # thinking off on Sonnet 5.5 ("disabled" is a 400)

SEXES = ["Female", "Male"]
RACES = ["White", "Black", "Asian", "Other", "Unknown"]

# Structured outputs need an object root and additionalProperties: false on every object
SCHEMA = {
    "type": "object",
    "properties": {"patients": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "age": {"type": "integer"},
                "sex": {"type": "string", "enum": SEXES},
                "race": {"type": "string", "enum": RACES},
            },
            "required": ["age", "sex", "race"],
            "additionalProperties": False,
        },
    }},
    "required": ["patients"],
    "additionalProperties": False,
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

# Exploratory: blind wording; the site-countries line is added to the description
BLIND_LOCATIONS_TEMPLATE = BLIND_TEMPLATE
LOCATIONS_LINE = "Trial site countries (number of sites): {countries}"

# Exploratory: blind input, but ask for summary numbers instead of a patient list
MARGINALS_TEMPLATE = (
    "Below is a Phase 3 clinical trial registry entry.\n\n"
    "{description}\n\n"
    "Estimate the baseline demographics of the patients who enrolled in this trial.\n"
    "Return JSON only: an object with\n"
    "age_mean and age_sd (years), pct_female (0 to 100),\n"
    "pct_white, pct_black, pct_asian, pct_other, pct_unknown\n"
    "(percent of all enrolled patients; these five must sum to 100).")
MARGINAL_KEYS = ["age_mean", "age_sd", "pct_female"] + [f"pct_{r.lower()}" for r in RACES]
MARGINALS_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "number"} for k in MARGINAL_KEYS},
    "required": MARGINAL_KEYS,
    "additionalProperties": False,
}
# Exploratory: memorization check. Only the NCT ID; numbers first so the recall can't steer them
ID_ONLY_TEMPLATE = (
    "ClinicalTrials.gov trial {nct_id}.\n\n"
    "Estimate the baseline demographics of the patients who enrolled in this trial.\n"
    "If you don't recognize the trial, give your best estimate.\n"
    "Return JSON only: an object with\n"
    "age_mean and age_sd (years), pct_female (0 to 100),\n"
    "pct_white, pct_black, pct_asian, pct_other, pct_unknown\n"
    "(percent of all enrolled patients; these five must sum to 100),\n"
    "then recalled_title and recalled_drugs: the trial's title and the drugs it tested,\n"
    "as you remember them, or \"unknown\".")
ID_RECALL_KEYS = ["recalled_title", "recalled_drugs"]
ID_ONLY_SCHEMA = {**MARGINALS_SCHEMA,
                  "properties": {**MARGINALS_SCHEMA["properties"],
                                 **{k: {"type": "string"} for k in ID_RECALL_KEYS}},
                  "required": MARGINAL_KEYS + ID_RECALL_KEYS}
RACE_SUM_TOLERANCE = 5  # race % summing to 95-105 is rescaled to 100; otherwise retry

PROMPTS = {"blind": BLIND_TEMPLATE, "conditioned": CONDITIONED_TEMPLATE,
           "reworded": REWORDED_TEMPLATE, "blind_locations": BLIND_LOCATIONS_TEMPLATE,
           "blind_marginals": MARGINALS_TEMPLATE, "id_only": ID_ONLY_TEMPLATE}
MARGINAL_PROMPTS = ["blind_marginals", "id_only"]  # one call per trial for summary numbers
MAIN_PROMPTS = ["blind", "conditioned", "reworded"]  # what --prompt all runs


def describe(t, countries=None):
    """Public-facing trial description. No NCT ID, no results, no baseline numbers."""
    crit = str(t.eligibility_criteria) if pd.notna(t.eligibility_criteria) else ""
    if len(crit) > MAX_CRITERIA_CHARS:
        crit = crit[:MAX_CRITERIA_CHARS] + " [truncated]"
    where = LOCATIONS_LINE.format(countries=countries) + "\n" if countries is not None else ""
    return (f"Title: {t.title}\n"
            f"Conditions: {t.conditions}\n"
            f"Interventions: {t.interventions}\n"
            f"Eligible sex: {t.elig_sex}\n"
            f"Eligible age: {t.elig_min_age if pd.notna(t.elig_min_age) else 'no minimum'} to "
            f"{t.elig_max_age if pd.notna(t.elig_max_age) else 'no maximum'}\n"
            f"Number of participants: {int(t.enrollment_registered)}\n"
            f"{where}"
            f"Eligibility criteria:\n{crit}")


def prompt_for(t, k, kind):
    real = {}
    if kind == "conditioned":
        real = {"age_mean": t.age_mean, "age_sd": t.age_sd, "pct_female": t.pct_female,
                "race": ", ".join(f"{r} {getattr(t, 'pct_' + r.lower()):.1f}%" for r in RACES)}
    countries = t.countries if kind == "blind_locations" else None
    return PROMPTS[kind].format(description=describe(t, countries), k=k, nct_id=t.nct_id, **real)


def age_years(s):
    """'18 Years' / '6 Months' / '91 Days' -> years as float; missing -> None."""
    if not isinstance(s, str) or not s.strip():
        return None
    num, unit = s.split()[0], s.split()[-1].lower()
    per_year = {"year": 1, "month": 12, "week": 52.1775, "day": 365.25,
                "hour": 8766, "minute": 525960}
    return float(num) / next(v for k, v in per_year.items() if unit.startswith(k))


_client = None
# Errors a retry can't fix (no credit, bad key, invalid request): stop the run instead of
# logging every remaining call as a failure. 429/5xx are already retried by the SDK.
FATAL_API_ERRORS = (anthropic.BadRequestError, anthropic.AuthenticationError,
                    anthropic.PermissionDeniedError, anthropic.NotFoundError)


def chat(model, prompt, schema=SCHEMA):
    """Return (reply text, metadata). Raises on refusal or a reply cut off at MAX_TOKENS."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=5)  # SDK retries 429/5xx/connection errors
    msg = _client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        thinking=THINKING,
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    meta = {"request_id": msg._request_id, "served_model": msg.model,
            "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens}
    if msg.stop_reason == "refusal":
        cat = msg.stop_details.category if msg.stop_details else None
        raise ValueError(f"refusal (category {cat}); {meta}")
    if msg.stop_reason == "max_tokens":
        raise ValueError(f"reply cut off at max_tokens={MAX_TOKENS}; {meta}")
    return "".join(b.text for b in msg.content if b.type == "text"), meta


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


def parse_marginals(text):
    """Return the model's marginals, race rescaled to sum to 100. Raises if invalid."""
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("response is not a JSON object")
    m = {}
    for k in MARGINAL_KEYS:
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{k} missing or not a number: {v!r}")
        m[k] = float(v)
    if m["age_sd"] <= 0:
        raise ValueError(f"age_sd must be > 0, got {m['age_sd']}")
    pcts = [k for k in MARGINAL_KEYS if k.startswith("pct_")]
    bad = [k for k in pcts if not 0 <= m[k] <= 100]
    if bad:
        raise ValueError(f"percentages outside 0-100: {', '.join(bad)}")
    race = [f"pct_{r.lower()}" for r in RACES]
    total = sum(m[k] for k in race)
    if abs(total - 100) > RACE_SUM_TOLERANCE:
        raise ValueError(f"race percentages sum to {total:g}, not 95-105")
    for k in race:
        m[k] *= 100 / total
    m["race_sum_raw"] = total
    return m


def out_of_age_range(age, lo, hi):
    return (lo is not None and age < math.floor(lo)) or (hi is not None and age > hi)


def print_summary(kind, info, pts):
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


def add_usage(info, rec):
    for k in ("input_tokens", "output_tokens"):
        info[k] += rec.get(k) or 0
    if rec.get("served_model"):
        info["served_models"] = sorted(set(info["served_models"]) | {rec["served_model"]})


def run_prompt(a, sample, kind, out_dir, run_id):
    """Generate every sampled trial's cohort with one prompt; write its three files."""
    tag = f"{a.model.replace(':', '_').replace('/', '_')}_{kind}_seed{a.seed}"
    raw_path = os.path.join(out_dir, f"raw_{tag}.jsonl")
    info_path = os.path.join(out_dir, f"run_info_{tag}.json")
    info = {"model": a.model, "provider": "anthropic", "prompt": kind,
            "temperature": "API default (non-default values rejected by Sonnet 5.5)",
            "thinking": THINKING, "max_tokens": MAX_TOKENS,
            "seed": a.seed, "seed_note": "label only; the Claude API takes no seed",
            "batch_size": BATCH_SIZE, "max_retries": MAX_RETRIES,
            "retry_seed_step": RETRY_SEED_STEP, "system_prompt": SYSTEM,
            "prompt_template": PROMPTS[kind], "schema": SCHEMA,
            **({"description_extra_line": LOCATIONS_LINE,
                "locations_source": "trial_locations.csv"} if kind == "blind_locations" else {}),
            "run_id": run_id,
            "started": dt.datetime.now().isoformat(timespec="seconds"),
            "trials": {}, "responses": 0, "responses_parsed": 0,
            "input_tokens": 0, "output_tokens": 0, "served_models": []}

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
                        rec["response"], meta = chat(a.model, prompt)
                        rec.update(meta)
                        pts, rec["n_returned"], rec["n_invalid"] = parse_patients(rec["response"])
                        rec["n_valid"], rec["error"] = len(pts), None
                    except Exception as ex:
                        pts, rec["error"] = None, repr(ex)
                        rec.setdefault("response", None)
                        if isinstance(ex, FATAL_API_ERRORS):
                            log.write(json.dumps(rec) + "\n")
                            raise
                    rec["seconds"] = round(time.time() - t0, 1)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    info["responses"] += 1
                    add_usage(info, rec)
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
                rows.append({"nct_id": t.nct_id, "patient_idx": i, **p,
                             "out_of_age_range": bool(out_of_age_range(p["age"], lo, hi))})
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
    print_summary(kind, info, pts)


def run_marginals(a, sample, out_dir, run_id, kind="blind_marginals"):
    """blind_marginals/id_only: one call per trial for summary numbers, then sample patients in code."""
    schema = ID_ONLY_SCHEMA if kind == "id_only" else MARGINALS_SCHEMA
    tag = f"{a.model.replace(':', '_').replace('/', '_')}_{kind}_seed{a.seed}"
    raw_path = os.path.join(out_dir, f"raw_{tag}.jsonl")
    info_path = os.path.join(out_dir, f"run_info_{tag}.json")
    info = {"model": a.model, "provider": "anthropic", "prompt": kind,
            "temperature": "API default (non-default values rejected by Sonnet 5.5)",
            "thinking": THINKING, "max_tokens": MAX_TOKENS,
            "seed": a.seed, "seed_note": "label only for API calls; seeds numpy sampling",
            "max_retries": MAX_RETRIES,
            "retry_seed_step": RETRY_SEED_STEP, "system_prompt": SYSTEM,
            "prompt_template": PROMPTS[kind], "schema": schema,
            "patients": "sampled in code from the model's marginals, not written by the model",
            "sampling": {"age": "Normal(age_mean, age_sd), rounded to whole years, clipped at 0 "
                                "(not clipped to the eligibility range)",
                         "sex": "Female with probability pct_female/100",
                         "race": "categorical over the five race percentages",
                         "rng": "numpy default_rng([seed, trial position in sample])",
                         "race_rescale": f"race % summing to {100 - RACE_SUM_TOLERANCE}-"
                                         f"{100 + RACE_SUM_TOLERANCE} rescaled to 100, else retry"},
            "run_id": run_id,
            "started": dt.datetime.now().isoformat(timespec="seconds"),
            "trials": {}, "responses": 0, "responses_parsed": 0,
            "input_tokens": 0, "output_tokens": 0, "served_models": []}

    rows, marg_rows = [], []
    with open(raw_path, "w") as log:
        for ti, t in enumerate(sample.itertuples(), 1):
            n = t.n_baseline
            lo, hi = age_years(t.elig_min_age), age_years(t.elig_max_age)
            prompt = prompt_for(t, None, kind)
            m = None
            for attempt in range(MAX_RETRIES + 1):
                seed = a.seed + 1 + RETRY_SEED_STEP * attempt  # batch-1 seed, as in run_prompt
                t0 = time.time()
                rec = {"nct_id": t.nct_id, "prompt_kind": kind, "attempt": attempt,
                       "seed": seed, "prompt": prompt}
                try:
                    rec["response"], meta = chat(a.model, prompt, schema=schema)
                    rec.update(meta)
                    m, rec["error"] = parse_marginals(rec["response"]), None
                except Exception as ex:
                    m, rec["error"] = None, repr(ex)
                    rec.setdefault("response", None)
                    if isinstance(ex, FATAL_API_ERRORS):
                        log.write(json.dumps(rec) + "\n")
                        raise
                rec["seconds"] = round(time.time() - t0, 1)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                info["responses"] += 1
                add_usage(info, rec)
                status = (f"age {m['age_mean']:.1f} (SD {m['age_sd']:.1f}), "
                          f"{m['pct_female']:.0f}% female, race sum {m['race_sum_raw']:g}"
                          if m else f"FAILED {rec['error'][:120]}")
                print(f"[{kind} trial {ti}/{len(sample)}] {t.nct_id} attempt {attempt + 1}: "
                      f"{status} ({rec['seconds']}s)", flush=True)
                if m:
                    info["responses_parsed"] += 1
                    break

            got = 0
            if m:
                marg_rows.append({"nct_id": t.nct_id, **{k: round(m[k], 3) for k in MARGINAL_KEYS},
                                  "race_sum_raw": m["race_sum_raw"], "attempts": attempt + 1,
                                  **({k: json.loads(rec["response"]).get(k) for k in ID_RECALL_KEYS}
                                     if kind == "id_only" else {})})
                rng = np.random.default_rng([a.seed, ti])
                ages = np.clip(np.rint(rng.normal(m["age_mean"], m["age_sd"], n)), 0, None).astype(int)
                female = rng.random(n) < m["pct_female"] / 100
                race_p = np.array([m[f"pct_{r.lower()}"] for r in RACES]) / 100
                races = rng.choice(RACES, size=n, p=race_p / race_p.sum())
                for i in range(n):
                    age = int(ages[i])
                    rows.append({"nct_id": t.nct_id, "batch": 1, "patient_idx": i + 1, "age": age,
                                 "sex": "Female" if female[i] else "Male", "race": str(races[i]),
                                 "out_of_age_range": bool(out_of_age_range(age, lo, hi))})
                got = n
            else:
                print(f"WARNING {t.nct_id}: no valid marginals after {MAX_RETRIES + 1} attempts")
            info["trials"][t.nct_id] = {"n_baseline": n, "rows": got, "complete": got == n,
                                        "attempts": attempt + 1, "failures": int(m is None)}
            info["parse_rate"] = round(info["responses_parsed"] / max(info["responses"], 1), 3)
            with open(info_path, "w") as f:
                json.dump(info, f, indent=2)

    marg_cols = (["nct_id", *MARGINAL_KEYS, "race_sum_raw", "attempts"]
                 + (ID_RECALL_KEYS if kind == "id_only" else []))
    pd.DataFrame(marg_rows, columns=marg_cols).to_csv(
        os.path.join(out_dir, f"marginals_{tag}.csv"), index=False)
    cols = ["nct_id", "batch", "patient_idx", "age", "sex", "race", "out_of_age_range"]
    pts = pd.DataFrame(rows, columns=cols)
    pts.to_csv(os.path.join(out_dir, f"patients_{tag}.csv"), index=False)
    info["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print_summary(kind, info, pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", choices=["all", *PROMPTS], default="all",
                    help="which prompt to run (default: all = blind, conditioned, reworded; "
                         "the exploratory prompts run only when named)")
    ap.add_argument("--seed", type=int, default=1,
                    help="run label; the Claude API has no seed (seeds numpy for blind_marginals)")
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None, help="only the first K sampled trials")
    ap.add_argument("--dry-run", action="store_true",
                    help="print first trial's prompts and call count, then exit")
    a = ap.parse_args()
    kinds = MAIN_PROMPTS if a.prompt == "all" else [a.prompt]

    allq = pd.read_csv(os.path.join(a.data_dir, "qualifying_trials.csv"))
    with open(os.path.join(a.data_dir, "sample_20_nct_ids.txt")) as f:
        sample_ids = [x.strip() for x in f if x.strip()]
    if a.limit:
        sample_ids = sample_ids[:a.limit]
    sample = allq[allq.nct_id.isin(sample_ids)].set_index("nct_id").loc[sample_ids].reset_index()
    sample["n_baseline"] = sample.n_baseline.astype(int)
    if "blind_locations" in kinds:
        locs = pd.read_csv(os.path.join(a.data_dir, "trial_locations.csv"))
        sample = sample.merge(locs, on="nct_id", how="left", validate="one_to_one")
        if sample.countries.isna().any():
            ap.error("trial_locations.csv is missing sampled trials; run pull_locations.py")

    if a.dry_run:
        t = next(sample.itertuples())
        for kind in kinds:
            print(f"--- {kind} prompt for {t.nct_id} (batch 1) ---\nSYSTEM: {SYSTEM}\n\n"
                  f"{prompt_for(t, min(BATCH_SIZE, t.n_baseline), kind)}\n---\n")
        batched = sum(math.ceil(n / BATCH_SIZE) for n in sample.n_baseline)
        calls = {k: len(sample) if k in MARGINAL_PROMPTS else batched for k in kinds}
        print(f"Trials: {len(sample)}; prompts: {', '.join(kinds)}")
        print(f"Total n_baseline (patients to generate per prompt): {sample.n_baseline.sum()}")
        print(f"Model calls if every call succeeds: "
              f"{', '.join(f'{k} {c}' for k, c in calls.items())}; {sum(calls.values())} total")
        return

    run_id = os.environ.get("GITHUB_RUN_NUMBER") or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    # Prompt and seed in the folder name so parallel local runs started in the same second don't share one
    out_dir = os.path.join(a.out, f"run_{run_id}" if os.environ.get("GITHUB_RUN_NUMBER")
                           else f"run_{run_id}_{a.prompt}_seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    for kind in kinds:
        if kind in MARGINAL_PROMPTS:
            run_marginals(a, sample, out_dir, run_id, kind)
        else:
            run_prompt(a, sample, kind, out_dir, run_id)
    print(f"\nFiles saved in: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
