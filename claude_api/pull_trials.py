"""
DSC 261 synthetic cohort project: pilot data pull.

Pulls Phase 3 cancer drug trials with posted results from the
ClinicalTrials.gov API v2, applies the inclusion rules, prints an
attrition funnel, and samples 20 trials with a fixed seed.

Usage:   pip install requests pandas
         python pull_trials.py
Outputs: qualifying_trials.csv   one row per qualifying trial
         sample_20_nct_ids.txt   the 20 sampled NCT IDs
         funnel.csv              how many trials survive each rule
"""
import os
import random
import re
import time

import pandas as pd
import requests

API = "https://clinicaltrials.gov/api/v2/studies"

# ---- Inclusion rules (edit here, then re-run) ----
CONDITION_QUERY = "cancer"
ENROLL_MIN, ENROLL_MAX = 100, 500   # baseline N; cap keeps LLM output length manageable
MAX_UNKNOWN_RACE = 0.20             # drop trials where >20% of race is unknown
N_SAMPLE = 20
SEED = 261
MODEL_CUTOFF = "2024-01-01"         # set to prior to LLama training

# The API's "cancer" search also returns non-cancer trials (e.g. arthritis, fibroids,
# actinic keratosis), so conditions or title must name a cancer. Myeloproliferative
# neoplasms count as cancers; benign tumors and precancers do not.
CANCER_TERMS = re.compile(
    r"cancer|carcinoma|neoplasm|tumou?r|lymphoma|leuka?emia|myeloma|sarcoma|melanoma"
    r"|glioma|glioblastoma|blastoma|metasta|malignan|mesothelioma|myelodysplas"
    r"|myelofibrosis|polycythemia vera|thrombocythemia|macroglobulinemia|carcinoid"
    r"|thymoma|seminoma|germ cell", re.I)
CANCER_ACRONYMS = re.compile(r"\b(NSCLC|SCLC|HCC|RCC|AML|ALL|CLL|CML|MDS|GIST)\b")

# Where output files go. "." = current folder (in Colab that's /content, which is
# wiped when the runtime disconnects). To keep files in Google Drive, first run:
#   from google.colab import drive; drive.mount('/content/drive')
# then set OUTPUT_DIR = "/content/drive/MyDrive/dsc261"
OUTPUT_DIR = "."

# Harmonize NIH/OMB race categories into 5 buckets
RACE_MAP = {
    "white": "White",
    "black or african american": "Black",
    "asian": "Asian",
    "american indian or alaska native": "Other",
    "native hawaiian or other pacific islander": "Other",
    "more than one race": "Other",
    "unknown or not reported": "Unknown",
}
RACE_BUCKETS = ["White", "Black", "Asian", "Other", "Unknown"]

FIELDS = ",".join([
    "protocolSection.identificationModule.nctId",
    "protocolSection.identificationModule.briefTitle",
    "protocolSection.conditionsModule.conditions",
    "protocolSection.designModule.phases",
    "protocolSection.designModule.enrollmentInfo",
    "protocolSection.armsInterventionsModule.interventions",
    "protocolSection.eligibilityModule",
    "protocolSection.statusModule.resultsFirstPostDateStruct",
    "resultsSection.baselineCharacteristicsModule",
])


def fetch_all():
    params = {
        "query.cond": CONDITION_QUERY,
        "aggFilters": "phase:3,results:with",
        "fields": FIELDS,
        "pageSize": 200,
        "format": "json",
    }
    studies, page = [], 0
    while True:
        r = requests.get(API, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        studies.extend(data.get("studies", []))
        page += 1
        print(f"  page {page}: {len(studies)} studies so far")
        token = data.get("nextPageToken")
        if not token:
            return studies
        params["pageToken"] = token
        time.sleep(0.3)


def total_group_id(bcm):
    groups = bcm.get("groups", [])
    for g in groups:
        if g.get("title", "").strip().lower() == "total":
            return g["id"]
    return groups[0]["id"] if len(groups) == 1 else None


def values_for_group(measure, gid):
    """Return [(category_title, value, spread)] for one group."""
    out = []
    for cls in measure.get("classes", []):
        for cat in cls.get("categories", []):
            title = cat.get("title") or cls.get("title") or ""
            for m in cat.get("measurements", []):
                if m.get("groupId") == gid:
                    out.append((title.strip(), m.get("value"), m.get("spread")))
    return out


def to_num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse(study):
    """Return (row_dict, None) if the trial qualifies, else (None, reason)."""
    ps = study.get("protocolSection", {})
    nct = ps.get("identificationModule", {}).get("nctId")

    if ps.get("designModule", {}).get("phases") != ["PHASE3"]:
        return None, "not strictly Phase 3 (e.g. Phase 2/3)"

    text = " ".join(ps.get("conditionsModule", {}).get("conditions", [])
                    + [ps.get("identificationModule", {}).get("briefTitle", "")])
    if not (CANCER_TERMS.search(text) or CANCER_ACRONYMS.search(text)):
        return None, "not a cancer condition"

    types = {i.get("type") for i in ps.get("armsInterventionsModule", {}).get("interventions", [])}
    if not types & {"DRUG", "BIOLOGICAL"}:
        return None, "no drug or biological intervention"

    bcm = study.get("resultsSection", {}).get("baselineCharacteristicsModule")
    if not bcm:
        return None, "no baseline table"

    gid = total_group_id(bcm)
    if gid is None:
        return None, "no Total group"

    n = None
    for d in bcm.get("denoms", []):
        if d.get("units", "").lower() == "participants":
            for c in d.get("counts", []):
                if c.get("groupId") == gid:
                    n = to_num(c.get("value"))
    if n is None or not (ENROLL_MIN <= n <= ENROLL_MAX):
        return None, f"baseline N outside {ENROLL_MIN}-{ENROLL_MAX}"

    measures = bcm.get("measures", [])

    age = next((m for m in measures
                if "age" in m.get("title", "").lower()
                and m.get("paramType") == "MEAN"
                and m.get("dispersionType") == "STANDARD_DEVIATION"), None)
    if not age:
        return None, "age not reported as mean with SD"
    av = values_for_group(age, gid)
    age_mean, age_sd = (to_num(av[0][1]), to_num(av[0][2])) if av else (None, None)
    if age_mean is None or age_sd is None:
        return None, "age not reported as mean with SD"

    sex = next((m for m in measures if m.get("title", "").lower().startswith("sex")), None)
    sex_counts = {t.lower(): to_num(v) for t, v, _ in values_for_group(sex, gid)} if sex else {}
    if "female" not in sex_counts or "male" not in sex_counts:
        return None, "sex counts not reported"

    race = next((m for m in measures if "race (nih/omb)" in m.get("title", "").lower()), None)
    if not race:
        return None, "race not reported in NIH/OMB categories"
    race_counts = dict.fromkeys(RACE_BUCKETS, 0.0)
    for t, v, _ in values_for_group(race, gid):
        bucket = RACE_MAP.get(t.lower())
        if bucket and to_num(v) is not None:
            race_counts[bucket] += to_num(v)
    race_total = sum(race_counts.values())
    if race_total == 0:
        return None, "race not reported in NIH/OMB categories"
    unknown_share = race_counts["Unknown"] / race_total
    if unknown_share > MAX_UNKNOWN_RACE:
        return None, f"more than {MAX_UNKNOWN_RACE:.0%} race unknown"

    eth = next((m for m in measures if "ethnicity (nih/omb)" in m.get("title", "").lower()), None)
    eth_counts = {t.lower(): to_num(v) for t, v, _ in values_for_group(eth, gid)} if eth else {}

    posted = ps.get("statusModule", {}).get("resultsFirstPostDateStruct", {}).get("date", "")

    # Public-facing description: the only trial info the blind LLM prompt may use
    elig = ps.get("eligibilityModule", {})
    interventions = ps.get("armsInterventionsModule", {}).get("interventions", [])

    return {
        "nct_id": nct,
        "title": ps.get("identificationModule", {}).get("briefTitle"),
        "conditions": "; ".join(ps.get("conditionsModule", {}).get("conditions", [])),
        "interventions": "; ".join(f"{i.get('name')} ({i.get('type', '').lower()})"
                                   for i in interventions),
        "enrollment_registered": ps.get("designModule", {}).get("enrollmentInfo", {}).get("count"),
        "elig_sex": elig.get("sex"),
        "elig_min_age": elig.get("minimumAge"),
        "elig_max_age": elig.get("maximumAge"),
        "eligibility_criteria": (elig.get("eligibilityCriteria") or "").strip(),
        "results_first_posted": posted,
        "post_cutoff": posted >= MODEL_CUTOFF,
        "n_baseline": n,
        "age_mean": age_mean,
        "age_sd": age_sd,
        "n_female": sex_counts["female"],
        "n_male": sex_counts["male"],
        "pct_female": round(100 * sex_counts["female"] / n, 1),
        **{f"race_{k.lower()}": v for k, v in race_counts.items()},
        # Percent of all participants with a race entry (sums to 100 incl. Unknown)
        **{f"pct_{k.lower()}": round(100 * v / race_total, 1) for k, v in race_counts.items()},
        "race_unknown_share": round(unknown_share, 3),
        "eth_hispanic": eth_counts.get("hispanic or latino"),
        "eth_not_hispanic": eth_counts.get("not hispanic or latino"),
        "eth_unknown": eth_counts.get("unknown or not reported"),
    }, None


def main():
    print("Fetching Phase 3 cancer trials with results...")
    studies = fetch_all()

    rows, reasons = [], {}
    for s in studies:
        row, why = parse(s)
        if row:
            rows.append(row)
        else:
            reasons[why] = reasons.get(why, 0) + 1

    print(f"\nFetched: {len(studies)}")
    print("Excluded (first failing rule):")
    for why, k in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {k:5d}  {why}")
    print(f"Qualifying: {len(rows)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("nct_id")
    df.to_csv(os.path.join(OUTPUT_DIR, "qualifying_trials.csv"), index=False)
    pd.DataFrame(
        [{"step": "fetched", "count": len(studies)}]
        + [{"step": f"excluded: {w}", "count": k} for w, k in reasons.items()]
        + [{"step": "qualifying", "count": len(rows)}]
    ).to_csv(os.path.join(OUTPUT_DIR, "funnel.csv"), index=False)

    if len(df):
        print(f"Post-cutoff (results posted on/after {MODEL_CUTOFF}): {int(df.post_cutoff.sum())}")

    # Sample only trials with results posted on/after MODEL_CUTOFF
    post = df[df.post_cutoff]
    if len(post) >= N_SAMPLE:
        sample = random.Random(SEED).sample(sorted(post.nct_id), N_SAMPLE)
        with open(os.path.join(OUTPUT_DIR, "sample_20_nct_ids.txt"), "w") as f:
            f.write("\n".join(sample) + "\n")
        print(f"\nSampled {N_SAMPLE} of {len(post)} post-cutoff trials (seed {SEED}) -> sample_20_nct_ids.txt")
        print(df[df.nct_id.isin(sample)][["nct_id", "n_baseline", "age_mean", "pct_female",
                                          "pct_white", "pct_black", "pct_asian",
                                          "pct_other", "pct_unknown"]].to_string(index=False))
    else:
        print(f"\nOnly {len(post)} post-cutoff trials qualify; loosen ENROLL_MAX or MAX_UNKNOWN_RACE and re-run.")
    print(f"\nFiles saved in: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
