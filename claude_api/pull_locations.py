"""
DSC 261 synthetic cohort project: site countries for the sampled trials.

Fetches each sampled trial's site locations from the ClinicalTrials.gov API v2
(protocolSection.contactsLocationsModule.locations, field country) and writes
trial_locations.csv with columns nct_id, countries, e.g.
    NCT05388669,"China (32), Japan (18), United States (17), ..."
Countries are listed by number of sites, most first. Trials with no listed
locations get "Not listed". Used by cohort.py --prompt blind_locations.

Usage:
    python pull_locations.py
"""

import argparse
import collections
import os

import pandas as pd
import requests

API = "https://clinicaltrials.gov/api/v2/studies"


def format_countries(locations):
    counts = collections.Counter(l["country"] for l in locations if l.get("country"))
    if not counts:
        return "Not listed"
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{c} ({n})" for c, n in ranked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    a = ap.parse_args()

    with open(os.path.join(a.data_dir, "sample_20_nct_ids.txt")) as f:
        sample_ids = [x.strip() for x in f if x.strip()]
    r = requests.get(API, timeout=60, params={
        "filter.ids": ",".join(sample_ids), "pageSize": len(sample_ids), "format": "json",
        "fields": "protocolSection.identificationModule.nctId,"
                  "protocolSection.contactsLocationsModule.locations"})
    r.raise_for_status()
    locs = {s["protocolSection"]["identificationModule"]["nctId"]:
            s["protocolSection"].get("contactsLocationsModule", {}).get("locations", [])
            for s in r.json()["studies"]}
    missing = set(sample_ids) - set(locs)
    if missing:
        raise SystemExit(f"API returned no record for: {', '.join(sorted(missing))}")

    out = pd.DataFrame({"nct_id": sample_ids,
                        "countries": [format_countries(locs[n]) for n in sample_ids]})
    path = os.path.join(a.data_dir, "trial_locations.csv")
    out.to_csv(path, index=False)
    print(f"Not listed: {(out.countries == 'Not listed').sum()} of {len(out)} trials")
    print(f"Saved {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
