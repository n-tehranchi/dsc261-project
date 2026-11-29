# DSC 261: Do LLM-generated trial cohorts match real ones?

We give an LLM the public registry description of a Phase 3 cancer trial
(title, condition, drugs, eligibility criteria, N) and ask it to generate the
patients who enrolled (age, sex, race). We then compare the generated cohort to
the trial's real baseline table on ClinicalTrials.gov.

Two models were run on the same 20 trials: **llama3.1:8b** (open weights, local
via Ollama) and **Claude Sonnet 5.5** (Anthropic API, in `claude_api/`).

**Headline:** on the primary *blind* prompt, neither model meets the proposal's
trust claim (|age SMD|, sex TVD and race TVD all < 0.10 in at least 16 of 20
trials). Full numbers are in [`results/SUMMARY.md`](results/SUMMARY.md) (Llama)
and [`claude_api/results/SUMMARY.md`](claude_api/results/SUMMARY.md) (Claude);
paper figures are in [`figures/`](figures/).

## Where to look

| Path | What it is |
|---|---|
| `results/SUMMARY.md` | Readable table of every scored Llama run. **Start here.** |
| `claude_api/results/SUMMARY.md` | Same table for the Claude runs |
| `figures/` | Table 1 and Figures 1–3 for the paper (`make_figures.py`) |
| `exploratory_plan.md` | Seed reruns and exploratory prompts, written before running them |

## Code

| File | What it does |
|---|---|
| `pull_trials.py` | Pulls qualifying trials from ClinicalTrials.gov, prints the attrition funnel (`funnel.csv`), samples 20 with seed 261 (`sample_20_nct_ids.txt`) |
| `pull_locations.py` | Fetches each sampled trial's site countries into `trial_locations.csv` |
| `cohort.py` | Generates a patient-level cohort per trial with Ollama. Main prompts: `blind`, `conditioned`, `reworded`. Exploratory: `blind_locations`, `blind_marginals`, `id_only` |
| `score_cohort.py` | Scores cohorts against the real baselines, alongside a leave-one-out baseline and an oracle noise floor |
| `recall_check.py` | Drug-recall check for the `id_only` memorization runs |
| `make_summary.py` | Writes `results/SUMMARY.md` from the scores |
| `make_figures.py` | Writes Table 1 and the figures from both models' `scores_trials.csv` |
| `pilot.py` | Early pilot: asks for aggregate percentages instead of patients (superseded by `cohort.py`) |
| `claude_api/` | Copy of the project whose `cohort.py` calls Claude instead of Ollama. See its README |

Data files at the root (`qualifying_trials.csv`, `real_baselines.csv`,
`sample_20_nct_ids.txt`, `trial_locations.csv`, `funnel.csv`) are the outputs of
the pull scripts, committed so every result can be rescored without re-pulling.

### Results layout

Each `results/run_*/` folder holds one generation run: `patients_*.csv`
(generated cohort), `raw_*.jsonl` (every model response, including retries) and
`run_info_*.json` (settings, model digest, parse rate). Folders named by
timestamp were run locally; `run_<N>` folders came from the GitHub Actions
workflow (`.github/workflows/pilot.yml`), numbered by run. Where a
configuration was run twice, the extra run is listed under *Replicates* in
`SUMMARY.md` and isn't part of the main table.

## Reproducing

```bash
pip install -r requirements.txt

# Rescore and redraw from the committed outputs (no model needed).
# The main table leaves out the replicate folders run_14 to run_17.
python score_cohort.py --run results/run_2026* results/run_{7,8,9,10,18,19,20}
python make_summary.py
python make_figures.py

# Generate new cohorts (needs Ollama with the model pulled; set OLLAMA_URL if it's remote)
python cohort.py --dry-run                         # print prompts, no model calls
python cohort.py --model llama3.1:8b --prompt blind --seed 1
```

For the Claude runs, see [`claude_api/README.md`](claude_api/README.md).

## Notes

- Errors are **generated minus real**, in percentage points (age in years).
- Race is compared as shares of *all* participants, with Unknown kept as its own
  category (not dropped and rescaled).
- `cohort.py` gives batch *i* the seed `seed + i`, so different seeds overlap in
  batch seeds and seed-to-seed variation is underestimated. See
  `exploratory_plan.md`.
