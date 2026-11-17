# Exploratory plan

Written 2026-11-16, before any of the runs below were started.

## Primary result (unchanged)

Blind prompt, llama3.1:8b, seed 1: 0 of 20 trials pass, where "pass" means
beating leave-one-out on race TVD (Unknown kept as its own category; see
`score_cohort.py`). The runs below are exploratory and don't replace it.

## Seeds

Rerun the blind and reworded prompts with seeds 2 and 3 to measure run-to-run
variation.

Known limitation: `cohort.py` gives batch *i* the seed `seed + i`, so seed 2's
batch *i* uses the same seed as seed 1's batch *i + 1* (and seed 3 likewise,
shifted by two). Full 50-patient batches have identical prompts, so many
batches will repeat seed 1's output, and the measured variation will be an
underestimate. The seed scheme is kept as is so existing results stay
reproducible.

## Exploratory 1: blind_locations

The blind prompt plus each trial's site countries from the registry
(sites per country, from ClinicalTrials.gov `contactsLocationsModule`).

Hypothesis: race TVD drops sharply, mostly in the Asian-majority trials.

## Exploratory 2: blind_marginals

Same blind input, but the model returns summary numbers (mean and SD of age,
% female, % of each race) instead of a patient list, and code samples the
patients from those numbers.

Hypothesis: if race TVD is much lower than the blind run's, writing patient
lists is what pushes the model toward an even race mix; if it's about the
same, the model doesn't know these trials' demographics.

## Scoring

Both exploratory runs are scored the same way as the main run
(`score_cohort.py`), on the same 20 trials.

## Runs

- blind seed 2, blind seed 3
- reworded seed 2, reworded seed 3
- blind_locations seed 1
- blind_marginals seeds 1, 2 and 3
