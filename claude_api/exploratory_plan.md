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

## Exploratory 3: id_only (memorization check)

Added 2026-11-18, after the Claude Sonnet 5.5 runs (blind race TVD about
14.5, beating leave-one-out in 17 of 20 trials) and before any id_only run.

All 20 sampled trials posted results after llama's cutoff, but probably
before Sonnet 5.5's, so a pre/post-cutoff split can't separate memorization
from reasoning for Claude. Instead the model gets only the trial's NCT ID: no
title, conditions, drugs, eligibility or N. An ID carries no information about
who enrolled, so any accuracy beyond leave-one-out has to come from memory.

The model returns the same summary numbers as blind_marginals (age mean/SD,
% female, five race percentages; patients sampled in code the same way), then
the trial's title and drugs as it remembers them, or "unknown". The numbers
come first in the reply so the recall answer can't steer them.

Readouts:
- Race TVD and the other metrics, scored by `score_cohort.py` as usual.
- Drug recall: a trial counts as recalled when a real intervention name
  (placebo and generic terms excluded) appears in the model's drugs answer.
  Chance level is the same match rate computed against the other 19 trials'
  interventions, since common drugs such as pembrolizumab can match by luck.

Hypotheses:
- llama: about leave-one-out or worse, drug recall at chance (its training
  predates these results).
- Claude: if id_only race TVD is near leave-one-out (about 31) and drug recall
  is at chance, the blind results come from the description, not memory. If
  id_only clearly beats leave-one-out, or drug recall is well above chance,
  the blind results may be partly memorized.

Runs: id_only seeds 1, 2 and 3 on Claude Sonnet 5.5 and on llama3.1:8b.
