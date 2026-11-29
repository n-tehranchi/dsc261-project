# Claude API copy

This folder is a copy of the project, made from the repo root on 2026-11-17,
whose `cohort.py` calls Claude (`claude-sonnet-5-5`) through the Anthropic API
instead of a local Ollama model. See the [top-level README](../README.md) for
the project and what each script does.

- **`cohort.py`** is the only changed script. Its docstring lists every
  difference from the Ollama version: no temperature or seed (the API has
  neither), thinking off, and the patient list wrapped in an object for
  structured outputs.
- The other scripts are unchanged copies, so `pilot.py` here still uses Ollama.
- `results/` contains the Claude runs (`run_20261117-*`, `run_20261118-*`), plus
  the llama3.1:8b seed-1 runs that were in the root `results/` when the folder
  was copied.
- [`results/SUMMARY.md`](results/SUMMARY.md) is the readable table for these runs.

## Running

From this folder, with `ANTHROPIC_API_KEY` set:

```bash
pip install -r requirements.txt
for p in blind conditioned reworded blind_locations blind_marginals; do
  python -u cohort.py --prompt "$p" --seed 1 --out results
done
```
