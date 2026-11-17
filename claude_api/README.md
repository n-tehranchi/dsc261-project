# DSC 261: Do LLM-generated trial cohorts match real ones?

> **This folder is the Claude API copy of the project.** Everything here was
> copied from the repo root on 2026-11-17, including the llama3.1:8b results.
> `cohort.py` here calls Claude (`claude-sonnet-5-5`) through the Anthropic API
> instead of a local Ollama model; its docstring lists every difference
> (no temperature or seed, thinking off, schema wrapped in an object). The other
> scripts are unchanged copies, so `pilot.py` still uses Ollama. Runs here don't
> go through the Legion workflow: run from this folder with `ANTHROPIC_API_KEY`
> set, and results land in `claude_api/results/`.
>
> ```bash
> cd claude_api
> for p in blind conditioned reworded blind_locations blind_marginals; do
>   python -u cohort.py --prompt "$p" --seed 1 --out results
> done
> ```

We give an open-weight LLM the public description of a Phase 3 cancer trial
(title, condition, drugs, eligibility criteria, N) and ask it to predict who
enrolled. We then compare its predictions to the trial's real baseline table
on ClinicalTrials.gov.

| File | What it does |
|---|---|
| `pull_trials.py` | Pulls qualifying trials from ClinicalTrials.gov, samples 20 (seed 261) |
| `pilot.py` | Asks the LLM about each sampled trial and scores it against the real data |
| `cohort.py` | Generates a patient-level cohort per sampled trial (blind, conditioned, reworded, plus exploratory blind_locations and blind_marginals) |
| `score_cohort.py` | Scores generated cohorts against the real baselines, leave-one-out and an oracle floor |
| `pull_locations.py` | Fetches each sampled trial's site countries into `trial_locations.csv` |
| `exploratory_plan.md` | Seed reruns and exploratory prompts, written before running them |
| `results/` | Raw model responses, per-run predictions, and summary tables |

## Running it (teammates)

All runs happen on the Legion laptop's GPU. You don't need to install anything.

1. Go to the **Actions** tab, pick **Run on Legion**, click **Run workflow**.
2. Choose the options:
   - **task**: `pull_trials` (refresh the trial sample; rarely needed) or `pilot`
   - **model**: `llama3.1:8b` or `qwen2.5:7b`
   - **mode**: `aggregate` (fast) or `individual` (generates every patient; slow)
   - **seeds**: repeats per trial, e.g. `5`
   - **limit**: leave blank for all 20 trials, or e.g. `2` for a quick test
3. Wait. A full aggregate run takes roughly 10–30 minutes. Runs queue if
   someone else's is going.
4. The headline numbers appear on the run's summary page. All output files are
   committed into `results/`, so `git pull` (or browse `results/` on GitHub).

If the run fails at "Check Ollama is running", the Legion is asleep or off.
Message Natalie.

### Reading the summary table

Errors are **LLM minus real**, in percentage points (age in years).

- `llm_mean_signed`: direction of bias (e.g. +15 on `err_white` = over-predicts White enrollment by 15 points)
- `llm_mean_abs` vs `baseline_mean_abs`: does the LLM beat just guessing the average of all other trials?
- `llm_seed_sd`: how much answers change between repeats
- `..._pre_cutoff` vs `..._post_cutoff`: better accuracy on older trials hints at memorization

### Notes

- Re-running the same model and mode **adds to** the existing raw log rather
  than starting over (e.g. raising seeds from 5 to 10 only runs the new seeds).
  To start fresh, delete that model's files in `results/` and push.
- Race is compared as shares of participants with **known** race.
- `MODEL_CUTOFF` in `pull_trials.py` should be the earlier of the two models'
  training cutoffs.

## Running locally (optional)

With [Ollama](https://ollama.com) installed and a model pulled:

```bash
pip install -r requirements.txt
python pilot.py --model llama3.1:8b --seeds 1 --limit 2
```

Set `OLLAMA_URL` to use an Ollama on another machine.

---

## Legion setup (Natalie, one time)

Windows Smart App Control blocks pandas, so Python runs inside WSL (Linux),
while Ollama stays on Windows where it has the GPU.

**1. Windows side**
- Ollama installed, models pulled, NVIDIA driver up to date.
- Power: plugged in, sleep = Never, lid close = Do nothing, stay signed in.
- Create `C:\Users\ntehranchi\.wslconfig` so WSL reaches Ollama at `localhost`:
  ```
  [wsl2]
  networkingMode=mirrored
  ```

**2. Install WSL** (admin PowerShell, then restart):
```powershell
wsl --install -d Ubuntu
```
Open Ubuntu, create a user, then:
```bash
sudo apt update && sudo apt install -y python3-venv git curl
curl -sf http://localhost:11434/api/tags   # should print JSON
```

**3. Install the runner.** In the repo on GitHub: Settings → Actions → Runners →
New self-hosted runner → **Linux**. Run its download and `config.sh` commands in
Ubuntu. When asked for labels, enter `legion`. Then install it as a service:
```bash
sudo ./svc.sh install
sudo ./svc.sh start
```

**4. Keep WSL alive.** WSL shuts down when no window is open, which stops the
runner. In Task Scheduler, create a task that runs **At log on** with
program `wsl.exe` and arguments `-d Ubuntu --exec sleep infinity`, and check
"Run whether user is logged on or not" off / "Hidden" on.

**5. Give teammates access.** Settings → Collaborators, with **Write** access
(needed to run workflows). Keep the repo **private**: the runner executes
whatever code is in the repo on this laptop.
