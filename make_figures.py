"""
DSC 261: figures and Table 1 for the final paper.

Reads the per-trial scores written by score_cohort.py and draws:
    fig1_sample_demographics real age, % female and race of the 20 sampled trials (Fig 3 order)
    table1_main_results   .csv, .tex (for Overleaf) and .png
    fig2_race_tvd_box     race TVD by cohort type: box plus one point per trial
    fig3_race_composition real vs. Llama blind race shares, per trial (paired bars, Llama striped)

Usage (from the repo root, after `git pull`):
    pip install pandas matplotlib
    python make_figures.py
    python make_figures.py --out figures --seeds mean   # defaults shown

Conventions:
    - TVD and SMD on the 0-1 scale; pass thresholds 0.10 (proposal).
    - Seeds: by default each trial's error is averaged over seeds 1-3 before plotting.
      Table 1 pass counts are the mean over seeds (min-max shown), and the Wilson CI pools
      every trial x seed run.
    - Race shares are of all participants, with Unknown kept as its own category
      (same as score_cohort.py).
"""
import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------- settings ----------------
THRESH = 0.10
CLAIM = 16
RACES = ["white", "black", "asian", "other", "unknown"]
RACE_LABELS = ["White", "Black", "Asian", "Other", "Unknown"]
# Team palette
DARK_BLUE, LIGHT_BLUE, PALE, CORAL, NAVY = "#3D5A80", "#98C1D9", "#E0FBFC", "#EE6C4D", "#293241"
RACE_COLORS = [PALE, NAVY, CORAL, DARK_BLUE, LIGHT_BLUE]        # White, Black, Asian, Other, Unknown
PROMPTS = ["blind_locations", "blind_marginals", "blind", "conditioned", "reworded", "id_only"]
PRIMARY = ["blind", "conditioned", "reworded"]
EXPLORATORY = ["blind_locations", "blind_marginals", "id_only"]
MODEL_NAMES = {"llama3.1_8b": "Llama 3.1 8B", "claude-sonnet-5-5": "Claude Sonnet 5.5"}
PROMPT_NAMES = {"blind": "Blind", "conditioned": "Conditioned", "reworded": "Reworded",
                "blind_locations": "Blind + countries", "blind_marginals": "Blind, summary numbers",
                "id_only": "NCT ID only"}
# One look per cohort type, used in every figure (filled = blind, hollow = conditioned)
STYLE = {
    "oracle": dict(color=LIGHT_BLUE, marker="o", label="Oracle floor"),
    "loo": dict(color=DARK_BLUE, marker="s", label="Leave-one-out"),
    "llama3.1_8b": dict(color=CORAL, marker="D", label="Llama 3.1 8B"),
    "claude-sonnet-5-5": dict(color=NAVY, marker="^", label="Claude Sonnet 5.5"),
}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.bbox": "tight", "hatch.linewidth": 0.6,
                     "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": NAVY, "axes.edgecolor": NAVY})

METHOD_RE = re.compile(r"^(?P<model>.+?)_(?P<prompt>" + "|".join(PROMPTS) + r")_seed(?P<seed>\d+)$")


# ---------------- data ----------------
def load_scores(paths):
    """Stack the per-trial score files and split 'method' into model, prompt and seed."""
    frames = [pd.read_csv(p) for p in paths]
    base = frames[0][frames[0].method.isin(["oracle", "loo"])]          # same in every file
    llm = pd.concat([f[~f.method.isin(["oracle", "loo"])] for f in frames], ignore_index=True)
    df = pd.concat([base, llm], ignore_index=True)
    parts = df.method.str.extract(METHOD_RE)
    df["model"] = parts.model.fillna(df.method)                         # oracle / loo keep their name
    df["prompt"] = parts.prompt.fillna(df.method)
    df["seed"] = pd.to_numeric(parts.seed)
    unknown = df.loc[df.model.isna() | df.prompt.isna(), "method"].unique()
    if len(unknown):
        print("WARNING: could not parse method names:", list(unknown))
    # 0-1 scale for the claim metrics
    df["race_tvd01"] = df.race_tvd / 100
    df["sex_tvd01"] = df.sex_tvd / 100
    df["abs_smd"] = df.abs_age_smd
    return df


def per_trial(df, model, prompt, seeds="mean"):
    """One row per trial: errors averaged over seeds (or a single seed)."""
    s = df[(df.model == model) & (df.prompt == prompt)]
    if seeds != "mean":
        s = s[s.seed == int(seeds)] if s.seed.notna().any() else s
    cols = ["abs_smd", "sex_tvd01", "race_tvd01"] + [f"err_{r}" for r in RACES]
    return s.groupby("nct_id")[cols].mean()


def real_shares(trials_csv, ids):
    """Real race shares (% of all participants), as in score_cohort.real_targets."""
    q = pd.read_csv(trials_csv).set_index("nct_id").loc[ids]
    counts = q[[f"race_{r}" for r in RACES]]
    return 100 * counts.div(counts.sum(axis=1), axis=0).set_axis(RACES, axis=1)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, centre - half), min(1, centre + half)


# ---------------- Table 1 ----------------
def table1(df, models, out):
    rows = []

    def add(label, group, s, loo_race=None):
        by_seed = s.groupby(s.seed.fillna(0))
        passes = by_seed.passes.sum()                                    # per seed (oracle: expected)
        n_runs = len(s)
        lo, hi = wilson(s.passes.sum(), n_runs)
        beats = ""
        if loo_race is not None:
            per = s.groupby("nct_id").race_tvd01.mean()
            beats = f"{int((per < loo_race.loc[per.index]).sum())}/20"
        rows.append({
            "Group": group, "Cohort": label,
            "Mean |SMD|": s.abs_smd.mean(), "Mean sex TVD": s.sex_tvd01.mean(),
            "Mean race TVD": s.race_tvd01.mean(),
            "Pass (of 20)": (f"{passes.mean():.1f} (expected)" if label == "Oracle floor" else
                             f"{passes.mean():.0f}" if len(passes) == 1 else
                             f"{passes.mean():.1f} ({passes.min():.0f}-{passes.max():.0f})"),
            "95% Wilson CI": "" if label == "Oracle floor" else f"{100*lo:.0f}-{100*hi:.0f}%",
            "Beats LOO on race": beats,
        })

    add("Oracle floor", "Reference", df[df.method == "oracle"])
    add("Leave-one-out", "Reference", df[df.method == "loo"])
    loo_race = df[df.method == "loo"].set_index("nct_id").race_tvd01
    for m in models:
        for p in PRIMARY + EXPLORATORY:
            s = df[(df.model == m) & (df.prompt == p)]
            if len(s):
                tag = "" if p in PRIMARY else " *"
                add(PROMPT_NAMES[p] + tag, MODEL_NAMES.get(m, m), s, loo_race)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "table1_main_results.csv"), index=False, float_format="%.3f")

    # LaTeX for Overleaf (booktabs)
    tex = t.copy()
    for c in ["Mean |SMD|", "Mean sex TVD", "Mean race TVD"]:
        tex[c] = tex[c].map("{:.2f}".format)
    tex["Group"] = tex.Group.where(tex.Group != tex.Group.shift(), "")
    with open(os.path.join(out, "table1_main_results.tex"), "w") as f:
        f.write(tex.to_latex(index=False, escape=True, column_format="llcccccc")
                .replace("|SMD|", r"$|$SMD$|$"))

    # PNG preview
    show = t.rename(columns={"Mean |SMD|": "Age |SMD|", "Mean sex TVD": "Sex TVD",
                             "Mean race TVD": "Race TVD", "95% Wilson CI": "Wilson CI",
                             "Beats LOO on race": "Beats LOO (race)"}).copy()
    show["Group"] = show.Group.where(show.Group != show.Group.shift(), "")
    for c in ["Age |SMD|", "Sex TVD", "Race TVD"]:
        show[c] = show[c].map("{:.2f}".format)
    fig, ax = plt.subplots(figsize=(8.6, 0.3 * len(show) + 1.0))
    ax.axis("off")
    tb = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.35)
    tb.auto_set_column_width(list(range(len(show.columns))))
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(NAVY)
        cell.get_text().set_color(NAVY)
        if r == 0:
            cell.set_facecolor(DARK_BLUE); cell.get_text().set_color("white")
        if r > 0 and c <= 1:
            cell.get_text().set_ha("left"); cell._loc = "left"
    ax.set_title(f"Table 1. Main results. Pass = |SMD|, sex TVD and race TVD all < {THRESH}; "
                 f"claim needs {CLAIM}/20.\n"
                 f"Errors averaged over 20 trials and 3 seeds; pass counts are the mean over seeds (range). * exploratory",
                 fontsize=8, loc="left")
    fig.savefig(os.path.join(out, "table1_main_results.png"), dpi=250)
    plt.close(fig)
    return t


# ---------------- Figure 1 (sample demographics) ----------------
def fig1(trials_csv, real, out):
    """Real demographics of the 20 sampled trials: age, % female and race, same order as Fig 3."""
    q = pd.read_csv(trials_csv).set_index("nct_id").loc[real.index]
    order = real.white.sort_values(ascending=False).index
    q, d = q.loc[order], real.loc[order]
    x = np.arange(len(order)) * 1.25
    fig, (ax_age, ax_sex, ax_race) = plt.subplots(
        3, 1, figsize=(7.2, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 0.8, 2.4], hspace=0.12))

    # Age: mean +/- SD per trial, line at the mean over trials
    ax_age.errorbar(x, q.age_mean, yerr=q.age_sd, fmt="o", ms=4, color=DARK_BLUE,
                    mec=NAVY, mew=0.4, ecolor=LIGHT_BLUE, elinewidth=2.2, capsize=0)
    ax_age.axhline(q.age_mean.mean(), ls="--", color=NAVY, lw=0.8, zorder=0)
    ax_age.text(x[-1] + 0.75, q.age_mean.mean(), f"mean\n{q.age_mean.mean():.0f}", fontsize=6.5,
                va="center", ha="left", clip_on=False)
    ax_age.set_ylabel("Age (years)\nmean ± SD")
    ax_age.set_ylim(-8, 90)
    kid = q.age_mean.idxmin()
    if q.age_mean[kid] < 18:
        i = list(order).index(kid)
        ax_age.annotate("pediatric", (x[i], q.age_mean[kid]), xytext=(6, 0), textcoords="offset points",
                        fontsize=6.5, va="center")

    # Sex: % female as lollipops from parity
    ax_sex.vlines(x, 50, q.pct_female, color=CORAL, lw=1.4)
    ax_sex.scatter(x, q.pct_female, s=18, color=CORAL, edgecolor=NAVY, lw=0.4, zorder=3)
    ax_sex.axhline(50, color=NAVY, lw=0.8)
    ax_sex.text(x[-1] + 0.75, 50, "parity", fontsize=6.5, va="center", ha="left", clip_on=False)
    ax_sex.set_ylabel("% female")
    ax_sex.set_ylim(-8, 108)
    ax_sex.set_yticks([0, 50, 100])

    # Race: stacked shares (% of all participants, Unknown kept), N on top
    bottom = np.zeros(len(order))
    for r, col in zip(RACES, RACE_COLORS):
        ax_race.bar(x, d[r].values, 0.8, bottom=bottom, color=col, edgecolor=NAVY, lw=0.35)
        bottom += d[r].values
    for xi, n in zip(x, q.n_baseline):
        ax_race.text(xi, 101.5, f"{int(n)}", fontsize=5.5, ha="center", va="bottom")
    ax_race.text(x[0] - 0.75, 101.5, "N", fontsize=5.5, ha="right", va="bottom", style="italic")
    ax_race.set_ylabel("% of participants")
    ax_race.set_ylim(0, 100)
    ax_race.set_xticks(x)
    ax_race.set_xticklabels(order, rotation=60, ha="right", fontsize=6.5)
    ax_race.set_xlim(x[0] - 0.7, x[-1] + 0.7)
    race_h = [Patch(facecolor=c, edgecolor=NAVY, lw=0.35, label=l) for c, l in zip(RACE_COLORS, RACE_LABELS)]
    ax_age.legend(handles=race_h, ncol=5, frameon=False, fontsize=7,
                  loc="lower center", bbox_to_anchor=(0.5, 1.02))
    for ax in (ax_age, ax_sex):
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
    fig.align_ylabels()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig1_sample_demographics.{ext}"), dpi=250)
    plt.close(fig)


# ---------------- Figure 2 (box + points) ----------------
def fig2(df, models, out, seeds, metric="race_tvd01", ylabel="Race TVD"):
    groups = [("Oracle", "oracle", df[df.method == "oracle"].set_index("nct_id")[metric], True)]
    groups.append(("Leave-\none-out", "loo", df[df.method == "loo"].set_index("nct_id")[metric], True))
    for m in models:
        short = MODEL_NAMES.get(m, m).split()[0]
        for p in ["blind", "conditioned"]:
            s = per_trial(df, m, p, seeds)[metric]
            if len(s):
                groups.append((f"{short}\n{p}", m, s, p == "blind"))
    rng = np.random.default_rng(261)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for i, (lab, key, s, filled) in enumerate(groups):
        st = STYLE[key]
        ax.boxplot([s.values], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="white", edgecolor=NAVY, lw=0.8),
                   medianprops=dict(color=NAVY, lw=1.6),
                   whiskerprops=dict(color=NAVY, lw=0.8), capprops=dict(color=NAVY, lw=0.8), zorder=2)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s.values, marker=st["marker"], s=15, zorder=3,
                   facecolor=st["color"] if filled else "white", edgecolor=NAVY if filled else st["color"],
                   lw=0.3 if filled else 0.9)
    ax.axhline(THRESH, ls="--", color=NAVY, lw=0.9, zorder=1)
    ax.text(len(groups) - 0.35, THRESH, f"pass\n< {THRESH}", fontsize=7,
            ha="left", va="center", color=NAVY, clip_on=False)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig2_race_tvd_box.{ext}"), dpi=250)
    plt.close(fig)


# ---------------- Figure 3 (race composition) ----------------
def fig3(df, models, real, out, seeds, model="llama3.1_8b"):
    """Real (left, solid) vs. Llama blind (right, striped) race shares, one pair per trial."""
    err = per_trial(df, model, "blind", seeds)[[f"err_{r}" for r in RACES]]
    syn = (real + err.set_axis(RACES, axis=1).loc[real.index]).clip(lower=0)
    syn = syn.div(syn.sum(axis=1), axis=0) * 100                         # seed averaging can leave tiny gaps
    order = real.white.sort_values(ascending=False).index
    x = np.arange(len(order)) * 1.25
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for data, offset, hatch, edge in [(real, -0.24, None, NAVY), (syn, 0.24, "////", "white")]:
        d = data.loc[order]
        bottom = np.zeros(len(order))
        for r, col in zip(RACES, RACE_COLORS):
            ax.bar(x + offset, d[r].values, 0.44, bottom=bottom, color=col, edgecolor=edge, lw=0.35, hatch=hatch)
            bottom += d[r].values
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=6.5)
    ax.set_ylabel("% of participants")
    ax.set_ylim(0, 100)
    ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
    race_h = [Patch(facecolor=c, edgecolor=NAVY, lw=0.35, label=l) for c, l in zip(RACE_COLORS, RACE_LABELS)]
    bar_h = [Patch(facecolor="white", edgecolor=NAVY, label="Left: real"),
             Patch(facecolor="white", edgecolor=NAVY, hatch="////", label="Right: Llama")]
    ax.legend(handles=race_h + bar_h, ncol=7, frameon=False, fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, 1.12))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig3_race_composition.{ext}"), dpi=250, transparent=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+",
                    default=["results/scores_trials.csv", "claude_api/results/scores_trials.csv"])
    ap.add_argument("--trials", default="qualifying_trials.csv")
    ap.add_argument("--ids", default="sample_20_nct_ids.txt")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--seeds", default="mean", help="'mean' (average seeds) or a seed number, e.g. 1")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    df = load_scores(a.scores)
    ids = [x.strip() for x in open(a.ids) if x.strip()]
    df = df[df.nct_id.isin(ids)]
    models = [m for m in MODEL_NAMES if m in set(df.model)]
    real = real_shares(a.trials, ids)

    t = table1(df, models, a.out)
    fig1(a.trials, real, a.out)
    fig2(df, models, a.out, a.seeds)
    fig3(df, models, real, a.out, a.seeds)
    print(t.to_string(index=False, float_format="%.3f"))
    print(f"\nSaved to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
