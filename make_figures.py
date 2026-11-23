"""
DSC 261: figures and Table 1 for the final paper.

Reads the per-trial scores written by score_cohort.py and draws:
    table1_main_results   .csv, .tex (for Overleaf) and .png
    fig1_per_trial_error  per-trial |age SMD|, sex TVD, race TVD: oracle, LOO, blind runs
    fig2_race_tvd_box     race TVD by cohort type: box plus one point per trial
    fig3_race_composition real vs. synthetic race shares, per trial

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
RACE_COLORS = ["#CFD4DC", "#1F3A5F", "#E69F00", "#56B4E9", "#8C8C8C"]
PROMPTS = ["blind_locations", "blind_marginals", "blind", "conditioned", "reworded", "id_only"]
PRIMARY = ["blind", "conditioned", "reworded"]
EXPLORATORY = ["blind_locations", "blind_marginals", "id_only"]
MODEL_NAMES = {"llama3.1_8b": "Llama 3.1 8B", "claude-sonnet-5-5": "Claude Sonnet 5.5"}
PROMPT_NAMES = {"blind": "Blind", "conditioned": "Conditioned", "reworded": "Reworded",
                "blind_locations": "Blind + countries", "blind_marginals": "Blind, summary numbers",
                "id_only": "NCT ID only"}
# One look per cohort type, used in every figure (filled = blind, hollow = conditioned)
STYLE = {
    "oracle": dict(color="#7F7F7F", marker="o", label="Oracle floor"),
    "loo": dict(color="#009E73", marker="s", label="Leave-one-out"),
    "llama3.1_8b": dict(color="#D55E00", marker="D", label="Llama 3.1 8B"),
    "claude-sonnet-5-5": dict(color="#0072B2", marker="^", label="Claude Sonnet 5.5"),
}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.bbox": "tight"})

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
                             "Beats LOO on race": "Beats LOO\n(race)"}).copy()
    show["Group"] = show.Group.where(show.Group != show.Group.shift(), "")
    for c in ["Age |SMD|", "Sex TVD", "Race TVD"]:
        show[c] = show[c].map("{:.2f}".format)
    fig, ax = plt.subplots(figsize=(8.6, 0.3 * len(show) + 1.0))
    ax.axis("off")
    tb = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.35)
    tb.auto_set_column_width(list(range(len(show.columns))))
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        if r == 0:
            cell.set_facecolor("#14213D"); cell.get_text().set_color("white")
        if r > 0 and c <= 1:
            cell.get_text().set_ha("left"); cell._loc = "left"
        if r > 0 and show.Cohort.iloc[r - 1] == "Blind":
            cell.set_facecolor("#FBE4D0")
    ax.set_title(f"Table 1. Main results. Pass = |SMD|, sex TVD and race TVD all < {THRESH}; "
                 f"claim needs {CLAIM}/20.\n"
                 f"Errors averaged over 20 trials and 3 seeds; pass counts are the mean over seeds (range). * exploratory",
                 fontsize=8, loc="left")
    fig.savefig(os.path.join(out, "table1_main_results.png"), dpi=250)
    plt.close(fig)
    return t


# ---------------- Figure 1 ----------------
def fig1(df, models, out, seeds):
    oracle = df[df.method == "oracle"].set_index("nct_id")
    loo = df[df.method == "loo"].set_index("nct_id")
    blind = {m: per_trial(df, m, "blind", seeds) for m in models}
    order = blind[models[-1]].race_tvd01.sort_values().index           # sort by last model's race TVD
    y = np.arange(len(order))
    panels = [("abs_smd", "Age |SMD|"), ("sex_tvd01", "Sex TVD"), ("race_tvd01", "Race TVD")]

    caps = {"abs_smd": 2.0}                   # one infant trial's LOO error would stretch the axis
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.4), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        series = [("oracle", oracle[col]), ("loo", loo[col])] + [(m, blind[m][col]) for m in models]
        cap = caps.get(col)
        for key, s in series:
            st = STYLE[key]
            v = s.loc[order].to_numpy()
            shown = np.minimum(v, cap) if cap else v
            ax.scatter(shown, y, color=st["color"], marker=st["marker"], s=18, zorder=3,
                       label=st["label"] + (" (blind)" if key in models else ""))
            if cap:
                for yy, val in zip(y[v > cap], v[v > cap]):
                    ax.annotate(f"{val:.1f} \u2192", (cap, yy), xytext=(-4, 5), textcoords="offset points",
                                fontsize=6, color=st["color"], ha="right")
        if cap:
            ax.set_xlim(0, cap * 1.05)
        ax.axvline(THRESH, ls="--", color="#B22222", lw=0.9, zorder=2)
        ax.set_xlim(left=0)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", color="#EEEEEE", zorder=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order, fontsize=6.5)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="--", color="#B22222", lw=0.9)); labels.append(f"Pass threshold ({THRESH})")
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig1_per_trial_error.{ext}"), dpi=250)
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
        ax.boxplot([s.values], positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color="#14213D", lw=1.2), boxprops=dict(color="#999999"),
                   whiskerprops=dict(color="#999999"), capprops=dict(color="#999999"))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s.values, marker=st["marker"], s=14, zorder=3,
                   facecolor=st["color"] if filled else "white", edgecolor=st["color"], lw=0.9)
    ax.axhline(THRESH, ls="--", color="#B22222", lw=0.9)
    ax.text(len(groups) - 0.5, THRESH, f"pass < {THRESH}", color="#B22222", fontsize=7, va="bottom", ha="right")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig2_race_tvd_box.{ext}"), dpi=250)
    plt.close(fig)


# ---------------- Figure 3 (race composition) ----------------
def fig3(df, models, real, out, seeds):
    bars = [("Real", real, None)]
    for m in models:
        err = per_trial(df, m, "blind", seeds)[[f"err_{r}" for r in RACES]]
        syn = (real + err.set_axis(RACES, axis=1).loc[real.index]).clip(lower=0)
        bars.append((MODEL_NAMES.get(m, m).split()[0], syn, m))
    hatches = [None, "////", "...."]
    order = real.white.sort_values(ascending=False).index
    k = len(bars)
    width = 0.8 / k
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for b, (lab, data, _) in enumerate(bars):
        d = data.loc[order]
        bottom = np.zeros(len(order))
        pos = x - 0.4 + width * (b + 0.5)
        for r, rl, col in zip(RACES, RACE_LABELS, RACE_COLORS):
            ax.bar(pos, d[r].values, width * 0.92, bottom=bottom, color=col, edgecolor="white",
                   lw=0.3, hatch=hatches[b % len(hatches)])
            bottom += d[r].values
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=6.5)
    ax.set_ylabel("% of participants")
    ax.set_ylim(0, 100)
    race_h = [Patch(facecolor=c, label=l) for c, l in zip(RACE_COLORS, RACE_LABELS)]
    bar_h = [Patch(facecolor="white", edgecolor="#555555", hatch=hatches[b % len(hatches)],
                   label=("Bar %d: %s" % (b + 1, lab)) + (" blind" if b else ""))
             for b, (lab, _, _) in enumerate(bars)]
    ax.legend(handles=race_h + bar_h, ncol=len(race_h) + len(bar_h), fontsize=6.5, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig3_race_composition.{ext}"), dpi=250)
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
    fig1(df, models, a.out, a.seeds)
    fig2(df, models, a.out, a.seeds)
    fig3(df, models, real, a.out, a.seeds)
    print(t.to_string(index=False, float_format="%.3f"))
    print(f"\nSaved to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
