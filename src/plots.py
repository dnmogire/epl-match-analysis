"""Figure helpers. Every function returns a matplotlib Figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from analysis import RESULT_ORDER, STAT_NAMES

COLORS = {"HomeWin": "#2a9d8f", "Draw": "#e9c46a", "AwayWin": "#e76f51"}
sns.set_theme(style="whitegrid", font_scale=0.95)


def result_bar(d):
    counts = d.FullTime.value_counts(normalize=True).reindex(RESULT_ORDER) * 100
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(counts.index, counts.values, color=[COLORS[r] for r in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center")
    ax.set_ylabel("Share of matches (%)")
    ax.set_xlabel("Full time result")
    ax.set_ylim(0, counts.max() + 8)
    ax.set_title("Match results, 2010/11 to 2019/20")
    fig.tight_layout()
    return fig


def goals_hist(d):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.arange(-0.5, 10.5, 1)
    ax.hist([d.HomeGoals, d.AwayGoals], bins=bins, label=["Home", "Away"],
            color=["#264653", "#f4a261"])
    ax.set_xlabel("Goals scored by the team in one match")
    ax.set_ylabel("Number of matches")
    ax.set_xticks(range(0, 10))
    ax.legend()
    ax.set_title("Goals per match: home vs away")
    fig.tight_layout()
    return fig


def season_lines(season_df):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = range(len(season_df))
    ax.plot(x, season_df["home win %"], marker="o", color=COLORS["HomeWin"], label="Home win %")
    ax.plot(x, season_df["draw %"], marker="o", color=COLORS["Draw"], label="Draw %")
    ax.plot(x, season_df["away win %"], marker="o", color=COLORS["AwayWin"], label="Away win %")
    ax.set_xticks(list(x))
    ax.set_xticklabels(season_df.index, rotation=45)
    ax.set_ylabel("Share of matches (%)")
    ax.set_xlabel("Season")
    ax.set_title("Result shares by season")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    return fig


def boxplots(d):
    pairs = [("Shots", "HomeShots", "AwayShots"), ("Fouls", "HomeFouls", "AwayFouls"),
             ("Corners", "HomeCorners", "AwayCorners")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
    for ax, (name, h, a) in zip(axes, pairs):
        sns.boxplot(data=d[[h, a]].rename(columns={h: "Home", a: "Away"}), ax=ax,
                    palette=["#264653", "#f4a261"], flierprops={"markersize": 3})
        ax.set_title(name)
        ax.set_ylabel("per match")
    fig.suptitle("Home vs away match stats (dots are IQR outliers)")
    fig.tight_layout()
    return fig


def corr_heatmap(d):
    cols = [f"{s}Diff" for s in STAT_NAMES] + ["GoalDiff"]
    labels = [s.replace("OnTarget", " on target").replace("Cards", " cards") + " diff"
              for s in STAT_NAMES] + ["Goal diff"]
    m = d[cols].corr()
    m.index, m.columns = labels, labels
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    sns.heatmap(m, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation of home minus away differences")
    fig.tight_layout()
    return fig


def sot_scatter(d):
    rng = np.random.default_rng(1)
    jx = d.ShotsOnTargetDiff + rng.uniform(-0.25, 0.25, len(d))
    jy = d.GoalDiff + rng.uniform(-0.25, 0.25, len(d))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(jx, jy, s=6, alpha=0.25, color="#264653")
    m, b = np.polyfit(d.ShotsOnTargetDiff, d.GoalDiff, 1)
    xs = np.array([d.ShotsOnTargetDiff.min(), d.ShotsOnTargetDiff.max()])
    ax.plot(xs, m * xs + b, color="#e63946", lw=2, label=f"line of best fit (slope {m:.2f})")
    ax.set_xlabel("Shots on target: home minus away")
    ax.set_ylabel("Goals: home minus away")
    ax.set_title("Shots on target difference vs goal difference")
    ax.legend()
    fig.tight_layout()
    return fig


def team_home_bar(team_df):
    t = team_df["home win %"].sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(t.index, t.values, color="#2a9d8f")
    ax.set_xlabel("Home win %")
    ax.set_title("Home win rate by team (teams with 100+ home matches)")
    fig.tight_layout()
    return fig


def confusion_heatmap(cm, title):
    fig, ax = plt.subplots(figsize=(5.2, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def importance_bar(imp):
    s = imp.sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(s.index, s.values, color="#264653")
    ax.set_xlabel("Importance (Random Forest)")
    ax.set_title("Which stats matter most for predicting the result")
    fig.tight_layout()
    return fig
