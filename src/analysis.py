"""Analysis helpers for the EPL match statistics project.

Everything the Streamlit app shows (tables, tests, models) is computed here so the
same code can be re-run from the command line (python src/analysis.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "epl-allseasons-matchstats.csv"
RESULT_ORDER = ["HomeWin", "Draw", "AwayWin"]

STAT_NAMES = ["Shots", "ShotsOnTarget", "Corners", "Fouls", "YellowCards", "RedCards"]


# ---------------------------------------------------------------- loading / cleaning
def load_raw():
    return pd.read_csv(DATA_PATH)


def quality_report(df):
    """Missing values, duplicates and logically impossible rows."""
    out = {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    # a team cannot put more shots on target than total shots
    out["home_sot_gt_shots"] = int((df.HomeShotsOnTarget > df.HomeShots).sum())
    out["away_sot_gt_shots"] = int((df.AwayShotsOnTarget > df.AwayShots).sum())
    # a team cannot score more goals than shots on target
    out["home_goals_gt_sot"] = int((df.HomeGoals > df.HomeShotsOnTarget).sum())
    out["away_goals_gt_sot"] = int((df.AwayGoals > df.AwayShotsOnTarget).sum())
    # FullTime label must agree with the goals
    implied = np.where(df.HomeGoals > df.AwayGoals, "HomeWin",
                       np.where(df.HomeGoals < df.AwayGoals, "AwayWin", "Draw"))
    out["label_mismatch"] = int((implied != df.FullTime).sum())
    return out


def clean(df):
    """Return a cleaned copy with a few new columns. Nothing is dropped:
    the quality checks above found no missing values, duplicates or impossible rows."""
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d["GoalDiff"] = d.HomeGoals - d.AwayGoals
    for s in STAT_NAMES:
        d[f"{s}Diff"] = d[f"Home{s}"] - d[f"Away{s}"]
    d["TotalGoals"] = d.HomeGoals + d.AwayGoals
    d["TotalCards"] = (d.HomeYellowCards + d.AwayYellowCards
                       + d.HomeRedCards + d.AwayRedCards)
    d["FullTime"] = pd.Categorical(d["FullTime"], categories=RESULT_ORDER)
    return d


# ---------------------------------------------------------------- outliers
def iqr_outliers(d, cols):
    rows = []
    for c in cols:
        q1, q3 = d[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((d[c] < lo) | (d[c] > hi)).sum())
        rows.append({"column": c, "lower fence": round(lo, 2), "upper fence": round(hi, 2),
                     "outliers": n, "% of matches": round(100 * n / len(d), 2),
                     "max value": d[c].max()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- group-by
def by_season(d):
    g = d.groupby("Season", observed=True)
    out = pd.DataFrame({
        "matches": g.size(),
        "home win %": g.FullTime.apply(lambda s: 100 * (s == "HomeWin").mean()),
        "draw %": g.FullTime.apply(lambda s: 100 * (s == "Draw").mean()),
        "away win %": g.FullTime.apply(lambda s: 100 * (s == "AwayWin").mean()),
        "avg goals/match": g.TotalGoals.mean(),
        "avg cards/match": g.TotalCards.mean(),
    })
    return out.round(2)


def by_team_home(d):
    g = d.groupby("HomeTeam", observed=True)
    out = pd.DataFrame({
        "home matches": g.size(),
        "home win %": g.FullTime.apply(lambda s: 100 * (s == "HomeWin").mean()),
        "avg goals scored": g.HomeGoals.mean(),
        "avg shots": g.HomeShots.mean(),
    })
    return out[out["home matches"] >= 100].sort_values("home win %", ascending=False).round(2)


def by_result(d):
    cols = ["HomeShots", "AwayShots", "HomeShotsOnTarget", "AwayShotsOnTarget",
            "HomeCorners", "AwayCorners", "HomeFouls", "AwayFouls"]
    return d.groupby("FullTime", observed=True)[cols].mean().round(2)


# ---------------------------------------------------------------- hypothesis tests
def run_tests(d):
    """Each entry: name, H0, why, statistic, p, interpretation."""
    tests = []

    # 1. paired t-test: home goals vs away goals (same match -> paired)
    t, p = stats.ttest_rel(d.HomeGoals, d.AwayGoals)
    diff = d.HomeGoals - d.AwayGoals
    cohen = diff.mean() / diff.std(ddof=1)
    tests.append({
        "name": "Paired t-test: home goals vs away goals",
        "H0": "The mean number of goals scored by the home team equals the mean scored by the away team.",
        "why": "Each match gives one home value and one away value, so the two samples are paired. "
               "Goals are counts, but with 3,800 matches the t-test is reliable.",
        "stat": f"t = {t:.2f}", "p": p,
        "result": f"Home mean {d.HomeGoals.mean():.2f} vs away mean {d.AwayGoals.mean():.2f} "
                  f"(difference {diff.mean():.2f}, Cohen's d = {cohen:.2f}).",
    })

    # 2. one-way ANOVA: shots on target difference across the 3 results
    groups = [d.loc[d.FullTime == r, "ShotsOnTargetDiff"] for r in RESULT_ORDER]
    f, p2 = stats.f_oneway(*groups)
    means = ", ".join(f"{r}: {g.mean():.2f}" for r, g in zip(RESULT_ORDER, groups))
    tests.append({
        "name": "One-way ANOVA: shots on target difference across match results",
        "H0": "The mean (home minus away) shots on target difference is the same for home wins, draws and away wins.",
        "why": "We compare the means of one numeric variable across three groups, which is what ANOVA does.",
        "stat": f"F = {f:.1f}", "p": p2,
        "result": f"Mean shots on target difference: {means}.",
    })

    # 3. chi-square test of independence: season vs result
    table = pd.crosstab(d.Season, d.FullTime)
    chi2, p3, dof, _ = stats.chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    tests.append({
        "name": "Chi-square test of independence: season vs match result",
        "H0": "The match result (home win / draw / away win) is independent of the season.",
        "why": "Both variables are categorical, so a chi-square test of independence checks whether "
               "the share of home wins changed from season to season.",
        "stat": f"chi2 = {chi2:.1f} (df = {dof})", "p": p3,
        "result": f"Cramer's V = {cramers_v:.2f}.",
    })

    # 4. correlations with goal difference
    rows = []
    for s in STAT_NAMES:
        r, pr = stats.pearsonr(d[f"{s}Diff"], d.GoalDiff)
        rows.append({"stat (home minus away)": s, "Pearson r": round(r, 3), "p-value": pr})
    corr = pd.DataFrame(rows).sort_values("Pearson r", ascending=False)
    top = corr.iloc[0]
    tests.append({
        "name": "Pearson correlation: match stat differences vs goal difference",
        "H0": "There is no linear relationship (r = 0) between a stat's home-minus-away difference and the goal difference.",
        "why": "Both variables are numeric, and we want to know which stats move together with scoring more goals than the opponent.",
        "stat": f"strongest: {top['stat (home minus away)']} r = {top['Pearson r']:.2f}", "p": float(top["p-value"]),
        "result": "See the correlation table below.",
        "table": corr,
    })
    return tests


# ---------------------------------------------------------------- machine learning
FEATURES = ["HomeShots", "AwayShots", "HomeShotsOnTarget", "AwayShotsOnTarget",
            "HomeCorners", "AwayCorners", "HomeFouls", "AwayFouls",
            "HomeYellowCards", "AwayYellowCards", "HomeRedCards", "AwayRedCards"]
TRAIN_SEASONS_END = "2017/18"   # train on 2010/11 to 2017/18, test on 2018/19 and 2019/20


def split(d):
    seasons = sorted(d.Season.unique())
    train_seasons = seasons[: seasons.index(TRAIN_SEASONS_END) + 1]
    tr = d[d.Season.isin(train_seasons)]
    te = d[~d.Season.isin(train_seasons)]
    return tr, te


def run_models(d, seed=42):
    tr, te = split(d)
    Xtr, Xte = tr[FEATURES], te[FEATURES]
    ytr, yte = tr.FullTime.astype(str), te.FullTime.astype(str)

    scaler = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=2000, random_state=seed)
    lr.fit(scaler.transform(Xtr), ytr)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    rf.fit(Xtr, ytr)

    preds = {
        "Always predict HomeWin (naive)": np.array(["HomeWin"] * len(yte)),
        "Logistic Regression (baseline)": lr.predict(scaler.transform(Xte)),
        "Random Forest (advanced)": rf.predict(Xte),
    }
    rows, cms = [], {}
    for name, p in preds.items():
        rows.append({"model": name,
                     "accuracy": round(accuracy_score(yte, p), 3),
                     "macro F1": round(f1_score(yte, p, average="macro"), 3),
                     "weighted F1": round(f1_score(yte, p, average="weighted"), 3)})
        cms[name] = pd.DataFrame(confusion_matrix(yte, p, labels=RESULT_ORDER),
                                 index=[f"true {r}" for r in RESULT_ORDER],
                                 columns=[f"pred {r}" for r in RESULT_ORDER])
    importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    coefs = pd.DataFrame(lr.coef_, index=lr.classes_, columns=FEATURES).T
    return {"metrics": pd.DataFrame(rows), "confusion": cms, "importance": importance,
            "coefs": coefs, "n_train": len(tr), "n_test": len(te),
            "train_seasons": sorted(tr.Season.unique()), "test_seasons": sorted(te.Season.unique())}


if __name__ == "__main__":
    raw = load_raw()
    print(quality_report(raw))
    d = clean(raw)
    print(iqr_outliers(d, ["HomeGoals", "AwayGoals", "HomeShots", "AwayShots", "HomeFouls", "AwayFouls"]))
    print(by_season(d))
    print(by_result(d))
    for t in run_tests(d):
        print(t["name"], t["stat"], t["p"], t["result"])
    res = run_models(d)
    print(res["metrics"])
    print(res["importance"])
