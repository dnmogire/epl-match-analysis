"""Streamlit report: what wins Premier League games?

Run with:  streamlit run src/app.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai_assistant as ai
import analysis as an
import plots

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
REPO_URL = os.environ.get("REPO_URL", "https://github.com/dnmogire/epl-match-analysis")
DATA_URL = "https://github.com/tara-nguyen/english-premier-league-datasets-for-10-seasons"

st.set_page_config(page_title="What Wins Premier League Games?", layout="wide")

# print styles so the page exports cleanly to PDF
st.markdown("""
<style>
@media print {
  header, [data-testid="stSidebar"], [data-testid="stToolbar"], [data-testid="stHeader"],
  [data-testid="stSidebarCollapsedControl"], .st-key-ai_workspace { display: none !important; }
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
  .stMain, section.main, .main, [data-testid="stMainBlockContainer"] {
    height: auto !important; overflow: visible !important; position: static !important; }
  .block-container { max-width: 100% !important; padding: 0 1rem !important; }
  img, table, [data-testid="stImage"], [data-testid="stTable"] { break-inside: avoid; }
  h1, h2, h3 { break-after: avoid; }
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data (cached)
@st.cache_data
def get_data():
    raw = an.load_raw()
    return raw, an.quality_report(raw), an.clean(raw)


@st.cache_data
def get_models(_d):
    return an.run_models(_d)


raw, quality, d = get_data()
tests = an.run_tests(d)
models = get_models(d)
season_df = an.by_season(d)
team_df = an.by_team_home(d)
result_df = an.by_result(d)
metrics = models["metrics"].set_index("model")
log = ai.load_log()


def show_fig(fig, name, caption, interpretation):
    """Display a figure, save it to figures/, and print its caption and interpretation."""
    fig.savefig(FIG_DIR / f"{name}.png", dpi=170, bbox_inches="tight")
    left, mid, right = st.columns([1, 8, 1])
    with mid:
        st.pyplot(fig)
    st.caption(f"**{caption}**")
    st.markdown(f"**How to read it:** {interpretation}")


def show_table(df, nd=2):
    """Static table (prints cleanly to PDF) with floats rounded to nd decimals."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: f"{x:,.{nd}f}")
    st.table(out)


def pfmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


home_pct = 100 * (d.FullTime == "HomeWin").mean()
draw_pct = 100 * (d.FullTime == "Draw").mean()
away_pct = 100 * (d.FullTime == "AwayWin").mean()

# ------------------------------------------------------------------ title
st.title("What Wins Premier League Games?")
st.markdown("**An individual data science project** | David Mogire | CSC 405 Data Science, Fall 2026")

st.header("1. Project overview")
st.markdown(f"""
**Research question:** Which match statistics (shots, shots on target, corners, fouls and cards) are most
connected to winning a Premier League game, and how big is home advantage?

**Why it matters:** Fans and coaches argue about what really wins games, for example whether taking a lot of
shots matters or whether shots on target matter more. This project checks those ideas with ten seasons of real
data.

**Dataset:** English Premier League match statistics, 2010/11 to 2019/20 (3,800 matches).
Source: [{DATA_URL}]({DATA_URL}), file `epl-allseasons-matchstats.csv`. The original data comes from
[football-data.co.uk](https://www.football-data.co.uk/englandm.php).

**Workflow in this report:** data quality checks, exploratory analysis, hypothesis tests, two machine learning
models, and a section showing how an AI assistant (LangChain plus an LLM API) was used and checked.
""")

# ------------------------------------------------------------------ dataset overview
st.header("2. Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Matches (rows)", f"{quality['rows']:,}")
c2.metric("Columns", quality["columns"])
c3.metric("Seasons", d.Season.nunique())
c4.metric("Teams", d.HomeTeam.nunique())
st.markdown("First five rows of the raw data (columns down the side so they fit the page):")
st.table(raw.head().T.astype(str))
st.markdown("""
**Main columns:** `Season`, `Date`, `Referee`, `HomeTeam`, `AwayTeam`; `FullTime` and `Halftime` (HomeWin, Draw or
AwayWin); goals at full time and half time; and for both teams the shots, shots on target, corners, fouls, yellow
cards and red cards. The label for the machine learning part is `FullTime`.
""")

# ------------------------------------------------------------------ cleaning
st.header("3. Data quality and cleaning")
st.markdown("### Missing values and duplicates")
st.markdown(f"""
I checked every column for missing values and the whole table for duplicate rows. There are
**{quality['missing_total']} missing values** and **{quality['duplicate_rows']} duplicate rows**, so no imputation
or dropping was needed. I also checked that `FullTime` agrees with the goals scored:
{quality['label_mismatch']} rows disagree.
""")
st.markdown("### Logical consistency checks")
checks = pd.DataFrame({
    "check": ["Home shots on target > home shots", "Away shots on target > away shots",
              "Home goals > home shots on target", "Away goals > away shots on target"],
    "rows": [quality["home_sot_gt_shots"], quality["away_sot_gt_shots"],
             quality["home_goals_gt_sot"], quality["away_goals_gt_sot"]],
})
st.table(checks)
st.markdown(f"""
**Decision:** I kept all rows. A team cannot have more shots on target than shots, so the
{quality['home_sot_gt_shots']} row where that happens is most likely a typing error in the source, but one match
out of 3,800 will not change the results. Goals can be higher than shots on target in a few matches because of own
goals and deflections, so those {quality['home_goals_gt_sot'] + quality['away_goals_gt_sot']} matches are
not treated as errors. Nothing was dropped without a reason.
""")
st.markdown("### Steps I did to prepare the data")
st.markdown("""
- Changed `Date` to a real date type.
- Created `GoalDiff` (home goals minus away goals) and a home minus away difference for shots, shots on target,
  corners, fouls, yellow cards and red cards.
- Created `TotalGoals` and `TotalCards` for each match.
- Set `FullTime` as an ordered category: HomeWin, Draw, AwayWin.
""")

# ------------------------------------------------------------------ EDA
st.header("4. Exploratory data analysis")
st.markdown("### Descriptive statistics")
desc_cols = ["HomeGoals", "AwayGoals", "HomeShots", "AwayShots", "HomeShotsOnTarget", "AwayShotsOnTarget",
             "HomeCorners", "AwayCorners", "HomeFouls", "AwayFouls", "HomeYellowCards", "AwayYellowCards"]
show_table(d[desc_cols].describe().T.drop(columns="count"))

st.markdown("### Group-by: results by season")
show_table(season_df)
st.markdown("### Group-by: average stats for each result")
show_table(result_df)
st.markdown("### Group-by: home win rate by team (teams with at least 100 home matches)")
show_table(team_df)

st.markdown("### Outlier detection (IQR rule)")
out_df = an.iqr_outliers(d, ["HomeGoals", "AwayGoals", "HomeShots", "AwayShots", "HomeFouls", "AwayFouls"])
show_table(out_df)
hg = out_df.set_index("column").loc["HomeGoals"]
st.markdown(f"""
A value is flagged as an outlier if it is more than 1.5 times the IQR outside the middle 50% of the data.
{int(hg['outliers'])} matches ({hg['% of matches']}%) are flagged for home goals only because the typical home team
scores 0 to 3 goals, so a 4 or 5 is flagged. These are real high-scoring matches (the biggest is {int(hg['max value'])}
goals), not mistakes, so I **kept them**. Removing them would remove exactly the matches that show how dominant a
team can be.
""")

st.markdown("### Figures")
show_fig(plots.result_bar(d), "01_result_distribution",
         "Figure 1. Share of home wins, draws and away wins",
         f"Home teams win {home_pct:.1f}% of matches, away teams win {away_pct:.1f}% and {draw_pct:.1f}% end in a "
         f"draw. Home teams win about {home_pct - away_pct:.0f} percentage points more often than away teams, "
         "which is the home advantage.")
show_fig(plots.season_lines(season_df), "02_results_by_season",
         "Figure 2. Home win, draw and away win share in each season",
         f"The home win share moves between {season_df['home win %'].min():.1f}% "
         f"({season_df['home win %'].idxmin()}) and {season_df['home win %'].max():.1f}% "
         f"({season_df['home win %'].idxmax()}). It goes up and down but the home win line stays above the "
         "away win line in every season, so home advantage is there every year.")
show_fig(plots.goals_hist(d), "03_goals_histogram",
         "Figure 3. Goals scored by home and away teams",
         f"Home teams score {d.HomeGoals.mean():.2f} goals per match on average and away teams score "
         f"{d.AwayGoals.mean():.2f}. The home bars are higher for 2 goals or more, while the away bars are "
         "higher for 0 and 1 goals. Most teams score 0 to 3 goals in a match.")
show_fig(plots.boxplots(d), "04_boxplots",
         "Figure 4. Shots, fouls and corners for home and away teams",
         "Home teams have higher shots and corners on average. Fouls are about the same for both. The dots above "
         "the boxes are the outliers from the IQR rule, and there are more of them for shots than for fouls.")
show_fig(plots.team_home_bar(team_df), "05_team_home_win_rate",
         "Figure 5. Home win rate by team",
         f"Home win rate depends a lot on the team: {team_df['home win %'].idxmax()} has the highest "
         f"({team_df['home win %'].max():.1f}%) and {team_df['home win %'].idxmin()} the lowest "
         f"({team_df['home win %'].min():.1f}%). Part of the home advantage is just that good teams win more.")
show_fig(plots.corr_heatmap(d), "06_correlation_heatmap",
         "Figure 6. Correlation between stat differences and goal difference",
         "Each number is a correlation between two home-minus-away differences. The last row shows what moves with "
         f"goal difference: shots on target has the strongest link (r = {d.ShotsOnTargetDiff.corr(d.GoalDiff):.2f}), "
         f"then total shots ({d.ShotsDiff.corr(d.GoalDiff):.2f}) and corners ({d.CornersDiff.corr(d.GoalDiff):.2f}). "
         f"Fouls have almost no link ({d.FoulsDiff.corr(d.GoalDiff):.2f}) and cards are slightly negative "
         f"(red cards {d.RedCardsDiff.corr(d.GoalDiff):.2f}), which makes sense because a team with more red cards "
         "usually does worse.")
show_fig(plots.sot_scatter(d), "07_sot_vs_goal_diff",
         "Figure 7. Shots on target difference vs goal difference (points are jittered a little so they do not overlap)",
         "The cloud slopes upward: when the home team has more shots on target than the away team, it usually also "
         "scores more goals. The cloud is wide, so there is still a lot of luck in each single match.")

# ------------------------------------------------------------------ stats
st.header("5. Statistical analysis and hypothesis testing")
st.markdown("All tests use a significance level of 0.05.")
for i, t in enumerate(tests, 1):
    st.markdown(f"### Test {i}: {t['name']}")
    st.markdown(f"**Null hypothesis (H0):** {t['H0']}")
    st.markdown(f"**Why this test:** {t['why']}")
    st.markdown(f"**Test statistic:** {t['stat']}  |  **p-value:** {pfmt(t['p'])}")
    st.markdown(f"**Details:** {t['result']}")
    if "table" in t:
        tab = t["table"].copy()
        tab["p-value"] = tab["p-value"].map(pfmt)
        show_table(tab.set_index("stat (home minus away)"), 3)

t1, t2, t3, t4 = tests
st.markdown("### What the tests tell us")
st.markdown(f"""
- **Test 1:** We reject H0 (p {pfmt(t1['p'])}). Home teams score more, about 0.36 goals per match, so home
  advantage is real. The effect size is small to medium (Cohen's d = 0.20).
- **Test 2:** We reject H0 (p {pfmt(t2['p'])}). Matches that the home team wins have a much bigger shots on target
  advantage than draws or away wins, so shots on target go together with the result.
- **Test 3:** The p-value is {pfmt(t3['p'])}, just under 0.05, so we only barely reject H0. The effect size is tiny
  (Cramer's V = 0.06). The share of home wins changes a bit from season to season, but home advantage stays about the
  same overall, so I would not make a big claim from this one.
- **Test 4:** Shots on target has the strongest correlation with goal difference. All the correlations are shown
  in the table above. Correlation does not mean cause: teams that score also tend to take more shots.
""")

# ------------------------------------------------------------------ ML
st.header("6. Machine learning")
st.markdown(f"""
**Task:** predict the full time result (HomeWin, Draw or AwayWin) from the match statistics.

**Features (12):** shots, shots on target, corners, fouls, yellow cards and red cards for the home and away team.
I did **not** use goals or the half time result as features, because the result is decided by the goals, so
using them would be cheating (data leakage).

**Train and test split:** trained on {len(models['train_seasons'])} seasons
({models['train_seasons'][0]} to {models['train_seasons'][-1]}, {models['n_train']:,} matches) and tested on the
last {len(models['test_seasons'])} seasons ({models['test_seasons'][0]} and {models['test_seasons'][-1]},
{models['n_test']:,} matches). Splitting by season means the model is tested on seasons it has never seen.

**Models:** Logistic Regression as the baseline and Random Forest (300 trees) as the advanced model. I also show a
naive model that always says "HomeWin" to see if the models are actually learning something.
""")
st.markdown("### Evaluation")
show_table(models["metrics"].set_index("model"), 3)
lr_m, rf_m, nv_m = (metrics.loc["Logistic Regression (baseline)"], metrics.loc["Random Forest (advanced)"],
                    metrics.loc["Always predict HomeWin (naive)"])

cm_rf = models["confusion"]["Random Forest (advanced)"]
cm_lr = models["confusion"]["Logistic Regression (baseline)"]
draw_recall_rf = cm_rf.loc["true Draw", "pred Draw"] / cm_rf.loc["true Draw"].sum()
draw_recall_lr = cm_lr.loc["true Draw", "pred Draw"] / cm_lr.loc["true Draw"].sum()
home_recall_rf = cm_rf.loc["true HomeWin", "pred HomeWin"] / cm_rf.loc["true HomeWin"].sum()
away_recall_rf = cm_rf.loc["true AwayWin", "pred AwayWin"] / cm_rf.loc["true AwayWin"].sum()

st.markdown(f"""
Accuracy is the share of matches predicted correctly. Macro F1 gives the three results the same weight, so it
shows how well the model does on draws too.
""")
show_fig(plots.confusion_heatmap(cm_lr, "Logistic Regression: confusion matrix"), "08_confusion_logreg",
         "Figure 8. Confusion matrix for Logistic Regression on the test seasons",
         f"Rows are the true results and columns are the predictions. Draws are the hardest: only "
         f"{100 * draw_recall_lr:.0f}% of real draws were predicted correctly.")
show_fig(plots.confusion_heatmap(cm_rf, "Random Forest: confusion matrix"), "09_confusion_rf",
         "Figure 9. Confusion matrix for Random Forest on the test seasons",
         f"The Random Forest gets {100 * home_recall_rf:.0f}% of home wins, {100 * away_recall_rf:.0f}% of away "
         f"wins and {100 * draw_recall_rf:.0f}% of draws right. Draws are again the weak spot.")
show_fig(plots.importance_bar(models["importance"]), "10_feature_importance",
         "Figure 10. Random Forest feature importance",
         "Shots on target for the home and away team are the two most important features, followed by total shots. "
         "Corners, fouls and yellow cards come in a similar middle range, and red cards matter least, partly "
         "because red cards are rare. (Random Forest importance can be a bit inflated for stats with many different "
         "values, so I treat the order of the middle features as rough.)")

st.markdown(f"""
**Discussion:** Both models beat the naive model (accuracy {nv_m['accuracy']:.3f}) by a lot: Logistic Regression
reaches {lr_m['accuracy']:.3f} and Random Forest {rf_m['accuracy']:.3f}. The advanced model is **not clearly better**
on accuracy ({rf_m['accuracy']:.3f} vs {lr_m['accuracy']:.3f}), but its macro F1 is a bit higher
({rf_m['macro F1']:.3f} vs {lr_m['macro F1']:.3f}), mostly because it finds slightly more draws. The simple model
is almost as good, which suggests the relationship between the stats and the result is mostly simple and roughly
linear. Neither model predicts draws well, which makes sense because a draw can happen with any mix of stats.
""")

# ------------------------------------------------------------------ AI
st.header("7. AI-assisted analysis")
st.markdown("""
I used an AI assistant inside this Streamlit app through **LangChain** (a prompt template, a chat model and an output
parser chained together) and an **LLM API** (OpenAI or Google Gemini). For each major decision I wrote a prompt that
includes the real numbers from my data, read the answer critically, and then recorded whether I **accepted,
modified or rejected** the suggestion and why. The interactions below are the ones I saved.
""")
if not log:
    st.info("No AI interactions have been saved yet. Use the AI workspace at the bottom of the app (it is hidden in "
            "the PDF) to run the prompts and save your evaluations, then export the PDF again.")
for e in log:
    st.markdown(f"### Decision {e['decision_id']}: {e['title']}")
    st.markdown(f"**Model used:** {e['provider']} / {e['model']}  |  **Saved:** {e['saved_at']}")
    st.markdown("**Prompt I sent:**")
    st.markdown("> " + e["question"].replace("\n", "\n> "))
    st.markdown("**AI response:**")
    st.markdown(e["response"])
    st.markdown(f"**My decision:** {e['verdict']}")
    st.markdown(f"**Why:** {e['justification']}")

# ------------------------------------------------------------------ conclusions
st.header("8. Final conclusions")
imp = models["importance"]
st.markdown(f"""
1. **Home advantage is real.** Home teams win {home_pct:.1f}% of matches versus {away_pct:.1f}% for away teams, and
   they score about 0.36 more goals per match (paired t-test, p {pfmt(t1['p'])}). It shows up in every one of the
   ten seasons.
2. **Shots on target matter most.** Shots on target difference has the strongest correlation with goal difference
   and is the top feature in the Random Forest ({imp.index[0]} and {imp.index[1]} are the top two). Total shots help
   some and corners a little. Fouls have no relationship with goal difference, and red cards go with worse results.
3. **The results can be predicted a bit, but not perfectly.** Both models reach about {lr_m['accuracy']:.0%} accuracy
   on unseen seasons, compared with {nv_m['accuracy']:.0%} for always guessing a home win. Draws are very hard to
   predict.
4. **A simple model is enough here.** Random Forest did not beat Logistic Regression by much, so a more complicated
   model was not worth it for this data.

### Limitations
- The stats are recorded **during** the match, so the models explain what goes with winning. They cannot predict a
  match before it starts. A pre-match model would need team form or ratings from earlier games.
- Shots and shots on target are strongly related to each other, which makes it hard to say which one matters more.
- Only 10 seasons of one league are included, so the results may not apply to other leagues or to newer seasons.
- Correlation is not cause: teams that are winning may change how they play, which changes their stats.

### Future work
Build a pre-match prediction model using rolling form (points and goals in the last 5 matches) and team ratings.
""")

st.header("9. GitHub repository")
st.markdown(f"Source code, data and instructions for running this report: [{REPO_URL}]({REPO_URL})")

# ------------------------------------------------------------------ AI workspace (hidden when printing)
DECISIONS = [
    (1, "Handling logically impossible rows",
     f"Our checks found {quality['home_sot_gt_shots']} match where a team had more shots on target than shots, and "
     f"{quality['home_goals_gt_sot'] + quality['away_goals_gt_sot']} matches where a team scored more goals than "
     "shots on target.",
     "Should I drop these rows, fix them, or keep them? Explain the risks of each choice."),
    (2, "Treating outliers",
     f"The IQR rule flags {int(hg['outliers'])} matches ({hg['% of matches']}%) for home goals (values of 4 or more), "
     "and a smaller share for shots and fouls. Goals are counts, not measurements.",
     "Should I remove, cap or keep these outliers before testing and modeling? Why?"),
    (3, "Choosing a hypothesis test for home vs away goals",
     "I want to test if home teams score more goals than away teams. I have 3,800 matches, each with one home goal "
     "count and one away goal count (average 1.55 vs 1.19). Goals are non-negative integers.",
     "Is a paired t-test appropriate, or should I use a different test such as the Wilcoxon signed-rank test? Explain."),
    (4, "Choosing features and avoiding data leakage",
     "I want to predict FullTime (HomeWin, Draw, AwayWin). Columns: goals, half time goals, half time result, shots, "
     "shots on target, corners, fouls, yellow cards, red cards, Referee, team names, Season.",
     "Which columns should be features and which should I leave out? Point out any leakage problems."),
    (5, "Choosing a model and metric",
     f"Test set (last 2 seasons): naive accuracy {nv_m['accuracy']:.3f}, Logistic Regression accuracy "
     f"{lr_m['accuracy']:.3f} (macro F1 {lr_m['macro F1']:.3f}), Random Forest accuracy {rf_m['accuracy']:.3f} "
     f"(macro F1 {rf_m['macro F1']:.3f}). Draws are only {draw_pct:.0f}% of matches and both models are poor at them.",
     "How should I interpret these results, and is accuracy enough or should I focus on macro F1? What would you try next?"),
]

with st.container(key="ai_workspace"):
    st.divider()
    st.header("AI workspace (not included in the PDF)")
    st.markdown("Pick a provider, paste your API key, then run each prompt. Edit the prompt if you want. After you "
                "read the answer, record your decision and save it. Saved entries appear in Section 7.")
    pcol1, pcol2, pcol3 = st.columns(3)
    provider = pcol1.selectbox("Provider", list(ai.PROVIDERS))
    model_name = pcol2.text_input("Model name", ai.PROVIDERS[provider]["default_model"])
    api_key = pcol3.text_input("API key", type="password",
                               value=os.environ.get(ai.PROVIDERS[provider]["key_name"], ""))

    for did, title, context, question in DECISIONS:
        st.subheader(f"Decision {did}: {title}")
        ctx = st.text_area("Project facts sent to the AI", context, key=f"ctx{did}")
        q = st.text_area("Your prompt", question, key=f"q{did}")
        if st.button("Ask the AI", key=f"ask{did}"):
            if not api_key:
                st.error("Please enter an API key first.")
            else:
                try:
                    with st.spinner("Thinking..."):
                        chain = ai.build_chain(ai.build_llm(provider, api_key, model_name))
                        st.session_state[f"resp{did}"] = ai.ask(chain, ctx, q)
                except Exception as err:  # show the real error to the user
                    st.error(f"The API call failed: {err}")
        resp = st.session_state.get(f"resp{did}")
        if resp:
            st.markdown("**AI response:**")
            st.markdown(resp)
            with st.form(f"form{did}"):
                verdict = st.selectbox("My decision", ["Accepted", "Modified", "Rejected"])
                why = st.text_area("Why? (what did you agree or disagree with, and what did you do?)")
                if st.form_submit_button("Save to report"):
                    if len(why.strip()) < 20:
                        st.warning("Please write a real justification (at least a sentence).")
                    else:
                        ai.save_entry({"decision_id": did, "title": title, "provider": provider,
                                       "model": model_name, "question": f"{ctx}\n\n{q}",
                                       "response": resp, "verdict": verdict, "justification": why})
                        st.success("Saved. Reload the page to see it in Section 7.")
