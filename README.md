# What Wins Premier League Games?

Individual data science project for CSC 405 Data Science (Fall 2026) by David Mogire.

## Project objective
Find out which match statistics (shots, shots on target, corners, fouls and cards) are most connected to winning an
English Premier League game, how big home advantage is, and how well two machine learning models can predict the
match result from those stats.

## Dataset
English Premier League match statistics, 2010/11 to 2019/20 (3,800 matches, 23 columns).

- Source: https://github.com/tara-nguyen/english-premier-league-datasets-for-10-seasons (file `epl-allseasons-matchstats.csv`)
- Original data: https://www.football-data.co.uk/englandm.php
- A copy of the file is in `data/`.

## What the Streamlit report covers
1. Project overview and dataset overview
2. Data quality checks (missing values, duplicates, impossible rows) and cleaning decisions
3. Exploratory analysis: descriptive statistics, group-by tables, outlier detection, 7 figures
4. Hypothesis tests: paired t-test, ANOVA, chi-square test, Pearson correlation (null hypothesis, reason, statistic, p-value, interpretation)
5. Machine learning: Logistic Regression (baseline) and Random Forest (advanced), evaluated on unseen seasons
6. AI-assisted analysis using LangChain and an LLM API (OpenAI or Google Gemini), with a log of prompts, responses and my decisions
7. Conclusions and limitations

## Project structure
```
data/        epl-allseasons-matchstats.csv
src/         app.py (Streamlit report), analysis.py (cleaning, tests, models),
             plots.py (figures), ai_assistant.py (LangChain), export_pdf.py (PDF export)
figures/     figures saved by the app
report/      epl_report.pdf (exported report) and ai_log.json (saved AI interactions)
```

## How to run
```bash
# 1. get the code
git clone <this repository's URL>
cd <repository folder>

# 2. install the requirements (Python 3.10+)
pip install -r requirements.txt

# 3. run the Streamlit report
streamlit run src/app.py
```

To run the analysis only, without the app: `python src/analysis.py`

### Using the AI assistant
The AI workspace is at the bottom of the app. Choose OpenAI or Google Gemini, paste an API key (or set
`OPENAI_API_KEY` / `GOOGLE_API_KEY` as an environment variable first), run each prompt, then record whether you
accepted, modified or rejected the answer and why. Saved entries go to `report/ai_log.json` and show up in
Section 7 of the report. API keys are never saved to disk.

### Exporting the PDF
```bash
playwright install chromium
python src/export_pdf.py --repo-url https://github.com/<your-username>/<your-repo>
```
The PDF is saved to `report/epl_report.pdf`. You can also open the app in Chrome and use Print > Save as PDF.

## Main results
See the report for all numbers. In short: home teams win about 46% of matches versus about 30% for away teams, shots
on target are the stat most connected to winning, and both models reach about 61% accuracy on unseen seasons
(naive baseline: 46%), with draws being very hard to predict.
