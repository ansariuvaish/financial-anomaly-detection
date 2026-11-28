# Anomaly Lens: Financial Anomaly Detection dashboard

Streamlit dashboard and REST API for the Financial Anomaly Detection project (Statistical Machine Learning Lab).
It uses the three best detectors from the notebook (PCA reconstruction error, Gaussian Mixture, LOF) and goes beyond flagging:
each flagged transaction gets reasons, a risk tier, a recommended action and an analyst review step.

## What it does after a transaction is flagged
1. **Explain:** the three columns that contributed most to the PCA reconstruction error. V1 to V28 are anonymized PCA columns, so a reason names a column and its distance from normal in standard deviations.
2. **Tier and action:** Critical, High, Medium or Low, each with a recommended response (hold and call, step-up verification, watch, allow). The playbook is an example, editable on the *Actions & Policy* page.
3. **Consensus:** optionally flag only when at least 2 of the 3 detectors agree.
4. **Review queue:** analysts confirm fraud or false alarm. The app shows live precision and suggests a higher cut-off for a human to approve.
5. **Record and share:** batches, reviews and alerts are stored in SQLite; Excel and PDF reports; Slack and email alerts; a REST API.

## Pages
Dashboard, Model Performance, Threshold Analysis, **Cost Analysis**, **Evidence**, Live Transaction Scoring, **Review Queue**, **Actions & Policy**, **Operations**, Methodology.

## Run
```bash
cd dashboard
pip install -r requirements.txt
streamlit run app.py
# REST API (optional); docs at http://localhost:8000/docs
pip install -r api/requirements.txt
uvicorn api.main:app --reload
# tests
pip install pytest httpx && pytest -q tests
```

## Advanced analysis (needs the full Kaggle file; run once)
*Cost Analysis* and *Evidence* (consensus vs PCA, bootstrap significance, supervised baselines, time-based test, drift reference) read results created by:
```bash
python analysis/advanced_analysis.py --csv /path/to/creditcard.csv
```
It rebuilds the notebook's 70/30 split from `--seed` (default 42) and stops if PCA test AUPRC does not match 0.671.
Commit the files it creates: `data/advanced_results.json` and `models/reference_sample.npy`.

## Configuration
| Setting | Purpose |
|---|---|
| `ANOMALY_DB` | SQLite path. On Streamlit Community Cloud the disk is temporary, so saved batches reset on restart. |
| `ANOMALY_API_KEY` | Require an `X-API-Key` header on the API. |
| `SLACK_WEBHOOK_URL`, `SMTP_*`, `ALERT_EMAIL_*` | Alerts. See `.streamlit/secrets.toml.example`. |

## Honest limits
- The anomaly score is not a fraud probability.
- The demo file has about 1.5% fraud (about 9x the real rate). The demo reviewer is simulated from its labels.
- Tier rules, response times and costs are example assumptions, not validated bank policy.
- Only 142 test frauds, so results are noisy.

Team: Uvaish, Amaan Ullah, Harsh Sharma.
