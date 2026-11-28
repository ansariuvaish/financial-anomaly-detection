import pandas as pd
import streamlit as st

from core import alerts, reports, store
from core.engine import DEFAULT_POLICY, PLAYBOOK, summarize
from ui import TIER_COL, badge, callout, cards, header, section


def render_policy():
    header("Actions and policy", "What the system does after a transaction is flagged, and the rules that decide how urgent it is.")
    pol = st.session_state.setdefault("policy", dict(DEFAULT_POLICY))
    cards([("Step 1", "Score", "three detectors", "primary", "target"), ("Step 2", "Explain", "top reasons per flag", "primary", "layers"),
           ("Step 3", "Decide", "tier by risk and amount", "warn", "scale"), ("Step 4", "Act", "hold, verify or watch", "bad", "bell"),
           ("Step 5", "Learn", "analyst reviews tune the cut-off", "good", "check")])
    section("Playbook")
    rows = "".join(f"<tr><td>{badge(t, TIER_COL[t])}</td><td>{w}</td><td>{a}</td></tr>" for t, (a, w) in PLAYBOOK.items())
    st.markdown(f"<table class='lb'><tr><th>Tier</th><th>Response time (example)</th><th>Recommended action</th></tr>{rows}</table>", unsafe_allow_html=True)
    section("Tier rules")
    with st.container(border=True):
        c1, c2 = st.columns(2, gap="large")
        pol["critical_mult"] = c1.slider("Critical when utilization is at least (x threshold)", 1.5, 10.0, float(pol["critical_mult"]), 0.5)
        pol["large_amount"] = c1.number_input("Critical when a flagged amount is at least ($)", 100.0, 100000.0, float(pol["large_amount"]), 100.0)
        pol["medium_pct"] = c2.slider("Medium (watch) from this % of the threshold", 20, 90, int(pol["medium_pct"]), 5)
        c2.caption("A flagged transaction is also Critical when all three detectors agree.")
        if c2.button("Reset to defaults"):
            st.session_state["policy"] = dict(DEFAULT_POLICY)
            st.rerun()
    callout("<b>Critical</b>: flagged and (all 3 detectors agree, or utilization or amount is above the limits). <b>High</b>: flagged. "
            "<b>Medium</b>: not flagged but close to the threshold. <b>Low</b>: everything else. "
            "These are example rules. A real bank sets actions and response times with its risk and compliance teams.", kind="info")


def render_ops():
    header("Operations", "Saved batches, report downloads, alert settings and the REST API.")
    t1, t2, t3 = st.tabs(["Batch history", "Alerts", "REST API"])
    with t1:
        callout("<b>Storage note.</b> Batches are saved in a SQLite file. On Streamlit Community Cloud the disk is temporary, so saved "
                "batches disappear when the app restarts. For permanent storage set the ANOMALY_DB path to a persistent disk, or move to a hosted database.", kind="info")
        b = store.list_batches()
        if b.empty:
            st.info("No saved batches yet.")
        else:
            st.dataframe(b.rename(columns={"id": "Batch", "created_at": "Saved (UTC)", "source": "Source", "rule": "Rule", "n_rows": "Rows",
                                           "n_flagged": "Flagged", "n_critical": "Critical", "is_demo": "Demo"}), hide_index=True, use_container_width=True)
            bid = st.selectbox("Batch for a report", list(b["id"]))
            row = b.set_index("id").loc[bid]
            d = store.batch_rows(bid)
            S = {**summarize(d), "source": row["source"], "created": row["created_at"], "rule_label": row["rule"], "is_demo": bool(row["is_demo"])}
            c1, c2 = st.columns(2)
            c1.download_button("Excel report", reports.make_excel(d, S), f"batch_{bid}.xlsx", use_container_width=True,
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            c2.download_button("PDF report", reports.make_pdf(d, S), f"batch_{bid}.pdf", mime="application/pdf", use_container_width=True)
    with t2:
        try:
            secrets = st.secrets
        except Exception:
            secrets = None
        ch = alerts.channels(alerts.config(secrets))
        cards([("Slack", "Ready" if ch["slack"] else "Not set", "incoming webhook", "good" if ch["slack"] else "muted", "bell"),
               ("Email", "Ready" if ch["email"] else "Not set", "SMTP server", "good" if ch["email"] else "muted", "bell")])
        st.markdown("Set these as environment variables, or in `.streamlit/secrets.toml` (never commit real values to GitHub):")
        st.code('SLACK_WEBHOOK_URL = "https://hooks.slack.com/services/..."\nSMTP_HOST = "smtp.example.com"\nSMTP_PORT = "587"\n'
                'SMTP_USER = "..."\nSMTP_PASSWORD = "..."\nALERT_EMAIL_FROM = "alerts@example.com"\nALERT_EMAIL_TO = "analyst@example.com"', language="toml")
        log = store.alerts_df()
        section("Alert log")
        st.dataframe(log, hide_index=True, use_container_width=True) if len(log) else st.info("No alerts sent yet.")
    with t3:
        st.markdown("Run the API next to the dashboard (from the `dashboard` folder) and open `http://localhost:8000/docs` for the interactive docs:")
        st.code("pip install -r api/requirements.txt\nuvicorn api.main:app --reload", language="bash")
        st.code('curl -X POST http://localhost:8000/v1/score-file \\\n  -H "X-API-Key: YOUR_KEY" \\\n  -F "file=@data/demo_transactions.csv" -F "rule=primary"', language="bash")
        st.markdown("| Endpoint | Purpose |\n|---|---|\n| `POST /v1/score` | Score JSON transactions (up to 10,000) |\n"
                    "| `POST /v1/score-file` | Score an uploaded CSV and save the batch |\n| `GET /v1/batches` | List saved batches |\n"
                    "| `GET /v1/queue` | Flagged transactions waiting for review |\n| `POST /v1/reviews` | Record an analyst decision |\n"
                    "| `GET /v1/threshold-suggestion` | Cut-off advice from reviewed alerts |")
        st.caption("Set the ANOMALY_API_KEY environment variable to require the X-API-Key header.")
