import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core import alerts, load_bundle, reports, store
from core.engine import DEFAULT_POLICY, PLAYBOOK, analyse, drift_report, summarize, validate_frame
from ui import TIER_COL, badge, callout, cards, header, section

BASE = Path(__file__).resolve().parent.parent
RULES = {"primary": "Primary detector (PCA)", "consensus": "Consensus (at least 2 of 3)"}


@st.cache_data(show_spinner=False)
def _run(raw, rule, medium, crit, large):
    return analyse(raw, load_bundle(), dict(rule=rule, medium_pct=medium, critical_mult=crit, large_amount=large))


def _reference():
    p = BASE / "models" / "reference_sample.npy"
    return np.load(p) if p.exists() else None


def render():
    header("Live transaction scoring", "Score a file with the three best detectors, see why each transaction was flagged, and what to do next.")
    B = load_bundle()
    need = list(B["feature_names"])
    pol = st.session_state.setdefault("policy", dict(DEFAULT_POLICY))
    with st.container(border=True):
        c1, c2 = st.columns([1, 2], gap="large")
        pol["rule"] = c1.selectbox("Detection rule", list(RULES), index=list(RULES).index(pol["rule"]), format_func=RULES.get,
                                   help="Primary uses the PCA detector's validated threshold. Consensus flags a transaction when at least 2 of the 3 detectors agree.")
        use_demo = c1.button("Load demo file")
        up = c2.file_uploader("Upload a CSV file", type="csv")
        with st.expander("Supported format and required columns"):
            st.markdown(f"- A CSV with a header row and one transaction per row, up to 100,000 rows.\n"
                        f"- **Required:** `{need[0]}` to `{need[-1]}` and `Amount`. All numeric, no missing values, `Amount` not negative.\n"
                        "- **Optional:** `txn_id` (your own transaction ID), `Time` (ignored) and `Class` (0 = normal, 1 = fraud).")

    raw, is_demo, source = None, False, ""
    if use_demo:
        st.session_state["demo"] = True
    if up is not None:
        st.session_state["demo"] = False
        source = up.name
        try:
            raw = pd.read_csv(up)
        except Exception:
            st.error("The file could not be read as a CSV. Check that it is comma-separated and has a header row.")
    elif st.session_state.get("demo"):
        raw, is_demo, source = pd.read_csv(BASE / "data" / "demo_transactions.csv"), True, "demo_transactions.csv"
    if raw is None:
        if up is None:
            st.info("Upload a CSV or load the demo file to start scoring.")
        return
    if is_demo:
        callout("<b>Demo sample, not a real-world rate.</b> 4,000 normal and 60 labelled fraud rows from the test set "
                "(1.5% fraud, about 9x the real rate). Precision here looks better than it would on real traffic.")
    err = validate_frame(raw, need)
    if err:
        st.error(err)
        return

    st.success(f"File checked: {len(raw):,} transactions, all {len(need)} required columns found.")
    prog = st.progress(15, text="Scoring with three detectors...")
    out = _run(raw, pol["rule"], pol["medium_pct"], pol["critical_mult"], pol["large_amount"])
    prog.progress(100, text="Done")
    prog.empty()
    S = summarize(out)
    sig = hashlib.md5(pd.util.hash_pandas_object(out[["txn_id", "utilization", "tier"]]).to_numpy().tobytes()).hexdigest()[:12] + pol["rule"]
    S.update(source=source, rule_label=RULES[pol["rule"]], is_demo=is_demo)
    flagged = out[out["status"] == "Flagged"]

    section("Results summary", first=True)
    if "Class" in raw.columns:
        caught = int(((out["status"] == "Flagged") & (out["true_label"] == 1)).sum())
        c4 = ("Labelled frauds caught", f"{caught} / {int((out['true_label'] == 1).sum())}",
              f"{caught / max(S['flagged'], 1) * 100:.1f}% of flags are real" + (", demo sample" if is_demo else ""), "good", "check")
    else:
        c4 = ("All 3 detectors agree", f"{int((out['votes'] == 3).sum())}", "highest-confidence flags", "good", "check")
    cards([("Transactions scored", f"{S['rows']:,}", RULES[pol["rule"]], "primary", "layers"),
           ("Flagged", f"{S['flagged']}", f"{S['flagged'] / S['rows'] * 100:.2f}% of file", "warn", "alert"),
           ("Critical", f"{S['critical']}", "hold and contact the customer", "bad", "bell"), c4])

    section("What happens next")
    rows = "".join(f"<tr><td>{badge(t, TIER_COL[t])}</td><td><b>{int((out['tier'] == t).sum()):,}</b></td><td>{a}</td><td>{w}</td></tr>"
                   for t, (a, w) in PLAYBOOK.items())
    st.markdown(f"<table class='lb'><tr><th>Tier</th><th>Transactions</th><th>Recommended action</th><th>Response time (example)</th></tr>{rows}</table>",
                unsafe_allow_html=True)
    st.caption("The playbook is an example. Change the tier rules on the Actions & Policy page.")

    section("Risk feed (top 25)")
    t = ("<table class='lb'><tr><th>Transaction</th><th>Amount</th><th>Threshold utilization</th><th>Agree</th><th>Tier</th>"
         "<th>Why it was flagged (top 3 columns)</th></tr>")
    for _, r in out.head(25).iterrows():
        col = TIER_COL[r["tier"]]
        t += (f"<tr><td><b>{r['txn_id']}</b></td><td>${r['amount']:,.2f}</td>"
              f"<td><span class='bw'><span class='bar' style='width:{min(r['utilization'], 100):.0f}%;background:{col}'></span></span>{r['utilization']:,.0f}%</td>"
              f"<td>{int(r['votes'])}/3</td><td>{badge(r['tier'], col)}</td><td style='font-size:.82rem;color:#94A3B8'>{r['reasons'] or '-'}</td></tr>")
    st.markdown(t + "</table>", unsafe_allow_html=True)
    callout("<b>The anomaly score is not a fraud probability.</b> Threshold utilization is the PCA (or consensus) score as a percentage "
            "of its validation-chosen threshold. <b>Reasons:</b> V1 to V28 are anonymized PCA columns, so a reason names a column, "
            "how far it is from normal in standard deviations (sd), and its share of the reconstruction error. "
            "For Amount, the sd is measured on log(1 + Amount).", kind="info")

    ref = _reference()
    status, drift, method = drift_report(raw, B, ref)
    with st.expander(f"Data drift check: {status}"):
        st.caption(f"Compares this file with the training data ({method}). A shift means the model may be less reliable on it. "
                   + ("The demo file contains extra fraud, so some shift is expected." if is_demo else ""))
        st.dataframe(drift.head(8).round(3), use_container_width=True, hide_index=True)

    section("Take action")
    saved = st.session_state.setdefault("saved", {})
    ready = st.session_state.setdefault("ready", {})

    def ensure_saved():
        if sig not in saved:
            saved[sig] = store.save_batch(out, source, pol["rule"], is_demo)
            st.session_state["last_batch"] = saved[sig]
        return saved[sig]

    with st.container(border=True):
        a, b, c = st.columns(3, gap="large")
        a.markdown("**Save and review**")
        if a.button("Save to database", use_container_width=True):
            ensure_saved()
        if sig in saved:
            a.success(f"Saved as batch #{saved[sig]}. Review it on the Review Queue page.")
        b.markdown("**Reports and files**")
        if b.button("Prepare Excel report", use_container_width=True):
            ready[("xlsx", sig)] = reports.make_excel(out, S)
        if ("xlsx", sig) in ready:
            b.download_button("Download Excel report", ready[("xlsx", sig)], "fraud_report.xlsx", use_container_width=True,
                              mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if b.button("Prepare PDF report", use_container_width=True):
            ready[("pdf", sig)] = reports.make_pdf(out, S)
        if ("pdf", sig) in ready:
            b.download_button("Download PDF report", ready[("pdf", sig)], "fraud_report.pdf", mime="application/pdf", use_container_width=True)
        b.download_button("Download all scored rows (CSV)", out.to_csv(index=False).encode(), "scored_transactions.csv", "text/csv", use_container_width=True)
        b.download_button("Download flagged only (CSV)", flagged.to_csv(index=False).encode(), "flagged_transactions.csv", "text/csv", use_container_width=True)
        c.markdown("**Send an alert**")
        try:
            secrets = st.secrets
        except Exception:
            secrets = None
        cfg = alerts.config(secrets)
        ch = alerts.channels(cfg)
        msg = alerts.build_message("(new)", S, flagged.head(5).to_dict("records"), RULES[pol["rule"]], is_demo)
        c.text_area("Message preview", msg, height=190, disabled=True, label_visibility="collapsed")
        if not any(ch.values()):
            c.info("No channel is configured yet. Add Slack or email settings on the Operations page.")
        if ch["slack"] and c.button("Send to Slack", use_container_width=True):
            bid = ensure_saved()
            ok, d = alerts.send_slack(cfg["SLACK_WEBHOOK_URL"], msg.replace("(new)", f"#{bid}"))
            store.log_alert(bid, "slack", ok, d)
            (c.success if ok else c.error)(f"Slack: {d}")
        if ch["email"] and c.button("Send by email", use_container_width=True):
            bid = ensure_saved()
            ok, d = alerts.send_email(cfg, f"Fraud alert, batch #{bid}", msg.replace("(new)", f"#{bid}"),
                                      ("fraud_report.pdf", reports.make_pdf(out, S), "application/pdf"))
            store.log_alert(bid, "email", ok, d)
            (c.success if ok else c.error)(f"Email: {d}")

    with st.expander("Full results with all features"):
        flt = st.multiselect("Filter by tier", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
        full = out[out["tier"].isin(flt)].head(500).merge(raw.assign(row_no=np.arange(1, len(raw) + 1)).drop(columns=["Amount"], errors="ignore"),
                                                          on="row_no", how="left", suffixes=("", "_raw"))
        st.dataframe(full, use_container_width=True)
