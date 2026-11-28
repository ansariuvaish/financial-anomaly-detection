import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.engine import ACTIVE
from views import evidence, live, ops, queue

st.set_page_config(page_title="Anomaly Lens | Fraud Detection", page_icon="🛡️", layout="wide")
BASE = Path(__file__).parent


# ------------------------------------------------------------------ data and scoring (unchanged logic)
@st.cache_data
def load():
    with open(BASE / "data" / "dashboard_data.json") as f:
        return json.load(f)


D = load()


META = D["meta"]
GRID = np.array(D["grid"])
N_POS, N_NEG = META["n_test_fraud"], META["n_test_normal"]
M = pd.DataFrame(D["metrics"]).sort_values("auprc", ascending=False).reset_index(drop=True)
for c in ["precision", "recall", "f1", "tp", "fp", "fn"]:
    if c not in M.columns:
        M[c] = np.nan
M = M[M["method"].isin(ACTIVE)].reset_index(drop=True)  # the dashboard focuses on the three best detectors
BEST = M.iloc[0]

from ui import COL, DET, ICONS, _svg, callout, cards, header, inject_css, section, style  # noqa: E402

inject_css()


def leaderboard(df):
    mx = M["auprc"].max()
    out = ("<table class='lb'><tr><th>#</th><th>Method</th><th>Type</th><th>AUPRC (95% CI)</th>"
           "<th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1 Score</th><th>Alerts</th></tr>")
    dash = "<span class='dim'>-</span>"
    for i, (_, r) in enumerate(df.iterrows(), 1):
        kind = "ml" if r["type"] == "ML detector" else "st"
        has = pd.notna(r["f1"])
        is_best = r["method"] == BEST["method"]
        tag = "<span class='badge best'>Best AUPRC</span>" if is_best else ""
        row = (f"<tr class='{'top' if is_best else ''}'><td class='dim'>{i}</td>"
               f"<td><span class='dot' style='background:{DET.get(r['method'], '#94A3B8')}'></span><b>{r['method']}</b>{tag}</td>"
               f"<td><span class='badge {kind}'>{r['type']}</span></td>"
               f"<td><span class='bw'><span class='bar' style='width:{r['auprc'] / mx * 100:.0f}%'></span></span>"
               f"<b>{r['auprc']:.3f}</b><span class='ci'>[{r['ci_low']:.2f}-{r['ci_high']:.2f}]</span></td>"
               f"<td>{r['roc_auc']:.3f}</td>")
        if has:
            row += (f"<td>{r['precision']:.3f}</td><td>{r['recall']:.3f}</td><td>{r['f1']:.3f}</td>"
                    f"<td>{int(r['tp'] + r['fp'])}</td></tr>")
        else:
            row += f"<td>{dash}</td><td>{dash}</td><td>{dash}</td><td>{dash}</td></tr>"
        out += row
    return out + "</table>"


# ------------------------------------------------------------------ sidebar
PAGES = {"Dashboard": ":material/dashboard:", "Model Performance": ":material/monitoring:",
         "Threshold Analysis": ":material/tune:", "Cost Analysis": ":material/payments:", "Evidence": ":material/science:",
         "Live Transaction Scoring": ":material/bolt:",
         "Review Queue": ":material/fact_check:", "Actions & Policy": ":material/rule:",
         "Operations": ":material/settings:", "Methodology": ":material/menu_book:"}
with st.sidebar:
    st.markdown(f'<div class="brand"><span class="logo">{_svg(ICONS["shield"], 20)}</span>'
                f'<div>Anomaly Lens<small>Statistical ML fraud detection</small></div></div>'
                '<div class="status"><i></i>Test results loaded</div>'
                '<div class="navlabel">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), format_func=lambda p: f"{PAGES[p]} {p}", label_visibility="collapsed")
    st.markdown('<div class="sidenote">Data: ULB credit-card fraud (Kaggle).<br>All results are from a held-out '
                'test set.<br>Detectors are fit on normal transactions only.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ Dashboard
if page == "Dashboard":
    header("Fraud detection dashboard",
           f"Held-out test set of {META['n_test']:,} transactions with {N_POS} confirmed frauds "
           f"({META['fraud_rate'] * 100:.3f}% of the total).")
    top = M.dropna(subset=["f1"]).sort_values("f1", ascending=False).iloc[0]
    cards([
        ("Test transactions", f"{META['n_test']:,}", "never used for fitting", "primary", "database"),
        ("Confirmed frauds", f"{N_POS}", f"{META['fraud_rate'] * 100:.3f}% of test", "bad", "alert"),
        ("Best AUPRC", f"{BEST['auprc']:.3f}", f"{BEST['method']}, {BEST['auprc'] / META['fraud_rate']:,.0f}x random", "good", "trend"),
        ("Precision", f"{top['precision'] * 100:.1f}%", f"{top['method']} at tuned threshold", "primary", "target"),
        ("Recall", f"{top['recall'] * 100:.1f}%", f"{int(top['tp'])} of {N_POS} frauds caught", "warn", "check"),
    ])

    section("Model performance comparison")
    left, right = st.columns([3, 2], gap="large")
    s = M.sort_values("auprc")
    groups = [("Best detector", s[s["method"] == BEST["method"]], "#38BDF8"),
              ("Other ML detectors", s[(s["type"] == "ML detector") & (s["method"] != BEST["method"])], "#2B6CB0"),
              ("Statistical baselines", s[(s["type"] != "ML detector") & (s["method"] != BEST["method"])], "#64748B")]
    fig = go.Figure()
    for name, g, colr in groups:
        if len(g):
            fig.add_bar(x=g["auprc"], y=g["method"], orientation="h", name=name, marker_color=colr,
                        error_x=dict(type="data", symmetric=False, array=(g["ci_high"] - g["auprc"]).clip(lower=0),
                                     arrayminus=(g["auprc"] - g["ci_low"]).clip(lower=0), color="#94A3B8"),
                        hovertemplate="%{y}: AUPRC %{x:.3f}<extra></extra>")
    fig.update_layout(title=f"AUPRC by method (random guess = {META['fraud_rate']:.4f})", barmode="overlay")
    fig.update_xaxes(range=[0, 0.85])
    fig.update_yaxes(categoryorder="array", categoryarray=list(s["method"]))
    left.plotly_chart(style(fig, 400), use_container_width=True)

    fd = go.Figure(go.Bar(x=["Normal", "Fraud"], y=[N_NEG, N_POS], marker_color=["#2B6CB0", COL["bad"]],
                          text=[f"{N_NEG:,}", f"{N_POS:,}"], textposition="outside", cliponaxis=False,
                          hovertemplate="%{x}: %{y:,}<extra></extra>"))
    fd.update_layout(title="Fraud vs normal transactions (test set)", showlegend=False)
    fd.update_yaxes(type="log", range=[0, 5.7], dtick=1, title="Transactions (log scale)")
    right.plotly_chart(style(fd, 400), use_container_width=True)
    right.caption(f"About 1 in {1 / META['fraud_rate']:,.0f} test transactions is fraud, which is why AUPRC "
                  "is the headline metric here.")

    section("Model leaderboard")
    f2c, _sp = st.columns([1, 3], gap="medium")
    sort_label = f2c.selectbox("Sort by", ["AUPRC", "ROC-AUC", "F1 Score"])
    sort = {"AUPRC": "auprc", "ROC-AUC": "roc_auc", "F1 Score": "f1"}[sort_label]
    df = M
    df = df.sort_values(sort, ascending=False, na_position="last")
    st.markdown(leaderboard(df), unsafe_allow_html=True)
    st.caption("AUPRC and ROC-AUC: full-train models. Precision, recall, F1, alerts: models refit on 75% of train, "
               "threshold chosen on validation data (max F1), applied once to test.")

# ------------------------------------------------------------------ Model Performance
elif page == "Model Performance":
    header("Model performance",
           f"Curves computed from the test-set ranking at {len(GRID)} alert counts. "
           "Precision-recall is the honest view at a 0.17% fraud rate.")
    names = [n for n in D["curves"] if n in ACTIVE]
    pc, _sp = st.columns([2, 3], gap="large")
    pick = pc.multiselect("Methods to compare", names, default=[m for m in M["method"] if m in names][:4])
    if not pick:
        st.info("Select at least one method to draw the curves.")
    else:
        f_pr, f_roc = go.Figure(), go.Figure()
        for m in pick:
            tp = np.array(D["curves"][m]["tp"]); fp = np.array(D["curves"][m]["fp"])
            f_pr.add_scatter(x=tp / N_POS, y=tp / GRID, mode="lines", name=m, line=dict(color=DET.get(m), width=2.6))
            f_roc.add_scatter(x=fp / N_NEG, y=tp / N_POS, mode="lines", name=m, line=dict(color=DET.get(m), width=2.6))
        f_pr.add_hline(y=META["fraud_rate"], line_dash="dash", line_color="#64748B")
        f_roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="random", line=dict(color="#64748B", dash="dash"))
        f_pr.update_layout(title="Precision-recall curve (test set)", xaxis_title="Recall", yaxis_title="Precision")
        f_roc.update_layout(title="ROC curve (test set)", xaxis_title="False positive rate", yaxis_title="True positive rate")
        f_roc.update_xaxes(range=[0, 1])
        l, r = st.columns(2, gap="large")
        l.plotly_chart(style(f_pr, 520), use_container_width=True)
        l.caption("Higher and further right is better. Shows how many of the alerts are real frauds (precision) "
                  "as more of the frauds are caught (recall). The dashed line is a random guesser.")
        r.plotly_chart(style(f_roc, 520), use_container_width=True)
        r.caption("Shows frauds caught against normal transactions wrongly flagged. At a 0.17% fraud rate the "
                  "false positive rate stays tiny, so ROC looks good even for weak detectors.")

        section("Summary metrics for the selected methods")
        t = M[M["method"].isin(pick)]
        rows = "".join(f"<tr><td><span class='dot' style='background:{DET.get(r['method'], '#94A3B8')}'></span>"
                       f"<b>{r['method']}</b></td><td>{r['auprc']:.3f}</td><td>{r['roc_auc']:.3f}</td></tr>"
                       for _, r in t.iterrows())
        st.markdown(f"<table class='lb'><tr><th>Method</th><th>AUPRC</th><th>ROC-AUC</th></tr>{rows}</table>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ Threshold Analysis
elif page == "Threshold Analysis":
    header("Threshold analysis",
           "More alerts catch more frauds but raise more false alarms. Alerts are the N highest-scoring test transactions.")
    ops = [n for n in D["operating"] if n in ACTIVE]
    with st.container(border=True):
        c1, c2 = st.columns([1, 2], gap="large")
        method = c1.selectbox("Method", ops, index=ops.index("PCA recon. error") if "PCA recon. error" in ops else 0)
        chosen = D["operating"][method]["chosen_alerts"]
        key = f"n_{method}"
        if key not in st.session_state:
            st.session_state[key] = chosen
        if c1.button("Jump to validation-chosen threshold"):
            st.session_state[key] = chosen
        n = c2.slider("Number of alerts", 10, 300, key=key)
        c2.caption(f"Validation-chosen threshold: {chosen} alerts. "
                   + ("You are at the validation-chosen setting." if n == chosen else "Move the slider or use the button to return to it."))
    j = int(np.searchsorted(GRID, n))
    tp = int(D["operating"][method]["tp"][j]); fp = n - tp; fn = N_POS - tp; tn = N_NEG - fp
    prec, rec = tp / n, tp / N_POS
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    st.write("")
    cards([
        ("Alerts raised", n, f"validation-chosen: {chosen}", "primary", "bell"),
        ("Frauds caught", tp, f"of {N_POS}", "good", "check"),
        ("False alarms", fp, f"{fp / N_NEG * 100:.3f}% of normal", "warn", "alert"),
        ("Precision", f"{prec * 100:.1f}%", "alerts that are real", "primary", "target"),
        ("Recall", f"{rec * 100:.1f}%", "frauds caught", "primary", "trend"),
        ("F1 Score", f"{f1:.3f}", "balance of both", "muted", "scale"),
    ])
    section("Confusion matrix at this threshold")
    left, right = st.columns([3, 2], gap="large")
    cm_cols = ["#0F4C5C", "#8A5A0B", "#8C2A2A", "#0B6B4F"]  # TN, FP, FN, TP
    cm = go.Figure(go.Heatmap(
        z=[[0, 1], [2, 3]], zmin=-0.5, zmax=3.5,
        x=["Predicted normal", "Predicted fraud"], y=["Actually normal", "Actually fraud"],
        text=[[f"TN<br>{tn:,}", f"FP<br>{fp:,}"], [f"FN<br>{fn:,}", f"TP<br>{tp:,}"]], texttemplate="%{text}",
        textfont=dict(size=20, color="#F8FAFC"), xgap=4, ygap=4, showscale=False, hoverinfo="skip",
        colorscale=[[0, cm_cols[0]], [.25, cm_cols[0]], [.25, cm_cols[1]], [.5, cm_cols[1]],
                    [.5, cm_cols[2]], [.75, cm_cols[2]], [.75, cm_cols[3]], [1, cm_cols[3]]]))
    cm.update_yaxes(autorange="reversed")
    cm.update_layout(title=f"{method} with {n} alerts")
    left.plotly_chart(style(cm, 400), use_container_width=True)
    defs = [("True positive (TP)", "A fraud that was flagged. The goal.", tp, cm_cols[3]),
            ("True negative (TN)", "A normal transaction correctly left alone.", tn, cm_cols[0]),
            ("False positive (FP)", "A normal transaction flagged by mistake. This is a false alarm.", fp, cm_cols[1]),
            ("False negative (FN)", "A fraud the detector missed.", fn, cm_cols[2])]
    terms = "".join(f"<div class='term'><div class='sw' style='background:{c}'></div><div style='flex:1'>"
                    f"<b>{a}</b><em>{v:,}</em><span>{b}</span></div></div>" for a, b, v, c in defs)
    right.markdown(f'<div class="sec first">How to read it</div>{terms}', unsafe_allow_html=True)

# ------------------------------------------------------------------ Live scoring, review queue, policy, operations
elif page == "Cost Analysis":
    evidence.render_cost(D)
elif page == "Evidence":
    evidence.render_evidence()
elif page == "Live Transaction Scoring":
    live.render()
elif page == "Review Queue":
    queue.render()
elif page == "Actions & Policy":
    ops.render_policy()
elif page == "Operations":
    ops.render_ops()

# ------------------------------------------------------------------ Methodology
elif page == "Methodology":
    header("Methodology and limitations", "How the results were produced, and what they do and do not show.")
    cards([("Raw rows", f"{META['raw_rows']:,}", f"{META['raw_fraud']} frauds", "primary", "database"),
           ("After de-duplication", f"{META['clean_rows']:,}", f"{META['clean_fraud']} frauds (0.167%)", "primary", "layers"),
           ("Training rows", f"{META['train_rows']:,}", "detectors fit on normal only", "good", "check"),
           ("Test rows", f"{META['n_test']:,}", f"{N_POS} frauds, labels used only to evaluate", "warn", "target")])
    st.write("")
    with st.expander("Dataset information", expanded=True):
        st.markdown(f"ULB credit-card fraud data: **{META['raw_rows']:,}** rows and **{META['raw_fraud']}** frauds. "
                    f"After removing duplicate rows: **{META['clean_rows']:,}** rows and **{META['clean_fraud']}** frauds (0.167%). "
                    "The features V1 to V28 are anonymized PCA components.")
    with st.expander("Data preprocessing"):
        st.markdown("- **Features:** V1 to V28 and log(1+Amount). `Time` was dropped.\n"
                    "- **Split:** stratified 70/30 before any scaling.\n"
                    "- **Scaling:** the scaler is fit on training data only.\n"
                    f"- **Validation:** a validation split is taken from the training data ({META['val_frauds']} frauds in it).")
    with st.expander("Statistical and ML methods"):
        a, b = st.columns(2, gap="large")
        a.markdown("**Statistical baselines**\n\n- Z-score\n- IQR\n- Mahalanobis distance")
        b.markdown(f"**ML detectors**\n\n- PCA reconstruction error (k = {META['K_PCA']})\n- Gaussian Mixture (k = {META['K_GMM']})\n"
                   "- Local Outlier Factor\n- One-Class SVM\n- Isolation Forest\n\nThe last two used default settings and were not tuned.")
        st.caption("Detectors are fit on normal training transactions only (one-class setting).")
    with st.expander("Evaluation methodology"):
        st.markdown("- **Headline metric:** AUPRC. ROC-AUC is above 0.90 for every method and does not separate them at a 0.17% fraud rate.\n"
                    "- **Uncertainty:** intervals are 95% bootstrap CIs over the test set.\n"
                    f"- **Leakage controls:** hyper-parameters (PCA k = {META['K_PCA']}, GMM k = {META['K_GMM']}) and alert thresholds "
                    "were chosen on the validation split; test labels are used only for evaluation.")
    with st.expander("Limitations and future improvements"):
        a, b = st.columns(2, gap="large")
        a.markdown("**Limitations**\n\n"
                   "- **Selection was not fully blind.** Test AUPRC was inspected during early model exploration; final hyper-parameters were then chosen on validation data.\n"
                   "- **Small sample.** 142 test frauds (83 in validation), so metrics are noisy. Validation F1 exceeded test F1 for every method.\n"
                   "- **Fit-to-fit variance.** GMM and LOF moved by about 0.04 AUPRC when refit on 75% of the training data; do not read a firm ordering between them.\n"
                   "- **Features are already PCA outputs**, which may favor a PCA-based detector. Results may not transfer to raw financial data.\n"
                   "- **Random split.** The data spans two days.\n"
                   "- **Missed frauds** tend to be small amounts (median 1.79 vs 33.59 for caught ones); this is descriptive, not causal.\n"
                   "- **The demo file is enriched** (1.5% fraud), so its precision is not representative.")
        b.markdown("**Future improvements**\n\n"
                   "- Train on the past and test on the future, as a real system would.\n"
                   "- Test on raw financial features instead of PCA components.\n"
                   "- Tune One-Class SVM and Isolation Forest.\n"
                   "- Collect more labelled frauds to tighten the intervals.")
    with st.expander("Detectors used in the dashboard"):
        st.markdown("Eight detectors were screened in the notebook. The dashboard uses the **three best by test AUPRC**: PCA reconstruction error (primary), "
                    "Gaussian Mixture and Local Outlier Factor.\n\n"
                    "- **Consensus rule:** a transaction is flagged when at least 2 of the 3 detectors are over their own thresholds.\n"
                    "- **Reasons:** for each flagged transaction, the three columns with the largest PCA reconstruction error, with how far each is from normal "
                    "(standard deviations) and its share of the error. The columns V1 to V28 are anonymized, so reasons name a column, not a business cause.")
    with st.expander("What happens after a transaction is flagged"):
        st.markdown("1. **Tier:** Critical, High, Medium or Low, from the utilization, the number of detectors that agree, and the amount.\n"
                    "2. **Action:** a recommended response per tier (hold, step-up verification, watch, allow). The playbook is an example.\n"
                    "3. **Review:** analysts confirm or reject flags in the Review Queue.\n"
                    "4. **Learn:** reviewed decisions give the live precision of alerts and a suggested cut-off, for a human to approve.\n"
                    "5. **Record:** batches, reviews and alerts are stored in a database; reports can be exported as Excel or PDF; Slack and email alerts and a REST API are available.")
