import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import DET, callout, cards, header, section, style

BASE = Path(__file__).resolve().parent.parent
ADV = BASE / "data" / "advanced_results.json"
HOWTO = "python analysis/advanced_analysis.py --csv /path/to/creditcard.csv"


@st.cache_data
def _load(mtime):
    return json.loads(ADV.read_text())


def _adv():
    if not ADV.exists():
        header("Advanced analysis", "These pages need results from the full dataset, which is not stored in the repository.")
        st.info("Run this once where the Kaggle file is available (for example in Colab), then commit the two files it creates "
                "(`data/advanced_results.json` and `models/reference_sample.npy`):")
        st.code(HOWTO, language="bash")
        return None
    return _load(ADV.stat().st_mtime)


def _banner(A):
    c = A["meta"]["check"]
    if c.get("skipped"):
        callout(f"<b>Numbers not verified.</b> The split check was skipped (PCA test AUPRC {c['got']} vs {c['expected_pca_auprc']} in the notebook).")
    elif not c["ok"]:
        callout("<b>Do not trust these numbers.</b> The rebuilt split does not match the notebook.")
    else:
        callout(f"Split verified: PCA test AUPRC {c['got']} matches the notebook ({c['expected_pca_auprc']}). "
                f"{A['meta']['n_test']:,} test transactions, {A['meta']['n_test_fraud']} frauds. Generated {A['meta']['created']}.", kind="info")


def _table(df, fmt):
    h = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{fmt.get(c, str)(v)}</td>" for c, v in r.items()) + "</tr>" for r in df.to_dict("records"))
    st.markdown(f"<table class='lb'><tr>{h}</tr>{rows}</table>", unsafe_allow_html=True)


def render_cost(dash):
    A = _adv()
    if A is None:
        return
    header("Cost analysis", "Choose how many alerts to raise by weighing the cost of reviewing alerts against the fraud money that slips through.")
    _banner(A)
    C = A["cost"]
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4, gap="large")
        rule = c1.selectbox("Detection rule", list(C["curves"]))
        review = c2.number_input("Cost to review one alert ($)", 0.5, 500.0, 5.0, 0.5)
        share = c3.slider("Loss per missed fraud (% of its amount)", 10, 100, 100, 5)
        fixed = c4.number_input("Fixed cost per missed fraud ($)", 0.0, 1000.0, 25.0, 5.0, help="For example chargeback fees and handling.")
    cv = C["curves"][rule]
    n, tp, caught = np.array(cv["n"]), np.array(cv["tp"]), np.array(cv["caught"])
    cost = review * n + share / 100 * (C["total_fraud_amount"] - caught) + fixed * (C["n_fraud"] - tp)
    none = share / 100 * C["total_fraud_amount"] + fixed * C["n_fraud"]
    i = int(np.argmin(cost))
    chosen = dash["operating"]["PCA recon. error"]["chosen_alerts"]
    cards([("Best number of alerts", f"{n[i]}", f"for these costs ({rule})", "primary", "bell"),
           ("Fraud money caught", f"${caught[i]:,.0f}", f"{caught[i] / C['total_fraud_amount'] * 100:.0f}% of ${C['total_fraud_amount']:,.0f}", "good", "check"),
           ("Total cost at that point", f"${cost[i]:,.0f}", "reviews plus missed fraud", "warn", "scale"),
           ("Saving vs no detector", f"${none - cost[i]:,.0f}", f"no detector costs ${none:,.0f}", "good", "trend")])
    fig = go.Figure(go.Scatter(x=n, y=cost, mode="lines", line=dict(color="#38BDF8", width=3), name="Total cost",
                               hovertemplate="%{x} alerts: $%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[n[i]], y=[cost[i]], mode="markers", marker=dict(size=13, color="#10B981"), name="Cheapest"))
    fig.add_vline(x=chosen, line_dash="dash", line_color="#F59E0B", annotation_text=f"validation-chosen ({chosen})", annotation_font_color="#F59E0B")
    fig.update_layout(title="Total cost by number of alerts (test set)", xaxis_title="Alerts raised", yaxis_title="Total cost ($)")
    st.plotly_chart(style(fig, 440), use_container_width=True)
    callout("The costs above are <b>your assumptions</b>, not data. The dataset only provides the transaction amounts. The validation-chosen alert count "
            "maximises F1; the cheapest count depends on how you value reviews against missed fraud. Amounts are in the dataset's own currency units.")


def render_evidence():
    A = _adv()
    if A is None:
        return
    header("Evidence", "Do the detectors agree, are the differences real, what does skipping fraud labels cost, and does it hold up over time?")
    _banner(A)
    pct, f3 = (lambda v: f"{v * 100:.1f}%"), (lambda v: f"{v:.3f}")
    cols = {"auprc": f3, "roc_auc": f3, "precision": pct, "recall": pct, "f1": f3, "alerts": str, "tp": str, "fp": str}

    def rows(d, extra=None):
        out = [dict(Method=k, AUPRC=v["auprc"], **{"ROC-AUC": v["roc_auc"], "Precision": v["precision"], "Recall": v["recall"],
                                                     "F1": v["f1"], "Alerts": v["alerts"], "Caught": v["tp"], "False alarms": v["fp"]}) for k, v in d.items()]
        return pd.DataFrame(out)
    fmt = {"AUPRC": f3, "ROC-AUC": f3, "Precision": pct, "Recall": pct, "F1": f3}

    section("1. Consensus of three detectors vs PCA alone", first=True)
    d = {**A["detectors"], "Consensus (2 of 3)": A["consensus"]}
    _table(rows(d), fmt)
    p, c = A["detectors"]["PCA recon. error"], A["consensus"]
    better = "higher" if c["f1"] > p["f1"] else "lower"
    st.caption(f"Consensus F1 is {c['f1']:.3f} against {p['f1']:.3f} for PCA alone ({better}), with AUPRC {c['auprc']:.3f} against {p['auprc']:.3f}. "
               "Thresholds come from validation data; test labels are used only for these numbers.")

    section("2. Are the differences real? Paired bootstrap on AUPRC")
    b = pd.DataFrame(A["bootstrap"])
    b["Reading"] = np.where((b["lo"] > 0) | (b["hi"] < 0), "Clear difference", "Not distinguishable")
    b = b.rename(columns={"pair": "Comparison", "mean_diff": "Mean AUPRC difference", "p_first_better": "Chance first is better"})
    b["95% interval"] = b.apply(lambda r: f"{r['lo']:+.3f} to {r['hi']:+.3f}", axis=1)
    _table(b[["Comparison", "Mean AUPRC difference", "95% interval", "Chance first is better", "Reading"]],
           {"Mean AUPRC difference": lambda v: f"{v:+.3f}", "Chance first is better": pct})
    st.caption(f"{A['meta']['bootstrap_draws']} resamples of the test set, scored on the same rows each time. With few frauds, intervals are wide. "
               "An interval that includes 0 means the data cannot separate the two.")

    if "supervised" in A:
        section("3. What does training on normal data only cost?")
        s = {**A["supervised"], "PCA (normal data only)": A["detectors"]["PCA recon. error"]}
        _table(rows(s), fmt)
        fig = go.Figure(go.Bar(x=list(s), y=[v["auprc"] for v in s.values()], marker_color=["#F59E0B", "#F472B6", "#38BDF8"], text=[f"{v['auprc']:.3f}" for v in s.values()], textposition="outside"))
        fig.update_layout(title="Test AUPRC: supervised vs normal-only", yaxis_title="AUPRC", showlegend=False)
        st.plotly_chart(style(fig, 360), use_container_width=True)
        st.caption("The supervised models learn from labelled frauds. The detectors do not, which matters when fraud labels are scarce or late.")

    if "time_based" in A:
        T = A["time_based"]
        section("4. Does it hold up over time? Train on earlier, test on later")
        _table(rows({**T["detectors"], "Consensus (2 of 3)": T["consensus"]}), fmt)
        st.caption(f"Trained on the earlier {T['train_rows']:,} transactions and tested on the later {T['test_rows']:,} ({T['test_frauds']} frauds). "
                   "Models were refit on the earlier period, and thresholds were chosen on its last 25%.")
        dr = pd.DataFrame(T["drift_top"]).rename(columns={"feature": "Feature", "ks": "KS statistic", "psi": "PSI"})
        st.markdown("**Features that changed most between the two periods**")
        _table(dr, {"KS statistic": f3, "PSI": f3})
