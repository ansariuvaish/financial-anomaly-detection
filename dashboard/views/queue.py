import pandas as pd
import streamlit as st

from core import store
from core.engine import suggest_threshold
from ui import TIER_COL, badge, callout, cards, header, section

LABELS = {"": "", "Confirmed fraud": "fraud", "False alarm": "false_alarm", "Unsure": "unsure"}
NAMES = {v: k for k, v in LABELS.items() if v}


def render():
    header("Review queue", "Analysts confirm or reject each flagged transaction. Those decisions measure the real precision of the alerts and tune the threshold.")
    batches = store.list_batches()
    if batches.empty:
        st.info("No batches yet. Score a file on Live Transaction Scoring and click Save to database.")
        return
    ids = list(batches["id"])
    default = st.session_state.get("last_batch", ids[0])
    bid = st.selectbox("Batch", ids, index=ids.index(default) if default in ids else 0,
                       format_func=lambda i: "#{}  {}  {}  ({} flagged){}".format(
                           i, batches.set_index("id").loc[i, "created_at"], batches.set_index("id").loc[i, "source"],
                           batches.set_index("id").loc[i, "n_flagged"], "  [demo]" if batches.set_index("id").loc[i, "is_demo"] else ""))
    d = store.batch_rows(bid)
    fl = d[d["status"] == "Flagged"]
    if (d["reviewer"] == "demo-simulated").any():
        callout("<b>Simulated reviews.</b> Some decisions in this batch were generated from the demo file's labels, not by a person.")
    done = fl[fl["decision"].notna()]
    pend = fl[fl["decision"].isna()]
    conf = done[done["decision"].isin(["fraud", "false_alarm"])]
    prec = (conf["decision"] == "fraud").mean() * 100 if len(conf) else None
    cards([("Flagged", f"{len(fl)}", "in this batch", "warn", "alert"), ("Reviewed", f"{len(done)}", f"{len(pend)} still pending", "primary", "check"),
           ("Confirmed fraud", f"{int((done['decision'] == 'fraud').sum())}", "by analysts", "bad", "bell"),
           ("Live precision", "-" if prec is None else f"{prec:.0f}%", "confirmed / (confirmed + false alarms)", "good", "target")])

    section("Pending alerts")
    if pend.empty:
        st.success("Nothing is waiting for review in this batch.")
    else:
        view = pend.head(25)[["txn_id", "amount", "tier", "utilization", "reasons"]].rename(
            columns={"txn_id": "Transaction", "amount": "Amount", "tier": "Tier", "utilization": "Utilization %", "reasons": "Why flagged"})
        view["Decision"], view["Note"] = "", ""
        edited = st.data_editor(
            view, hide_index=True, use_container_width=True, key=f"ed_{bid}_{len(done)}",
            disabled=["Transaction", "Amount", "Tier", "Utilization %", "Why flagged"],
            column_config={"Decision": st.column_config.SelectboxColumn("Decision", options=list(LABELS)[1:], required=False),
                           "Amount": st.column_config.NumberColumn(format="$%.2f"), "Utilization %": st.column_config.NumberColumn(format="%.0f%%")})
        r1, r2 = st.columns([1, 2])
        who = r1.text_input("Reviewer name", value=st.session_state.get("reviewer", "analyst"))
        st.session_state["reviewer"] = who
        if r2.button("Save decisions", type="primary"):
            rows = [dict(txn_id=r["Transaction"], decision=LABELS[r["Decision"]], reviewer=who, note=r["Note"])
                    for _, r in edited.iterrows() if r["Decision"]]
            if rows:
                store.add_reviews(bid, rows)
                st.rerun()
            else:
                st.warning("Choose a decision for at least one row first.")
        if d["true_label"].notna().any() and st.button("Simulate a reviewer from the demo labels"):
            store.add_reviews(bid, [dict(txn_id=r.txn_id, decision="fraud" if r.true_label == 1 else "false_alarm", reviewer="demo-simulated")
                                    for r in pend.itertuples()])
            st.rerun()
        st.caption("The simulated reviewer uses the labels in the demo file. It is for demonstration only, not a real analyst.")

    section("Learning from reviews")
    allr = store.reviewed_all()
    c1, c2 = st.columns([1, 2], gap="large")
    target = c1.slider("Target precision", 0.5, 0.99, 0.8, 0.01)
    s = suggest_threshold(allr, target)
    if not s["ok"]:
        c2.info(s["reason"])
    else:
        st.dataframe(s["table"].assign(precision=(s["table"]["precision"] * 100).round(1)).rename(
            columns={"multiple_of_threshold": "Cut-off (x current threshold)", "reviewed_alerts": "Reviewed alerts", "precision": "Precision %"}),
            hide_index=True, use_container_width=True)
        if s["multiple"] is None:
            c2.warning(s["reason"])
        elif s["multiple"] == 1:
            c2.success("The current threshold already reaches the target precision on reviewed alerts. No change suggested.")
        else:
            c2.success(f"Suggestion: raise the alert cut-off to {s['multiple']:g}x the current threshold to reach {target:.0%} precision on reviewed alerts.")
    callout("Reviewed alerts only tell us about transactions that were already flagged, so this can suggest raising the cut-off but cannot "
            "estimate missed frauds (recall). Treat it as advice for a human to approve, not an automatic change.", kind="info")
    if len(allr):
        st.download_button("Download reviewed labels (CSV)", allr.to_csv(index=False).encode(), "reviewed_labels.csv", "text/csv")
