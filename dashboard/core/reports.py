"""Excel and PDF reports for a scored batch. Only columns kept in the database are needed."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

import pandas as pd

from .engine import PLAYBOOK

NAVY = "0B1F4B"
NOTES = ["The anomaly score is the detector's raw output. It is not a fraud probability.",
         "Utilization is the score as a percentage of the validation-chosen threshold.",
         "Tiers and actions follow an example playbook, not a validated bank policy."]
SHOW = {"txn_id": "Transaction", "amount": "Amount", "utilization": "Utilization %", "votes": "Agree",
        "tier": "Tier", "action": "Recommended action", "reasons": "Top reasons"}


def _meta(summary: dict) -> list[tuple[str, str]]:
    m = [("Source", summary.get("source", "")), ("Created", summary.get("created") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
         ("Detection rule", summary.get("rule_label", "")), ("Transactions scored", f"{summary['rows']:,}"),
         ("Flagged", str(summary["flagged"])), ("Critical", str(summary["critical"])), ("High", str(summary["high"])),
         ("Medium (watch)", str(summary["medium"]))]
    if summary.get("is_demo"):
        m.append(("Data", "Demo sample with extra fraud (about 1.5%). Not a real-world rate."))
    return m


def make_excel(out: pd.DataFrame, summary: dict, max_rows: int = 5000) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill
    buf = BytesIO()
    flagged = out[out["status"] == "Flagged"]
    actions = pd.DataFrame([(t, int((out["tier"] == t).sum()), a, w) for t, (a, w) in PLAYBOOK.items()],
                           columns=["Tier", "Transactions", "Recommended action", "Response time (example)"])
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(_meta(summary) + [("", "")] + [("Note", n) for n in NOTES], columns=["Item", "Value"]).to_excel(xw, sheet_name="Summary", index=False)
        actions.to_excel(xw, sheet_name="Actions", index=False)
        flagged.drop(columns=["row_no"], errors="ignore").to_excel(xw, sheet_name="Flagged", index=False)
        out.head(max_rows).drop(columns=["row_no"], errors="ignore").to_excel(xw, sheet_name=f"Top {max_rows} scores", index=False)
        for ws in xw.book.worksheets:
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor=NAVY)
            ws.freeze_panes = "A2"
            for col in ws.columns:
                w = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 70)
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    c.alignment = Alignment(vertical="top", wrap_text=False)
    return buf.getvalue()


def make_pdf(out: pd.DataFrame, summary: dict, top_n: int = 25) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, textColor=colors.HexColor("#" + NAVY), alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#" + NAVY))
    sm = ParagraphStyle("sm", parent=ss["BodyText"], fontSize=8, leading=10)
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=14 * mm, rightMargin=14 * mm, topMargin=12 * mm, bottomMargin=12 * mm,
                            title="Fraud review report", author="Anomaly Lens")
    st = []
    st += [Paragraph("Fraud review report", h1)]
    meta = Table([[k, v] for k, v in _meta(summary)], colWidths=[45 * mm, 200 * mm])
    meta.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), colors.grey),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    st += [meta, Spacer(1, 6), Paragraph("Recommended actions", h2)]
    rows = [["Tier", "Transactions", "Recommended action", "Response time (example)"]] + \
           [[t, str(int((out["tier"] == t).sum())), a, w] for t, (a, w) in PLAYBOOK.items()]
    t1 = Table(rows, colWidths=[28 * mm, 30 * mm, 130 * mm, 55 * mm])
    t1.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey)]))
    st += [t1, Spacer(1, 8), Paragraph(f"Top {top_n} flagged transactions", h2)]
    f = out[out["status"] == "Flagged"].head(top_n)
    if f.empty:
        st.append(Paragraph("No transactions were flagged.", ss["BodyText"]))
    else:
        data = [[SHOW[c] for c in SHOW]]
        for _, r in f.iterrows():
            data.append([r["txn_id"], f"${r['amount']:,.2f}", f"{r['utilization']:,.0f}%", f"{int(r['votes'])}/3", r["tier"],
                         Paragraph(r["action"], sm), Paragraph(r["reasons"], sm)])
        t2 = Table(data, colWidths=[24 * mm, 20 * mm, 22 * mm, 22 * mm, 17 * mm, 62 * mm, 84 * mm], repeatRows=1)
        t2.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                ("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6FB")])]))
        st.append(t2)
    st += [Spacer(1, 8)] + [Paragraph("• " + n, sm) for n in NOTES]
    doc.build(st)
    return buf.getvalue()
