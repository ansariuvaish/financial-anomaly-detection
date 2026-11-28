import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------ theme
COL = dict(bg="#0B1220", side="#111827", card="#172033", line="#243049", text="#F8FAFC",
           muted="#94A3B8", primary="#38BDF8", good="#10B981", warn="#F59E0B", bad="#EF4444")
TONES = {"primary": (COL["primary"], "rgba(56,189,248,.14)"), "good": (COL["good"], "rgba(16,185,129,.14)"),
         "warn": (COL["warn"], "rgba(245,158,11,.14)"), "bad": (COL["bad"], "rgba(239,68,68,.14)"),
         "muted": (COL["muted"], "rgba(148,163,184,.14)")}
# one fixed colour per detector, reused in every chart
DET = {"PCA recon. error": "#38BDF8", "Gaussian Mixture": "#10B981", "LOF": "#F59E0B",
       "Mahalanobis": "#A78BFA", "Isolation Forest": "#F472B6", "One-Class SVM": "#FB923C",
       "Z-score": "#94A3B8", "IQR": "#E2E8F0"}


def _svg(inner, size=18):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{inner}</svg>')


ICONS = {
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "trend": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "bell": '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
    "x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "scale": '<line x1="12" x2="12" y1="3" y2="21"/><path d="M5 7h14"/><path d="m5 7-3 8a4 4 0 0 0 6 0z"/><path d="m19 7-3 8a4 4 0 0 0 6 0z"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 12 10 5 10-5"/><path d="m2 17 10 5 10-5"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
.stApp, .stApp [data-testid="stMarkdownContainer"], .stApp label, .stApp button, .stApp input, .stApp textarea
  {font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', sans-serif;}
.block-container {padding-top:1.6rem; padding-bottom:3rem; max-width:1400px;}

/* sidebar */
[data-testid="stSidebar"] {border-right:1px solid #243049;}
.brand {display:flex; align-items:center; gap:10px; font-size:1.3rem; font-weight:700; color:#F8FAFC;}
.brand .logo {display:inline-flex; width:34px; height:34px; border-radius:9px; align-items:center; justify-content:center;
  background:rgba(56,189,248,.15); color:#38BDF8;}
.brand small {display:block; font-size:.74rem; font-weight:400; color:#94A3B8; margin-top:1px;}
.status {display:flex; align-items:center; gap:8px; margin:14px 0 6px; font-size:.82rem; color:#94A3B8;}
.status i {width:8px; height:8px; border-radius:50%; background:#10B981; box-shadow:0 0 0 3px rgba(16,185,129,.18);}
.navlabel {font-size:.8rem; color:#94A3B8; margin:18px 0 4px; font-weight:500;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:2px;}
[data-testid="stSidebar"] label[data-baseweb="radio"] {padding:9px 12px; border-radius:9px; width:100%; margin:0;}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {display:none;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {background:rgba(148,163,184,.10);}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {background:rgba(56,189,248,.14);}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {color:#38BDF8; font-weight:600;}
.sidenote {font-size:.76rem; color:#7C8AA5; line-height:1.55; margin-top:22px; padding-top:14px; border-top:1px solid #243049;}

/* page header */
.phead {padding-bottom:14px; margin-bottom:22px; border-bottom:1px solid #243049;}
.ptitle {font-size:2.35rem; font-weight:700; letter-spacing:-.02em; line-height:1.15; margin:0; color:#F8FAFC;}
.psub {color:#94A3B8; font-size:1rem; margin:8px 0 0; max-width:900px;}
.sec {font-size:1.2rem; font-weight:600; margin:2rem 0 .7rem; color:#F8FAFC;}
.sec.first {margin-top:.2rem;}
.hint {color:#94A3B8; font-size:.86rem; line-height:1.55; margin-top:2px;}

/* KPI cards */
.kpi {background:#172033; border:1px solid #243049; border-radius:12px; padding:16px 18px 15px;
  box-shadow:inset 3px 0 0 var(--ac); min-height:176px;}
.kh {display:flex; justify-content:space-between; align-items:center;}
.kl {color:#94A3B8; font-size:.86rem; font-weight:500;}
.ki {display:inline-flex; width:32px; height:32px; border-radius:9px; align-items:center; justify-content:center;}
.kv {font-size:1.95rem; font-weight:700; line-height:1.2; margin-top:10px; color:#F8FAFC; font-variant-numeric:tabular-nums;}
.ks {font-size:.8rem; color:#94A3B8; margin-top:3px;}

/* callouts */
.callout {background:#172033; border:1px solid #243049; border-left:4px solid #F59E0B; border-radius:10px;
  padding:12px 16px; color:#CBD5E1; font-size:.88rem; line-height:1.55; margin:6px 0 14px;}
.callout.info {border-left-color:#38BDF8;}
.callout b {color:#F8FAFC;}

/* leaderboard table */
table.lb {width:100%; border-collapse:separate; border-spacing:0; font-size:.92rem; background:#172033;
  border:1px solid #243049; border-radius:12px; overflow:hidden; font-variant-numeric:tabular-nums;}
table.lb th {text-align:left; color:#94A3B8; font-weight:500; font-size:.8rem; padding:13px 14px;
  background:#131C2E; border-bottom:1px solid #243049;}
table.lb td {padding:14px; border-bottom:1px solid #1E2A42; color:#E2E8F0;}
table.lb tr:last-child td {border-bottom:none;}
table.lb td b {white-space:nowrap;}
table.lb th, table.lb td {border-left:none; border-right:none;}
table.lb td:nth-child(2) {white-space:nowrap;}
table.lb tr.top td {background:rgba(56,189,248,.08);}
table.lb tr.top td:first-child {box-shadow:inset 3px 0 0 #38BDF8;}
.badge {padding:3px 10px; border-radius:999px; font-size:.74rem; font-weight:600; border:1px solid; white-space:nowrap;}
.ml {color:#38BDF8; border-color:rgba(56,189,248,.45); background:rgba(56,189,248,.10);}
.st {color:#CBD5E1; border-color:#3B4A66; background:rgba(148,163,184,.10);}
.best {color:#10B981; border-color:rgba(16,185,129,.5); background:rgba(16,185,129,.12); margin-left:8px;}
.bw {display:inline-block; width:110px; height:7px; background:#243049; border-radius:4px; margin-right:10px;
  overflow:hidden; vertical-align:middle;}
.bar {display:block; height:100%; background:linear-gradient(90deg,#38BDF8,#10B981);}
.dim {color:#4F5D78;} .ci {color:#7C8AA5; font-size:.78rem; margin-left:6px;}
.dot {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:9px; vertical-align:middle;}

/* confusion-matrix legend */
.term {display:flex; gap:12px; align-items:flex-start; padding:11px 0; border-bottom:1px solid #1E2A42;}
.term:last-child {border-bottom:none;}
.term .sw {width:12px; height:12px; border-radius:3px; margin-top:5px; flex:none;}
.term b {color:#F8FAFC; font-size:.95rem;} .term span {display:block; color:#94A3B8; font-size:.85rem; line-height:1.5;}
.term em {font-style:normal; color:#F8FAFC; font-weight:600; float:right; font-variant-numeric:tabular-nums;}

/* streamlit containers */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .ctl) {}
div[data-testid="stExpander"] {border:1px solid #243049; border-radius:12px; background:#172033; margin-bottom:10px;}
div[data-testid="stExpander"] summary {padding:14px 18px;}
div[data-testid="stExpander"] summary p {font-weight:600; font-size:1.02rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def kpi(label, value, sub="", tone="primary", icon="database"):
    fg, bg = TONES[tone]
    return (f'<div class="kpi" style="--ac:{fg}"><div class="kh"><span class="kl">{label}</span>'
            f'<span class="ki" style="color:{fg};background:{bg}">{_svg(ICONS[icon])}</span></div>'
            f'<div class="kv">{value}</div><div class="ks">{sub}</div></div>')


def cards(items):
    cols = st.columns(len(items), gap="medium")
    for col, it in zip(cols, items):
        col.markdown(kpi(*it), unsafe_allow_html=True)


def header(title, sub):
    st.markdown(f'<div class="phead"><div class="ptitle">{title}</div><div class="psub">{sub}</div></div>',
                unsafe_allow_html=True)


def section(text, first=False):
    st.markdown(f'<div class="sec{" first" if first else ""}">{text}</div>', unsafe_allow_html=True)


def callout(html, kind="warn"):
    st.markdown(f'<div class="callout {"info" if kind == "info" else ""}">{html}</div>', unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=60, b=10), font=dict(color="#CBD5E1", size=13),
                      title=dict(font=dict(size=17, color="#F8FAFC"), x=0, xanchor="left"),
                      legend=dict(orientation="h", y=-0.18, font=dict(size=12)),
                      hoverlabel=dict(bgcolor="#172033", bordercolor="#243049", font_color="#F8FAFC"))
    fig.update_xaxes(gridcolor="#223049", zerolinecolor="#223049")
    fig.update_yaxes(gridcolor="#223049", zerolinecolor="#223049")
    return fig



TIER_COL = {"Critical": "#EF4444", "High": "#F59E0B", "Medium": "#38BDF8", "Low": "#10B981"}


def badge(text, col):
    return f"<span class='badge' style='color:{col};border-color:{col};background:{col}22'>{text}</span>"
