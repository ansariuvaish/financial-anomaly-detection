"""Scoring, explanations, consensus and the action policy. No Streamlit imports, so the API can reuse it."""
from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE = ["PCA recon. error", "Gaussian Mixture", "LOF"]  # the three best detectors by test AUPRC
SHORT = {"PCA recon. error": "pca", "Gaussian Mixture": "gmm", "LOF": "lof"}
PRIMARY = "PCA recon. error"

DEFAULT_POLICY = dict(rule="primary", medium_pct=50.0, critical_mult=3.0, large_amount=1000.0)
# Example playbook. Real response times and actions are set by a bank's risk and compliance teams.
PLAYBOOK = {
    "Critical": ("Hold the transaction and contact the customer", "Immediately"),
    "High": ("Step-up verification (OTP) and send to the analyst queue", "Same day"),
    "Medium": ("Allow, log it and watch the customer's next transactions", "No action"),
    "Low": ("Allow", "None"),
}
TIER_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
SCORE_COLS = ["score_pca", "score_gmm", "score_lof", "util_pca", "util_gmm", "util_lof"]
OUT_COLS = (["txn_id", "row_no", "amount"] + SCORE_COLS +
            ["votes", "consensus_util", "utilization", "status", "tier", "action", "reasons", "amount_z", "true_label"])


def validate_frame(raw: pd.DataFrame, need: list[str], max_rows: int = 100_000) -> str | None:
    """Return an error message, or None when the frame is fine to score."""
    if len(raw) == 0:
        return "The file has no rows."
    miss = [c for c in need if c not in raw.columns]
    if miss:
        return f"Missing required columns: {miss[:6]}{' ...' if len(miss) > 6 else ''}"
    if not all(pd.api.types.is_numeric_dtype(raw[c]) for c in need):
        return "All required columns must be numeric. Remove text values and try again."
    if raw[need].isnull().any().any():
        return "The data has missing values in the required columns."
    if (raw["Amount"] < 0).any():
        return "Amount must be non-negative."
    if len(raw) > max_rows:
        return f"Please send at most {max_rows:,} rows."
    return None


def _prepare(raw: pd.DataFrame, b: dict) -> np.ndarray:
    X = raw[b["feature_names"]].astype(float).copy()
    X["Amount"] = np.log1p(X["Amount"])
    return b["scaler"].transform(X)


def _pca_error(Z: np.ndarray, b: dict) -> np.ndarray:
    pca = b["models"][PRIMARY]
    return (Z - pca.inverse_transform(pca.transform(Z))) ** 2  # per-feature squared reconstruction error


def model_scores(Z: np.ndarray, b: dict, err: np.ndarray | None = None) -> dict:
    m = b["models"]
    err = _pca_error(Z, b) if err is None else err
    return {"PCA recon. error": err.sum(axis=1),
            "Gaussian Mixture": -m["Gaussian Mixture"].score_samples(Z),
            "LOF": -m["LOF"].score_samples(Z)}


def _reasons(Z, err, idx, names, top=3):
    share = err[idx] / np.maximum(err[idx].sum(axis=1, keepdims=True), 1e-12)
    order = np.argsort(-err[idx], axis=1)[:, :top]
    out = []
    for r, (cols, i) in enumerate(zip(order, idx)):
        out.append("; ".join(f"{names[j]} {Z[i, j]:+.1f} sd ({share[r, j] * 100:.0f}%)" for j in cols))
    return out


def analyse(raw: pd.DataFrame, b: dict, policy: dict | None = None) -> pd.DataFrame:
    """Score every row with the three detectors, add consensus, reasons, tier and action."""
    p = {**DEFAULT_POLICY, **(policy or {})}
    names = list(b["feature_names"])
    Z = _prepare(raw, b)
    err = _pca_error(Z, b)
    sc, thr = model_scores(Z, b, err), b["thresholds"]

    ids = raw["txn_id"].astype(str) if "txn_id" in raw.columns else pd.Series([f"TXN-{i:05d}" for i in range(1, len(raw) + 1)])
    if ids.duplicated().any():
        ids = pd.Series([f"TXN-{i:05d}" for i in range(1, len(raw) + 1)])
    out = pd.DataFrame({"txn_id": ids.to_numpy(), "row_no": np.arange(1, len(raw) + 1), "amount": raw["Amount"].to_numpy()})
    for n in ACTIVE:
        k = SHORT[n]
        out[f"score_{k}"] = sc[n]
        out[f"util_{k}"] = sc[n] / thr[n] * 100
    util = out[[f"util_{SHORT[n]}" for n in ACTIVE]].to_numpy()
    out["votes"] = (util >= 100).sum(axis=1)
    out["consensus_util"] = np.median(util, axis=1)  # median >= 100 means at least 2 of 3 detectors agree
    out["utilization"] = out["util_pca"] if p["rule"] == "primary" else out["consensus_util"]
    flagged = (out["utilization"] >= 100).to_numpy()
    critical = flagged & ((out["votes"].to_numpy() == 3) | (out["utilization"].to_numpy() >= p["critical_mult"] * 100)
                          | (out["amount"].to_numpy() >= p["large_amount"]))
    out["status"] = np.where(flagged, "Flagged", "Not flagged")
    out["tier"] = np.select([critical, flagged, out["utilization"].to_numpy() >= p["medium_pct"]],
                            ["Critical", "High", "Medium"], "Low")
    out["action"] = out["tier"].map(lambda t: PLAYBOOK[t][0])
    out["reasons"] = ""
    idx = np.flatnonzero(out["tier"].to_numpy() != "Low")
    if len(idx):
        out.loc[idx, "reasons"] = _reasons(Z, err, idx, names)
    out["amount_z"] = Z[:, names.index("Amount")]
    out["true_label"] = raw["Class"].to_numpy() if "Class" in raw.columns else np.nan
    out["_rank"] = out["tier"].map(TIER_RANK)
    out = out.sort_values(["_rank", "utilization"], ascending=[True, False]).drop(columns="_rank").reset_index(drop=True)
    return out[OUT_COLS]


def summarize(out: pd.DataFrame) -> dict:
    c = out["tier"].value_counts()
    return dict(rows=len(out), flagged=int((out["status"] == "Flagged").sum()), critical=int(c.get("Critical", 0)),
                high=int(c.get("High", 0)), medium=int(c.get("Medium", 0)), low=int(c.get("Low", 0)))


# ------------------------------------------------------------------ drift (data shift between training data and a new file)
def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(new, edges)[0] / len(new)
    a, c = np.clip(a, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - a) * np.log(c / a)).sum())


def drift_report(raw: pd.DataFrame, b: dict, reference: np.ndarray | None = None):
    """Mean shift (in training standard deviations) per feature; adds KS and PSI when a reference sample exists."""
    Z, names, n = _prepare(raw, b), list(b["feature_names"]), len(raw)
    d = pd.DataFrame({"feature": names, "mean_shift_sd": Z.mean(axis=0)})
    d["shifted"] = (d["mean_shift_sd"].abs() >= 0.25) & (d["mean_shift_sd"].abs() * np.sqrt(n) >= 4)
    method = "mean shift"
    if reference is not None and reference.shape[1] == Z.shape[1]:
        from scipy.stats import ks_2samp
        d["ks"] = [ks_2samp(reference[:, j], Z[:, j]).statistic for j in range(Z.shape[1])]
        d["psi"] = [psi(reference[:, j], Z[:, j]) for j in range(Z.shape[1])]
        d["shifted"] = d["shifted"] | (d["psi"] >= 0.25)
        method = "mean shift, KS and PSI"
    d = d.assign(_a=d["mean_shift_sd"].abs()).sort_values("_a", ascending=False).drop(columns="_a").reset_index(drop=True)
    if n < 200:
        status = "Too few rows to judge (need 200 or more)"
    else:
        k = int(d["shifted"].sum())
        status = "Stable" if k == 0 else f"{k} feature{'s' if k > 1 else ''} shifted"
    return status, d, method


# ------------------------------------------------------------------ feedback: reviewed labels -> threshold suggestion
def suggest_threshold(rev: pd.DataFrame, target_precision: float = 0.8, min_reviewed: int = 30) -> dict:
    """rev needs columns utilization (percent of threshold) and decision (fraud or false_alarm)."""
    r = rev[rev["decision"].isin(["fraud", "false_alarm"])]
    if len(r) < min_reviewed:
        return dict(ok=False, reason=f"Need at least {min_reviewed} reviewed alerts; there are {len(r)}.", table=pd.DataFrame())
    fraud = (r["decision"] == "fraud").to_numpy()
    u = r["utilization"].to_numpy()
    rows = []
    for m in [1, 1.5, 2, 3, 4, 6, 8, 12]:
        k = u >= m * 100
        if k.sum():
            rows.append(dict(multiple_of_threshold=m, reviewed_alerts=int(k.sum()), precision=float(fraud[k].mean())))
    tab = pd.DataFrame(rows)
    good = tab[(tab["precision"] >= target_precision) & (tab["reviewed_alerts"] >= max(10, min_reviewed // 3))]
    if good.empty:
        return dict(ok=True, multiple=None, table=tab, reason="No cut-off reaches the target precision with enough reviewed alerts.")
    return dict(ok=True, multiple=float(good.iloc[0]["multiple_of_threshold"]), table=tab, reason="")
