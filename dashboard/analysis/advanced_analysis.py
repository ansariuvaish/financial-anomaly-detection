"""Advanced analysis on the FULL credit-card dataset (run in Colab or locally; the dataset is not in the repo).

    python analysis/advanced_analysis.py --csv /path/to/creditcard.csv

Creates   data/advanced_results.json   (cost curves, consensus vs PCA, significance tests, supervised baselines, time-based test)
          models/reference_sample.npy  (training sample used by the dashboard's drift check)
It reuses the fitted models and thresholds in models/bundle.joblib, rebuilds the notebook's stratified 70/30 split from --seed
and checks that PCA test AUPRC matches the notebook (0.671). If the check fails, do not trust the numbers: fix --seed first."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, precision_recall_curve, roc_auc_score as AUC
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import load_bundle  # noqa: E402
from core.engine import ACTIVE, SHORT, psi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--boot", type=int, default=1000, help="bootstrap draws")
ap.add_argument("--lof-fit-rows", type=int, default=20000, help="normal rows used to fit LOF (the notebook used 20,000)")
ap.add_argument("--expected-pca-auprc", type=float, default=0.671)
ap.add_argument("--skip-check", action="store_true", help="only for code testing: skips the AUPRC reproduction check")
ap.add_argument("--skip-supervised", action="store_true")
ap.add_argument("--skip-time", action="store_true")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
B = load_bundle()
FEATS = list(B["feature_names"])


def scaled(df, scaler):
    X = df[FEATS].astype(float).copy()
    X["Amount"] = np.log1p(X["Amount"])
    return scaler.transform(X)


def scores_from(models, Z):
    pca = models["PCA recon. error"]
    return {"PCA recon. error": ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(1),
            "Gaussian Mixture": -models["Gaussian Mixture"].score_samples(Z), "LOF": -models["LOF"].score_samples(Z)}


def consensus(sc, thr):
    return np.median(np.vstack([sc[n] / thr[n] for n in ACTIVE]), axis=0)  # >= 1 means at least 2 of 3 detectors agree


def op(score, y, thr):
    f = score >= thr
    tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
    fn = int(((~f) & (y == 1)).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, alerts=tp + fp, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12),
                auprc=float(AP(y, score)), roc_auc=float(AUC(y, score)))


def best_f1_threshold(score, y):
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f))])


# ------------------------------------------------------------------ data and the notebook's split
df = pd.read_csv(a.csv).drop_duplicates().reset_index(drop=True)
y_all = df["Class"].to_numpy()
tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y_all, random_state=a.seed)
tr, te = df.iloc[tr_idx], df.iloc[te_idx]
Zte, yte, amt = scaled(te, B["scaler"]), te["Class"].to_numpy(), te["Amount"].to_numpy()
sc = scores_from(B["models"], Zte)
thr = {n: B["thresholds"][n] for n in ACTIVE}
cons = consensus(sc, thr)
got = float(AP(yte, sc["PCA recon. error"]))
check = dict(expected_pca_auprc=a.expected_pca_auprc, got=round(got, 4), ok=bool(abs(got - a.expected_pca_auprc) <= 0.005), skipped=a.skip_check)
print(f"Split check: PCA test AUPRC {got:.4f} (expected {a.expected_pca_auprc})  ->  {'OK' if check['ok'] else 'MISMATCH'}")
if not check["ok"] and not a.skip_check:
    sys.exit("The rebuilt split does not match the notebook. Try another --seed (or check the dedupe step) before using these results.")

res = dict(meta=dict(created=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), seed=a.seed, rows=len(df), n_test=len(te),
                     n_test_fraud=int(yte.sum()), bootstrap_draws=a.boot, check=check))

# ------------------------------------------------------------------ 3 and 1: detectors and consensus at the validation-chosen thresholds
res["detectors"] = {n: op(sc[n], yte, thr[n]) for n in ACTIVE}
res["consensus"] = {**op(cons, yte, 1.0), "rule": "at least 2 of 3 detectors over their thresholds"}

# ------------------------------------------------------------------ 7: paired bootstrap on AUPRC
pairs = {"PCA vs Gaussian Mixture": (sc["PCA recon. error"], sc["Gaussian Mixture"]), "PCA vs LOF": (sc["PCA recon. error"], sc["LOF"]),
         "Consensus vs PCA": (cons, sc["PCA recon. error"])}
diffs = {k: [] for k in pairs}
n = len(yte)
for _ in range(a.boot):
    i = rng.integers(0, n, n)
    if yte[i].sum() == 0:
        continue
    for k, (s1, s2) in pairs.items():
        diffs[k].append(AP(yte[i], s1[i]) - AP(yte[i], s2[i]))
res["bootstrap"] = [dict(pair=k, mean_diff=float(np.mean(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                         p_first_better=float(np.mean(np.array(v) > 0))) for k, v in diffs.items()]

# ------------------------------------------------------------------ 2: cost curves (top-N alerts, with the money at stake)
grid = np.unique(np.r_[10:400:5, 400:1001:25]).astype(int)
total_amt = float(amt[yte == 1].sum())
curves = {}
for name, s in {"PCA": sc["PCA recon. error"], "Consensus": cons}.items():
    o = np.argsort(-s)
    cy, ca = np.cumsum(yte[o]), np.cumsum((yte * amt)[o])
    curves[name] = dict(n=grid.tolist(), tp=cy[grid - 1].astype(int).tolist(), caught=np.round(ca[grid - 1], 2).tolist())
res["cost"] = dict(n_fraud=int(yte.sum()), total_fraud_amount=round(total_amt, 2), curves=curves)

# ------------------------------------------------------------------ reference sample for the dashboard's drift check
Ztr = scaled(tr, B["scaler"])
np.save(ROOT / "models" / "reference_sample.npy", Ztr[rng.choice(len(Ztr), min(5000, len(Ztr)), replace=False)].astype("float32"))

# ------------------------------------------------------------------ 5: supervised baselines (use fraud labels; the detectors do not)
if not a.skip_supervised:
    ytr = tr["Class"].to_numpy()
    fit_i, val_i = train_test_split(np.arange(len(tr)), test_size=0.25, stratify=ytr, random_state=a.seed)
    sup = {}
    for name, m in {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
                    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=a.seed)}.items():
        m.fit(Ztr[fit_i], ytr[fit_i])
        t = best_f1_threshold(m.predict_proba(Ztr[val_i])[:, 1], ytr[val_i])
        sup[name] = op(m.predict_proba(Zte)[:, 1], yte, t)
        print("supervised", name, round(sup[name]["auprc"], 3))
    res["supervised"] = sup

# ------------------------------------------------------------------ 6: time-based evaluation (train on the earlier 70%, test on the later 30%)
if not a.skip_time and "Time" in df.columns:
    d = df.sort_values("Time").reset_index(drop=True)
    cut = int(len(d) * 0.7)
    early, late = d.iloc[:cut], d.iloc[cut:]
    k_fit = int(len(early) * 0.75)
    fit_p, val_p = early.iloc[:k_fit], early.iloc[k_fit:]
    from sklearn.preprocessing import StandardScaler
    X0 = fit_p[fit_p["Class"] == 0][FEATS].astype(float).copy(); X0["Amount"] = np.log1p(X0["Amount"])
    scl = StandardScaler().fit(X0)
    Zn = scl.transform(X0)
    models = {k: clone(B["models"][k]) for k in ACTIVE}
    models["PCA recon. error"].fit(Zn)
    models["Gaussian Mixture"].fit(Zn)
    models["LOF"].fit(Zn[rng.choice(len(Zn), min(a.lof_fit_rows, len(Zn)), replace=False)])
    Zv, yv = scaled(val_p, scl), val_p["Class"].to_numpy()
    Zl, yl = scaled(late, scl), late["Class"].to_numpy()
    sv, sl = scores_from(models, Zv), scores_from(models, Zl)
    tt = {k: best_f1_threshold(sv[k], yv) if yv.sum() else float(np.quantile(sv[k], 0.999)) for k in ACTIVE}
    tb = dict(train_rows=len(early), test_rows=len(late), test_frauds=int(yl.sum()), val_frauds=int(yv.sum()),
              detectors={k: op(sl[k], yl, tt[k]) for k in ACTIVE}, consensus={**op(consensus(sl, tt), yl, 1.0)})
    Zfit_all = scl.transform(early[FEATS].astype(float).assign(Amount=lambda x: np.log1p(x["Amount"])))
    dr = [dict(feature=f, ks=float(ks_2samp(Zfit_all[:, j], Zl[:, j]).statistic), psi=psi(Zfit_all[:, j], Zl[:, j])) for j, f in enumerate(FEATS)]
    tb["drift_top"] = sorted(dr, key=lambda r: -r["ks"])[:8]
    res["time_based"] = tb
    print("time-based PCA AUPRC", round(tb["detectors"]["PCA recon. error"]["auprc"], 3))

out = ROOT / "data" / "advanced_results.json"
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
