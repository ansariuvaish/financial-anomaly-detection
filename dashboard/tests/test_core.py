import os, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["ANOMALY_DB"] = str(Path(__file__).resolve().parent / "test.db")
from fastapi.testclient import TestClient
from core import load_bundle, store
from core.engine import analyse, validate_frame, summarize, drift_report, suggest_threshold
from core.reports import make_excel, make_pdf
from api.main import app

BASE = Path(__file__).resolve().parent.parent
RAW = pd.read_csv(BASE / "data" / "demo_transactions.csv")
B = load_bundle()


@pytest.fixture(autouse=True)
def clean():
    p = Path(os.environ["ANOMALY_DB"]); p.unlink(missing_ok=True); yield; p.unlink(missing_ok=True)


def test_pca_score_matches_notebook_maths():
    out = analyse(RAW, B).sort_values("row_no")
    Z = B["scaler"].transform(RAW[B["feature_names"]].assign(Amount=np.log1p(RAW["Amount"])))
    pca = B["models"]["PCA recon. error"]
    assert np.allclose(out["score_pca"], ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(1))


def test_tiers_actions_and_consensus():
    p = analyse(RAW, B, {"rule": "primary"}); c = analyse(RAW, B, {"rule": "consensus"})
    assert set(p["tier"]) <= {"Critical", "High", "Medium", "Low"}
    assert (c[c["status"] == "Flagged"]["votes"] >= 2).all()
    assert (p[p["tier"] == "Low"]["reasons"] == "").all() and (p[p["tier"] != "Low"]["reasons"] != "").all()


def test_validation_messages():
    need = list(B["feature_names"])
    assert validate_frame(RAW, need) is None
    assert "Missing" in validate_frame(RAW.drop(columns=["V3"]), need)
    assert "negative" in validate_frame(RAW.assign(Amount=-1), need)


def test_store_review_and_suggestion():
    out = analyse(RAW, B); bid = store.save_batch(out, "t", "primary", True)
    f = out[out["status"] == "Flagged"].head(3)
    store.add_reviews(bid, [dict(txn_id=r.txn_id, decision="fraud") for r in f.itertuples()])
    assert len(store.reviewed_all()) == 3
    assert store.batch_rows(bid)["decision"].notna().sum() == 3
    assert suggest_threshold(store.reviewed_all())["ok"] is False
    with pytest.raises(KeyError):
        store.add_reviews(bid, [dict(txn_id="nope", decision="fraud")])


def test_reports_open():
    out = analyse(RAW, B); s = {**summarize(out), "source": "t", "rule_label": "PCA"}
    assert make_pdf(out, s)[:4] == b"%PDF" and make_excel(out, s)[:2] == b"PK"


def test_drift_runs():
    assert drift_report(RAW, B)[0]


def test_api_flow(monkeypatch):
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    rows = RAW.head(300).to_dict("records")
    r = c.post("/v1/score", json={"transactions": rows, "save": True}).json()
    assert r["summary"]["rows"] == 300 and "batch_id" in r
    bid = r["batch_id"]; q = c.get("/v1/queue", params={"batch_id": bid}).json()
    if q:
        assert c.post("/v1/reviews", json={"batch_id": bid, "txn_id": q[0]["txn_id"], "decision": "false_alarm"}).json()["ok"]
    assert c.post("/v1/score", json={"transactions": [{"V1": 1}]}).status_code == 422
    assert c.get("/v1/threshold-suggestion").json()["ok"] in (True, False)
    monkeypatch.setenv("ANOMALY_API_KEY", "k")
    assert c.get("/v1/batches").status_code == 401 and c.get("/v1/batches", headers={"X-API-Key": "k"}).status_code == 200
    csv = RAW.head(50).to_csv(index=False).encode()
    assert c.post("/v1/score-file", files={"file": ("a.csv", csv, "text/csv")}, headers={"X-API-Key": "k"}).status_code == 200
