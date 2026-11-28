"""REST API for scoring and review.   Run from the dashboard folder:   uvicorn api.main:app --reload
Set ANOMALY_API_KEY to require an X-API-Key header on every request."""
from __future__ import annotations

import io
import os
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from core import load_bundle, store
from core.engine import DEFAULT_POLICY, analyse, suggest_threshold, summarize, validate_frame

app = FastAPI(title="Anomaly Lens API", version="1.0",
              description="Score credit-card transactions with three anomaly detectors, get reasons and recommended actions.")
RULES = {"primary": "Primary detector (PCA)", "consensus": "Consensus (at least 2 of 3)"}
PUBLIC = ["txn_id", "amount", "utilization", "votes", "status", "tier", "action", "reasons", "score_pca", "score_gmm", "score_lof"]


def auth(x_api_key: str | None = Header(default=None)):
    key = os.environ.get("ANOMALY_API_KEY")
    if key and x_api_key != key:
        raise HTTPException(401, "Missing or wrong X-API-Key header")


class ScoreRequest(BaseModel):
    transactions: list[dict] = Field(..., min_length=1, max_length=10_000, description="Rows with V1..V28 and Amount (txn_id optional)")
    rule: Literal["primary", "consensus"] = "primary"
    save: bool = False
    source: str = "api"


class ReviewIn(BaseModel):
    batch_id: int
    txn_id: str
    decision: Literal["fraud", "false_alarm", "unsure"]
    reviewer: str = "analyst"
    note: str = ""


def _score(raw: pd.DataFrame, rule: str, save: bool, source: str):
    b = load_bundle()
    err = validate_frame(raw, list(b["feature_names"]))
    if err:
        raise HTTPException(422, err)
    out = analyse(raw, b, {**DEFAULT_POLICY, "rule": rule})
    res = {"rule": RULES[rule], "summary": summarize(out)}
    if save:
        res["batch_id"] = store.save_batch(out, source, rule)
    res["results"] = out[PUBLIC].replace({np.nan: None}).round(4).to_dict("records")
    return res


@app.get("/health")
def health():
    return {"status": "ok", "detectors": ["PCA recon. error", "Gaussian Mixture", "LOF"]}


@app.post("/v1/score", dependencies=[Depends(auth)])
def score(req: ScoreRequest):
    return _score(pd.DataFrame(req.transactions), req.rule, req.save, req.source)


@app.post("/v1/score-file", dependencies=[Depends(auth)])
async def score_file(file: UploadFile = File(...), rule: Literal["primary", "consensus"] = "primary", save: bool = True):
    try:
        raw = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(422, "The file could not be read as a CSV")
    return _score(raw, rule, save, file.filename or "upload")


@app.get("/v1/batches", dependencies=[Depends(auth)])
def batches():
    return store.list_batches().to_dict("records")


@app.get("/v1/batches/{batch_id}/flagged", dependencies=[Depends(auth)])
def flagged(batch_id: int, limit: int = Query(100, le=1000)):
    d = store.batch_rows(batch_id)
    if d.empty:
        raise HTTPException(404, "Batch not found")
    d = d[d["status"] == "Flagged"].head(limit)
    return d[PUBLIC + ["decision"]].replace({np.nan: None}).round(4).to_dict("records")


@app.get("/v1/queue", dependencies=[Depends(auth)])
def queue(batch_id: int, limit: int = Query(50, le=500)):
    d = store.batch_rows(batch_id)
    d = d[(d["status"] == "Flagged") & d["decision"].isna()].head(limit)
    return d[PUBLIC].replace({np.nan: None}).round(4).to_dict("records")


@app.post("/v1/reviews", dependencies=[Depends(auth)])
def review(r: ReviewIn):
    try:
        store.add_reviews(r.batch_id, [r.model_dump()])
    except KeyError as e:
        raise HTTPException(404, str(e))
    return {"ok": True}


@app.get("/v1/threshold-suggestion", dependencies=[Depends(auth)])
def suggestion(target_precision: float = Query(0.8, ge=0.5, le=0.99)):
    s = suggest_threshold(store.reviewed_all(), target_precision)
    return {"ok": s["ok"], "multiple_of_current_threshold": s.get("multiple"), "message": s.get("reason", ""),
            "table": s["table"].to_dict("records")}
