import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.preprocessing import prepare_inference


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.art = joblib.load(os.getenv("MODEL_PATH", "models/rf_cicids2017.joblib"))
    app.state.art["model"].set_params(n_jobs=1)
    yield


app = FastAPI(title="CICIDS2017 Intrusion Detection", lifespan=lifespan)


class PredictRequest(BaseModel):
    flows: list[dict[str, float | None]] = Field(..., min_length=1, max_length=1000)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_run_id": request.app.state.art["run_id"]}


@app.post("/predict")
def predict(req: PredictRequest, request: Request):
    art = request.app.state.art
    df = pd.DataFrame(req.flows)
    df.columns = df.columns.str.strip()
    try:
        X, undefined = prepare_inference(df, art["features"])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    model = art["model"]
    proba = model.predict_proba(X)
    idx = proba.argmax(axis=1)
    return {"predictions": [
        {"label": str(model.classes_[i]),
         "is_attack": bool(model.classes_[i] != "BENIGN"),
         "confidence": float(proba[n, i]),
         "undefined_inputs": bool(undefined[n])}
        for n, i in enumerate(idx)
    ]}