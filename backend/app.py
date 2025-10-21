# backend/app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib, time, json, os
from statistics import mean

app = FastAPI(title="Sentiment API", version="1.0")

# CORS (ileride React'tan istek atabilmek için)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # güvenlik için prod'da domainini yaz
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "backend/models/tfidf_lr.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model not found. Train it with backend/train_tfidf.py first.")
model = joblib.load(MODEL_PATH)

# basit metrik deposu (son N isteği tutalım)
HISTORY_N = 200
_latencies = []
_req_sizes = []
_res_sizes = []

class PredictIn(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok", "model": "tfidf_lr"}

@app.post("/predict")
def predict(inp: PredictIn):
    t0 = time.perf_counter()
    pred = model.predict([inp.text])[0]
    proba = getattr(model, "predict_proba", None)
    score = float(proba([inp.text])[0][1]) if proba else None
    latency_ms = (time.perf_counter() - t0) * 1000

    res = {
        "label": "positive" if int(pred) == 1 else "negative",
        "score": score,
        "latency_ms": round(latency_ms, 2),
        "req_size": len(inp.text.encode("utf-8")),
    }
    res_str = json.dumps(res)
    res["res_size"] = len(res_str.encode("utf-8"))

    # metrikleri sakla (son N)
    _latencies.append(res["latency_ms"])
    _req_sizes.append(res["req_size"])
    _res_sizes.append(res["res_size"])
    if len(_latencies) > HISTORY_N:
        _latencies.pop(0); _req_sizes.pop(0); _res_sizes.pop(0)

    return res

def _percentile(values, p):
    if not values: return None
    arr = sorted(values)
    k = int(round((p/100.0)*(len(arr)-1)))
    return arr[k]

@app.get("/metrics")
def metrics():
    if not _latencies:
        return {"count": 0}
    return {
        "count": len(_latencies),
        "latency_ms": {
            "avg": round(mean(_latencies), 2),
            "p50": _percentile(_latencies, 50),
            "p95": _percentile(_latencies, 95),
        },
        "req_size": {
            "avg": round(mean(_req_sizes), 2),
        },
        "res_size": {
            "avg": round(mean(_res_sizes), 2),
        },
    }
