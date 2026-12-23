"""Reproducible, leakage-aware direct multi-horizon demand forecasting."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

START = date(2024, 1, 1)
HORIZON = 28
TRAIN_END = 420
CAL_ORIGINS = list(range(420, 589, 28))[:-1]
TEST_ORIGINS = list(range(588, 701, 28))
N = 731
SERIES = {
    "coffee": {"label": "Coffee & tea", "store": "North market", "level": 132, "slope": .048, "promo": 43, "noise": 9, "phase": .4},
    "snacks": {"label": "Healthy snacks", "store": "Central market", "level": 88, "slope": .035, "promo": 32, "noise": 7, "phase": 2.2},
    "pantry": {"label": "Pantry staples", "store": "East market", "level": 181, "slope": .065, "promo": 48, "noise": 11, "phase": 4.1},
}
FEATURES = ["time", "weekly_sin", "weekly_cos", "annual_sin", "annual_cos",
            "promotion", "calendar_event", "mean7", "mean28", "weekday_lag", "horizon"]

def calendar_event(i: int) -> int:
    d = START + timedelta(days=i)
    return int((d.month, d.day) in {(1, 1), (7, 4), (11, 24), (11, 25), (12, 24), (12, 25)})

def make_series(key: str) -> dict:
    p = SERIES[key]
    rng = np.random.default_rng(2026 + list(SERIES).index(key))
    count = N + HORIZON
    indices = np.arange(count)
    promo = ((indices + 5 * list(SERIES).index(key)) % 19 < 3).astype(int)
    # The calendar is generated before outcomes. Future prices/promotions are
    # assumed known at the forecast origin, never inferred from future demand.
    event = np.array([calendar_event(int(i)) for i in indices])
    innovations = rng.normal(0, p["noise"], N)
    ar = np.zeros(N)
    for i in range(1, N):
        ar[i] = .47 * ar[i - 1] + innovations[i]
    t = indices[:N]
    values = (p["level"] + p["slope"] * t + 19*np.sin(2*np.pi*t/7 + p["phase"])
              + 13*np.sin(2*np.pi*t/365.25 + p["phase"]) + p["promo"]*promo[:N]
              + 21*event[:N] + ar)
    return {"id":key, "dates":[(START + timedelta(days=int(i))).isoformat() for i in indices],
            "units":np.maximum(0,np.rint(values)).astype(int), "promo":promo, "event":event}

def features(s: dict, origin: int, target: int, promotion: int | None = None) -> list[float]:
    if origin < 27 or target <= origin or target-origin > HORIZON or origin >= len(s["units"]):
        raise ValueError("origin needs 28 observed days; horizon must be 1..28")
    y = s["units"]
    h = target-origin
    lag = target - 7*((h+6)//7)
    # Every demand feature is observed no later than the origin.
    return [target/365.25, float(np.sin(2*np.pi*target/7)), float(np.cos(2*np.pi*target/7)),
            float(np.sin(2*np.pi*target/365.25)), float(np.cos(2*np.pi*target/365.25)),
            int(s["promo"][target] if promotion is None else promotion), int(s["event"][target]),
            float(np.mean(y[origin-6:origin+1])), float(np.mean(y[origin-27:origin+1])),
            float(y[lag]), h/HORIZON]

def naive(s: dict, origin: int, target: int) -> float:
    return float(s["units"][target - 7*((target-origin+6)//7)])

@dataclass
class Model:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, x) -> np.ndarray:
        return np.maximum(0, self.intercept + (np.asarray(x)-self.mean)/self.scale @ self.coef)

    def export(self) -> dict:
        return {"mean":self.mean.tolist(),"scale":self.scale.tolist(),
                "coef":self.coef.tolist(),"intercept":self.intercept}

def training_examples(s: dict, cutoff: int = TRAIN_END):
    x,y,targets = [],[],[]
    for o in range(27,cutoff):
        for t in range(o+1,min(o+HORIZON,cutoff)+1):
            x.append(features(s,o,t)); y.append(s["units"][t]); targets.append(t)
    return np.array(x),np.array(y),np.array(targets)

def fit(s: dict) -> Model:
    x,y,_ = training_examples(s)
    scaler = StandardScaler().fit(x)
    estimator = Ridge(alpha=12.0).fit(scaler.transform(x), y)
    return Model(scaler.mean_,scaler.scale_,estimator.coef_,float(estimator.intercept_))

def bucket(h: int) -> int:
    return 0 if h<=7 else 1 if h<=14 else 2

def calibrate(s: dict, model: Model) -> list[float]:
    errors = [[],[],[]]
    for o in CAL_ORIGINS:
        for h in range(1,HORIZON+1):
            t=o+h
            errors[bucket(h)].append(abs(float(s["units"][t])-float(model.predict(features(s,o,t)))))
    # Empirical held-out residual quantiles; temporal dependence means these
    # are indicative intervals, not a distribution-free coverage guarantee.
    return [float(np.quantile(e,.8,method="higher")) for e in errors]

def predict_row(s: dict, model: Model, widths: list[float], o: int, h: int, promotion: int|None=None) -> dict:
    t=o+h
    yhat=float(model.predict(features(s,o,t,promotion)))
    width=widths[bucket(h)]
    return {"date":s["dates"][t],"index":t,"horizon":h,"promo":int(s["promo"][t]),
            "event":int(s["event"][t]),"prediction":yhat,"baseline":naive(s,o,t),
            "lower":max(0,yhat-width),"upper":yhat+width,
            "actual":int(s["units"][t]) if t<len(s["units"]) else None}

def backtest(s: dict, model: Model, widths: list[float]) -> list[dict]:
    return [{"origin":s["dates"][o],"rows":[predict_row(s,model,widths,o,h)
            for h in range(1,HORIZON+1)]} for o in TEST_ORIGINS]

def metrics(rows: list[dict]) -> dict:
    a=np.array([r["actual"] for r in rows], dtype=float)
    p=np.array([r["prediction"] for r in rows]); b=np.array([r["baseline"] for r in rows])
    if len(a)==0 or np.any(~np.isfinite(a)):
        raise ValueError("metrics require actuals")
    ae=np.abs(a-p); be=np.abs(a-b); denominator=np.sum(np.abs(a))
    covered=np.array([r["lower"]<=r["actual"]<=r["upper"] for r in rows])
    return {"n":len(a), "mae":float(np.mean(ae)), "baseline_mae":float(np.mean(be)),
            "wape":float(ae.sum()/denominator) if denominator else None,
            "baseline_wape":float(be.sum()/denominator) if denominator else None,
            "coverage":float(np.mean(covered))}

def build(out: Path=Path(".")):
    output={"version":1,"horizon":HORIZON,"target_coverage":.8,"features":FEATURES,
            "splits":{"train_end":(START+timedelta(days=TRAIN_END)).isoformat(),
                      "calibration_end":(START+timedelta(days=588)).isoformat(),
                      "test_end":(START+timedelta(days=728)).isoformat()},
            "series":[]}
    all_rows=[]
    with (out/"synthetic_sales.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["series","date","units","promotion","calendar_event"])
        for key,p in SERIES.items():
            s=make_series(key); model=fit(s); widths=calibrate(s,model); folds=backtest(s,model,widths)
            rows=[r for fold in folds for r in fold["rows"]]
            all_rows += rows
            for i in range(N):
                w.writerow([key,s["dates"][i],int(s["units"][i]),int(s["promo"][i]),int(s["event"][i])])
            o=N-1
            output["series"].append({"id":key,"label":p["label"],"store":p["store"],
                "origin":o,"history":[{"index":i,"date":s["dates"][i],"units":int(s["units"][i])}
                for i in range(N-120,N)],"future":[predict_row(s,model,widths,o,h) for h in range(1,HORIZON+1)],
                "model":model.export(),"widths":widths,"metrics":metrics(rows),
                "folds":[{"origin":fold["origin"],"metrics":metrics(fold["rows"]),
                          "rows":fold["rows"]} for fold in folds]})
    output["aggregate"]=metrics(all_rows)
    (out/"forecast-data.js").write_text("globalThis.DEMANDCAST = "+json.dumps(output,separators=(",",":"),allow_nan=False)+";\n")
    (out/"evaluation.json").write_text(json.dumps({"aggregate":output["aggregate"],
        "series":[{"id":s["id"],"metrics":s["metrics"]} for s in output["series"]]},indent=2)+"\n")
    return output

if __name__=="__main__":
    data=build(Path(__file__).resolve().parent)
    print(json.dumps(data["aggregate"],indent=2))
