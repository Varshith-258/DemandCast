# DemandCast

**Retail demand forecasting and rolling-origin model evaluation** — a reproducible portfolio project combining Python machine learning, time-series feature engineering, and browser-side inference.

[Open the interactive demo](https://varshith-258.github.io/DemandCast/)

## Problem

A retailer needs daily unit-demand estimates for the next 28 days, wants to compare promotion scenarios, and needs an honest baseline and uncertainty estimates. DemandCast builds a direct multi-horizon ridge regression model and evaluates it against a seasonal-naive forecast, using only information available on the forecast origin.

## Architecture

```text
Seeded synthetic transaction-level aggregates
       ↓
Daily series + assumed-known promotion/calendar features
       ↓
Chronological training → standardization → ridge regression
       ↓
Separate rolling calibration → horizon-bucket residual widths
       ↓
Held-out rolling-origin evaluation → model + metrics export
       ↓
JavaScript inference → scenario dashboard → forecast CSV
```

The original synthetic CSV contains **2,193 daily observations** across three fictional product categories, generated from weekly and annual seasonality, trend, scheduled promotions, calendar events and autocorrelated noise. No private, scraped, or customer data is used.

## Results

The checked-in evaluation is fully reproducible; metrics are based on the held-out synthetic test period, not production data.

| Metric | Ridge | Weekly seasonal naive |
| --- | ---: | ---: |
| MAE (units) | 8.52 | 20.26 |
| WAPE | 4.88% | 11.59% |
| Empirical interval coverage | 85.71% | N/A |

420 test predictions across three series (five disjoint 28-day forecasts per series). Relative WAPE reduction: approximately 58%. There is no claim these results generalize to real retail demand.

### Preventing temporal leakage

- Model training uses only outcomes through Feb 24, 2025 (index 420); the scaler is fitted on the training examples.
- Calibration uses six disjoint 28-day blocks after training, through index 588. The forecast width is the upper empirical 80th percentile of absolute errors in three horizon buckets.
- Testing begins at origin 588 with five disjoint 28-day forecast blocks per series (indices 589–728).
- At each origin, the target-time calendar and promotion schedule are assumed known. Rolling demand and weekday lags use observations **at or before** that origin. Evaluation does not tune hyperparameters, and no model refit occurs after training.
- WAPE is summed absolute error divided by summed actual demand. MAE is mean absolute error. Coverage is the fraction of actual values between lower and upper bounds.
- A promotion counterfactual changes only the promotion feature; it does not estimate a causal effect. Intervals are empirical estimates, not formal guarantees (time-series residuals are dependent).

## Run locally

Python 3.10+, Node.js 18+ for parity tests.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python forecast.py
python -m unittest -v
python -m http.server 8080
```

Open http://localhost:8080. Select a product, promotion scenario, and forecast horizon. Download the resulting CSV. The static demo executes the exported ridge model in JavaScript (no backend, paid API, or credentials). The historical metrics are fixed test results, not recalculated for hypothetical scenarios.

## Source map

| File | Purpose |
| --- | --- |
| `forecast.py` | Seeded data creation, feature engineering, training, calibration and evaluation |
| `synthetic_sales.csv` | Reproducible fictional daily observations |
| `forecast-data.js` | Exported coefficients, forecast rows, history and test-fold metrics |
| `evaluation.json` | Machine-readable held-out results |
| `model.js` | Pure JavaScript inference |
| `index.html`, `style.css`, `app.js` | Responsive interactive dashboard and CSV export |
| `test_forecast.py`, `test_model.cjs` | Unit, leakage, split, metrics, and cross-runtime parity tests |

## Scope and next steps

This is an AI-assisted portfolio implementation for learning and demonstration. It is not a production replenishment system. The synthetic process is intentionally predictable; no stockouts, changing prices, external events, or distribution shifts are modeled. Future work: hierarchical pooling, prediction-interval recalibration, nested chronological tuning and genuine external validation with a properly licensed dataset.

Designed to run on free GitHub Pages; all inference is performed locally in the browser.
