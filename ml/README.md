# Machine learning

Training, evaluation, and local interfaces for the flight-delay model. For the
full application (Flask API, Angular frontend, CI/CD), see the
[root README](../README.md). For the research argument, see
[NOVELTY.md](../NOVELTY.md).

All commands below run from this `ml/` folder:

```powershell
cd ml
py -m pip install -r requirements.txt
```

## Folder layout

```text
ml/
├── app/app.py                      # Tkinter desktop interface
├── data/flights.csv                # 2015 BTS dataset (local only, git-ignored)
├── models/
│   ├── flight_delay_models.pkl     # Trained pre-departure classifier
│   └── base_paper_results.json     # Base-paper reproduction results
├── scripts/
│   ├── build_flight_stats.py     # Builds the frontend's compact insights data
│   ├── train_model.py              # Trains the deployed classifier
│   ├── reproduce_base_paper.py     # Reproduces the base paper + novelty comparison
│   └── run_model.py                # Command-line prediction
└── requirements.txt
```

## Dataset insights

The Angular **Dataset insights** view uses the checked-in
`frontend/src/flight-stats.json` summary, so it is available without the Flask
API and does not send the 2015 CSV to browsers. Regenerate the summary from the
local `data/flights.csv` with:

```powershell
py scripts/build_flight_stats.py
```

The script reads the CSV in chunks. Delay rates count completed flights
(not canceled or diverted) arriving at least 15 minutes late; cancellation
rates use all records. Airport rates describe late arrivals grouped by the
flight's departure or arrival airport. The dashboard labels these as historical
associations, not current predictions or causal effects.

## Base paper

*Flight Delay Prediction Using Machine Learning Algorithm XGBoost*
([PDF](../docs/papers/base-paper-xgboost-flight-delay.pdf)). It uses the public
2015 U.S. domestic flight dataset from the Bureau of Transportation Statistics,
applies preprocessing and an 80/20 split, and compares XGBoost with linear
regression for predicting arrival delay.

`data/flights.csv` is the same 2015 dataset. The paper reports a processed
dataset with 19 features, while the source file has 31 columns, so the
reproduction documents its feature selection, target, filtering, and split
instead of claiming an exact numerical match.

## Reproduce the base paper and evaluate the novelty

```powershell
py scripts/reproduce_base_paper.py
```

This predicts continuous `ARRIVAL_DELAY` with Linear Regression and XGBoost on
an 80/20 split, using three feature sets on the same rows and the same split:

1. **Paper-aligned operational:** the paper's 19 predictors, including
   post-departure values such as `DEPARTURE_DELAY`.
2. **Strict pre-departure:** only values known before departure.
3. **Strict pre-departure + engineered features:** adds scheduled departure
   hour, peak-hour and red-eye flags, scheduled speed, and route.

Results are written to `models/base_paper_results.json`. Use
`--sample-frac 0.01` for a quick test run.

| Experiment | Model | MAE | RMSE | R2 |
| --- | --- | ---: | ---: | ---: |
| Paper-aligned operational | Linear Regression | 2.7081 | 4.9604 | 0.9840 |
| Paper-aligned operational | XGBoost | 4.9379 | 8.9955 | 0.9473 |
| Strict pre-departure | Linear Regression | 20.8741 | 38.7079 | 0.0248 |
| Strict pre-departure | XGBoost | 20.2981 | 38.1269 | 0.0539 |
| Strict pre-departure + engineered features | Linear Regression | 20.9305 | 38.7412 | 0.0232 |
| Strict pre-departure + engineered features | XGBoost | 20.3246 | 38.1767 | 0.0514 |

- The large gap between the operational and strict rows shows that
  post-departure variables, especially `DEPARTURE_DELAY`, make the paper's task
  much easier. The strict rows are the fair, deployable comparison.
- The engineered features did not improve the strict regression (XGBoost R2
  0.0539 → 0.0514). Most of that information is already in
  `SCHEDULED_DEPARTURE`, `DISTANCE`, `SCHEDULED_TIME`, and the airport columns,
  and the high-cardinality `ROUTE` encoding adds sparse columns without new
  signal. This is reported as a negative result.

## Train the deployed classifier

```powershell
py scripts/train_model.py
```

Trains a strict pre-departure classifier that predicts whether a flight arrives
15 or more minutes late. It excludes `DEPARTURE_DELAY` and every other
post-departure variable, and compares Logistic Regression (baseline) with
XGBoost:

| Model | ROC-AUC | F1-score |
| --- | ---: | ---: |
| Logistic Regression (baseline) | 0.641 | 0.363 |
| XGBoost | 0.709 | 0.414 |

The artifact `models/flight_delay_models.pkl` contains the fitted
preprocessing pipeline, both models, their decision thresholds, and feature
metadata. The Flask API serves the XGBoost model only. These classification
metrics are a different task from the regression results above and should not
be compared with MAE or R2.

## Local prediction tools

Command line (prompts for flight details, prints probability and prediction):

```powershell
py scripts/run_model.py
```

Tkinter desktop interface (choose each flight detail from a dropdown, then
click **Predict delay**):

```powershell
py app/app.py
```
