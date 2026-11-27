# Research novelty

## Base paper

K.P. Surya Teja, Vigneswara Reddy, and Shaik Subhani, "Flight Delay Prediction
Using Machine Learning Algorithm XGBoost," *Journal of Advanced Research in
Dynamical & Control Systems*, Vol. 11, No. 5. ISSN 1943-023X.
([PDF](docs/papers/base-paper-xgboost-flight-delay.pdf))

The paper predicts arrival delay on the 2015 U.S. Bureau of Transportation
Statistics flight dataset with Linear Regression and XGBoost, using 19 flight
variables, an 80/20 train/test split, and mean absolute error (MAE).

## Research gap

1. **Data leakage.** Several of the paper's 19 inputs are only known after the
   flight has left: `DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`,
   `WHEELS_OFF`, `AIR_TIME`, and `ARRIVAL_TIME`. A model given how late a plane
   departed can easily "predict" that it will arrive late, so the setup cannot
   be used before departure, when a prediction is actually useful.
2. **Small, unverifiable evaluation.** The paper reports training on 570
   samples (456 train, 114 test) and publishes no numerical results, so its
   performance cannot be checked or compared.

## Contribution

A leakage-aware evaluation and a deployable pre-departure model:

- **Reproduce the paper's method** on about one million flights from the same
  dataset (a 20% sample of each file chunk).
- **Measure the leakage** by re-running the identical experiment with only
  pre-departure inputs: same rows, same split, same models, same metrics.
- **Test engineered pre-departure features:** scheduled departure hour,
  peak-hour and red-eye flags, scheduled speed, and route.
- **Deploy the honest model** as a Flask API and Angular web app, built and
  published by a GitHub Actions CI/CD pipeline.

## Results

### Regression: reproduction and leakage test

Predicting `ARRIVAL_DELAY` in minutes, with the same rows and the same 80/20
split for every row (from
[`ml/models/base_paper_results.json`](ml/models/base_paper_results.json)):

| Experiment | Model | MAE (min) | RMSE (min) | R² |
| --- | --- | ---: | ---: | ---: |
| Base paper method (with leakage) | Linear Regression | 2.71 | 4.96 | 0.984 |
| Base paper method (with leakage) | XGBoost | 4.94 | 9.00 | 0.947 |
| Strict pre-departure | Linear Regression | 20.87 | 38.71 | 0.025 |
| Strict pre-departure | XGBoost | 20.30 | 38.13 | 0.054 |
| Strict pre-departure + engineered features | Linear Regression | 20.93 | 38.74 | 0.023 |
| Strict pre-departure + engineered features | XGBoost | 20.32 | 38.18 | 0.051 |

### Classification: deployed model

Predicting whether a flight arrives 15 or more minutes late, using only
pre-departure inputs (`ml/scripts/train_model.py`):

| Model | ROC-AUC | F1-score |
| --- | ---: | ---: |
| Logistic Regression (baseline) | 0.641 | 0.363 |
| **XGBoost (deployed)** | **0.709** | **0.414** |

These classification metrics are a different task from the regression results
and are not compared with MAE or R².

## Findings

1. **Leakage is confirmed.** Removing the post-departure inputs drops XGBoost
   R² from 0.947 to 0.054 and raises MAE from 4.94 to 20.30 minutes. Almost all
   of the paper's apparent accuracy comes from information that does not exist
   before take-off.
2. **Engineered features do not help.** XGBoost R² moves from 0.054 to 0.051.
   Hour, speed, and route can already be derived from columns the model has,
   and the high-cardinality route encoding adds sparse columns without new
   signal. This is reported as a negative result.
3. **An honest model still has value.** The pre-departure XGBoost classifier
   ranks delayed flights clearly better than chance (ROC-AUC 0.709) and better
   than the Logistic Regression baseline.

## How this improves on the base paper

| | Base paper | This project |
| --- | --- | --- |
| Uses post-departure data | Yes | No |
| Usable before departure | No | Yes |
| Evaluation size | 570 flights | ~1 million flights |
| Published, reproducible results | No | Yes (script + JSON) |
| Deployed | No | Web app with CI/CD |

The contribution is **improved validity, not higher raw accuracy**. The base
paper's high scores are not achievable in a real pre-departure setting; this
project measures that gap and delivers a model that works with the information
actually available.

## Limitations

- The paper does not publish its exact preprocessing or results, so the
  reproduction follows its described method rather than matching its numbers.
- Pre-departure schedule data alone explains little of the variation in delay
  minutes (R² ≈ 0.05). Better pre-departure signals, such as weather forecasts,
  airport congestion, or historical delay rates per route and airline, are
  future work.

## Implementation

- [`ml/scripts/reproduce_base_paper.py`](ml/scripts/reproduce_base_paper.py):
  reproduction, leakage test, and engineered-feature comparison.
- [`ml/scripts/train_model.py`](ml/scripts/train_model.py): deployed
  pre-departure classifier.
- [`backend/app.py`](backend/app.py) and [`frontend/`](frontend/): the deployed
  application.
