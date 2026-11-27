# Research novelty

## Research gap

The base paper predicts flight delay using operational flight variables,
including information such as `DEPARTURE_DELAY` that is only known after a
flight has started. This can produce strong benchmark scores but is not
strictly suitable for pre-departure prediction.

## Proposed contribution

This project introduces a leakage-aware evaluation framework that separates:

- **Operational baseline:** follows the base-paper-style setup and measures
  performance when operational variables are available.
- **Strict pre-departure model:** uses only information available before
  departure. This is the model that is deployed.

The gap between the two shows how much post-departure information inflates
performance.

The proposed improvement also evaluates engineered pre-departure features such
as route, scheduled speed, peak-hour, and red-eye indicators.

## Evaluation plan

The comparison uses the same dataset, target, train/test split, and metrics
where possible:

1. Reproduce the base-paper operational model.
2. Train the strict pre-departure model.
3. Compare basic features with the engineered pre-departure features.
4. Report accuracy, precision, recall, F1-score, MAE, RMSE, or R² only where
   the task and model type are comparable.

## Results

Regression on `ARRIVAL_DELAY`, same rows and same 80/20 split for every row
(from [`ml/models/base_paper_results.json`](../ml/models/base_paper_results.json)):

| Experiment | Model | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Base paper (operational, leaky) | Linear Regression | 2.71 | 4.96 | 0.984 |
| Base paper (operational, leaky) | XGBoost | 4.94 | 9.00 | 0.947 |
| Strict pre-departure, basic features | Linear Regression | 20.87 | 38.71 | 0.025 |
| Strict pre-departure, basic features | XGBoost | 20.30 | 38.13 | 0.054 |
| Strict pre-departure + engineered features | Linear Regression | 20.93 | 38.74 | 0.023 |
| Strict pre-departure + engineered features | XGBoost | 20.32 | 38.18 | 0.051 |

Findings:

1. **Leakage is confirmed.** Removing post-departure variables drops R² from
   0.98 to about 0.05. Almost all of the base paper's apparent performance
   comes from information that is unavailable before departure.
2. **The engineered features do not improve the strict model.** The
   difference (R² 0.054 vs 0.051) is negligible and slightly negative, because
   hour, speed, and route are largely derivable from columns the model already
   has. This is reported as a negative result rather than hidden.

## Current conclusion

The current results show that post-departure information produces much higher
scores than strict pre-departure information. Therefore, the contribution is
not a claim of higher raw accuracy. It is a claim of improved practical
validity, transparent leakage detection, and a deployable pre-departure
prediction workflow.

The implementation is available in
[`ml/scripts/train_model.py`](../ml/scripts/train_model.py) and
[`ml/scripts/reproduce_base_paper.py`](../ml/scripts/reproduce_base_paper.py).
