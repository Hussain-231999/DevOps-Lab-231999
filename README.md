# Flight Delay Prediction

Predicts whether a U.S. domestic flight will arrive 15 or more minutes late,
using only information known **before departure**. The project reproduces a
published XGBoost flight-delay paper, shows that its high accuracy depends on
post-departure data (data leakage), and deploys an honest pre-departure model
as a web application with a GitHub Actions CI/CD pipeline.

Live frontend: <https://hussain-231999.github.io/DevOps-Lab-231999/>

## Repository structure

```text
.
├── .github/workflows/
│   ├── ci.yml              # Build and validate on every push / pull request
│   └── cd.yml              # Deploy the frontend to GitHub Pages
├── backend/                # Flask prediction API
│   ├── app.py
│   └── requirements.txt
├── frontend/               # Angular web interface
│   ├── src/
│   ├── angular.json
│   └── package.json
├── ml/                     # Training, evaluation, model artifact, Tkinter app
│   └── README.md           # ML details and results
├── docs/papers/            # Base paper and related work (PDF)
├── examples/               # Early lab exercises
├── ME.md                   # Student details
├── NOVELTY.md              # Research gap, contribution, and results
└── README.md
```

## Run the application locally

Start the Flask API from the repository root:

```powershell
py -m pip install -r backend\requirements.txt
py backend\app.py
```

In a second terminal, start Angular:

```powershell
cd frontend
npm install
npm start
```

Open <http://localhost:4200/DevOps-Lab-231999/>. Every flight field is a
dropdown; airports and airlines are loaded from the trained model.
Use **Dataset insights** to explore 2015 delay rates by airline, airport, and
month. The dashboard reads a compact summary bundled with the frontend, so it
works on GitHub Pages even when the prediction API is offline.

### Run with Docker

With Docker Desktop running, open a terminal in the repository root and start
both services:

```powershell
docker compose up --build
```

Open <http://localhost:4200/DevOps-Lab-231999/>. The frontend calls the API at
<http://localhost:5000/>. Stop the services with `Ctrl+C`, or run
`docker compose down` in another terminal.

### API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/options` | Airlines and airports the model knows (for the dropdowns) |
| POST | `/predict` | Delay probability and prediction from the XGBoost model |

### Dataset insights

The insights dashboard summarizes the local BTS CSV into a small static JSON
file. To regenerate it after adding or replacing `ml/data/flights.csv`, run
`py ml\scripts\build_flight_stats.py` from the repository root. See
[ml/README.md](ml/README.md) for the calculation definitions.

## Research summary

Base paper: Surya Teja et al., *Flight Delay Prediction Using Machine Learning
Algorithm XGBoost*, JARDCS, 2019.

| | Base paper method | This project |
| --- | ---: | ---: |
| Uses data from after take-off | Yes | No |
| XGBoost R² (arrival delay) | 0.947 | 0.054 |
| XGBoost MAE (arrival delay) | 4.94 min | 20.30 min |
| Usable before departure | No | Yes |

The paper's high score depends on post-departure inputs such as
`DEPARTURE_DELAY`. With only pre-departure information, delay is much harder to
predict, and the deployed XGBoost classifier reaches ROC-AUC 0.709 (F1 0.414).
The contribution is improved validity, not higher raw accuracy. See
[NOVELTY.md](NOVELTY.md) for the full argument and results.

## Machine learning

The training data (`ml/data/flights.csv`, the 2015 BTS dataset) is large and
kept out of Git. See [ml/README.md](ml/README.md) for training, the base-paper
reproduction, and how to rerun every experiment.

## CI/CD

On every push or pull request targeting `main`, **CI**:

1. Installs Python dependencies.
2. Compiles the Python sources.
3. Validates the trained model artifact.
4. Installs Angular dependencies.
5. Builds the Angular production bundle.

After CI succeeds on `main`, **Deploy GitHub Pages** builds and publishes the
Angular bundle. GitHub Pages hosts only the frontend; the Flask API must run
locally or on a separate Python-capable server, so the live site shows an
"API offline" notice unless the backend is running.
