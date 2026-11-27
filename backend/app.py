import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        str(ROOT_DIR / "ml" / "models" / "flight_delay_models.pkl"),
    )
)

app = Flask(__name__)
CORS(app)


def load_artifact():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


ARTIFACT = load_artifact()
EXPERIMENT = ARTIFACT["experiments"]["Strict Pre-Departure"]
# XGBoost is the best-performing model (ROC-AUC 0.709 vs 0.641 for the
# Logistic Regression baseline), so it is the only model the API serves.
MODEL_NAME = "XGBoost Optimized"
MODEL_INFO = EXPERIMENT["models"][MODEL_NAME]

# Carrier names for the 14 airlines in the 2015 BTS dataset.
AIRLINE_NAMES = {
    "AA": "American Airlines",
    "AS": "Alaska Airlines",
    "B6": "JetBlue Airways",
    "DL": "Delta Air Lines",
    "EV": "ExpressJet Airlines",
    "F9": "Frontier Airlines",
    "HA": "Hawaiian Airlines",
    "MQ": "Envoy Air (American Eagle)",
    "NK": "Spirit Airlines",
    "OO": "SkyWest Airlines",
    "UA": "United Airlines",
    "US": "US Airways",
    "VX": "Virgin America",
    "WN": "Southwest Airlines",
}


def known_categories(column):
    encoder = (
        EXPERIMENT["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    )
    index = EXPERIMENT["categorical_columns"].index(column)
    return sorted(str(value) for value in encoder.categories_[index])


def build_options():
    # October 2015 rows use numeric airport IDs instead of IATA codes;
    # only the three-letter codes are meaningful to users.
    airports = sorted(
        set(known_categories("ORIGIN_AIRPORT"))
        | set(known_categories("DESTINATION_AIRPORT"))
    )
    return {
        "airlines": [
            {"code": code, "name": AIRLINE_NAMES.get(code, code)}
            for code in known_categories("AIRLINE")
        ],
        "airports": [code for code in airports if code.isalpha()],
    }


OPTIONS = build_options()


def build_features(payload):
    required = [
        "MONTH",
        "DAY",
        "DAY_OF_WEEK",
        "AIRLINE",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
        "SCHEDULED_TIME",
        "DISTANCE",
        "SCHEDULED_DEPARTURE_HOUR",
    ]
    missing = [field for field in required if field not in payload]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")

    hour = int(payload["SCHEDULED_DEPARTURE_HOUR"])
    scheduled_time = max(int(payload["SCHEDULED_TIME"]), 1)
    distance = int(payload["DISTANCE"])
    origin = str(payload["ORIGIN_AIRPORT"]).strip().upper()
    destination = str(payload["DESTINATION_AIRPORT"]).strip().upper()

    if not 1 <= int(payload["MONTH"]) <= 12:
        raise ValueError("MONTH must be between 1 and 12")
    if not 1 <= int(payload["DAY"]) <= 31:
        raise ValueError("DAY must be between 1 and 31")
    if not 1 <= int(payload["DAY_OF_WEEK"]) <= 7:
        raise ValueError("DAY_OF_WEEK must be between 1 and 7")
    if not 0 <= hour <= 23:
        raise ValueError("SCHEDULED_DEPARTURE_HOUR must be between 0 and 23")
    if not origin or not destination:
        raise ValueError("Airport codes cannot be empty")
    if distance <= 0:
        raise ValueError("DISTANCE must be greater than zero")

    values = {
        "MONTH": int(payload["MONTH"]),
        "DAY": int(payload["DAY"]),
        "DAY_OF_WEEK": int(payload["DAY_OF_WEEK"]),
        "AIRLINE": str(payload["AIRLINE"]).strip().upper(),
        "ORIGIN_AIRPORT": origin,
        "DESTINATION_AIRPORT": destination,
        "SCHEDULED_TIME": scheduled_time,
        "DISTANCE": distance,
        "SCHEDULED_DEPARTURE_HOUR": hour,
        "IS_PEAK_HOURS": int(hour in [6, 7, 8, 16, 17, 18, 19, 20]),
        "IS_RED_EYE": int(hour in [23, 0, 1, 2, 3, 4]),
        "SCHEDULED_SPEED": distance / scheduled_time,
        "ROUTE": f"{origin}_{destination}",
    }
    return pd.DataFrame(
        [{column: values[column] for column in EXPERIMENT["feature_columns"]}]
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/options")
def options():
    return jsonify(OPTIONS)


@app.post("/predict")
def predict():
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")

        input_data = build_features(payload)
        processed_data = EXPERIMENT["preprocessor"].transform(input_data)
        probability = float(
            MODEL_INFO["model"].predict_proba(processed_data)[:, 1][0]
        )
        delayed = probability >= MODEL_INFO["threshold"]
        return jsonify(
            {
                "prediction": "Delayed" if delayed else "Not delayed",
                "delay_probability": probability,
                "model": "XGBoost",
                "threshold": float(MODEL_INFO["threshold"]),
            }
        )
    except (TypeError, ValueError, KeyError) as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
