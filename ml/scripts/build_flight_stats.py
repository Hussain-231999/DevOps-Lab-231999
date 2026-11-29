import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT_DIR / "data" / "flights.csv"
OUTPUT_PATH = ROOT_DIR.parent / "frontend" / "src" / "flight-stats.json"
CHUNK_SIZE = 250_000
DELAY_THRESHOLD_MINUTES = 15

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


def _new_accumulator():
    return defaultdict(
        lambda: {
            "flights": 0,
            "delayed_flights": 0,
            "arrival_delay_sum": 0.0,
        }
    )


def _add_completed_flights(summary, rows, key_column):
    grouped = rows.groupby(key_column).agg(
        flights=("ARRIVAL_DELAY", "size"),
        delayed_flights=("is_delayed", "sum"),
        arrival_delay_sum=("ARRIVAL_DELAY", "sum"),
    )
    for key, values in grouped.iterrows():
        if pd.isna(key):
            continue
        accumulator = summary[str(key)]
        accumulator["flights"] += int(values["flights"])
        accumulator["delayed_flights"] += int(values["delayed_flights"])
        accumulator["arrival_delay_sum"] += float(values["arrival_delay_sum"])


def _rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _completed_stats(values):
    flights = values["flights"]
    return {
        "completed_flights": flights,
        "delayed_flights": values["delayed_flights"],
        "delay_rate": round(_rate(values["delayed_flights"], flights), 6),
        "avg_arrival_delay_minutes": round(
            _rate(values["arrival_delay_sum"], flights), 2
        ),
    }


def aggregate_csv(input_path, chunk_size=CHUNK_SIZE):
    airline_stats = _new_accumulator()
    airport_departures = _new_accumulator()
    airport_arrivals = _new_accumulator()
    monthly_stats = _new_accumulator()

    airline_totals = defaultdict(
        lambda: {"total_flights": 0, "canceled_flights": 0, "diverted_flights": 0}
    )
    total_flights = 0
    canceled_flights = 0
    diverted_flights = 0
    completed_flights = 0

    columns = [
        "MONTH",
        "AIRLINE",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
        "ARRIVAL_DELAY",
        "CANCELLED",
        "DIVERTED",
    ]
    for chunk in pd.read_csv(
        input_path,
        usecols=columns,
        dtype={
            "AIRLINE": "string",
            "ORIGIN_AIRPORT": "string",
            "DESTINATION_AIRPORT": "string",
        },
        chunksize=chunk_size,
    ):
        total_flights += len(chunk)
        canceled_flights += int(chunk["CANCELLED"].sum())
        diverted_flights += int(chunk["DIVERTED"].sum())

        airline_counts = chunk.groupby("AIRLINE").agg(
            total_flights=("AIRLINE", "size"),
            canceled_flights=("CANCELLED", "sum"),
            diverted_flights=("DIVERTED", "sum"),
        )
        for airline, values in airline_counts.iterrows():
            if pd.isna(airline):
                continue
            totals = airline_totals[str(airline)]
            totals["total_flights"] += int(values["total_flights"])
            totals["canceled_flights"] += int(values["canceled_flights"])
            totals["diverted_flights"] += int(values["diverted_flights"])

        completed = chunk[
            (chunk["CANCELLED"] == 0)
            & (chunk["DIVERTED"] == 0)
            & chunk["ARRIVAL_DELAY"].notna()
        ].copy()
        if completed.empty:
            continue

        completed["is_delayed"] = (
            completed["ARRIVAL_DELAY"] >= DELAY_THRESHOLD_MINUTES
        ).astype("uint8")
        completed_flights += len(completed)
        _add_completed_flights(airline_stats, completed, "AIRLINE")
        _add_completed_flights(monthly_stats, completed, "MONTH")

        for column, summary in (
            ("ORIGIN_AIRPORT", airport_departures),
            ("DESTINATION_AIRPORT", airport_arrivals),
        ):
            completed[column] = completed[column].str.strip().str.upper()
            valid_airport = completed[column].str.fullmatch(r"[A-Z]{3}", na=False)
            _add_completed_flights(summary, completed[valid_airport], column)

    airlines = []
    for code, values in airline_totals.items():
        stats = _completed_stats(airline_stats[code])
        airlines.append(
            {
                "code": code,
                "name": AIRLINE_NAMES.get(code, code),
                "total_flights": values["total_flights"],
                "canceled_flights": values["canceled_flights"],
                "diverted_flights": values["diverted_flights"],
                "cancellation_rate": round(
                    _rate(values["canceled_flights"], values["total_flights"]), 6
                ),
                **stats,
            }
        )

    airports = []
    for code in sorted(set(airport_departures) | set(airport_arrivals)):
        departure = airport_departures[code]
        arrival = airport_arrivals[code]
        departure_stats = _completed_stats(departure)
        arrival_stats = _completed_stats(arrival)
        airports.append(
            {
                "code": code,
                "departure_flights": departure_stats["completed_flights"],
                "departure_delayed_flights": departure_stats["delayed_flights"],
                "departure_delay_rate": departure_stats["delay_rate"],
                "departure_avg_arrival_delay_minutes": departure_stats[
                    "avg_arrival_delay_minutes"
                ],
                "arrival_flights": arrival_stats["completed_flights"],
                "arrival_delayed_flights": arrival_stats["delayed_flights"],
                "arrival_delay_rate": arrival_stats["delay_rate"],
                "arrival_avg_arrival_delay_minutes": arrival_stats[
                    "avg_arrival_delay_minutes"
                ],
            }
        )

    months = []
    for month in sorted(monthly_stats):
        months.append({"month": int(month), **_completed_stats(monthly_stats[month])})

    summary = {
        "data_year": 2015,
        "source": "U.S. Department of Transportation, Bureau of Transportation Statistics",
        "delay_threshold_minutes": DELAY_THRESHOLD_MINUTES,
        "definitions": {
            "completed_flight": (
                "Not canceled or diverted, with a recorded arrival delay."
            ),
            "delay_rate": (
                "Completed flights arriving at least 15 minutes after schedule, "
                "divided by completed flights."
            ),
            "airport_delay_rate": (
                "The share of completed flights associated with this departure "
                "or arrival airport that arrived at least 15 minutes late."
            ),
        },
        "overview": {
            "total_flights": total_flights,
            "completed_flights": completed_flights,
            "delayed_flights": sum(
                values["delayed_flights"] for values in airline_stats.values()
            ),
            "canceled_flights": canceled_flights,
            "diverted_flights": diverted_flights,
            "delay_rate": round(
                _rate(
                    sum(
                        values["delayed_flights"]
                        for values in airline_stats.values()
                    ),
                    completed_flights,
                ),
                6,
            ),
            "cancellation_rate": round(
                _rate(canceled_flights, total_flights), 6
            ),
            "avg_arrival_delay_minutes": round(
                _rate(
                    sum(
                        values["arrival_delay_sum"]
                        for values in airline_stats.values()
                    ),
                    completed_flights,
                ),
                2,
            ),
        },
        "airlines": sorted(
            airlines, key=lambda airline: airline["total_flights"], reverse=True
        ),
        "airports": airports,
        "monthly": months,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Build compact dashboard statistics from the BTS flights CSV."
    )
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    summary = aggregate_csv(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {summary['overview']['total_flights']:,} flight records "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
