import csv
import tempfile
import unittest
from pathlib import Path

from ml.scripts.build_flight_stats import aggregate_csv


class BuildFlightStatsTests(unittest.TestCase):
    def test_aggregates_completed_flights_and_excludes_invalid_airport_ids(self):
        rows = [
            ["1", "AA", "JFK", "LAX", "20", "0", "0"],
            ["1", "AA", "JFK", "LAX", "-5", "0", "0"],
            ["1", "AA", "JFK", "LAX", "", "1", "0"],
            ["2", "WN", "12345", "SFO", "30", "0", "0"],
            ["2", "WN", "SFO", "JFK", "40", "0", "1"],
            ["2", "WN", "SFO", "JFK", "15", "0", "0"],
        ]
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "flights.csv"
            with input_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "MONTH",
                        "AIRLINE",
                        "ORIGIN_AIRPORT",
                        "DESTINATION_AIRPORT",
                        "ARRIVAL_DELAY",
                        "CANCELLED",
                        "DIVERTED",
                    ]
                )
                writer.writerows(rows)

            summary = aggregate_csv(input_path, chunk_size=2)

        self.assertEqual(summary["overview"]["total_flights"], 6)
        self.assertEqual(summary["overview"]["completed_flights"], 4)
        self.assertEqual(summary["overview"]["delayed_flights"], 3)
        self.assertEqual(summary["overview"]["canceled_flights"], 1)
        self.assertEqual(summary["overview"]["diverted_flights"], 1)
        self.assertAlmostEqual(summary["overview"]["delay_rate"], 0.75)
        self.assertEqual(
            [airport["code"] for airport in summary["airports"]],
            ["JFK", "LAX", "SFO"],
        )
        self.assertEqual(summary["airlines"][0]["completed_flights"], 2)
        self.assertEqual(
            sum(month["completed_flights"] for month in summary["monthly"]), 4
        )


if __name__ == "__main__":
    unittest.main()
