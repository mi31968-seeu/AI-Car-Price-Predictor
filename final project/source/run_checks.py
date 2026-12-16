"""Write a transparent Week 4 normal/boundary/exception test matrix."""
import csv
from pathlib import Path
import pandas as pd
from app import FEATURES, TRAIN_FILE, build_model, estimate

ROOT = Path(__file__).resolve().parent
train = pd.read_csv(TRAIN_FILE)
model = build_model().fit(train[FEATURES], train["price_eur"])
valid = {
    "brand": "BMW", "model": "320d", "year": 2016, "mileage_km": 180000,
    "fuel": "Diesel", "transmission": "Automatic",
}
cases = [
    ("Normal known vehicle", "accepted", valid),
    ("Unknown model fallback", "overall median", {**valid, "model": "Unknown"}),
    ("Lower year and mileage boundaries", "accepted", {**valid, "year": 1990, "mileage_km": 0}),
    ("Upper year and mileage boundaries", "accepted", {**valid, "year": 2026, "mileage_km": 600000}),
    ("Year below range", "rejected", {**valid, "year": 1989}),
    ("Year above range", "rejected", {**valid, "year": 2027}),
    ("Mileage below range", "rejected", {**valid, "mileage_km": -1}),
    ("Mileage above range", "rejected", {**valid, "mileage_km": 600001}),
    ("Missing model", "rejected", {**valid, "model": ""}),
    ("Unsupported fuel", "rejected", {**valid, "fuel": "Unknown"}),
    ("Malformed mileage", "rejected", {**valid, "mileage_km": "unknown"}),
]
rows = []
for name, expected, car in cases:
    try:
        result = estimate(car, train, model)
        if expected == "overall median":
            actual = result["baseline_method"]
            passed = actual == expected
            detail = f"baseline EUR {result['baseline_eur']:.2f}; RF EUR {result['random_forest_eur']:.2f}"
        else:
            actual = "accepted"
            passed = actual == expected
            detail = f"baseline EUR {result['baseline_eur']:.2f}; RF EUR {result['random_forest_eur']:.2f}"
    except ValueError as exc:
        actual = "rejected"
        passed = actual == expected
        detail = str(exc)
    rows.append({
        "case": name, "expected": expected, "actual": actual,
        "status": "PASS" if passed else "FAIL", "detail": detail,
    })

out = ROOT / "evidence" / "final_test_matrix.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"{sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} checks passed")
for row in rows:
    print(f"{row['status']}: {row['case']} (expected {row['expected']}; actual {row['actual']})")
if any(row["status"] != "PASS" for row in rows):
    raise SystemExit(1)
