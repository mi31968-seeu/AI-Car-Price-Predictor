"""Evaluate Random Forest and Week 2 median baseline on the same held-out rows."""
import json
import statistics
from pathlib import Path
import pandas as pd
from app import FEATURES, TEST_FILE, TRAIN_FILE, build_model

ROOT = Path(__file__).resolve().parent


def main():
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    model = build_model()
    # Fit transformations and the model using training rows only.
    model.fit(train[FEATURES], train["price_eur"])
    predicted = model.predict(test[FEATURES])
    records = []
    for (_, row), prediction in zip(test.iterrows(), predicted):
        group = train[
            train["brand"].str.casefold().eq(str(row["brand"]).casefold())
            & train["model"].str.casefold().eq(str(row["model"]).casefold())
            & train["year"].eq(row["year"])
        ]["price_eur"].tolist()
        base = statistics.median(group) if len(group) >= 5 else statistics.median(train["price_eur"])
        records.append({
            "listing_id": row["listing_id"],
            "actual_eur": int(row["price_eur"]),
            "random_forest_eur": round(float(prediction), 2),
            "rf_absolute_error_eur": round(abs(float(prediction) - float(row["price_eur"])), 2),
            "baseline_eur": round(float(base), 2),
            "baseline_absolute_error_eur": round(abs(float(base) - float(row["price_eur"])), 2),
        })
    pd.DataFrame(records).to_csv(ROOT / "evidence" / "model_predictions.csv", index=False)
    rf_mae = statistics.mean(x["rf_absolute_error_eur"] for x in records)
    baseline_mae = statistics.mean(x["baseline_absolute_error_eur"] for x in records)
    result = {
        "dataset": "synthetic Week 2 fixture",
        "training_rows": len(train),
        "held_out_rows": len(test),
        "random_forest_mae_eur": round(rf_mae, 2),
        "median_baseline_mae_eur": round(baseline_mae, 2),
        "relative_mae_change_percent": round((rf_mae - baseline_mae) / baseline_mae * 100, 2),
        "interpretation": "Results describe only the fictional fixture and do not establish real-market accuracy.",
        "model": "RandomForestRegressor(n_estimators=200, random_state=42)",
        "preprocessing": "One-hot encode categories; pass through year and mileage; fit on training rows only.",
    }
    (ROOT / "evidence" / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
