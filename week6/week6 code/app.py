"""Final prototype: trained Random Forest and median baseline."""
from pathlib import Path
import statistics
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "data" / "train.csv"
TEST_FILE = ROOT / "data" / "test.csv"
CATEGORICAL = ["brand", "model", "fuel", "transmission"]
NUMERIC = ["year", "mileage_km"]
FEATURES = CATEGORICAL + NUMERIC
FUELS = {"Diesel", "Petrol", "Hybrid", "Electric"}
TRANSMISSIONS = {"Manual", "Automatic"}


def validate_car(car):
    """Normalize and validate the six user supplied vehicle fields."""
    brand = str(car.get("brand", "")).strip()
    model = str(car.get("model", "")).strip()
    if not brand or not model:
        raise ValueError("Brand and model are required.")
    try:
        year = int(car["year"])
        mileage = int(car["mileage_km"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Year and mileage must be whole numbers.")
    if not 1990 <= year <= 2026:
        raise ValueError("Year must be between 1990 and 2026.")
    if not 0 <= mileage <= 600_000:
        raise ValueError("Mileage must be between 0 and 600,000 km.")
    fuel = str(car.get("fuel", "")).strip().title()
    transmission = str(car.get("transmission", "")).strip().title()
    if fuel not in FUELS:
        raise ValueError("Fuel must be Diesel, Petrol, Hybrid or Electric.")
    if transmission not in TRANSMISSIONS:
        raise ValueError("Transmission must be Manual or Automatic.")
    return {
        "brand": brand, "model": model, "year": year, "mileage_km": mileage,
        "fuel": fuel, "transmission": transmission,
    }


def load_data():
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    return train, test


def build_model():
    preprocessing = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numbers", "passthrough", NUMERIC),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=200, random_state=42, min_samples_leaf=1
        )),
    ])


def estimate(car, train=None, model=None):
    clean = validate_car(car)
    if train is None:
        train, _ = load_data()
    if model is None:
        model = build_model()
        model.fit(train[FEATURES], train["price_eur"])
    # Match user spelling to the labels learned from this training split.
    for field in ("brand", "model"):
        labels = {label.casefold(): label for label in train[field].unique()}
        clean[field] = labels.get(clean[field].casefold(), clean[field])
    row = pd.DataFrame([clean], columns=FEATURES)
    model_price = float(model.predict(row)[0])
    matches = train[
        train["brand"].str.casefold().eq(clean["brand"].casefold())
        & train["model"].str.casefold().eq(clean["model"].casefold())
        & train["year"].eq(clean["year"])
    ]["price_eur"]
    if len(matches) >= 5:
        baseline_price = float(statistics.median(matches.tolist()))
        baseline_method = "matched median"
    else:
        baseline_price = float(statistics.median(train["price_eur"].tolist()))
        baseline_method = "overall median"
    return {
        "random_forest_eur": model_price,
        "baseline_eur": baseline_price,
        "baseline_method": baseline_method,
        "matching_training_rows": int(len(matches)),
        "note": "Synthetic-data prototype; not a real market valuation.",
    }


def interactive():
    fields = ("brand", "model", "year", "mileage_km", "fuel", "transmission")
    car = {field: input(f"{field}: ") for field in fields}
    result = estimate(car)
    print(f"Random Forest estimate: EUR {result['random_forest_eur']:,.2f}")
    print(
        f"Median baseline: EUR {result['baseline_eur']:,.2f} "
        f"({result['baseline_method']}; {result['matching_training_rows']} matching training rows)"
    )
    print(f"Warning: {result['note']}")


if __name__ == "__main__":
    try:
        interactive()
    except ValueError as error:
        print(f"Invalid input: {error}")
