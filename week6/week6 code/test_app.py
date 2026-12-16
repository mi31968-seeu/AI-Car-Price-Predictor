import unittest
import pandas as pd
from app import FEATURES, TEST_FILE, TRAIN_FILE, build_model, estimate, validate_car

VALID = {
    "brand": "BMW", "model": "320d", "year": 2016, "mileage_km": 180000,
    "fuel": "Diesel", "transmission": "Automatic",
}


class PredictorWeek4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = pd.read_csv(TRAIN_FILE)
        cls.model = build_model().fit(cls.train[FEATURES], cls.train["price_eur"])

    def test_normal_case_expected_and_actual_values(self):
        result = estimate(VALID, self.train, self.model)
        self.assertAlmostEqual(result["baseline_eur"], 11750.0)
        self.assertAlmostEqual(result["random_forest_eur"], 11902.5)
        self.assertEqual(result["matching_training_rows"], 8)

    def test_unknown_model_uses_fallback(self):
        result = estimate({**VALID, "model": "Unknown"}, self.train, self.model)
        self.assertEqual(result["baseline_method"], "overall median")
        self.assertEqual(result["baseline_eur"], 12500.0)

    def test_whitespace_and_case_are_normalized(self):
        result = validate_car({**VALID, "brand": " BMW ", "fuel": "diesel"})
        self.assertEqual(result["brand"], "BMW")
        self.assertEqual(result["fuel"], "Diesel")

    def test_inclusive_year_and_mileage_boundaries(self):
        cars = [
            {**VALID, "year": 1990, "mileage_km": 0},
            {**VALID, "year": 2026, "mileage_km": 600000},
        ]
        for car in cars:
            with self.subTest(car=car):
                cleaned = validate_car(car)
                self.assertEqual(cleaned["year"], car["year"])
                self.assertEqual(cleaned["mileage_km"], car["mileage_km"])
                result = estimate(car, self.train, self.model)
                self.assertGreater(result["random_forest_eur"], 0)

    def test_outside_boundaries_are_rejected(self):
        cases = [
            {**VALID, "year": 1989},
            {**VALID, "year": 2027},
            {**VALID, "mileage_km": -1},
            {**VALID, "mileage_km": 600001},
        ]
        for car in cases:
            with self.subTest(car=car), self.assertRaises(ValueError):
                validate_car(car)

    def test_exceptional_missing_or_unsupported_values_are_rejected(self):
        cases = [
            {**VALID, "brand": ""},
            {**VALID, "model": ""},
            {**VALID, "year": "not-a-year"},
            {**VALID, "mileage_km": "unknown"},
            {**VALID, "fuel": "Unknown"},
            {**VALID, "transmission": "CVT"},
            {k: v for k, v in VALID.items() if k != "mileage_km"},
        ]
        for car in cases:
            with self.subTest(car=car), self.assertRaises(ValueError):
                validate_car(car)

    def test_train_and_test_are_disjoint(self):
        test = pd.read_csv(TEST_FILE)
        self.assertEqual(len(self.train), 48)
        self.assertEqual(len(test), 12)
        self.assertFalse(set(self.train["listing_id"]) & set(test["listing_id"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
