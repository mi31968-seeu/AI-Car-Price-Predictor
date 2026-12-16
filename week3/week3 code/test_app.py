import unittest
import pandas as pd
from app import FEATURES, TEST_FILE, TRAIN_FILE, build_model, estimate, validate_car


VALID = {
    "brand": "BMW", "model": "320d", "year": 2016, "mileage_km": 180000,
    "fuel": "Diesel", "transmission": "Automatic",
}


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = pd.read_csv(TRAIN_FILE)
        cls.model = build_model().fit(cls.train[FEATURES], cls.train["price_eur"])

    def test_valid_example_returns_both_prices(self):
        result = estimate(VALID, self.train, self.model)
        self.assertAlmostEqual(result["baseline_eur"], 11750.0)
        self.assertEqual(result["matching_training_rows"], 8)
        self.assertGreater(result["random_forest_eur"], 0)

    def test_unknown_model_uses_overall_baseline(self):
        result = estimate({**VALID, "model": "Unknown"}, self.train, self.model)
        self.assertEqual(result["baseline_method"], "overall median")
        self.assertEqual(result["baseline_eur"], 12500.0)

    def test_trim_and_case_normalization(self):
        car = validate_car({**VALID, "brand": " BMW ", "fuel": "diesel"})
        self.assertEqual(car["brand"], "BMW")
        self.assertEqual(car["fuel"], "Diesel")

    def test_invalid_values_are_rejected(self):
        invalid = [
            {**VALID, "brand": ""},
            {**VALID, "model": ""},
            {**VALID, "year": "abc"},
            {**VALID, "year": 1980},
            {**VALID, "year": 2027},
            {**VALID, "mileage_km": -1},
            {**VALID, "mileage_km": 600001},
            {**VALID, "fuel": "Unknown"},
            {**VALID, "transmission": "CVT"},
            {k: v for k, v in VALID.items() if k != "mileage_km"},
        ]
        for car in invalid:
            with self.subTest(car=car), self.assertRaises(ValueError):
                estimate(car, self.train, self.model)

    def test_train_and_test_files_remain_separate(self):
        test = pd.read_csv(TEST_FILE)
        train_ids = set(self.train["listing_id"])
        test_ids = set(test["listing_id"])
        self.assertEqual(len(self.train), 48)
        self.assertEqual(len(test), 12)
        self.assertFalse(train_ids & test_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
