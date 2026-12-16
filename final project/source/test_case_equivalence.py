import unittest
from app import build_model, load_data, FEATURES, estimate

class CaseEquivalence(unittest.TestCase):
    def test_identical_car_with_lowercase_brand(self):
        train, _ = load_data()
        model = build_model().fit(train[FEATURES], train.price_eur)
        car = dict(brand="BMW", model="320d", year=2016, mileage_km=180000,
                   fuel="Diesel", transmission="Automatic")
        original = estimate(car, train, model)
        typed = estimate(dict(car, brand="bmw"), train, model)
        self.assertEqual(original, typed)

if __name__ == "__main__":
    unittest.main()
