# AI Car Price Predictor — Week 2
Mustafa Ismaili | 131968 | SEEU Tetovo

Run `python week2.py` (Python 3.8+; standard library only) to regenerate the synthetic dataset, split, baseline predictions and test logs. Run `python week2.py --interactive` to enter six vehicle details and obtain a synthetic estimate. All values are fictional; not a real market valuation. No AI model is trained yet.

Files: raw_cars.csv, clean_cars.csv, train.csv, test.csv, rejected_rows.csv, baseline_predictions.csv, test_results.csv, summary.json. The baseline takes the median of training prices matching brand/model/year if at least five exist, otherwise the overall training median. Fixed synthetic split: first eight IDs per group for training, last two for testing. The source identified in Week 1 remains a candidate, not the source of these records: https://huggingface.co/datasets/KTHESAT/european-used-car-market-2m-listings

Week 3: verify candidate data license and fields, obtain representative data, train and evaluate Random Forest against the baseline on a shared held-out set. The fixture error metrics measure only generated data. Code and documentation were prepared with ChatGPT assistance; review and run them before submission.
