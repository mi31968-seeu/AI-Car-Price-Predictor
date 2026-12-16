Mustafa Ismaili | AI Car Price Predictor | Week 5
Extract the ZIP, then open PowerShell in the folder containing experiment.py.
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
The script regenerates raw_predictions.csv, comparison.csv and model_log.json.
data/test.csv contains the original test set. For five-fold evaluation, fold assignments and actual prices are in raw_predictions.csv. Errors are predicted minus actual in EUR.
