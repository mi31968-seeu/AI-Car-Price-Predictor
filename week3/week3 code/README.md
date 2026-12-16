# AI Car Price Predictor - Week 3

Mustafa Ismaili | 131968 | South East European University

This is a first command-line prototype. It validates six vehicle inputs, trains a Random Forest regressor on the Week 2 synthetic training CSV, displays a price estimate and shows the Week 2 median baseline for comparison.

## Run it

`python -m pip install -r requirements.txt`

`python app.py`

Enter brand, model, registration year, mileage in km, fuel and transmission when prompted.

## Reproduce the evaluation and tests

`python evaluate.py`

`python -m unittest -v`

The training file contains 48 fictional listings and the held-out file contains 12. The Random Forest and baseline use the same held-out records. Categorical encoding is fitted as part of the pipeline using training data only. Outputs are in `evidence/`.

## Example

BMW | 320d | 2016 | 180000 km | Diesel | Automatic

The Week 2 baseline returns EUR 11,750 from eight matching training records. The Random Forest output is produced by the fitted model and is logged when the example is run.

## Scope and limitations

All prices and listings in this package are synthetic. The European Used Car Market source identified earlier has not been verified or used. This prototype cannot provide real-market accuracy or a reliable North Macedonia valuation. It does not consider condition, accident history, options, location or live listings. Streamlit and a polished user interface remain planned work.
