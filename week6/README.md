AI Car Price Predictor | Mustafa Ismaili, 131968 | SEEU
Extract the submission ZIP, then extract Final_Source_Code.zip. Open the extracted folder containing app.py in File Explorer.
Type powershell in the address bar and press Enter. With Python 3.13 installed, run:

py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py

Enter BMW, 320d, 2016, 180000, Diesel, Automatic on separate prompts.
To run another prediction repeat the last command.

Reproduce the final checks and evaluation:
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run_checks.py
.\.venv\Scripts\python.exe experiment.py

The experiment writes model_log.json, comparison.csv and raw_predictions.csv.
Week6_Dataset.csv combines both splits for inspection. The runnable source includes the same rows in two data CSVs containing 48 training and 12 held-out fictional listings.
Evidence includes the original failing test, correction diff, passing tests, matrix and CLI transcript.
Python and package versions used for final verification are recorded in model_log.json.
The final revision was exercised in the build environment. A fresh Windows installation of this revision remains unverified.
