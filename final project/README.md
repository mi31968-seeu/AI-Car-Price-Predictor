# AI Car Price Predictor
Mustafa Ismaili · 131968 · SEEU, Tetovo

## Install and run on Windows
Extract the entire ZIP. Open PowerShell inside the extracted folder, then run:
```powershell
cd source
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```
On macOS/Linux, enter the source folder, run `python3.12 -m venv .venv`, then use `.venv/bin/python` for the install and subsequent commands. Package installation requires internet access. The application runs locally after installation.

Enter BMW, 320d, 2016, 180000, Diesel, Automatic at the six prompts. The expected outputs are EUR 11,902.50 (forest) and EUR 11,750.00 (median). Start the command again to enter another car.

## Verify the project
In the source folder use the same virtual-environment Python executable to run:
```
python -m unittest -v
python run_checks.py
python experiment.py
```
The last command regenerates comparison.csv, raw_predictions.csv and model_log.json in source/. Submitted copies are in results/. The scenario checker writes source/evidence/final_test_matrix.csv. Final_Test_Log.txt in results/ includes the actual unit, scenario and CLI outputs.

## Dataset and scope
source/data/train.csv and source/data/test.csv are the exact model inputs, with 48 and 12 synthetic listings. Their union is the complete 60-row cleaned dataset. The original partition is preserved. The experiment pools both files for the additional shuffled five-fold evaluation. See the final report for field definitions and evaluation design. The final prototype was verified locally with Python 3.12. Windows installation instructions are supplied; a clean Windows installation was not independently tested.
