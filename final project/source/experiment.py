"""Controlled comparison on the original holdout and five stratified folds."""
from pathlib import Path
import json
import hashlib
import platform
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from app import FEATURES, build_model, estimate

ROOT = Path(__file__).resolve().parent

def compare(train, test, protocol, fold):
    assert set(train.listing_id).isdisjoint(test.listing_id)
    model = build_model()
    model.fit(train[FEATURES], train.price_eur)
    records = []
    for row in test.to_dict('records'):
        output = estimate(row, train, model)
        records.append(dict(protocol=protocol, fold=fold, **row,
                            forest=output['random_forest_eur'], baseline=output['baseline_eur']))
    return records

def main():
    train, test = [pd.read_csv(ROOT/'data'/name) for name in ('train.csv', 'test.csv')]
    records = compare(train, test, 'Original holdout', 0)
    all_rows = pd.concat([train, test]).sort_values('listing_id').reset_index(drop=True)
    groups = all_rows[['brand','model','year']].astype(str).agg('|'.join, axis=1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (a,b) in enumerate(cv.split(all_rows, groups), 1):
        records.extend(compare(all_rows.iloc[a], all_rows.iloc[b], 'Five-fold', fold))
    raw = pd.DataFrame(records)
    scores = []
    for method in ['forest','baseline']:
        raw[method+'_error'] = raw[method] - raw.price_eur
        for protocol,g in raw.groupby('protocol'):
            diff = g[method+'_error']
            scores.append(dict(protocol=protocol, method=method, rows=len(g),
                               mae=diff.abs().mean(), rmse=(diff.pow(2).mean())**0.5,
                               mape=(diff.abs()/g.price_eur).mean()*100))
    raw.to_csv(ROOT/'raw_predictions.csv', index=False)
    pd.DataFrame(scores).round(3).to_csv(ROOT/'comparison.csv', index=False)
    config = build_model().get_params(deep=True)
    log = dict(python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__,
               parameters={k:str(v) for k,v in config.items()}, features=FEATURES,
               folds='Stratified by brand/model/year. Five shuffled folds, seed 42. Held-out fold for each ID is in raw_predictions.csv.',
               sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data').glob('*.csv')})
    (ROOT/'model_log.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':
    main()
