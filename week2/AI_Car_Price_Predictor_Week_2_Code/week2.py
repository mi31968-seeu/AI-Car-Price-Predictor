"""Week 2: reproducible synthetic data, cleaning and a rule-based baseline."""
import csv, json, statistics, sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
FIELDS = ['listing_id','brand','model','year','mileage_km','fuel','transmission','price_eur']
GROUPS = [('BMW','320d',2016,10000),('Volkswagen','Golf',2017,8500),('Audi','A4',2018,14500),('Mercedes-Benz','C220',2016,13000),('Skoda','Octavia',2019,11500),('Ford','Focus',2018,7500)]
FUELS = {'Diesel','Petrol','Hybrid','Electric'}
GEARS = {'Automatic','Manual'}

def write_csv(name, rows, fields=FIELDS):
    with (BASE/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def generate():
    rows=[]
    for g,(brand,model,year,start) in enumerate(GROUPS):
        for i in range(10):
            offset = i*500 if i<8 else (1200+100*g if i==8 else 2800-150*g)
            rows.append(dict(listing_id=f'L{g*10+i+1:03}',brand=brand,model=model,year=year,
                mileage_km=210000-i*8000+g*3000,fuel='Petrol' if g==5 else 'Diesel',
                transmission='Manual' if (i+g)%3==0 else 'Automatic',price_eur=start+offset))
    rows += [rows[0].copy(),dict(rows[1],listing_id='BAD1',price_eur=''),dict(rows[2],listing_id='BAD2',mileage_km=-10),dict(rows[3],listing_id='BAD3',year=2030),dict(rows[4],listing_id='BAD4',fuel='unknown')]
    # Include a harmless formatting inconsistency to normalize.
    rows[5]['brand']=' BMW '; rows[5]['fuel']='diesel'
    return rows

def validate_car(row):
    brand=str(row.get('brand','')).strip(); model=str(row.get('model','')).strip()
    if not brand or not model: raise ValueError('Missing brand or model')
    try:
        year=int(row['year']); mileage=int(row['mileage_km'])
    except (ValueError,TypeError,KeyError): raise ValueError('Year and mileage must be integers')
    if not 1990<=year<=2026: raise ValueError('Year outside prototype range (1990–2026)')
    if not 0<=mileage<=600000: raise ValueError('Mileage outside prototype range (0–600000 km)')
    fuel=str(row.get('fuel','')).strip().title(); transmission=str(row.get('transmission','')).strip().title()
    if fuel not in FUELS or transmission not in GEARS: raise ValueError('Unsupported fuel or transmission')
    return dict(brand=brand,model=model,year=year,mileage_km=mileage,fuel=fuel,transmission=transmission)

def clean(rows):
    valid=[]; seen=set(); log=[]
    for row in rows:
        try:
            ident=str(row['listing_id']).strip()
            if not ident: raise ValueError('Missing listing ID')
            if ident in seen: raise ValueError('Duplicate listing ID')
            car=validate_car(row)
            try: price=int(row['price_eur'])
            except (ValueError,TypeError,KeyError): raise ValueError('Missing or invalid price')
            if not 500<=price<=150000: raise ValueError('Price outside prototype range')
            seen.add(ident); valid.append(dict(listing_id=ident,**car,price_eur=price))
        except ValueError as e: log.append({'listing_id':row['listing_id'],'reason':str(e)})
    return valid,log

def key(row): return (row['brand'].casefold(),row['model'].casefold(),row['year'])

def split(rows):
    # Fixed 8/2 split per synthetic group, using ordered IDs; no test prices in baseline.
    groups={}
    for row in rows: groups.setdefault(key(row),[]).append(row)
    train=[]; test=[]
    for group in groups.values():
        group=sorted(group,key=lambda r:r['listing_id']); n=int(len(group)*0.8)
        train.extend(group[:n]); test.extend(group[n:])
    return train,test

def estimate(row,train):
    car=validate_car(row)
    prices=[r['price_eur'] for r in train if key(r)==key(car)]
    if len(prices)>=5: return statistics.median(prices),'matched median',len(prices)
    return statistics.median(r['price_eur'] for r in train),'overall median',len(prices)

def main():
    raw=generate(); data,rejected=clean(raw); train,test=split(data)
    for name,rows in [('raw_cars.csv',raw),('clean_cars.csv',data),('train.csv',train),('test.csv',test)]: write_csv(name,rows)
    write_csv('rejected_rows.csv',rejected,['listing_id','reason'])
    demo=dict(brand='BMW',model='320d',year=2016,mileage_km=180000,fuel='Diesel',transmission='Automatic')
    fallback=statistics.median(r['price_eur'] for r in train)
    checks=[]
    def check(name,expected,actual): checks.append(dict(case=name,expected=str(expected),actual=str(actual),status='PASS' if expected==actual else 'FAIL'))
    check('Clean row count',60,len(data)); check('Rejected row count',5,len(rejected)); check('Train/test counts',(48,12),(len(train),len(test)))
    check('BMW matched median',(11750.0,'matched median',8),estimate(demo,train))
    # Overall median independently calculated from the 48 fixture prices (middle 2).
    check('Unknown model fallback',(12500.0,'overall median',0),estimate(dict(demo,model='Unknown'),train))
    check('Fewer than five matches fallback',(12250.0,'overall median',4),estimate(demo,[r for r in train if key(r)!=key(demo) or r['listing_id'] in ['L001','L002','L003','L004']]))
    invalid=[('Missing brand',{'brand':''}),('Missing model',{'model':''}),('Bad year',{'year':'abc'}),('Old year',{'year':1980}),('Future year',{'year':2030}),('Bad mileage',{'mileage_km':'abc'}),('Negative mileage',{'mileage_km':-1}),('Excessive mileage',{'mileage_km':700000}),('Bad fuel',{'fuel':'unknown'}),('Bad transmission',{'transmission':'unknown'})]
    for label,change in invalid:
        try: estimate(dict(demo,**change),train); actual='accepted'
        except ValueError: actual='rejected'
        check(label,'rejected',actual)
    predictions=[]
    for r in test:
        p,method,matches=estimate(r,train)
        predictions.append(dict(listing_id=r['listing_id'],actual_eur=r['price_eur'],predicted_eur=p,absolute_error_eur=abs(p-r['price_eur']),method=method))
    write_csv('baseline_predictions.csv',predictions,list(predictions[0]))
    write_csv('test_results.csv',checks,list(checks[0]))
    summary=dict(raw=len(raw),clean=len(data),rejected=len(rejected),train=len(train),test=len(test),passed=sum(c['status']=='PASS' for c in checks),total_checks=len(checks),fallback=fallback,baseline_mae=statistics.mean(r['absolute_error_eur'] for r in predictions),median_ape=statistics.median(100*r['absolute_error_eur']/r['actual_eur'] for r in predictions),demo=estimate(demo,train))
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2)); print('Synthetic demonstration only; no real-market accuracy claim.')
    if any(c['status']=='FAIL' for c in checks): sys.exit(1)
    if '--interactive' in sys.argv:
        try:
            car={k:input(f'{k}: ') for k in ('brand','model','year','mileage_km','fuel','transmission')}; p,method,n=estimate(car,train); print(f'Estimate: EUR {p:,.2f} ({method}; {n} matches; synthetic data only)')
        except ValueError as e: print('Invalid input:',e)
if __name__=='__main__': main()
