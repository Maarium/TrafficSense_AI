from pathlib import Path
from functools import lru_cache
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title='TrafficSense AI', version='1.0')
REPORTS = ROOT / 'reports'
FIGURES = ROOT / 'results' / 'figures'
TABLES = {
 'association': ('association','holdout_consistent_rules.csv'),
 'association-summary': ('association','experiment_summary.csv'),
 'association-comparison': ('association','algorithm_comparison.csv'),
 'clusters': ('spatial','dbscan_clusters.csv'),
 'spatial-summary': ('spatial','dbscan_summary.csv'),
 'hotspots': ('spatial','temporal_hotspot_cells.csv'),
 'temporal-summary': ('spatial','temporal_validation.csv'),
 'anomalies': ('anomaly','detected_anomalies_2025.csv'),
 'anomaly-summary': ('anomaly','anomaly_summary.csv'),
 'anomaly-profiles': ('anomaly','anomaly_feature_profiles.csv'),
 'models': ('classification','model_comparison.csv'),
 'validation': ('classification','validation_metrics.csv'),
 'importance': ('classification','feature_importance.csv'),
 'experiment': ('classification','experiment_summary.csv'),
}
GROUPS = {'eda','association','spatial','anomaly','classification'}
MODELS = {'Random Forest':'random_forest.joblib','Decision Tree':'decision_tree.joblib'}

@lru_cache(maxsize=20)
def load_table(key):
    if key not in TABLES: raise HTTPException(404,'Unknown report')
    folder, name = TABLES[key]
    return pd.read_csv(REPORTS/folder/name)

def records(frame):
    return json.loads(frame.to_json(orient='records'))

@app.get('/api/health')
def health():
    missing = [key for key,(folder,name) in TABLES.items() if not (REPORTS/folder/name).is_file()]
    missing += [str(p.relative_to(ROOT)) for p in [ROOT/'datasets/processed/collisions_cleaned.parquet', ROOT/'models/isolation_forest.joblib', *[ROOT/'models'/name for name in MODELS.values()]] if not p.is_file()]
    return {'status':'ready' if not missing else 'missing files','missing':missing}

@app.get('/api/overview')
def overview():
    df = pd.read_parquet(ROOT/'datasets/processed/collisions_cleaned.parquet', columns=['collision_year','collision_severity'])
    annual = df.groupby('collision_year').size().rename('count').reset_index()
    severity = df.collision_severity.map({1:'Fatal',2:'Serious',3:'Slight'}).value_counts().rename_axis('severity').reset_index(name='count')
    return {'total':len(df),'severe':int(df.collision_severity.isin([1,2]).sum()),'annual':records(annual),'severity':records(severity), **{key:records(load_table(key))[0] for key in ['spatial-summary','temporal-summary','anomaly-summary','association-summary','experiment']}}

@app.get('/api/table/{key}')
def table(key:str):
    return records(load_table(key))

@app.get('/api/hotspots/{year}')
def hotspots(year:int):
    if year not in (2024,2025): raise HTTPException(400,'Choose 2024 or 2025')
    df = load_table('hotspots')
    return records(df.loc[df[f'status_{year}'].ne('Other')])

@app.get('/api/gallery/{group}')
def gallery(group:str):
    if group not in GROUPS: raise HTTPException(404,'Unknown gallery')
    return [{'name':p.stem,'url':f'/figures/{group}/{p.name}'} for p in sorted((FIGURES/group).glob('*.png'))]

@app.get('/api/eda')
def eda():
    return [p.name for p in sorted((REPORTS/'eda').glob('*.csv'))]

@app.get('/api/eda/{name}')
def eda_report(name:str):
    if name not in eda(): raise HTTPException(404,'Unknown report')
    return records(pd.read_csv(REPORTS/'eda'/name))

@lru_cache(maxsize=3)
def model_bundle(name):
    filename = MODELS.get(name) if name != 'anomaly' else 'isolation_forest.joblib'
    if not filename: raise HTTPException(400,'Unknown model')
    return joblib.load(ROOT/'models'/filename)

@app.get('/api/options')
def options(model:str='Random Forest'):
    b = model_bundle(model)
    return {f:[str(v) for v in cats] for f,cats in zip(b['features'],b['encoder'].categories_)}

class Prediction(BaseModel):
    model: str
    conditions: dict[str,str]

@app.post('/api/predict')
def predict(body:Prediction):
    if body.model not in MODELS: raise HTTPException(400,'Unknown classifier')
    b = model_bundle(body.model)
    choices = options(body.model)
    if set(body.conditions)!=set(choices) or any(body.conditions[k] not in vals for k,vals in choices.items()):
        raise HTTPException(422,'Invalid or missing condition')
    frame = pd.DataFrame([body.conditions],columns=b['features']).astype('string')
    score = float(b['model'].predict_proba(b['encoder'].transform(frame))[0,1])
    a = model_bundle('anomaly')
    anomaly = float(-a['model'].score_samples(a['encoder'].transform(frame[a['features']]))[0])
    return {'score':score,'threshold':float(b['threshold']),'prediction':'Serious or fatal' if score>=b['threshold'] else 'Slight','anomaly_score':anomaly,'anomaly_threshold':float(a['threshold']),'is_anomaly':bool(anomaly>a['threshold'])}

@app.get('/map')
def map_html():
    path=ROOT/'results/maps/traffic_hotspot_intelligence.html'
    if not path.is_file(): raise HTTPException(404,'Run src/hotspot_map.py first')
    return FileResponse(path,media_type='text/html')

app.mount('/figures',StaticFiles(directory=FIGURES,check_dir=False),name='figures')
