import json
import numpy as np
import pandas as pd
from .data_loader import ART, DATA

KEYS = ['model','window','group','task','split']


def scores(y, p):
    err = p-y
    denom = np.sum((y-y.mean(axis=-1,keepdims=True))**2,axis=-1)
    with np.errstate(divide='ignore',invalid='ignore'):
        return dict(mae=np.mean(abs(err),axis=-1),rmse=np.sqrt(np.mean(err**2,axis=-1)),
                    mape=100*np.mean(abs(err/y),axis=-1),r2=np.where(denom>0,1-np.sum(err**2,axis=-1)/denom,np.nan),
                    median_ae=np.median(abs(err),axis=-1),bias=np.mean(err,axis=-1))


def evaluate():
    files = sorted((ART/'predictions').glob('run-*.csv'))
    pred = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    if pred.duplicated(KEYS+['cell']).any():
        raise ValueError('Duplicate battery prediction')
    pred.to_csv(ART/'predictions/predictions.csv',index=False)
    rows = []
    for key,part in pred.groupby(KEYS):
        y,p = part.actual.to_numpy(),part.predicted.to_numpy()
        idx = np.random.default_rng(23).integers(len(y),size=(1000,len(y)))
        row = dict(zip(KEYS,key),n=len(y),inference_ms=part.inference_ms.mean(),**{k:float(v) for k,v in scores(y,p).items()})
        for k,values in scores(y[idx],p[idx]).items():
            if np.isfinite(values).any():
                row[k+'_lo'],row[k+'_hi'] = np.nanpercentile(values,[2.5,97.5])
        rows.append(row)
    # Current SOH is observed. Forecast-SOH and RUL below are derived predictions.
    features = pd.read_parquet(DATA/'features.parquet')
    status = features.melt(id_vars=['window','split'], value_vars=['status_50','status_100','status_200'],
                           var_name='horizon',value_name='status')
    status['horizon'] = status.horizon.str.removeprefix('status_').astype(int)
    status.groupby(['window','split','horizon','status']).size().rename('n').reset_index().to_csv(
        ART/'metrics/forecast_coverage.csv',index=False)
    reference = features[['cell','window','initial_Ah']]
    derived = pred.merge(reference,on=['cell','window'],how='left',validate='many_to_one')
    life = derived.task.eq('life')
    for column in ['actual','predicted']:
        derived.loc[life,column] = (derived.loc[life,column]-derived.loc[life,'window']).clip(lower=0)
        derived.loc[~life,column] = 100*derived.loc[~life,column]/derived.loc[~life,'initial_Ah']
    derived['task'] = derived.task.replace('life','rul').str.replace('capacity_','soh_',regex=False)
    derived = derived.dropna(subset=['actual','predicted'])
    extra = []
    for key,part in derived.groupby(KEYS):
        extra.append(dict(zip(KEYS,key),n=len(part),**{k:float(v) for k,v in scores(part.actual.to_numpy(),part.predicted.to_numpy()).items()}))
    pd.DataFrame(extra).to_csv(ART/'metrics/derived_metrics.csv',index=False)
    table = pd.DataFrame(rows)
    table.to_csv(ART/'metrics/model_comparison.csv',index=False)
    table.to_json(ART/'metrics/metrics.json',orient='records',indent=2)
    metadata = [json.loads(f.read_text()) for f in sorted((ART/'models').glob('*.json'))]
    (ART/'metrics/hyperparameters.json').write_text(json.dumps(metadata,indent=2))


def predictions(part, pred, model, window, group, task, elapsed):
    out = part[['cell','split',task]].rename(columns={task:'actual'}).copy()
    return out.assign(model=model,window=window,group=group,task=task,predicted=pred,
                      inference_ms=elapsed*1000/len(part))


if __name__ == '__main__':
    evaluate()
