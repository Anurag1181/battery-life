"""Feature extraction takes only observations. Target lookup has a separate interface."""
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from .data_loader import DATA, HORIZONS, WINDOWS, load_tables

GROUPS = {
    'capacity': ['initial_Ah','latest_Ah','max_Ah','mean_Ah','sd_Ah','fade_Ah_cycle','retention','efficiency','charge_min','discharge_min'],
    'voltage': ['voltage_mean','voltage_min','voltage_max','energy_Wh','peak_V','peak_Ah_V',
                'delta_mean','delta_var','delta_min','delta_max','delta_skew','delta_kurt','log_delta_var'],
    'temperature': ['temperature_mean','temperature_max','temperature_range'],
    'resistance': ['initial_IR','growth_IR']}
GROUPS['all'] = sum(GROUPS.values(), [])
GROUPS['variance'] = ['log_delta_var']


def features(frame, curves, window):
    obs = frame.loc[frame.cycle.between(2,window)].set_index('cycle').sort_index()
    if window not in obs.index or len(curves) < window:
        raise ValueError('Incomplete observation window')
    q = obs.QDischarge.dropna()
    initial = obs.QDischarge.get(2, np.nan)
    latest = obs.QDischarge.loc[window]
    ir = obs.IR.dropna()
    earlier = 10 if window > 10 else 2
    delta = curves[window-1] - curves[earlier-1]
    d = delta[np.isfinite(delta)].astype(float)
    var = np.var(d,ddof=1) if len(d)>1 else np.nan
    values = [initial,latest,q.max(),q.mean(),q.std(),np.polyfit(q.index,q,1)[0] if len(q)>1 else np.nan,
              latest/initial if initial>0 else np.nan,(obs.QDischarge/obs.QCharge).median(),
              obs.chargetime.median(),obs.discharge_min.median(),
              obs.voltage_mean.mean(),obs.voltage_min.min(),obs.voltage_max.max(),obs.energy_Wh.median(),
              obs.peak_V.median(),obs.peak_Ah_V.median(),
              d.mean() if len(d) else np.nan,var,d.min() if len(d) else np.nan,d.max() if len(d) else np.nan,
              skew(d) if var>0 else np.nan,kurtosis(d) if var>0 else np.nan,np.log10(var) if var>0 else np.nan,
              obs.Tavg.mean(),obs.Tmax.max(),(obs.Tmax-obs.Tmin).mean(),
              ir.iloc[0] if len(ir) else np.nan,ir.iloc[-1]-ir.iloc[0] if len(ir)>1 else np.nan]
    return dict(zip(GROUPS['all'],values,strict=True))


def targets(frame, life, window):
    q = frame.set_index('cycle').QDischarge
    labels = {'life':life}
    for h in HORIZONS:
        k = window+h
        val = q.get(k,np.nan) if k <= life else np.nan
        labels[f'capacity_{h}'] = val
        labels[f'status_{h}'] = 'past_eol' if k>life else ('observed' if np.isfinite(val) else 'unavailable')
    return labels


def build():
    cells, cycles = load_tables()
    rows = []
    for r in cells.itertuples():
        frame = cycles[cycles.cell == r.cell]
        with np.load(DATA/f'{r.cell}.npz') as arrays:
            curves = arrays['curve']
        for w in WINDOWS:
            rows.append(dict(cell=r.cell,split=r.split,window=w,**features(frame,curves,w),**targets(frame,r.life,w)))
    pd.DataFrame(rows).to_parquet(DATA/'features.parquet',index=False)


if __name__ == '__main__':
    build()
