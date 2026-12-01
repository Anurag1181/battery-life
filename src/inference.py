import json
import joblib
import numpy as np
import pandas as pd
import torch
from .data_loader import ART, GRID
from .deep_models import inputs,normalize,BatteryNet
from .feature_engineering import features
from .preprocessing import derive

UPLOAD = ['cycle','time_min','voltage_V','current_A','temperature_C','charge_Ah','discharge_Ah','IR_ohm']


def from_upload(raw, w):
    missing = set(UPLOAD)-set(raw.columns)
    if missing:
        raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    raw = raw[UPLOAD].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(raw.to_numpy()).all() or not (raw.cycle==raw.cycle.astype(int)).all():
        raise ValueError('Each sample needs a finite measurement and integer cycle.')
    raw = raw[raw.cycle.between(1,w)]
    if set(raw.cycle) != set(range(1,w+1)):
        raise ValueError(f'Include complete cycles 1 through {w}.')
    if raw.duplicated(['cycle','time_min']).any():
        raise ValueError('Duplicate timestamps within a cycle.')
    for k,lo,hi in [('voltage_V',1.5,4.2),('charge_Ah',0,2),('discharge_Ah',0,2),
                    ('temperature_C',-30,100),('IR_ohm',0,1),('time_min',0,1000)]:
        if not raw[k].between(lo,hi).all():
            raise ValueError(f'Check units or instrument range for {k}.')
    rows,curves = [],[]
    for cycle,g in raw.groupby('cycle',sort=True):
        if (g.time_min.diff().dropna()<=0).any():
            raise ValueError(f'Time must increase within cycle {cycle}.')
        charge = g[g.current_A>0.05]
        dis = g[g.current_A < -0.05]
        if len(dis)<3 or len(charge)<2 or dis.discharge_Ah.max()<.05:
            raise ValueError(f'Cycle {cycle} needs a charge and discharge segment in A and Ah.')
        curve,_,stats = derive(g.voltage_V.to_numpy(),g.current_A.to_numpy(),g.time_min.to_numpy(),g.discharge_Ah.to_numpy())
        rows.append(dict(cycle=cycle,QDischarge=dis.discharge_Ah.max(),QCharge=charge.charge_Ah.max(),
                         IR=g.IR_ohm.median(),Tavg=g.temperature_C.mean(),Tmax=g.temperature_C.max(),
                         Tmin=g.temperature_C.min(),chargetime=np.ptp(charge.time_min.to_numpy()),**stats))
        curves.append(curve)
    return pd.DataFrame(rows),np.array(curves)


def estimate(frame,curves,w,model,h):
    f = pd.DataFrame([features(frame,curves,w)])
    task = f'capacity_{h}'
    deep_path = ART/f'models/{model}-{w}-all-multi.pt'
    if deep_path.exists():
        ck = torch.load(deep_path,map_location='cpu',weights_only=True)
        net = BatteryNet(ck['kind'],ck['small'])
        net.load_state_dict(ck['state'])
        net.eval()
        x = normalize(inputs(frame,curves,w)[None],ck['xm'].numpy(),ck['xs'].numpy())
        with torch.no_grad():
            pred = net(torch.from_numpy(x))[0]*ck['ys']+ck['ym']
        life,capacity = pred[0].exp().item(),pred[[50,100,200].index(h)+1].item()
    else:
        def run(target):
            path = ART/f'models/{model}-{w}-all-{target}.joblib'
            return float(joblib.load(path).predict(f)[0])
        life,capacity = run('life'),run(task)
    return dict(life=life,capacity_Ah=capacity,soh_pct=float(f.retention.iloc[0])*100,
                rul_cycles=max(0.,life-w))


def domain_flags(frame,curves,w):
    info = json.loads((ART/f'models/ridge-{w}-all-life.json').read_text())
    row = features(frame,curves,w)
    return [k for k,v in row.items() if not np.isfinite(v) or v<info['minimum'][k] or v>info['maximum'][k]]
