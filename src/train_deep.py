from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing
import os
import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from .data_loader import ART, DATA, WINDOWS, load_tables
from .deep_models import BatteryNet,device,inputs,normalize
from .evaluation import predictions

TASKS = ['life','capacity_50','capacity_100','capacity_200']


def fit(x, table, w, kind, small, epochs, backend):
    torch.manual_seed(23)
    torch.use_deterministic_algorithms(True,warn_only=True)
    ids = np.flatnonzero(table.split=='train')
    tr,va = train_test_split(ids,test_size=.2,random_state=23)
    y = table[TASKS].to_numpy(dtype='float32',copy=True)
    y[:,0] = np.log(y[:,0])
    xm = np.nanmean(x[tr],axis=(0,1))
    xs = np.maximum(np.nanstd(x[tr],axis=(0,1)),1e-6)
    ym,ys = np.nanmean(y[tr],axis=0),np.maximum(np.nanstd(y[tr],axis=0),1e-6)
    X = torch.tensor(normalize(x,xm,xs),device=backend)
    Y = torch.tensor((y-ym)/ys,device=backend)
    model = BatteryNet(kind,small).to(backend)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=4,factor=.5)
    name = kind+('-small' if small else '')
    key = f'{name}-{w}-all-multi'
    start = perf_counter()
    history,best,stale = [],np.inf,0
    def loss(ids):
        out = model(X[ids])
        label = Y[ids]
        mask = label.isfinite()
        return (out[mask]-label[mask]).square().mean()
    rng = np.random.default_rng(23)
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/8))):
            optimizer.zero_grad()
            error = loss(batch)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(error.item())
        model.eval()
        with torch.no_grad():
            score = loss(va).item()
        history.append(dict(epoch=epoch+1,train=float(np.mean(losses)),validation=score))
        schedule.step(score)
        if score < best:
            best,stale,state = score,0,copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale>=12:
                break
    model.load_state_dict(state)
    torch.save({'state':{k:v.cpu() for k,v in state.items()},'kind':kind,'small':small,
                **{k:torch.tensor(v) for k,v in dict(xm=xm,xs=xs,ym=ym,ys=ys).items()}},ART/f'models/{key}.pt')
    meta = dict(key=key,training_s=perf_counter()-start,history=history,
                training_cells=table.iloc[tr].cell.tolist(),validation_cells=table.iloc[va].cell.tolist(),
                optimizer='AdamW',lr=.001,batch_size=8,max_epochs=epochs,device=backend)
    (ART/f'models/{key}.json').write_text(json.dumps(meta,indent=2))
    test = np.flatnonzero(table.split!='train')
    start = perf_counter()
    with torch.no_grad():
        p = np.concatenate([model(X[b]).cpu().numpy() for b in np.array_split(test,11)])*ys+ym
    elapsed = perf_counter()-start
    p[:,0] = np.exp(p[:,0])
    rows = []
    for j,task in enumerate(TASKS):
        keep = table.iloc[test][task].notna().to_numpy()
        rows.append(predictions(table.iloc[test[keep]],p[keep,j],name,w,'all',task,elapsed*keep.mean()))
    pd.concat(rows).to_csv(ART/f'predictions/run-{key}.csv',index=False)
    print(key,len(history),'epochs',flush=True)


def train_window(w, epochs, backend):
    torch.set_num_threads(1)
    _, cycles = load_tables()
    data = pd.read_parquet(DATA/'features.parquet')
    table = data[data.window==w].reset_index(drop=True)
    x = []
    for cell in table.cell:
        with np.load(DATA/f'{cell}.npz') as f:
            x.append(inputs(cycles[cycles.cell==cell],f['curve'],w))
    values = np.array(x)
    for small in (False, True):
        for kind in ('cnn','lstm','hybrid'):
            fit(values,table,w,kind,small,epochs,backend)


def train(epochs=150, cpu_workers=1):
    backend = device()
    workers = min(cpu_workers, len(WINDOWS), os.cpu_count() or 1)
    if backend == 'cpu' and workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs = [pool.submit(train_window,w,epochs,backend) for w in reversed(WINDOWS)]
            for job in jobs:
                job.result()
    else:
        for w in WINDOWS:
            train_window(w,epochs,backend)


if __name__=='__main__':
    train()
