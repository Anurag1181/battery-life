"""Synthetic, deterministic boundary cases exclusively for software verification."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from src.data_loader import GRID,SUMMARY
from src.dataset_split import cohort
from src.deep_models import BatteryNet,inputs,normalize
from src.evaluation import scores
from src.feature_engineering import GROUPS,features,targets
from src.inference import UPLOAD,from_upload
from src import train_classical


@pytest.fixture
def fixture_cell():
    c = np.arange(1,231)
    q = 1.13 - c*.0003
    frame = pd.DataFrame(dict(cycle=c,QDischarge=q,QCharge=q+.002,Tavg=30+c*.001,Tmax=33.,
                              Tmin=29.,IR=.015+c*.00001,chargetime=12.,discharge_min=15.,
                              voltage_min=2.,voltage_max=3.5,voltage_mean=3.,energy_Wh=3*q,
                              peak_V=3.2,peak_Ah_V=12.))
    return frame, np.outer(q,np.linspace(0,1,len(GRID)))


def test_published_partitions_and_continuations():
    rows = cohort((46,48,46))
    unique = {(b,i) for b,i,_ in rows}
    assert len(unique)==len(rows)==124
    assert not unique.intersection({(2,i) for i in [7,8,9,15,16]})
    assert [s for _,_,s in rows].count('train')==41
    assert rows[82][2]==rows[83][2]=='primary' and rows[84][2]=='secondary'
    with pytest.raises(ValueError): cohort((46,47,47))


@pytest.mark.parametrize('w',[10,25,50,100])
def test_cutoff_and_target_isolation(fixture_cell,w):
    df,curves = fixture_cell
    f = features(df,curves,w)
    seq = inputs(df,curves,w)
    corrupted = df.copy()
    corrupted.loc[corrupted.cycle>w, SUMMARY] = -999
    corrupted['life'] = -1000
    later = curves.copy()
    later[w:] = -999
    assert features(corrupted,later,w)==f
    np.testing.assert_equal(inputs(corrupted,later,w),seq)
    assert set(f)==set(GROUPS['all']) and 'life' not in f
    earlier = 2 if w==10 else 10
    np.testing.assert_allclose(f['log_delta_var'],np.log10(np.var(curves[w-1]-curves[earlier-1],ddof=1)))


def test_target_availability(fixture_cell):
    df,_ = fixture_cell
    v = targets(df,190,100)
    assert v['status_50']=='observed' and v['status_100']=='past_eol'
    assert np.isnan(v['capacity_100'])
    assert targets(df,500,100)['status_200']=='unavailable'


def test_training_only_transform_and_selection(tmp_path,monkeypatch):
    (tmp_path/'models').mkdir()
    monkeypatch.setattr(train_classical,'ART',tmp_path)
    rows = []
    for i in range(12):
        split = 'train' if i<8 else 'primary'
        rows.append(dict(cell=f'fixture-{i}',window=10,split=split,life=500+i,
                         **{k:float(i) for k in GROUPS['all']}))
    frame = pd.DataFrame(rows)
    frame.loc[0,'initial_Ah'] = np.nan
    for shift in (0,1000):
        changed = frame.copy()
        changed.loc[changed.split!='train',GROUPS['all']+['life']] += shift
        train_classical.fit_one(changed,10,'life','all','ridge',2)
        key = tmp_path/'models/ridge-10-all-life'
        pipe = joblib.load(key.with_suffix('.joblib')).regressor_
        meta = json.loads(key.with_suffix('.json').read_text())
        assert pipe[0].statistics_[0]==4 and pipe[1].mean_[1]==3.5
        if shift:
            assert meta['cv_mae']==original and meta['params']==params
        original,params = meta['cv_mae'],meta['params']


@pytest.mark.parametrize('kind',['cnn','lstm','hybrid'])
def test_network_masks_and_shapes(kind,fixture_cell):
    frame,curves = fixture_cell
    x = inputs(frame,curves,10)[None]
    x[0,2,0] = np.nan
    z = normalize(x,np.zeros(x.shape[-1]),np.ones(x.shape[-1]))
    assert np.isfinite(z).all() and z[0,2,len(SUMMARY)]==0
    out = BatteryNet(kind,True).eval()(torch.tensor(z))
    assert out.shape==(1,4) and out.isfinite().all()


def test_upload_units_and_gaps():
    raw = pd.DataFrame([[i,t,v,a,30,qc,qd,.015] for i in range(1,11)
                        for t,v,a,qc,qd in [(0,3.1,2,0,0),(1,3.5,2,1,0),(2,3.4,-4,1,0),
                                            (3,3.1,-4,1,.5),(4,2.,-4,1,1)]],columns=UPLOAD)
    df,curves = from_upload(raw,10)
    assert len(df)==10 and curves.shape==(10,1000)
    with pytest.raises(ValueError): from_upload(raw[raw.cycle!=4],10)
    with pytest.raises(ValueError): from_upload(raw.assign(discharge_Ah=1000),10)
    with pytest.raises(ValueError): from_upload(pd.concat([raw,raw]),10)


def test_metrics_in_original_units():
    m = scores(np.array([100.,200.]),np.array([110.,180.]))
    assert (m['mae'],m['mape'],m['bias'])==(15.,10.,-5.)


def test_deep_transform_and_checkpoint_exclude_test_cells(tmp_path, monkeypatch):
    from src import train_deep

    (tmp_path/'models').mkdir()
    (tmp_path/'predictions').mkdir()
    monkeypatch.setattr(train_deep,'ART',tmp_path)
    torch.set_num_threads(1)
    rng = np.random.default_rng(23)
    x = rng.normal(size=(12,9,len(SUMMARY)+100)).astype('float32')
    table = pd.DataFrame(dict(cell=[f'fixture-{i}' for i in range(12)],
                              split=['train']*8+['primary']*2+['secondary']*2,
                              life=np.arange(400,412),capacity_50=1.04,
                              capacity_100=1.03,capacity_200=1.02))
    table.loc[0,'capacity_200'] = np.nan
    path = tmp_path/'models/lstm-small-10-all-multi.pt'
    train_deep.fit(x,table,10,'lstm',True,1,'cpu')
    first = torch.load(path,weights_only=True)
    x[8:] = 1e6
    table.loc[8:,train_deep.TASKS] *= 5
    train_deep.fit(x,table,10,'lstm',True,1,'cpu')
    second = torch.load(path,weights_only=True)
    for key in ['xm','xs','ym','ys']:
        torch.testing.assert_close(first[key],second[key],atol=0,rtol=0)
    for key in first['state']:
        torch.testing.assert_close(first['state'][key],second['state'][key],atol=0,rtol=0)


def test_evaluation_exports_json_and_horizon_coverage(tmp_path, monkeypatch):
    from src import evaluation

    monkeypatch.setattr(evaluation, 'ART', tmp_path)
    monkeypatch.setattr(evaluation, 'DATA', tmp_path)
    for directory in ('models', 'metrics', 'predictions'):
        (tmp_path/directory).mkdir()
    pd.DataFrame(dict(cell=['cell-a','cell-b'],window=10,split='primary',initial_Ah=1.1,
                      status_50='observed',status_100='observed',status_200='past_eol')).to_parquet(
                          tmp_path/'features.parquet',index=False)
    pd.DataFrame(dict(cell=['cell-a','cell-b'],window=10,split='primary',model='ridge',
                      group='all',task='life',actual=[100,200],predicted=[110,180],inference_ms=1)).to_csv(
                          tmp_path/'predictions/run-fixture.csv',index=False)
    evaluation.evaluate()
    row, = json.loads((tmp_path/'metrics/metrics.json').read_text())
    assert row['mae']==15 and row['r2']==.9
    coverage = pd.read_csv(tmp_path/'metrics/forecast_coverage.csv')
    assert coverage.query("horizon==200").iloc[0]['status']=='past_eol'
