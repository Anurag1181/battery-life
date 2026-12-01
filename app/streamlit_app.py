from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_loader import ART,DATA,ROOT,GRID,WINDOWS,HORIZONS,load_tables
from src.classical_models import NAMES
from src.feature_engineering import GROUPS
from src.inference import UPLOAD,domain_flags,estimate,from_upload

st.set_page_config(page_title='Battery life | IIT Kharagpur',layout='wide')
st.sidebar.title('Battery life research')
st.sidebar.caption('IIT Kharagpur · BTP')
st.sidebar.markdown('**Lithium-ion battery capacity and cycle-life prediction**')
pages = ['Dataset overview','Electrochemical analysis','Prediction engine','Model comparison','Explainability','Custom battery upload','Research report']
page = st.sidebar.radio('Workspace',pages)
st.title(page)
st.caption('Anurag Singh · 23CY10005  |  Supervisor · Dr. Tapas Kumar Bandyopadhyay')
if not (DATA/'cells.parquet').exists():
    st.info('Prepare the MATR dataset with python scripts/setup_data.py --download.')
    st.stop()
cells,cycles = st.cache_data(load_tables)()
cell = st.sidebar.selectbox('Reference battery',cells.cell)
row = cells.set_index('cell').loc[cell]
df = cycles[cycles.cell==cell]
w = st.sidebar.select_slider('Observation window (cycles)',WINDOWS,value=100)
with np.load(DATA/f'{cell}.npz') as store:
    curves = store['curve']
    dq = store['dqdv']
def chart(fig):
    fig.update_layout(template='plotly_white',margin=dict(l=10,r=10,t=24,b=10))
    st.plotly_chart(fig,use_container_width=True)
def series(x,y,xlabel,ylabel):
    chart(px.line(x=x,y=y,labels={'x':xlabel,'y':ylabel}))
if page=='Dataset overview':
    a,b,c = st.columns(3)
    a.metric('Batteries',len(cells))
    b.metric('Experimental batches',cells.batch.nunique())
    c.metric('Recorded cycles',f'{len(cycles):,}')
    chart(px.histogram(cells,x='life',color='split',barmode='overlay',labels={'life':'Cycle life (cycles)','split':'Partition'}))
    st.subheader(f'{cell} · capacity history')
    series(df.cycle,df.QDischarge,'Cycle','Discharge capacity (Ah)')
    st.write('Charging policy',row.policy)
elif page=='Electrochemical analysis':
    early = 10 if w>10 else 2
    a,b = st.columns(2)
    with a:
        series(curves[w-1],GRID,'Discharge capacity (Ah)','Voltage (V)')
        series(GRID,dq[w-1],'Voltage (V)','dQ/dV (Ah/V)')
    with b:
        series(GRID,curves[w-1]-curves[early-1],'Voltage (V)',f'Q({w}) − Q({early}) (Ah)')
        series(df.cycle,df.IR,'Cycle','Internal resistance (Ω)')
    series(df.cycle,df.Tavg,'Cycle','Mean temperature (°C)')
    feat = pd.read_parquet(DATA/'features.parquet')
    chart(px.imshow(feat[(feat.window==w)&(feat.split=='train')][GROUPS['all']].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title='Training-cell feature correlations'))
elif page in ['Prediction engine','Custom battery upload']:
    models = [m for m in NAMES if (ART/f'models/{m}-{w}-all-life.joblib').exists()]
    models += [p.name.split(f'-{w}-')[0] for p in sorted((ART/'models').glob(f'*-{w}-all-multi.pt'))]
    if not models:
        st.info('Run the training stages to enable prediction.')
        st.stop()
    candidates = [(json.loads(p.read_text())['cv_mae'],p.name.split('-')[0])
                  for p in (ART/'models').glob(f'*-{w}-all-life.json')]
    default = min(candidates)[1] if candidates else models[0]
    model = st.selectbox('Fitted estimator',models,index=models.index(default))
    h = st.selectbox('Forecast horizon (cycles after observation)',HORIZONS)
    if page=='Custom battery upload':
        st.write('Upload one cell with one row per timestamp, in acquisition order. Discharge current must be negative.')
        st.code(','.join(UPLOAD))
        upload = st.file_uploader('Early measurement CSV',type='csv')
        if upload is None:
            st.stop()
        try:
            df,curves = from_upload(pd.read_csv(upload),w)
            flagged = domain_flags(df,curves,w)
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
            st.stop()
        if flagged:
            st.warning('Outside the observed training range or missing measurements. Prediction withheld. Check '+', '.join(flagged))
            st.stop()
    result = estimate(df,curves,w,model,h)
    a,b,c,d = st.columns(4)
    a.metric('Predicted life',f"{result['life']:.0f} cycles")
    b.metric(f'Capacity at cycle {w+h}',f"{result['capacity_Ah']:.3f} Ah")
    c.metric('Measured SOH',f"{result['soh_pct']:.1f}%" if np.isfinite(result['soh_pct']) else 'Unavailable')
    d.metric('Predicted RUL',f"{result['rul_cycles']:.0f} cycles")
    st.caption('SOH uses cycle 2 as reference. Capacity forecasts are conditional on survival to the requested cycle.')
    observed = df[df.cycle.between(2,w)]
    fig = px.line(observed,x='cycle',y='QDischarge',
                  labels={'cycle':'Cycle','QDischarge':'Discharge capacity (Ah)'})
    fig.add_scatter(x=[w+h],y=[result['capacity_Ah']],mode='markers',
                    name='Forecast',marker=dict(size=11,color='#08786f',symbol='diamond'))
    if page=='Prediction engine' and row.split!='train':
        q = df.set_index('cycle').QDischarge.get(w+h,np.nan)
        if w+h>row.life:
            actual = 'horizon is past measured end of life'
        elif np.isfinite(q):
            actual = f'{q:.3f} Ah'
            fig.add_scatter(x=[w+h],y=[q],mode='markers',name='Measured at horizon',
                            marker=dict(size=11,color='#b9552a',symbol='circle-open'))
        else:
            actual = 'capacity measurement unavailable'
        st.write(f'Held-out {row.split} reference · observed life {row.life} cycles · {actual}')
    chart(fig)
    path = ART/'metrics/model_comparison.csv'
    if path.exists():
        benchmark = pd.read_csv(path)
        benchmark = benchmark[(benchmark.model==model)&(benchmark.window==w)&
                              (benchmark.group=='all')&(benchmark.task.isin(['life',f'capacity_{h}']))]
        with st.expander('Held-out error and uncertainty'):
            st.caption('MAE and 95% cell-bootstrap intervals are in cycles for life and Ah for capacity. Individual prediction intervals are unavailable.')
            st.dataframe(benchmark[['task','split','n','mae','mae_lo','mae_hi']],hide_index=True)
    st.download_button('Download prediction',pd.DataFrame([dict(cell=cell if page=='Prediction engine' else 'uploaded',model=model,window=w,horizon=h,**result)]).to_csv(index=False),'prediction.csv')
elif page=='Model comparison':
    path = ART/'metrics/model_comparison.csv'
    if not path.exists():
        st.info('Run evaluation to view model comparisons.')
        st.stop()
    metrics = pd.read_csv(path)
    task = st.selectbox('Prediction target',metrics.task.unique())
    split = st.radio('Test partition',['primary','secondary'],horizontal=True)
    filt = metrics[(metrics.split==split)&(metrics.task==task)&(metrics.group=='all')]
    st.dataframe(filt[filt.window==w].sort_values('mae'),hide_index=True)
    chart(px.line(filt,x='window',y='mae',color='model',labels={'window':'Observation window (cycles)','mae':'Mean absolute error'}))
    p = pd.read_csv(ART/'predictions/predictions.csv')
    p = p[(p.window==w)&(p.task==task)&(p.split==split)&(p.group=='all')].copy()
    chart(px.box(p.assign(error=p.predicted-p.actual),x='model',y='error',labels={'error':'Signed error (target units)'}))
    for fig in (ART/'figures').glob('17*.png'): st.image(str(fig))
elif page=='Explainability':
    st.write('Attributions quantify model responses to early measurements. Correlated signals and charging policies can share predictive information.')
    for fig in sorted((ART/'figures').glob('*.png')):
        if fig.name[:2] in ['18','19'] or 'occlusion' in fig.name: st.image(str(fig))
    path = ART/'metrics/feature_importance.csv'
    if path.exists(): st.dataframe(pd.read_csv(path))
else:
    for folder,patterns in [(ROOT/'reports',('*',)),(ART/'metrics',('*.csv','*.json')),
                            (ART/'predictions',('predictions.csv',))]:
        for pattern in patterns:
            for f in sorted(folder.glob(pattern)):
                if f.is_file():
                    st.download_button(f.name,f.read_bytes(),f.name,key=str(f))
    figure_dir = ART/'figures'
    if (figure_dir/'index.csv').exists():
        buffer = BytesIO()
        with ZipFile(buffer,'w',compression=ZIP_DEFLATED) as archive:
            for pattern in ('*.png','*.svg','index.csv'):
                for f in sorted(figure_dir.glob(pattern)):
                    archive.write(f,arcname=f.name)
        st.download_button('Download publication figures',buffer.getvalue(),'publication_figures.zip',
                           mime='application/zip')
