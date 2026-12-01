"""Generate numbered research figures from processed MATR cells and saved predictions."""
import argparse
import json
from textwrap import fill
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import seaborn as sns

from .data_loader import ART, DATA, GRID, load_tables
from .feature_engineering import GROUPS

FIGURES = ART / 'figures'
COLORS = {'train': '#376b84', 'primary': '#00796b', 'secondary': '#b9552a'}
PALETTE = ['#00796b', '#376b84', '#b9552a', '#7b4d86']
TEAL, BLUE, ORANGE, PLUM = PALETTE
INDEX = {}
SOURCE = 'Data from Severson et al., Nature Energy (2019), doi:10.1038/s41560-019-0356-8.'
STEMS = [
    'cycle_life_distribution', 'capacity_trajectories', 'early_capacity', 'voltage_capacity',
    'delta_q', 'incremental_capacity', 'temperature', 'resistance', 'feature_correlation',
    'feature_lifetime', 'cycle_life_prediction', 'future_capacity_prediction', 'residuals',
    'mae_comparison', 'rmse_comparison', 'mape_comparison', 'learning_curves',
    'shap_summary', 'shap_importance', 'window_sensitivity', 'individual_forecasts',
    'soh_trajectory', 'rul_prediction', 'ablation']
LABELS = {'initial_Ah':'Initial capacity', 'latest_Ah':'Latest capacity', 'max_Ah':'Maximum capacity',
          'mean_Ah':'Mean capacity', 'sd_Ah':'Capacity SD', 'fade_Ah_cycle':'Capacity slope',
          'retention':'Capacity retention', 'efficiency':'Coulombic efficiency',
          'charge_min':'Charge duration', 'discharge_min':'Discharge duration',
          'voltage_mean':'Mean discharge voltage', 'voltage_min':'Minimum voltage',
          'voltage_max':'Maximum voltage', 'energy_Wh':'Discharge energy', 'peak_V':'Peak voltage',
          'peak_Ah_V':'Incremental capacity peak', 'delta_mean':'Mean ΔQ', 'delta_var':'Variance of ΔQ',
          'delta_min':'Minimum ΔQ', 'delta_max':'Maximum ΔQ', 'delta_skew':'Skewness of ΔQ',
          'delta_kurt':'Kurtosis of ΔQ', 'log_delta_var':'Log variance of ΔQ',
          'temperature_mean':'Mean temperature', 'temperature_max':'Maximum temperature',
          'temperature_range':'Temperature range', 'initial_IR':'Initial resistance',
          'growth_IR':'Resistance growth'}


def canvas(rows=1, cols=1, size=(8.2, 5.2)):
    return plt.subplots(rows, cols, figsize=size, squeeze=(rows*cols == 1))


def labels(ax, x, y):
    ax.set_xlabel(x)
    ax.set_ylabel(y)


def save(fig, number, title, caption, bottom=.22, top=.84, left=None, right=None):
    stem = f'{number:02d}_{STEMS[number-1]}'
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(bottom=bottom, top=top, left=left or .12, right=right or .96,
                        hspace=.58, wspace=.72 if number==19 else .33)
    fig.text(.045, .967, title, va='top', fontsize=15, fontweight='bold', color='#183847')
    fig.text(.045, .032, fill(caption, width=int(fig.get_figwidth()*16))+'\n'+SOURCE,
             fontsize=7.7, color='#394e58', va='bottom', linespacing=1.5)
    for ext in ('png', 'svg'):
        fig.savefig(FIGURES / f'{stem}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)
    INDEX[number] = dict(number=number,stem=stem,title=title,caption=caption,source=SOURCE)


def persist_index():
    path = FIGURES / 'index.csv'
    rows = dict(INDEX)
    if path.exists():
        for r in pd.read_csv(path).to_dict('records'):
            rows.setdefault(int(r['number']), r)
    pd.DataFrame([rows[i] for i in sorted(rows)]).to_csv(path,index=False)


def trace_plot(frame, y, ylabel, cells, ax):
    for cell, color in zip(cells, PALETTE):
        subset = frame[frame.cell == cell].sort_values('cycle')
        ax.plot(subset.cycle, subset[y], color=color, lw=1.15, label=cell)
    labels(ax, 'Cycle number', ylabel)
    ax.legend(ncol=2)


def eda():
    cells, cycles = load_tables()
    feat = pd.read_parquet(DATA / 'features.parquet').query("window == 100 and split == 'train'")
    train_ids = cells.loc[cells.split == 'train','cell'].tolist()
    sample = train_ids[::max(1,len(train_ids)//3)][:3]
    fig, ax = canvas()
    bins = np.histogram_bin_edges(cells.life,bins='fd')
    for split, color in COLORS.items():
        part = cells[cells.split == split]
        ax.hist(part.life,bins=bins,histtype='step',linewidth=2,color=color,label=f'{split} (n={len(part)})')
    labels(ax, 'Measured cycle life (cycles)', 'Number of batteries')
    ax.legend()
    save(fig,1,'Lifetime across the published partitions','Each observation is one physical cell after continuation merging and the published channel exclusions.')

    fig, ax = canvas()
    for split, color in COLORS.items():
        ids = set(cells.loc[cells.split == split,'cell'])
        for _,part in cycles[cycles.cell.isin(ids)].groupby('cell'):
            part = part[part.cycle>=2]
            ax.plot(part.cycle,part.QDischarge,color=color,lw=.55,alpha=.23,rasterized=True)
    ax.legend(handles=[Line2D([0],[0],color=v,label=k) for k,v in COLORS.items()])
    labels(ax,'Cycle number','Discharge capacity (Ah)')
    save(fig,2,'Measured capacity over cell life','Each line follows one cell. Missing or invalid capacity samples appear as gaps.')

    early = cycles[cycles.cycle.between(2,100)]
    fig,ax = canvas()
    trace_plot(early,'QDischarge','Discharge capacity (Ah)',sample,ax)
    save(fig,3,'Early discharge-capacity variation','Three training cells selected at fixed positions in cohort order. Cycle 1 is omitted as a startup record.')

    cell = sample[0]
    with np.load(DATA/f'{cell}.npz') as archive:
        curves, dqdv = archive['curve'], archive['dqdv']
    fig,ax = canvas()
    for c,color in zip([2,10,50,100],PALETTE):
        ax.plot(curves[c-1],GRID,label=f'Cycle {c}',color=color)
    labels(ax,'Interpolated discharge capacity (Ah)','Terminal voltage (V)')
    ax.legend()
    save(fig,4,'Discharge profiles at four observations',f'Common-grid discharge profiles for {cell} preserve the voltage reference across cycles.')

    fig,ax = canvas()
    for cell_id,color in zip(sample,PALETTE):
        with np.load(DATA/f'{cell_id}.npz') as archive:
            q = archive['curve']
        ax.plot(GRID,q[99]-q[9],label=cell_id,color=color)
    ax.axhline(0,color='#8b9295',ls=':',lw=.9)
    labels(ax,'Terminal voltage (V)','ΔQ₁₀₀₋₁₀(V) (Ah)')
    ax.legend()
    save(fig,5,'Discharge-curve differences at equal voltage','Cycle 100 minus cycle 10. A zero crossing indicates equal interpolated discharge capacity at that voltage.')

    fig,ax = canvas()
    for c,color in zip([2,10,50,100],PALETTE):
        ax.plot(GRID,dqdv[c-1],color=color,label=f'Cycle {c}')
    labels(ax,'Terminal voltage (V)','Discharge dQ/dV (Ah/V)')
    ax.legend()
    save(fig,6,'Incremental capacity through early cycling',f'Reported differential capacity for {cell} on the discharge grid. Peak shapes depend on interpolation, smoothing and measurement noise.')

    for num, field, ylabel, title in [(7,'Tavg','Mean cycle temperature (°C)','Early-cycle temperature'),
                                      (8,'IR','Internal resistance (Ω)','Early-cycle internal resistance')]:
        fig,ax = canvas()
        trace_plot(early,field,ylabel,sample,ax)
        save(fig,num,title,'Per-cycle measurements for the same three training cells shown in the early-capacity comparison.')

    cols = GROUPS['all']
    corr = feat[cols].rename(columns=LABELS).corr(method='spearman')
    fig,ax = canvas(size=(10.8,9.6))
    sns.heatmap(corr,ax=ax,vmin=-1,vmax=1,center=0,cmap='vlag',square=True,
                cbar_kws={'label':'Spearman correlation','shrink':.70})
    ax.tick_params(axis='both',labelsize=7)
    save(fig,9,'Dependence among early measurements','Pairwise Spearman correlations on the training cells at cycle 100. Blank entries have undefined correlation.',
         left=.19,bottom=.23,top=.90)

    fig,axes = canvas(1,3,(11,5))
    for ax,col,label in zip(axes.flat,['log_delta_var','fade_Ah_cycle','growth_IR'],
                           ['log₁₀[var(ΔQ) / Ah²]','Capacity slope (Ah/cycle)','Resistance change (Ω)']):
        ax.scatter(feat[col],feat.life,color=TEAL,s=19,alpha=.8)
        labels(ax,label,'Measured life (cycles)')
        ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,3))
    save(fig,10,'Early measurements versus measured lifetime','Each point represents a training cell. Associations are observational and do not isolate a degradation mechanism.',
         left=.08, bottom=.26)
    persist_index()


def model_figures():
    predictions = pd.read_csv(ART/'predictions/predictions.csv')
    metrics = pd.read_csv(ART/'metrics/model_comparison.csv')
    _,cycles = load_tables()
    candidates = [r for r in json.loads((ART/'metrics/hyperparameters.json').read_text())
                  if r['key'].endswith('-100-all-life') and 'cv_mae' in r]
    model = min(candidates, key=lambda r: (r['cv_mae'], r['key']))['key'].split('-')[0]
    label = {'elastic':'Elastic net','ridge':'Ridge','forest':'Random forest','boost':'Gradient boosting',
             'xgb':'XGBoost','median':'Training median','linear':'Linear regression','svr':'SVR'}[model]
    at100 = predictions.query("group == 'all' and window == 100")
    life = at100.query("model == @model and task == 'life'")
    fig,ax = canvas()
    def parity(ax, frame, unit):
        if frame.empty:
            raise ValueError('Missing predictions for parity plot')
        lo = frame[['actual','predicted']].min().min()
        hi = frame[['actual','predicted']].max().max()
        for split,part in frame.groupby('split'):
            ax.scatter(part.actual,part.predicted,label=split,color=COLORS[split],s=24,alpha=.75)
        ax.plot([lo,hi],[lo,hi],color='#6e7e85',ls=':',lw=1)
        labels(ax,f'Measured ({unit})',f'Predicted ({unit})')
    parity(ax,life,'cycles')
    ax.legend()
    save(fig,11,'Lifetime predictions at cycle 100',f'{label} using all early features, selected by training CV. The dotted line marks equality.')

    fig,axes = canvas(1,3,(11,5))
    for h,ax in zip([50,100,200],axes.flat):
        frame = at100[
            (at100.model==model) & (at100.task==f'capacity_{h}')]
        parity(ax,frame,'Ah')
        ax.set_title(f'+{h} cycles · n={len(frame)}')
    axes.flat[0].legend()
    save(fig,12,'Forecasts of future discharge capacity',f'{label} fitted separately for each horizon. Dots represent cells with available targets at or before end of life.',
         left=.08,bottom=.24,top=.78)

    fig,ax = canvas()
    residual = life.predicted-life.actual
    bins = np.histogram_bin_edges(residual, bins='fd')
    for split, part in life.groupby('split'):
        ax.hist(part.predicted-part.actual,bins=bins,histtype='step',lw=2,color=COLORS[split],label=split)
    ax.axvline(0,color='#677c85',ls=':')
    labels(ax,'Predicted − measured lifetime (cycles)','Number of batteries')
    ax.legend()
    save(fig,13,'Distribution of signed lifetime errors',f'{label} at cycle 100. Positive residuals indicate overprediction of measured lifetime.')

    scores = metrics.query("group == 'all' and window == 100 and task == 'life'")
    for num,metric,unit,title in [(14,'mae','cycles','Mean absolute error'),(15,'rmse','cycles','Root mean squared error'),
                                  (16,'mape','%','Mean absolute percentage error')]:
        order = sorted(scores.model.unique())
        fig,ax = canvas(size=(8.8,7))
        for split,offset in [('primary',-.15),('secondary',.15)]:
            part = scores[scores.split==split].set_index('model').reindex(order)
            yy = np.arange(len(order))+offset
            ax.hlines(yy,part[metric+'_lo'],part[metric+'_hi'],color=COLORS[split],alpha=.65,lw=1.2)
            ax.scatter(part[metric],yy,label=split,color=COLORS[split],s=26)
        ax.set_yticks(np.arange(len(order)),labels=order)
        ax.invert_yaxis()
        ax.set_xlabel(f'{title} ({unit})')
        ax.legend()
        if scores[metric+'_hi'].max() > 15*scores[metric].median():
            ax.set_xscale('log')
        save(fig,num,title+' by model','All-feature lifetime prediction at cycle 100. Bars span the 2.5th–97.5th percentiles of a within-partition battery bootstrap.',
             bottom=.18,left=.19)

    fig,axes = canvas(1,3,(11,5))
    for ax,name in zip(axes.flat,['cnn','lstm','hybrid']):
        info = json.loads((ART/f'models/{name}-100-all-multi.json').read_text())
        history = pd.DataFrame(info['history'])
        ax.plot(history.epoch,history.train,label='Training',color=BLUE)
        ax.plot(history.epoch,history.validation,label='Validation',color=ORANGE)
        ax.set_title(name.upper())
        labels(ax,'Epoch','Masked MSE')
    axes.flat[0].legend()
    save(fig,17,'Neural-network learning curves','Full-width models at cycle 100. Loss is mean squared error in standardized target space across available tasks.',
         left=.08,top=.78,bottom=.25)

    shap_figure()
    fig,axes = canvas(1,2,(10,5.3))
    chosen = dict.fromkeys([model,'forest','cnn-small','lstm-small','hybrid-small','median'])
    for ax,split in zip(axes.flat,['primary','secondary']):
        for name in chosen:
            part = metrics.query("group == 'all' and task == 'life' and split == @split and model == @name").sort_values('window')
            ax.plot(part.window,part.mae,marker='o',markersize=3,label=name)
        ax.set_title(split.capitalize()+' test')
        ax.set_xticks([10,25,50,100])
        labels(ax,'Observation cutoff (cycles)','Lifetime MAE (cycles)')
    axes.flat[1].legend(fontsize=7,ncol=2)
    save(fig,20,'Sensitivity to observation length','Fixed model families are compared across observation windows. The two test cohorts remain disjoint.',
         left=.08,top=.80,bottom=.23)

    example = life[life.split=='primary'].cell.iloc[0]
    trajectory = cycles[(cycles.cell==example) & (cycles.cycle>=2)].set_index('cycle')
    part = at100[(at100.model==model) & (at100.cell==example) & at100.task.str.startswith('capacity_')].copy()
    part['cycle'] = 100+part.task.str.split('_').str[-1].astype(int)
    fig,ax = canvas()
    series = trajectory.loc[:300]
    ax.plot(series.index,series.QDischarge,color=BLUE,label='Measured capacity')
    ax.axvline(100,color=PLUM,ls='--',label='Observation cutoff')
    ax.scatter(part.cycle,part.predicted,color=ORANGE,marker='D',s=34,label=f'{label} forecast',zorder=3)
    labels(ax,'Cycle number','Discharge capacity (Ah)')
    ax.legend()
    save(fig,21,'Individual-cell capacity forecasts',f'{example}, first primary-test cell in the prediction file. Each diamond is a direct forecast from the same 100-cycle prefix.')

    fig,ax = canvas()
    reference = trajectory.loc[2,'QDischarge']
    ax.plot(trajectory.index,100*trajectory.QDischarge/reference,color=TEAL)
    labels(ax,'Cycle number','State of health (% of cycle 2)')
    save(fig,22,'Measured state of health',f'Observed discharge capacity for {example} is expressed as a percentage of its cycle-2 capacity ({reference:.4f} Ah).')

    fig,ax = canvas()
    pred = predictions[(predictions.model==model)&(predictions.group=='all')&(predictions.cell==example)&
                       (predictions.task=='life')].sort_values('window')
    ax.plot(pred.window,(pred.actual-pred.window).clip(lower=0),marker='o',label='From measured life',color=BLUE)
    ax.plot(pred.window,(pred.predicted-pred.window).clip(lower=0),marker='D',label='From predicted life',color=ORANGE)
    ax.set_xticks(pred.window)
    labels(ax,'Observation cutoff (cycles)','Remaining useful life (cycles)')
    ax.legend()
    save(fig,23,'Remaining life across observation windows',f'Each forecast for {example} uses a separate {label} model. Predicted remaining life is bounded below by zero.')

    fig,ax = canvas()
    group_names = ['capacity','voltage','temperature','resistance','all']
    for split,offset in [('primary',-.18),('secondary',.18)]:
        part = metrics.query("model == 'ridge' and window == 100 and task == 'life' and split == @split")
        part = part.set_index('group').reindex(group_names)
        ax.scatter(np.arange(len(group_names))+offset,part.mae,color=COLORS[split],label=split)
    ax.set_yscale('log')
    ax.set_xticks(np.arange(len(group_names)),labels=group_names)
    ax.set_ylabel('Lifetime MAE (cycles)')
    ax.legend()
    save(fig,24,'Feature-group ablation','Ridge regressors fitted separately for each feature group at cycle 100. The axis uses a logarithmic scale.')
    persist_index()


def shap_figure():
    vals = pd.read_csv(ART/'metrics/shap_values.csv')
    importance = pd.read_csv(ART/'metrics/feature_importance.csv')
    data = vals[vals.split=='primary']
    selected = (importance[importance.split=='primary'].nlargest(12,'mean_abs_shap')
                .sort_values('mean_abs_shap').feature)
    fig,ax = canvas(size=(9,6.6))
    rng = np.random.default_rng(23)
    for j,feat in enumerate(selected):
        part = data[data.feature==feat]
        # Percentile ranks give scale-free colors within each feature.
        colors = part.standardized_value.rank(pct=True)
        dot = ax.scatter(part.shap_value,j+rng.uniform(-.18,.18,len(part)),c=colors,
                         norm=Normalize(0,1),cmap='coolwarm',s=12,alpha=.85)
    ax.axvline(0,color='#677c85',ls=':',lw=1)
    ax.set_yticks(np.arange(len(selected)),labels=[LABELS.get(n,n) for n in selected])
    ax.set_xlabel('SHAP contribution to ln(lifetime / cycle)')
    fig.colorbar(dot,ax=ax,label='Within-feature percentile',pad=.02)
    window = int(data.window.iloc[0])
    save(fig,18,'Feature contributions in the random forest',
         f'Primary test, cycle {window}. Each point is one cell. Feature colors rank transformed measurements; positive SHAP values increase the predicted log lifetime.',bottom=.20,left=.24)

    fig, axes = canvas(1, 2, (13.2, 7))
    ax, neural = axes.flat
    occlusion = pd.read_csv(ART/'metrics/deep_occlusion.csv')
    occlusion['absolute_shift'] = occlusion.shift_cycles.abs()
    names = {'QDischarge':'Discharge capacity', 'QCharge':'Charge capacity',
             'IR':'Resistance', 'Tavg':'Mean temperature', 'Tmax':'Maximum temperature',
             'Tmin':'Minimum temperature', 'chargetime':'Charge duration', 'Q(V)':'Discharge curve'}
    ranks = occlusion[occlusion.split=='primary'].groupby('feature').absolute_shift.mean().sort_values().index
    for split,offset in [('primary',-.15),('secondary',.15)]:
        part = importance[importance.split==split].set_index('feature').reindex(selected)
        ax.barh(np.arange(len(selected))+offset,part.mean_abs_shap,height=.28,color=COLORS[split],label=split)
        impact = occlusion[occlusion.split==split].groupby('feature').absolute_shift.mean().reindex(ranks)
        neural.barh(np.arange(len(ranks))+offset,impact,height=.28,color=COLORS[split],label=split)
    ax.set_yticks(np.arange(len(selected)),labels=[LABELS.get(n,n) for n in selected])
    ax.set_xlabel('Mean |SHAP| in ln(lifetime / cycle)')
    ax.set_title('Random forest')
    neural.set_yticks(np.arange(len(ranks)),labels=[names[k] for k in ranks])
    neural.set_xlabel('Mean absolute lifetime shift (cycles)')
    neural.set_title('Small CNN–LSTM')
    neural.legend()
    save(fig,19,'Influence of early measurements on lifetime predictions',
         'The left panel ranks twelve forest features by primary-test mean absolute SHAP contribution. The right panel shows changes in hybrid predictions when each input group is replaced by its training mean. The panels have different units.',
         left=.145,bottom=.20,top=.81)



def generate(eda_only=False):
    sns.set_theme(style='ticks',context='paper',font_scale=1.08,
                  rc={'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                      'axes.labelcolor':'#243d49','axes.edgecolor':'#8d9aa1',
                      'axes.titlesize':11,'legend.frameon':False,'svg.fonttype':'none'})
    eda()
    if not eda_only:
        model_figures()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eda',action='store_true',help='Generate figures 1–10 from measurements only.')
    generate(parser.parse_args().eda)
