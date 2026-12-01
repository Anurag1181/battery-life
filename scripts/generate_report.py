"""Generate the academic report and research presentation from evaluated MATR runs.

Run from any directory using the project Python environment. Missing experiment
artifacts raise an actionable error. A model chosen by training CV anchors the
main results; test leaderboards remain descriptive comparisons.
"""
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape
import json
import math
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
ART = ROOT / 'artifacts'
TITLE = ('Prediction of Lithium-Ion Battery Capacity and Cycle Life from Early '
         'Electrochemical Data Using Classical Machine Learning and Deep Learning')
STUDENT = 'Anurag Singh'
ROLL = '23CY10005'
INSTITUTE = 'Indian Institute of Technology Kharagpur'
SUPERVISOR = 'Dr. Tapas Kumar Bandyopadhyay'
DEPT = 'Department of Metallurgical and Materials Engineering'
INK, MUTED, TEAL, RULE, PALE = '#193042', '#47616D', '#08786F', '#B9CFD1', '#E9F3F2'
MODELS = {'median':'Training median','linear':'Linear regression','ridge':'Ridge',
          'elastic':'Elastic net','svr':'SVR','forest':'Random forest','boost':'Gradient boosting',
          'xgb':'XGBoost','cnn':'CNN','lstm':'LSTM','hybrid':'CNN–LSTM',
          'cnn-small':'Compact CNN','lstm-small':'Compact LSTM','hybrid-small':'Compact CNN–LSTM'}
CLASSICAL = ['median','linear','ridge','elastic','svr','forest','boost','xgb']
DEEP = ['cnn','cnn-small','lstm','lstm-small','hybrid','hybrid-small']
REFS = [
    'Severson, K. A., Attia, P. M., et al. (2019). Data-driven prediction of battery cycle life before capacity degradation. Nature Energy 4, 383–391. DOI 10.1038/s41560-019-0356-8.',
    'Birkl, C. R., Roberts, M. R., McTurk, E., Bruce, P. G. and Howey, D. A. (2017). Degradation diagnostics for lithium ion cells. Journal of Power Sources 341, 373–386. DOI 10.1016/j.jpowsour.2016.12.011.',
    'Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems 30.',
    'MIT, Stanford University and Toyota Research Institute. MATR fast-charging dataset accompanying Severson et al. Project 5c48dd2bc625d700019f3204. https://data.matr.io/1/projects/5c48dd2bc625d700019f3204',
    'Braatz Research Group. LoadData.m and Load Data.ipynb. Data processing code accompanying Severson et al. GitHub repository rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation.',
    'Attia, P. M. Revisit Severson et al. Author-released cycle-life vectors and generation code. GitHub repository petermattia/revisit-severson-et-al.',
    'Microsoft Research. BatteryML. Materials and preprocessing guidance for battery machine learning. https://github.com/microsoft/BatteryML',
]


@dataclass
class Section:
    title: str
    paragraphs: list[str]
    figure: int | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    note: str = ''


def val(x, digits=1):
    if not math.isfinite(x):
        return '—'
    return f'{x:.2e}' if abs(x) >= 1e6 else f'{x:,.{digits}f}'


class Results:
    def __init__(self):
        self.metrics = pd.read_csv(ART/'metrics/model_comparison.csv')
        self.pred = pd.read_csv(ART/'predictions/predictions.csv')
        self.features = pd.read_parquet(ROOT/'data/processed/features.parquet')
        self.cells = pd.read_parquet(ROOT/'data/processed/cells.parquet')
        self.cycles = pd.read_parquet(ROOT/'data/processed/cycles.parquet')
        self.summary = json.loads((ART/'metrics/dataset_summary.json').read_text())
        self.derived = pd.read_csv(ART/'metrics/derived_metrics.csv')
        self.shap = pd.read_csv(ART/'metrics/feature_importance.csv')
        self.occlusion = pd.read_csv(ART/'metrics/deep_occlusion.csv')
        self.params = json.loads((ART/'metrics/hyperparameters.json').read_text())
        self.figures = pd.read_csv(ART/'figures/index.csv').set_index('number')
        if self.cells.cell.nunique() != 124 or self.cells.split.value_counts().to_dict() != {'train':41,'primary':43,'secondary':40}:
            raise ValueError('The academic report requires the verified MATR cohort and published partitions.')
        choices = [p for p in self.params if p['key'].endswith('-100-all-life') and 'cv_mae' in p]
        self.anchor = min(choices,key=lambda p:(p['cv_mae'],p['key']))['key'].split('-')[0]

    def metric(self,model=None,task='life',split='primary',window=100,group='all'):
        mask = dict(model=model or self.anchor,task=task,split=split,window=window,group=group)
        rows = self.metrics
        for key,value in mask.items():
            rows = rows[rows[key]==value]
        if len(rows)!=1:
            raise ValueError(f'Expected one metric row for {mask}, found {len(rows)}. Run evaluation first.')
        return rows.iloc[0]

    def figure(self,n):
        entry = self.figures.loc[n]
        return ART/'figures'/f'{entry.stem}.png',str(entry.caption)

    def pair(self,model=None,**kw):
        return [self.metric(model=model,split=s,**kw) for s in ('primary','secondary')]

    def maepair(self,model=None,**kw):
        return ' / '.join(val(m.mae) for m in self.pair(model,**kw))


def sections(r):
    anchor = MODELS[r.anchor]
    primary,secondary = r.pair()
    base1,base2 = r.pair('median')
    cells = r.cells
    exemplar = cells[cells.split=='primary'].iloc[0]
    case = r.pred[(r.pred.cell==exemplar.cell)&(r.pred.window==100)&(r.pred['group']=='all')&(r.pred.model==r.anchor)]
    life = case[case.task=='life'].iloc[0]
    case_q = r.cycles[(r.cycles.cell==exemplar.cell)].set_index('cycle').QDischarge
    ref,latest = case_q.loc[2],case_q.loc[100]
    feature100 = r.features[r.features.window==100]
    reg_rows = []
    for name in CLASSICAL:
        p,s = r.pair(name)
        reg_rows.append([MODELS[name],val(p.mae),val(s.mae),val(p.rmse),val(s.rmse)])
    deep_rows = []
    for name in DEEP:
        p,s = r.pair(name)
        training = next(v for v in r.params if v['key']==f'{name}-100-all-multi')
        deep_rows.append([MODELS[name],str(len(training['history'])),val(p.mae),val(s.mae),val(s.bias)])
    deep_results = r.metrics[(r.metrics.task=='life') & (r.metrics['group']=='all') & (r.metrics.window==100) & r.metrics.model.isin(DEEP)]
    deep_by_split = deep_results.groupby('split').mae.agg(['min','max'])
    outcomes = []
    for h in (50,100,200):
        p,s = r.pair(task=f'capacity_{h}')
        outcomes.append([str(h+100),str(int(p.n)),str(int(s.n)),val(p.mae,4),val(s.mae,4)])
    windows = []
    for w in (10,25,50,100):
        p,s = r.pair(window=w)
        windows.append([str(w),val(p.mae),val(s.mae),val(p.r2,2),val(s.r2,2)])
    abl = [[g.title(),r.maepair('ridge',group=g)] for g in ('capacity','voltage','temperature','resistance','variance','all')]
    logical = []
    for b,df in cells.groupby('batch'):
        logical.append([str(b),str(r.summary['raw_counts'][int(b)-1]),str(len(df)),str(sum(df.split=='train')),
                        str(sum(df.split=='primary')),str(sum(df.split=='secondary'))])
    life_rows = [[s.title(),str(len(g)),str(int(g.life.min())),val(g.life.median(),0),str(int(g.life.max()))]
                 for s,g in cells.groupby('split',sort=False)]
    mechanism = [
        ['Capacity and retention','Available charge; conditioning, loss of lithium inventory or active material.'],
        ['Coulombic efficiency','Charge imbalance; parasitic reactions, integration error or protocol effects.'],
        ['Resistance growth','Film, contact and charge-transfer contributions; sensitive to temperature.'],
        ['Peak voltage and height','Shape of the discharge profile; stoichiometry, kinetics and smoothing.'],
        ['Temperature span','Heat generation and heat removal; sensor position and thermal boundary conditions.'],
        ['Energy and duration','Accessible charge, operating voltage, polarization and applied current.']]
    guards = [
        ['Splitting','Physical battery','Preserve each battery ID across its cycle records and supervised targets.'],
        ['Windowing','Cycle N','Read features only from cycles through N. Future capacity is available to target construction.'],
        ['Feature preparation','Training fold','Learn medians and scale parameters inside each classical validation fold.'],
        ['Neural training','Training subset','Fit input and target scaling on fitting cells; monitor held-in validation loss.'],
        ['Reporting','Held-out battery','Keep primary and secondary scores separate; count eligible cells for each horizon.']]
    case_rows = []
    for item in case.itertuples():
        cap = item.task.startswith('capacity_')
        if not cap and item.task != 'life':
            continue
        case_rows.append([f'Cycle {100+int(item.task.split("_")[1])} (Ah)' if cap else 'Total life (cycles)',
                          val(item.actual,4 if cap else 1),val(item.predicted,4 if cap else 1)])
    periods = feature100[['status_50','status_100','status_200']].apply(lambda s:s.value_counts()).fillna(0)
    count_text = ', '.join(f'{int(periods.get(col,pd.Series(dtype=int)).get("past_eol",0))} at +{h}'
                           for col,h in zip(periods,(50,100,200)))
    training_shape = [v for v in r.params if v['key']=='hybrid-100-all-multi'][0]
    primary_shap = r.shap[r.shap.split=='primary'].nlargest(2,'mean_abs_shap')
    shifts = r.occlusion[r.occlusion.split=='primary'].copy()
    shifts['absolute_cycles'] = shifts.shift_cycles.abs()
    worst_group = shifts.groupby('feature').absolute_cycles.mean().sort_values(ascending=False).iloc[:1]
    derived = r.derived[(r.derived.model==r.anchor)&(r.derived.window==100)&(r.derived['group']=='all')]
    soh_mae = derived[derived.task=='soh_100'].set_index('split').mae
    rul_mae = derived[derived.task=='rul'].set_index('split').mae
    arch_fit = len(training_shape['training_cells'])
    arch_val = len(training_shape['validation_cells'])
    pitch = (f'At cycle 100, {anchor} was the lowest-cross-validation-MAE all-feature classical life model. '
             f'It achieved mean absolute errors of {val(primary.mae)} cycles on the primary test and '
             f'{val(secondary.mae)} cycles on the secondary test. The corresponding training-median errors '
             f'were {val(base1.mae)} and {val(base2.mae)} cycles.')
    conclusions = (f'Using the fixed {anchor} model at the 100-cycle cutoff, the primary and secondary '
                   f'life MAEs differed by {val(abs(primary.mae-secondary.mae))} cycles. '
                   f'The observed range of released cell lifetimes was {int(cells.life.min())}–{int(cells.life.max())} cycles. '
                   'A single error average therefore has different practical meaning for a short-lived and a long-lived cell.')
    return [
        Section('Abstract', [
            'This project asks whether measurements collected early in a cell’s life can predict the number of cycles it will deliver before reaching its prescribed capacity threshold. The same observation window supports a second, shorter-range question about future discharge capacity. These outcomes have different units and different rules for eligibility.',
            f'The analysis used three corrected MATR MATLAB batches, retained {len(cells)} distinct LFP/graphite cells and evaluated batteries on the published primary and secondary partitions. Across four observation windows, classical regressors consumed electrochemical summary features and independent neural models learned from curves, sequences or both.',
            pitch, 'Remaining life follows from the predicted lifetime and current cycle. Present state of health uses the measured discharge capacity at cycle 2 as its reference. Grouped validation and per-cell prediction records make it possible to inspect both partition averages and individual misses.'],
            columns=['Report guide','Pages'], rows=[['Context, cohort and outcomes','3–6'],['Early electrochemical observations','7–11'],['Validation and model families','12–14'],['Held-out results and explanations','15–23'],['Conclusions and references','24–25']],
            note='Keywords: lithium-ion cells, fast charging, capacity forecasting, cycle life, voltage curves, grouped validation.'),
        Section('Research scope and prior work', [
            'Accelerated cell testing creates a tension between information and time. A laboratory can wait for the capacity to cross an end-of-life threshold or use a short, common observation window to estimate the outcome earlier. A useful prognostic model needs an evaluation cohort independent of its feature fitting and model selection.',
            'Severson et al. studied commercial fast-charged LFP/graphite cells and identified early differences between voltage-resolved discharge curves as predictors of later life [1]. Matching the released cohort and tests makes the present model comparisons interpretable against that setting. The estimators and search spaces here are implementations for this project.',
            'Birkl et al. investigated how losses of lithium inventory and positive or negative active material affect cell responses [2]. Their controlled diagnostic setting supports physically motivated feature design. The present inputs come from cycling under load, where kinetic and thermal effects add further variation.',
            'Lundberg and Lee formalized additive feature attributions [3]. Attributions quantify how the fitted prediction changes relative to a reference. Their interpretation depends on the model, the output scale and how correlated measurements are represented.'],
            note='Research objectives: predict total life and future capacity, quantify sensitivity to observation length, and evaluate what early measurements contribute.'),
        Section('Experimental population', [
            'The MATR experiments used commercial A123 APR18650M1A lithium iron phosphate/graphite cells with nominal capacity 1.1 Ah under controlled fast charging [1,4]. The published study varied charging policies, maintained a 30 °C chamber and discharged the cells at 4C to 2.0 V. Thus a change in cell temperature during a cycle can remain informative even with controlled ambient temperature. Cycle life denotes the released outcome associated with the 80% nominal-capacity criterion (0.88 Ah).',
            'An experimental channel can continue a cell from an earlier run. Treating that channel as a new cell would inflate the sample count and could place measurements from the same physical battery in two partitions. Five continuations are assigned to their batch-one IDs. The reference exclusions remove incomplete or flagged channels [5].',
            f'The retained cohort contains {len(cells)} distinct cells and {r.summary["cycles"]:,} cell-cycle summary rows. The adjusted raw life descriptor differs from the author-published benchmark label in {r.summary["raw_label_differences"]} cells. The benchmark uses the published vectors and preserves both values in the cohort table [6]. The table below records the independent evaluation units by originating batch.'],
            columns=['Batch','Raw channels','Retained','Train','Primary','Secondary'],rows=logical),
        Section('Life distribution and batch composition', [
            'The two test cohorts answer complementary questions. The primary test draws from the first two batches using the published index rule. The secondary test comprises retained cells from the third experimental batch. Differences may reflect population composition, charge policies or instrumentation.',
            'Lifetime range affects MAE, RMSE and R² differently. A model can have a small typical error and still make a large miss on a rare long-lived cell. All released eligible cell labels enter the comparison, including extreme outcomes.'],1,
            ['Partition','Cells','Minimum','Median','Maximum'],life_rows,'Life statistics use cycles to the released end-of-life label.'),
        Section('Prediction targets and eligibility', [
            'At cutoff N the model receives only measurements obtained through N. Total-life regression estimates the released end-of-life label. Capacity forecasting estimates discharge Ah at exactly N + h. A missing summary or a cell already beyond its life label has no supervised capacity value at that horizon.',
            f'At the 100-cycle cutoff the counts of cells already past end of life by each target cycle, across all three partitions, were {count_text}. The denominator for each held-out capacity metric is the number of observed eligible targets.',
            'State of health at an observed cycle is 100 times measured discharge capacity divided by the cycle-2 discharge capacity. This reference is cell-specific. RUL equals predicted total life minus the current cycle, clipped at zero. Future SOH error can be calculated by applying the same capacity reference to both forecast and observation.'],
            columns=['Output','Measurement unit','Evaluation population'],rows=[
                ['Total life','Cycles','Held-out cells with released labels'],['Capacity at N + h','Ah','Held-out cells with observed, eligible targets'],
                ['Current SOH','% of cycle-2 capacity','Cells with usable reference and current measurements'],
                ['RUL','Cycles remaining','Held-out cells with a life prediction at N']]),
        Section('Observed capacity trajectories', [
            'Discharge capacity integrates the current delivered to a voltage limit. It depends on the amount of accessible charge, the operating rate, temperature and polarization. Early activation and short-term fluctuations can obscure a long-run capacity trend.',
            'The cutoff defines the information budget. The complete trajectory is useful for retrospective inspection and for constructing future targets. Model input at a given cutoff is taken only from the observed prefix. A shallow early slope makes extrapolation to an end-of-life crossing especially sensitive to noise.'],2),
        Section('Voltage alignment and difference curves', [
            'Comparing capacity at equal terminal voltage exposes differences in the shape of discharge. The analysis aligns curves on a common voltage grid and calculates later minus earlier capacity at each sampled voltage. Variance along the voltage axis measures the spread of this change.',
            'For the 100-cycle benchmark the later curve is cycle 100 and the earlier curve is cycle 10. The 25- and 50-cycle comparisons also use cycle 10 as the reference. The 10-cycle experiment uses cycle 2 so that both endpoints lie inside the observation window.',
            'Log variance offers a one-dimensional benchmark. Mean, extrema, skewness and kurtosis capture other aspects of the same difference. These summaries can respond to local changes in shape even when the net discharge capacity changes little.'],5),
        Section('Incremental capacity and polarization', [
            'The derivative dQ/dV describes how much capacity passes through a particular voltage interval. Plateaus in the discharge curve can yield prominent derivative peaks. Their positions and sizes depend on the electrode responses and the current-dependent overpotential.',
            'Discrete differentiation amplifies high-frequency noise. Smoothing the voltage-aligned capacity profile before computing peak features makes the procedure reproducible. Grid spacing, smoothing bandwidth and trace coverage still influence peak location and height.',
            'SEI growth can consume cyclable lithium and increase impedance. Loss of accessible active material can alter the capacity associated with particular voltage ranges. Under fast charging, a plating hypothesis requires independent evidence. These processes can overlap in a full-cell trace [2].'],6),
        Section('Temperature, resistance and energy', [
            'Increasing internal resistance produces a larger voltage drop at equal current. A cell may then reach its prescribed voltage limit sooner, reducing the delivered energy. Pulse-resistance measurements also depend on the state of charge, measurement protocol and temperature.',
            'Temperature rise reflects both heat generation and removal. A charging policy can influence heating and eventual lifetime, so a thermal feature can encode the protocol as well as a physical state of the cell. Thermocouple placement and chamber conditions introduce additional variability.',
            'The feature set includes mean and maximum temperature, the typical within-cycle temperature span, and the change in internal resistance over the window. Discharge energy integrates voltage against delivered capacity, while charge and discharge durations describe operation under the applied policy.'],8),
        Section('Electrochemical feature families', [
            'Feature ablations group quantities by measurement type. An all-feature model may learn combinations across these groups. Several descriptors arise from the same sensor trace and can carry similar information. The table gives candidate physical associations for interpreting the fitted relationships.',
            'A positive or negative regression coefficient depends on feature scaling and correlation with other predictors. A within-family ablation evaluates the information available from that family when a fixed estimator is used. A causal intervention on the corresponding material property would require a separate experiment.'],
            columns=['Signal family','Possible physical or experimental influences'],rows=mechanism),
        Section('Training and information boundaries', [
            'The battery is the independent sampling unit. Every observation window, capacity target and sequence belonging to a given cell remains under its original training or test ID. A cycle-level random split would let the model recognize an already observed trajectory.',
            'Predictive features use a fixed allowlist of measured quantities. Life labels, post-cutoff resistance, later temperatures and future capacities enter only target construction or retrospective visualisation. Validation folds are formed from training batteries.'],columns=['Stage','Boundary','Operation'],rows=guards),
        Section('Classical regression models', [
            'The median baseline predicts a constant learned from the training targets. Ordinary linear regression provides an unregularized comparison. Ridge penalizes large squared coefficients; elastic net combines shrinkage with sparsity. These approaches can use correlated electrochemical features differently.',
            'SVR supports nonlinear responses through a kernel. Random forests average predictions from many randomized trees. Gradient boosting and XGBoost fit additive tree ensembles. Limited independent batteries constrain the evidence for increasingly complex interactions.',
            'For cycle-life regression each nonconstant classical model predicts log life. The evaluation first applies the inverse transformation to obtain cycles. The tuning criterion is mean absolute error on held-in folds of training batteries. Imputation and scaling are fitted independently in each fold.',
            f'{anchor} anchors the main 100-cycle life comparison because it obtained the lowest grouped training-CV MAE among all-feature classical candidates. Individual test scores serve as performance measurements after tuning. The single-feature log-variance ridge result is reported separately in the ablation analysis.']),
        Section('Neural representations and optimization', [
            'The 1D CNN applies convolution, normalization, nonlinear activation and pooling to the early and cutoff voltage profiles. The LSTM reads the ordered cycle-summary measurements. The hybrid encodes each cycle’s voltage curve before a recurrent layer models its evolution alongside summary measurements.',
            'Each model has one output head for log lifetime and another for the three future capacities. A mask excludes unavailable targets from the training loss. Standardized targets prevent the units of one task from dominating simply because of their scale.',
            f'The 100-cycle hybrid used {arch_fit} batteries for fitting and {arch_val} for validation. The training loop uses AdamW, gradient clipping, dropout, adaptive learning-rate reduction and checkpoint selection on validation loss. Compact versions reduce channel counts and recurrent widths.',
            'Training and validation losses measure standardized multitask error. Their magnitude cannot be interpreted directly as MAE in cycles or Ah. Held-out performance is evaluated after reversing the output transformations.'],17),
        Section('Cycle-life results for classical models', [
            pitch, 'The table fixes the feature family and observation window. Primary and secondary metrics refer to different batteries. RMSE emphasizes unusually large misses; MAE weights each cycle of absolute error equally.'],11,
            ['Model','Primary MAE','Secondary MAE','Primary RMSE','Secondary RMSE'],reg_rows,
            'All entries are in cycles. Models use the first 100 cycles and all engineered features.'),
        Section('Cycle-life results for neural models', [
            f'At 100 cycles the deep models use the same {int(primary.n)} primary and {int(secondary.n)} secondary test cells as the classical models. Their optimisation includes capacity horizons as auxiliary targets. The input representation and the number of independent fitting cells also differ between model families.',
            f'Across these six architectures primary MAE ranged from {val(deep_by_split.loc["primary","min"])} to {val(deep_by_split.loc["primary","max"])} cycles. On the secondary batch the range was {val(deep_by_split.loc["secondary","min"])} to {val(deep_by_split.loc["secondary","max"])} cycles.',
            'A smaller model may fit a more stable mapping on a small cohort, while a larger one may capture additional shape information. Inspect the paired rows for each architecture. Positive bias indicates overprediction of life on average. Epoch counts include the early-stopping patience period where applicable.'],
            columns=['Architecture','Epochs run','Primary MAE','Secondary MAE','Secondary bias'],rows=deep_rows,
            note='MAE and bias are in cycles. The compact models were trained independently.'),
        Section('Future capacity forecasting', [
            f'Using {anchor} with all features at cycle 100, each row forecasts capacity at a specified future cycle. Eligible counts can decrease with horizon through end of life or an unavailable measurement. Errors in the table are absolute Ah differences.',
            'The life-CV anchor is retained when discussing capacity here so that the estimator family is fixed. The complete results also include separate training-CV hyperparameter tuning for each capacity target. Short-horizon errors can be numerically small when delivered capacities occupy a narrow range.',
            'Capacity errors at different horizons need not increase monotonically. The target changes, and selecting surviving cells changes the evaluation population. A paired comparison over common eligible cells would isolate part of this effect.'],12,
            ['Target cycle','Primary n','Secondary n','Primary MAE (Ah)','Secondary MAE (Ah)'],outcomes),
        Section('State of health and remaining life', [
            f'For the first primary-test cell in published order ({exemplar.cell}), observed cycle-2 discharge capacity was {val(ref,4)} Ah and cycle-100 capacity was {val(latest,4)} Ah. The resulting measured SOH at cycle 100 was {val(100*latest/ref,2)}%.',
            f'For the same cell, {anchor} estimated total life as {val(life.predicted)} cycles. Subtracting the observation cutoff and applying the zero lower bound gives a predicted RUL of {val(max(0,life.predicted-100))} cycles. The label implies {val(max(0,life.actual-100))} remaining cycles.',
            f'At the +100-cycle horizon, derived SOH MAEs were {val(soh_mae.primary,2)} and {val(soh_mae.secondary,2)} percentage points for the primary and secondary tests. The corresponding cycle-100 RUL MAEs were {val(rul_mae.primary)} and {val(rul_mae.secondary)} cycles.',
            'A ratio above 100% can arise when delivered capacity rises relative to the chosen early reference. The EOL criterion uses nominal rated capacity, while the SOH trace uses the cell’s measured cycle-2 value. Both reference choices must be recorded to interpret a plot.'],22),
        Section('Sensitivity to observation length', [
            'To study the value of waiting for additional cycling, hold the estimator family, feature group and test partition fixed. The table uses the study’s fixed 100-cycle CV-selected model family. Hyperparameters are selected within training data for each window.',
            'Longer windows supply more temporal separation for the difference curve and more cycles for fitting a capacity slope. Longer observation also costs test time. The 10-cycle feature uses a different reference cycle, so part of the difference at that cutoff reflects the reference choice.'],20,
            ['Observed cycles','Primary MAE','Secondary MAE','Primary R²','Secondary R²'],windows,
            'MAE is in cycles. The fixed estimator enables comparison across cutoffs.'),
        Section('Feature-family ablations', [
            'Ridge regressions are refit using a single predefined feature group, including capacity and time, voltage-related quantities, thermal summaries, or internal resistance. The variance row uses only log variance of the aligned difference curve.',
            'The logarithmic scale displays errors across feature groups. A group can perform well on its own and still be redundant once another group is available. Differences among these results describe this data representation, estimator and split. They do not identify the mechanism responsible for a cell’s eventual failure.'],24,
            ['Available early inputs','Primary / secondary MAE (cycles)'],abl),
        Section('Model explanations', [
            'The 100-cycle random forest attributes its log-life output to the fitted input features using SHAP. Each attribution is interpreted relative to the model’s reference value. A mean absolute attribution describes typical influence regardless of direction. The feature ranking applies to this trained forest [3].',
            f'The largest primary-test mean absolute SHAP contributions were {primary_shap.iloc[0].feature} ({val(primary_shap.iloc[0].mean_abs_shap,3)}) and {primary_shap.iloc[1].feature} ({val(primary_shap.iloc[1].mean_abs_shap,3)}) in natural-log lifetime units. The largest average compact-hybrid response occurred when {worst_group.index[0]} was occluded, giving a mean absolute shift of {val(worst_group.iloc[0])} cycles.',
            'Occlusion provides a complementary sensitivity test for the neural model. Replacing part of an input and measuring the prediction shift probes the fitted response to that perturbation. If several inputs encode the same signal, removing any one can underestimate their joint importance.',
            'Voltage-derived associations are compatible with changing polarization and electrode utilization. Direct evidence for lithium plating, SEI formation or active-material loss would require additional measurements. Feature importance is a basis for choosing follow-up experiments.'],19),
        Section('Error analysis and uncertainty', [
            f'For {anchor}, the primary test MAE was {val(primary.mae)} cycles with a cell-bootstrap 95% interval of {val(primary.mae_lo)}–{val(primary.mae_hi)}. On the secondary test the corresponding interval was {val(secondary.mae_lo)}–{val(secondary.mae_hi)} cycles around {val(secondary.mae)}.',
            f'The mean signed errors were {val(primary.bias)} and {val(secondary.bias)} cycles on the primary and secondary tests. Positive values indicate predicted lives longer than the labels. The median absolute errors were {val(primary.median_ae)} and {val(secondary.median_ae)} cycles.',
            'These intervals condition on the fitted parameters and resample batteries in the selected partition. They summarize uncertainty in a test statistic. Individual-cell prediction intervals need a separately validated calibration procedure.'],13),
        Section('A held-out cell in detail', [
            f'Cell {exemplar.cell} was selected by position as the first primary-test ID. Its recorded charging policy was {exemplar.policy}. All predictions below use the first 100 cycles and {anchor}. Each capacity target has a separately fitted classical regressor.',
            'Inspecting a fixed example links an aggregate test score to a physical trajectory. A model can make a close near-term capacity prediction yet misestimate the later time at which the cell crosses its end-of-life threshold. The two targets contain different amounts of information about subsequent degradation.'],
            figure=21,columns=['Outcome','Observed','Predicted'],rows=case_rows,
            note='A missing target is omitted from this table. The plots and prediction export retain the evaluation population for each task.'),
        Section('Limitations, conclusions and future work', [
            conclusions, 'The cohort covers one commercial chemistry and a limited laboratory setting. Shared protocols and correlated sensors limit attribution of a change in predictive error to one physical mechanism. The secondary test is an important transfer check within this study.',
            f'A data-quality review of an initial held-out error revealed an invalid voltage trace. The final run masks {r.summary["invalid_early_traces"]} early-cycle traces across the cohort based on capacity validity and the 1.5–4.2 V voltage range. The review involved the published test cohort, so an independent batch would strengthen confirmation of the final estimates.',
            'Prospective validation could reserve an entirely new manufacturing batch or charging policy family before fitting a model. Comparing a new cell with the training range is a useful first screen. Sensor response, current profile and thermal environment should also be checked before relying on a forecast.',
            'A second study could collect low-rate diagnostic cycles or independent electrode measurements at predeclared times. Paired diagnostic and cycling observations could test whether voltage-curve changes correspond to a particular degradation mode. Additional cells would also allow repeated training splits and calibration of individual forecasts.']),
        Section('References and reproducibility', REFS, note='The repository includes references.bib, dataset checksums, model hyperparameters, per-cell predictions, evaluation tables and the figure index. Run the documented reporting command after evaluating the models and generating figures.'),
    ]


def register_fonts():
    import matplotlib
    fonts = Path(matplotlib.get_data_path())/'fonts/ttf'
    for name,file in [('Body','DejaVuSerif.ttf'),('Heading','DejaVuSans-Bold.ttf'),
                      ('Label','DejaVuSans.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))


def paragraph(canvas, value, x, y, width, font='Body', size=10.6, leading=16.5, color=INK):
    style = ParagraphStyle('text',fontName=font,fontSize=size,leading=leading,textColor=colors.HexColor(color))
    item = Paragraph(escape(str(value)),style)
    _,height = item.wrap(width,1000)
    item.drawOn(canvas,x,y-height)
    return y-height


def pdf_table(canvas,cols,rows,x,y,width):
    def pieces(value,header):
        return Paragraph(escape(str(value)),ParagraphStyle('cell',fontName='Heading' if header else 'Label',
                             fontSize=8.5,leading=12,textColor=colors.white if header else colors.HexColor(INK)))
    largest = [max(len(str(row[i])) for row in [cols,*rows]) for i in range(len(cols))]
    weights = np.sqrt(np.maximum(largest,8))
    if len(cols)==2 and max(largest)>60:
        weights = [0.29,0.71]
    if len(cols)==3 and largest[-1]>70:
        weights = [0.22,0.22,0.56]
    widths = width * np.array(weights)/sum(weights)
    data = [[pieces(s,i==0) for s in row] for i,row in enumerate([cols,*rows])]
    table = Table(data,colWidths=widths.tolist())
    table.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor(TEAL)),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor(PALE)]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LINEBELOW',(0,-1),(-1,-1),0.4,colors.HexColor(RULE)),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    _,height = table.wrap(width,1000)
    table.drawOn(canvas,x,y-height)
    return y-height


def pdf(r,book):
    register_fonts()
    w,h = A4
    x,width = 47,w-94
    cv = Canvas(str(OUT/'academic_report.pdf'),pagesize=A4)
    cv.setTitle(TITLE)
    cv.setAuthor(STUDENT)
    cv.setSubject('B.Tech project on early battery lifetime and capacity forecasting')
    def rule(y):
        cv.setStrokeColor(colors.HexColor(RULE))
        cv.line(x,y,w-x,y)
    def footer(page):
        rule(47)
        cv.setFillColor(colors.HexColor(MUTED))
        cv.setFont('Label',8)
        cv.drawString(x,31,f'{STUDENT}   |   {ROLL}')
        cv.drawRightString(w-x,31,f'{page} / {len(book)+1}')
    paragraph(cv,INSTITUTE,x,h-78,width,'Heading',12,18,TEAL)
    rule(h-110)
    paragraph(cv,'Bachelor of Technology project report',x,h-167,width,'Label',13,20,MUTED)
    y = paragraph(cv,TITLE,x,h-210,width,'Body',30,43)
    y = paragraph(cv,STUDENT,x,y-55,width,'Heading',17,24)
    paragraph(cv,f'Roll number {ROLL}',x,y-5,width,'Label',11,17,MUTED)
    y = paragraph(cv,'Project supervisor',x,232,width,'Label',10,15,TEAL)
    y = paragraph(cv,SUPERVISOR,x,y-7,width,'Heading',14,20)
    paragraph(cv,DEPT,x,y-3,width,'Label',11,16,MUTED)
    footer(1)
    cv.showPage()
    for page,sec in enumerate(book,2):
        paragraph(cv,'B.Tech Project   /   Battery prognostics',x,h-31,width,'Label',8,13,TEAL)
        rule(h-53)
        cv.bookmarkPage(f'p{page}')
        cv.addOutlineEntry(sec.title,f'p{page}')
        y = paragraph(cv,sec.title,x,h-75,width,'Heading',21,29)-18
        for p in sec.paragraphs:
            y = paragraph(cv,p,x,y,width)-10
        if sec.columns:
            y = pdf_table(cv,sec.columns,sec.rows,x,y,width)-11
        if sec.note:
            y = paragraph(cv,sec.note,x,y,width,'Label',8.5,13,MUTED)-10
        if sec.figure is not None:
            path,cap = r.figure(sec.figure)
            label = f'Figure {sec.figure}. {cap}'
            sty = ParagraphStyle('caption',fontName='Label',fontSize=8,leading=11,textColor=colors.HexColor(MUTED))
            caption = Paragraph(escape(label),sty)
            _,cap_h = caption.wrap(width,1000)
            available = max(0,y-64-cap_h)
            with PILImage.open(path) as im:
                iw,ih = im.size
            scale = min(width/iw,available/ih)
            if scale*ih<62:
                raise ValueError(f'Figure does not fit on page {page}: {sec.title}')
            cw,ch = iw*scale,ih*scale
            cv.drawImage(str(path),x+(width-cw)/2,y-ch,cw,ch,preserveAspectRatio=True,mask='auto')
            caption.drawOn(cv,x,y-ch-cap_h-3)
            y -= ch+cap_h+3
        if y < 48:
            raise ValueError(f'Page overflow on {page}: {sec.title}. Reduce content or revise layout.')
        footer(page)
        cv.showPage()
    cv.save()


def rgb(value):
    return RGBColor.from_string(value.lstrip('#'))


def text_box(slide,value,x,y,w,h,size=18,color=INK,bold=False,family='DejaVu Sans'):
    shape = slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0)
    frame.margin_top = frame.margin_bottom = Inches(0)
    for i,line in enumerate(value.splitlines()):
        p = frame.paragraphs[0] if i==0 else frame.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.name = family
        p.font.color.rgb = rgb(color)
        p.space_after = Pt(6)
    return shape


def rect(slide,x,y,w,h,color):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x), Inches(y),Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(color)
    sh.line.fill.background()


def add_image(slide,path,x,y,w,h):
    with PILImage.open(path) as im:
        iw,ih = im.size
    scale = min(w/iw,h/ih)
    cw,ch = iw*scale,ih*scale
    slide.shapes.add_picture(str(path),Inches(x+(w-cw)/2),Inches(y+(h-ch)/2),Inches(cw),Inches(ch))


def add_slide_table(slide,cols,rows,x,y,w,h):
    table = slide.shapes.add_table(len(rows)+1,len(cols),Inches(x),Inches(y), Inches(w), Inches(h)).table
    for i,row in enumerate([cols,*rows]):
        for j,cell in enumerate(row):
            item = table.cell(i,j)
            item.fill.solid()
            item.fill.fore_color.rgb = rgb(TEAL if i==0 else (PALE if i%2 else '#FFFFFF'))
            item.margin_left = Inches(.09)
            item.margin_right = Inches(.06)
            item.text = str(cell)
            p = item.text_frame.paragraphs[0]
            p.font.name = 'DejaVu Sans'
            p.font.size = Pt(11.5 if len(cols)>4 else 13)
            p.font.bold = i==0
            p.font.color.rgb = rgb('#FFFFFF' if i==0 else INK)


def ppt(r,book):
    deck = Presentation()
    deck.slide_width,deck.slide_height = Inches(13.333),Inches(7.5)
    deck.core_properties.title = TITLE
    deck.core_properties.author = STUDENT
    anchor = MODELS[r.anchor]
    p,s = r.pair()
    sections_by_title = {item.title:item for item in book}
    def template(title):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        text_box(slide,'IIT Kharagpur     /     B.Tech project',.65,.28,9,.28,11,TEAL,True)
        text_box(slide,title,.65,.79,12.06,.8,30,INK,True)
        rect(slide,.65,1.67,12.04,.018,RULE)
        rect(slide,.65,7.0,12.04,.014,RULE)
        text_box(slide,f'{STUDENT}   ·   {ROLL}',.65,7.1,6,.25,10,MUTED)
        text_box(slide,f'{len(deck.slides):02d} / 15',11.6,7.1,1,.23,10,MUTED)
        return slide
    def content(title,lines,fig=None,table=None,source=''):
        slide = template(title)
        if fig or table:
            x,w=8.2,4.4
            if fig:
                path,caption = r.figure(fig)
                add_image(slide,path,.64,1.9,7.28,4.55)
                text_box(slide,f'Figure {fig} · {r.figures.loc[fig].title}',.72,6.54,7.2,.4,10,MUTED)
            else:
                cols,rows=table
                add_slide_table(slide,cols,rows,.65,2.05,7.16,min(4.65,.54*(len(rows)+1)))
        else:
            x,w=.85,11.45
        y = 2.02
        for label,body in lines:
            text_box(slide,label,x,y,w,.34,14,TEAL,True)
            text_box(slide,body,x,y+.39,w,1.01 if fig or table else .84,
                     16 if fig or table else 19)
            y += 1.53
        if source:
            text_box(slide,source,x,6.57,w,.34,9,MUTED)
        return slide
    cover = deck.slides.add_slide(deck.slide_layouts[6])
    rect(cover,0,0,13.333,.14,TEAL)
    text_box(cover,INSTITUTE,.84,.55,11.7,.52,21,TEAL,True)
    text_box(cover,'Bachelor of Technology project',.85,1.26,11.6,.45,16,MUTED)
    text_box(cover,TITLE,.84,1.99,11.7,3.02,33,INK,True,'DejaVu Serif')
    rect(cover,.85,5.32,11.6,.02,RULE)
    text_box(cover,STUDENT+'   ·   '+ROLL,.85,5.6,11.8,.43,19,INK,True)
    text_box(cover,f'Supervisor  {SUPERVISOR}\n{DEPT}',.85,6.19,11.7,.82,15,MUTED)
    content('What can early measurements tell us?',[
        ('Total life','Estimate the released number of cycles to the 80% nominal-capacity endpoint.'),
        ('Future capacity','Forecast discharge capacity 50, 100 and 200 cycles beyond the observation cutoff.'),
        ('Observation budget','Compare the first 10, 25, 50 and 100 cycles on a fixed battery-level split.')],fig=3)
    content('From 140 raw channels to 124 batteries',[
        ('Five continuations','Batch-two records extend earlier batch-one cells. Their identities stay together.'),
        ('Eleven exclusions','Apply the published exclusions to incomplete or flagged cells.'),
        ('Independent tests','41 train, 43 primary test and 40 secondary test cells.')],table=(
        sections_by_title['Experimental population'].columns,sections_by_title['Experimental population'].rows),
        source='Source: MATR and authors’ reference processing [1,4,5].')
    content('Voltage-resolved changes before capacity fade',[
        ('Aligned voltage','Compare discharged Ah at the same terminal voltage across early cycles.'),
        ('Benchmark signal','At 100 cycles, subtract the cycle-10 curve from the cycle-100 curve.'),
        ('Physical interpretation','Polarization and electrode utilization can both alter the curve shape.')],fig=5)
    content('Keep each battery inside one partition',[
        ('Feature boundary','Inputs stop at the chosen cycle. Later measurements are reserved for outcomes.'),
        ('Tuning boundary','Classical tuning uses grouped training folds. Neural checkpoints use an internal validation subset.'),
        ('Reporting boundary','Score primary and secondary cells independently. Report the eligible population for every horizon.')])
    content('Classical and neural models',[
        ('Classical inputs','Compare a median baseline with seven regressors using capacity, voltage, thermal and resistance features.'),
        ('Neural inputs','CNNs encode curves, LSTMs read summary sequences and the hybrid uses both.'),
        ('Small-cohort control','Train compact versions of every neural architecture. Score inverse-transformed predictions in physical units.')])
    reg = sections_by_title['Cycle-life results for classical models']
    content('Total life from the first 100 cycles',[
        ('Training-only choice',f'{anchor} had the lowest grouped CV MAE among all-feature classical models.'),
        ('Held-out MAE',f'{val(p.mae)} cycles on primary and {val(s.mae)} on secondary cells.'),
        ('Median baseline',f'Primary and secondary MAEs were {r.maepair("median")} cycles.')],
        table=(['Model','Primary MAE','Secondary MAE'],[row[:3] for row in reg.rows]))
    deep = sections_by_title['Cycle-life results for neural models']
    content('Neural performance by architecture',[
        ('Shared evaluation','Each row uses the same 100-cycle cutoff and held-out battery IDs.'),
        ('Outputs','A shared representation supports log life and three masked capacity targets.'),
        ('Interpretation','Compare compact and full versions within each architecture. Each cell contributes one life error.')],
        table=(['Architecture','Epochs','Primary MAE','Secondary MAE'],[row[:4] for row in deep.rows]))
    fore = sections_by_title['Future capacity forecasting']
    content('Future discharge capacity',[
        ('Fixed observation',f'Each forecast uses the first 100 cycles and {anchor}.'),
        ('Error in Ah',f'At +100 cycles, primary MAE is {val(r.metric(task="capacity_100").mae,4)} Ah.'),
        ('Survival matters','Eligible cells must reach the target cycle and have a usable discharge-capacity measurement.')],
        table=(fore.columns,fore.rows))
    content('How much observation is needed?',[
        ('Four cutoffs','Refit all-feature ridge at 10, 25, 50 and 100 cycles.'),
        ('Primary test',f'MAE changes from {val(r.metric("ridge",window=10).mae)} to {val(r.metric("ridge").mae)} cycles between the shortest and longest windows.'),
        ('Measurement cost','Waiting longer increases test time and changes the separation between reference and cutoff curves.')],fig=20)
    content('How much does each feature family contribute?',[
        ('Controlled comparison','Fit ridge separately on each feature family and on all early features.'),
        ('Voltage-only result',f'Primary / secondary MAE: {r.maepair("ridge",group="voltage")} cycles.'),
        ('Interpretation','Redundant signals can carry similar information. The ablation depends on the estimator and the cohort.')],fig=24)
    content('Which measurements influence predictions?',[
        ('Classical interpretation','SHAP assigns feature contributions on the fitted forest’s log-life scale.'),
        ('Neural sensitivity','Occluding part of the sequence measures the response of a trained neural model.'),
        ('Materials question','Test hypotheses about lithium inventory, active material and impedance with independent diagnostics.')],fig=19)
    content('A prediction has several meanings',[
        ('State of health','Measured discharge capacity as a percentage of the cell’s cycle-2 reference.'),
        ('Remaining useful life','Subtract the current cycle from predicted total life and clip the result at zero.'),
        ('Uncertainty',f'The primary 95% cell-bootstrap interval for mean absolute life error is {val(p.mae_lo)}–{val(p.mae_hi)} cycles.')],fig=23)
    content('Conclusions and next experiments',[
        ('Measured outcome',f'{anchor} gives 100-cycle primary / secondary life MAEs of {r.maepair()} cycles.'),
        ('Scope','The cohort covers controlled fast charging of one commercial LFP/graphite chemistry. Transfer needs independent evaluation.'),
        ('Next experiment','Reserve a new batch and charge policies in advance. Pair cycling curves with low-rate diagnostics and assess interval coverage.')])
    content('Sources and reproducible outputs',[
        ('Study and dataset','Severson et al., Nature Energy (2019), DOI 10.1038/s41560-019-0356-8. MATR project 5c48dd2bc625d700019f3204.'),
        ('Interpretation','Birkl et al., Journal of Power Sources (2017), DOI 10.1016/j.jpowsour.2016.12.011. Lundberg and Lee, NeurIPS (2017).'),
        ('Experimental record','The project includes batch checksums, cohort assignments, model metadata, per-cell predictions, evaluation tables and 300-DPI figures.')])
    assert len(deck.slides)==15
    deck.save(OUT/'research_presentation.pptx')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    r = Results()
    book = sections(r)
    assert len(book)==24
    pdf(r,book)
    ppt(r,book)
    p,s = r.pair()
    near,far = r.pair(task='capacity_100')
    summary = f"""# Experiment summary

{book[0].paragraphs[2]}

The verified cohort includes {len(r.cells)} cells with {r.summary['cycles']:,} cell-cycle records. The evaluation export contains {len(r.pred):,} held-out predictions and {len(r.metrics):,} partition-specific metric rows, including feature ablations and multiple prediction targets. Rows across models are repeated evaluations of the same batteries.

## Observed performance

| 100-cycle experiment | Primary | Secondary |
| --- | ---: | ---: |
| {MODELS[r.anchor]} life MAE (cycles) | {val(p.mae)} | {val(s.mae)} |
| 95% cell-bootstrap MAE interval (cycles) | {val(p.mae_lo)}–{val(p.mae_hi)} | {val(s.mae_lo)}–{val(s.mae_hi)} |
| Life RMSE (cycles) | {val(p.rmse)} | {val(s.rmse)} |
| Life MAPE (%) | {val(p.mape)} | {val(s.mape)} |
| Life R² | {val(p.r2,3)} | {val(s.r2,3)} |
| Life bias (cycles) | {val(p.bias)} | {val(s.bias)} |
| +100 capacity MAE (Ah), same estimator family | {val(near.mae,4)} | {val(far.mae,4)} |
| Eligible +100 capacity cells | {int(near.n)} | {int(far.n)} |

The life model family was selected using grouped training CV at 100 cycles. Every capacity fit used its own training targets. Compact and full neural, classical, ablation and window comparisons are available in `artifacts/metrics/model_comparison.csv`. Bootstrap intervals describe test-sample uncertainty conditional on fitted models.

The generated academic report is 25 pages. The presentation contains 15 slides. Figures and numerical values are read from this run’s saved artifacts.
"""
    (OUT/'experiment_summary.md').write_text(summary,encoding='utf-8')
    print('Generated reports/academic_report.pdf, research_presentation.pptx and experiment_summary.md')


if __name__=='__main__':
    main()
