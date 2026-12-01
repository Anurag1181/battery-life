# Experimental methodology

**Research question.** How much can early capacity, voltage, temperature and resistance measurements tell us about cycle life and future capacity in fast-charged commercial LFP/graphite cells? Each observation window ends at a specified cycle. Deployment would require these signals to be available with the same units, instrument settings and phase of the cycle.

## Study design and data custody

Use the three corrected MATLAB v7.3 batch files in the public MATR release. Their names, byte sizes and SHA-256 checksums are recorded in `configs/sources.json`. Number channels from zero within each batch. Use the authors' five batch-one exclusions and six batch-three exclusions. Five batch-two records continue existing batch-one batteries. Append their cycle summaries after the last earlier cycle, apply the reference continuation adjustments to the published life labels and assign each merged trajectory one identity. The benchmark indexes the resulting cohort in batch and channel order. Retain the published primary split and reserve the third batch for secondary testing. Preserve unusually long and short lifetimes. [MATR release](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204) · [Authors’ loading code](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation)

The reference cells have a nominal capacity of 1.1 Ah. End of life refers to 80% of nominal capacity, or 0.88 Ah. A measured capacity near this point can fluctuate with temperature or rate. For model targets, use the cell-aligned cycle-life vectors published by Peter Attia in the reanalysis of the original cohort. Store the adjusted raw MATLAB descriptor separately and count disagreements so that both conventions remain auditable. [Author’s released label vectors and generator](https://github.com/petermattia/revisit-severson-et-al/blob/master/generate_voltage_arrays.m) Each test estimate represents a distinct cell within its partition and task. [Original experimental study](https://doi.org/10.1038/s41560-019-0356-8)

## Measurement representation

Keep full-life summaries for target lookup and retrospective plots. Store within-cycle traces through cycle 100 for early-window modelling. The trace channels are current (A), voltage (V), elapsed time (min), cell temperature (°C), accumulated charge (Ah) and accumulated discharge (Ah). Convert the release’s current channel from C-rate to amperes with the nominal 1.1 Ah capacity. Check cycle continuity, unique cell-cycle pairs and summary units. Invalid summary readings become missing values. Mask derived trace inputs when the discharge capacity fails validation or a raw voltage lies outside 1.5–4.2 V. Retain the raw trace for auditing. Retain cell membership when a sensor reading is missing. Preserve measured capacity fluctuations in the time series.

Exclude the first startup cycle from the feature profile. Define four cutoffs at cycles 10, 25, 50 and 100. Within each window, align discharge capacity on the common voltage grid. Preserve the released Qdlin samples where available. Compare the cutoff curve with cycle 10, except for the 10-cycle experiment, which compares cycles 10 and 2. The cycle-100 benchmark uses Q100(V) − Q10(V). Negative differences at a voltage represent less accumulated discharge capacity at that voltage in the later cycle. Derivative peak features depend on smoothing and the voltage sampling interval.

## Signal definitions and interpretation

| Feature | Definition and plausible electrochemical association |
| --- | --- |
| Initial, latest and maximum discharge capacity | Delivered Ah at cycle 2, at cutoff, and the largest observed value. Early capacity can rise during conditioning. A decline can also follow reduced accessible lithium or active electrode material. |
| Mean and standard deviation of capacity | Central value and variability across the window. Variability can include thermal and measurement effects. |
| Capacity fade slope | Least-squares change in Ah per cycle. A short straight-line fit can miss later knees. |
| Retention | Latest divided by initial discharge capacity. The value can exceed unity during early activation. |
| Coulombic efficiency | Median of discharge Ah divided by charge Ah per cycle. Parasitic reactions including SEI growth can consume charge. Side reactions, temperature, current integration and protocol also affect the ratio. |
| Charge and discharge duration | Typical active duration in minutes. Fixed cutoff voltages can be reached earlier as polarization increases. Charging policy directly affects duration. |
| Mean, maximum and span of temperature | Average of cycle means, largest cycle maximum and typical max–min span. Reaction and resistive heating, ambient conditions and sensor placement all contribute. |
| Initial resistance and resistance growth | First available resistance and latest minus first in ohms. Film formation, contacts and charge transfer can all influence the measured pulse resistance. |
| Terminal voltage statistics | Average, minimum and maximum during observed discharge. Current-dependent overpotential and the voltage limits influence the result. |
| Discharge energy | Integral of terminal voltage against discharged capacity, in Wh. This combines the available charge with its delivered voltage. |
| Incremental capacity peak | Voltage location and magnitude of a dominant smoothed dQ/dV peak. Changes may reflect electrode stoichiometry, polarization or loss of accessible active material. |
| Delta Q mean and extrema | Average, minimum and maximum change in discharge capacity at aligned voltage. Localised differences may indicate which part of discharge changed most. |
| Delta Q variance and log variance | Dispersion of the difference along the voltage axis and its base-ten logarithm in squared Ah units. The logarithm reduces the range of positive values. |
| Delta Q skewness and kurtosis | Asymmetry and tail weight of the voltage-resolved difference. These descriptors can be sensitive to interpolation and edge artefacts. |

Loss of lithium inventory can follow continuing electrolyte reduction at the graphite interface. Lithium plating during aggressive charging can also reduce the reversible lithium inventory. Loss of active material reduces accessible electrode capacity. These mechanisms can produce overlapping changes in terminal voltage, resistance and capacity. Testing a mechanistic hypothesis requires additional evidence such as half-cell, reference-electrode, microscopy or low-rate diagnostic measurements. [Birkl et al.](https://doi.org/10.1016/j.jpowsour.2016.12.011)

## Targets, splitting and modelling

For cutoff N, predict total cycles to end of life and discharge Ah at N + 50, N + 100 and N + 200. Flag horizons beyond observed end of life and missing measurements separately. The capacity task is conditional on survival and an observed target. Report its eligible counts alongside error. Remaining useful life is max(0, predicted life − N). Current state of health is a measured capacity ratio with the observed cycle-2 discharge capacity as its reference.

The classical model families are the median baseline, ordinary linear regression, ridge, elastic net, SVR, random forest, gradient boosting and XGBoost. Fit imputation and standardization within the training-fold pipeline. Optimize on grouped cross-validation across training battery IDs. For cycle-life regressors, train on log life and evaluate predictions after inversion to cycles. The constant benchmark predicts the training median in raw units. Refit each chosen configuration on its available training cells. Entries for a single-input variance benchmark and feature-family ablations use ridge as a fixed estimator.

The convolutional network processes early and cutoff discharge curves, the LSTM processes early summary sequences and the hybrid combines per-cycle voltage encodings with a recurrent sequence model. Each has independent parameters and both a full and a compact version. The shared representation feeds a life head and a three-horizon capacity head. Standardize continuous inputs and supervised targets on the training subset. Exclude missing output targets from the loss. Use a reproducible validation subset of the published training set for checkpoint selection. Score each held-out partition independently. Relative data availability and effective training-set sizes should accompany architecture comparisons.

## Evaluation and interpretation

MAE and median absolute error describe typical absolute misses. RMSE gives more weight to large residuals. MAPE measures relative error as a percentage. Signed bias equals the mean prediction minus the observed value and indicates average overprediction when positive. R² compares squared loss with the test partition's observed mean. Small spread in a capacity target can produce a low or negative R² alongside a small Ah error. A cell-level percentile bootstrap characterises test-sample variability conditional on the fitted model.

Use SHAP to describe feature contributions to a fitted classical model relative to its reference distribution. Compare these contributions with response to occlusion in a neural model. Correlated inputs can share or exchange importance. A strong association with cycle life motivates targeted follow-up experiments. [SHAP](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

## Reproducibility

Run the commands in the project README from the repository root. Archive source hashes, Python package versions, chosen model parameters, train/validation settings, cohort assignments, per-cell predictions, metrics and figure captions together. Read experiment-specific timing and epoch information from the generated run metadata. Published MATR results serve as literature context. All quantitative BTP results are regenerated from local experimental artifacts.
