# Early-cycle prediction of lithium-ion battery capacity and cycle life

**Anurag Singh · 23CY10005 · Indian Institute of Technology Kharagpur**  
Supervisor: Dr. Tapas Kumar Bandyopadhyay, Metallurgical and Materials Engineering

This project reconstructs the MIT–Stanford MATR cohort from the three original MATLAB v7.3 batches. It compares tabular regression and neural networks on the authors’ cell partitions and provides a Streamlit workbench for inspecting measurements, predictions and errors.

## Run locally

Use Python 3.11. From this directory on Linux or macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce
make test
make dashboard
```

Open the local address printed by Streamlit. In Colab, use a Python 3.11 runtime, upload or clone this directory, change into it with `%cd`, install with `%pip install -r requirements.txt`, and run `!make reproduce`. Make and curl are required for the convenience commands and download respectively. The computation also runs through the Python entry points. PyTorch selects CUDA, then Apple MPS, then CPU, subject to runtime availability. For a CPU-only Linux installation, install the pinned PyTorch wheel from the official CPU wheel index before installing the remaining requirements. Reserve at least 15 GB for the batches, dependencies and outputs.

## Data acquisition

`python scripts/setup_data.py --download` downloads all three files from the BSEBench raw archive mirror, resumes partial HTTP transfers, checks the three SHA-256 digests in `configs/sources.json`, and runs preprocessing. For manual setup, open the project below, select the MATLAB download for each batch date, and save the following unchanged filenames in `data/raw/`. Then run `python scripts/setup_data.py` followed by `python scripts/run_experiments.py all`.

- `2017-05-12_batchdata_updated_struct_errorcorrect.mat`
- `2017-06-30_batchdata_updated_struct_errorcorrect.mat`
- `2018-04-12_batchdata_updated_struct_errorcorrect.mat`

[Original MATR project](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204) · [Mirror file inventory](https://huggingface.co/datasets/bsebench-org/severson-2019-raw/tree/main) · [Severson et al., Nature Energy (2019)](https://doi.org/10.1038/s41560-019-0356-8) · [Authors’ cohort code](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation) · [Coauthor’s published labels](https://github.com/petermattia/revisit-severson-et-al/tree/master/data/cycle_lives) · [BatteryML data preparation reference](https://github.com/microsoft/BatteryML/blob/main/dataprepare.md).

## Individual stages

| Command | Output |
|---|---|
| `make prepare` | Verify batches, align summaries and save one early-curve NPZ per battery |
| `make features` | Four cutoff-specific rows per cell with separate labels and horizon status |
| `make eda` | Descriptive plots from measured data |
| `make classical` | Median, OLS, ridge, elastic net, SVR, forest, gradient boosting, XGBoost and ridge feature ablations |
| `make deep` | Full and smaller CNN, LSTM and hybrid checkpoints, validation history |
| `make evaluate` | Predictions, metrics with cell bootstrap intervals, fit parameters and durations |
| `make explain` | SHAP attributions and neural input occlusion |
| `make figures` | PNG and SVG figures with source captions |
| `make report` | Academic report, presentation and supporting documentation |
| `make dashboard` | Interactive analysis, upload validation and result exports |
| `make test` | Protocol, leakage and implementation tests |
| `make reproduce` | Data preparation followed by all stages |

The experiment runner reads the tuning and epoch budgets from `configs/default.yaml`. Seeds are fixed at 23. Each saved fit records its parameters and training time. Floating point and accelerator differences can affect fitted weights and timings. All models for a cutoff and task use the same test cell eligibility. Feature-group ablations use ridge and total life; the single log-variance ridge model is a separate benchmark. Neural models reserve nine of the 41 training cells for early stopping. Classical models refit on all 41 after four-fold grouped CV.

## Data and outputs

- `data/processed/cells.parquet` identifies physical cells, charging policy, batch, label and split. `cycles.parquet` holds full-life scalar summaries and early-cycle derived measurements. NPZ arrays store recorded traces for the first 100 cycles in the order I (A), V (V), t (min), T (°C), Qc (Ah), Qd (Ah). Offsets delimit cycles. Raw current in C-rate is multiplied by the nominal 1.1 Ah to obtain amperes. Curves use 1,000 voltage points.
- `features.parquet` uses one-based cycle indices. Cycle 1 is omitted from model inputs. Cycle 2 gives the initial capacity and SOH reference. The 10-cycle difference uses cycles 10 and 2. Longer windows use the cutoff and cycle 10. The 100-cycle log-variance benchmark uses the base-10 log of the sample variance in Ah².
- `artifacts/metrics/model_comparison.csv` and `artifacts/predictions/predictions.csv` contain the numerical results. Capacity targets are conditional on survival to the requested horizon. Rows beyond observed life or without a valid measurement carry distinct status codes and do not enter that target’s fit or score.
- SOH is a measurement-derived percentage. RUL is the estimated life minus the cutoff, floored at zero. Aggregate bootstrap intervals describe uncertainty in test metrics. Individual prediction intervals are unavailable. Derived forecast SOH metrics (percentage points) and RUL metrics (cycles) are in `derived_metrics.csv`. Target coverage by split and horizon is in `forecast_coverage.csv`.
- `artifacts/figures/`, `reports/` and the five notebooks provide publication figures, narrative results and interactive analysis. Open notebooks after the referenced stage runs. Test fixtures stay in `tests/` and never enter experiment outputs.
- For custom prediction, upload a CSV for one battery. Required units are encoded in column names: `cycle,time_min,voltage_V,current_A,temperature_C,charge_Ah,discharge_Ah,IR_ohm`. Include charge and negative-current discharge samples for each observed cycle. Supply an internal resistance measurement for each cycle. The UI withholds extrapolations when engineered features exceed the training ranges; passing this check does not establish external validity.

### Feature interpretation

| Measurements | Engineering definition | Physical interpretation and confounders |
|---|---|---|
| Initial, latest, peak, average and SD of capacity (Ah) | Cycle 2, observed cutoff, and statistics over the observed interval | Changes in accessible charge can accompany loss of lithium inventory or active material. Conditioning, rate and temperature also change accessible capacity. |
| Fade slope (Ah/cycle) and retention | Linear slope over observed valid capacities and cutoff divided by cycle 2 | Early trends can include activation and recovery under cycling. A rising early trend can be genuine. |
| Coulombic efficiency | Median discharge/charge capacity ratio | Parasitic reactions, including SEI formation, can consume cyclable lithium. Instrument precision and protocol transients matter at efficiencies near one. |
| Charge and discharge duration (min) | Median reported charging time and median span of negative-current samples | Charging policy and resistance-driven early voltage cutoff both affect duration. |
| Average, maximum and range of temperature (°C) | Mean of cycle means, maximum cycle maximum and mean within-cycle range | Ohmic losses and reaction heat contribute alongside chamber and fixture effects. |
| Initial IR and IR growth (Ω) | First valid early resistance and latest minus first valid measurement | Contact resistance, SEI growth and transport limitations can change terminal resistance. |
| Voltage, energy and incremental capacity | Mean/min/max discharge voltage, median integral of V dQ (Wh), median voltage and magnitude of the largest smoothed differential-capacity peak | Track usable energy and changes to the discharge plateau. Peak shifts also reflect polarization and temperature. |
| Difference-curve statistics | Mean, sample variance, extremes, skewness and excess kurtosis over the common voltage grid; log10 of positive variance | The curve changes before large losses in integrated capacity. Fast charging may favor lithium plating, but these statistics alone cannot distinguish plating, impedance growth or active-material loss. Independent diagnostics would be needed. |

The NPZ keeps the released discharge dQ/dV where available. Engineered peak features use a 15-point quadratic Savitzky–Golay filter on Q(V) followed by a numerical derivative. An upload uses sorted unique discharge voltages for linear interpolation and leaves unsupported voltages missing. The released MATLAB data use the supplied Qdlin grid. Raw summary values outside documented analysis bounds are masked in processed tables; genuine long-lived cells remain in the cohort.
