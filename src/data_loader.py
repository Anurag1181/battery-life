from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
ART = ROOT / 'artifacts'
SOURCES = json.loads((ROOT / 'configs/sources.json').read_text())
GRID = np.linspace(3.5, 2.0, 1000)
SUMMARY = ['QDischarge', 'QCharge', 'IR', 'Tavg', 'Tmax', 'Tmin', 'chargetime']
WINDOWS = (10, 25, 50, 100)
HORIZONS = (50, 100, 200)


def referenced(h5, group, key, index):
    dataset = group[key]
    ref = dataset[index, 0] if dataset.shape[0] > 1 else dataset[0, index]
    return h5[ref]


def summary_frame(h5, batch, idx):
    group = referenced(h5, batch, 'summary', idx)
    frame = pd.DataFrame({k: np.ravel(group[k][:]) for k in [*SUMMARY, 'cycle']})
    if not np.array_equal(frame.cycle, np.arange(1, len(frame) + 1)):
        raise ValueError(f'Unexpected cycle alignment for channel {idx}')
    return frame


def load_tables():
    return pd.read_parquet(DATA/'cells.parquet'), pd.read_parquet(DATA/'cycles.parquet')
