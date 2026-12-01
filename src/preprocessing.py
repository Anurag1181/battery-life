"""Stream one early cycle at a time. Full-life summaries are kept separately for labels."""
from contextlib import ExitStack
import json
import h5py
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from .data_loader import DATA, ROOT, SOURCES, GRID, SUMMARY, referenced, summary_frame
from .dataset_split import CONTINUE, cohort

TRACE = ['I', 'V', 't', 'T', 'Qc', 'Qd']


def derive(v, i, t, q, supplied=None):
    dis = (i < -0.05) & np.isfinite(v + i + t + q)
    vv, tt, qq = v[dis], t[dis], q[dis]
    curve = np.full(len(GRID), np.nan)
    if supplied is not None and len(supplied) == len(GRID):
        curve = supplied.astype(float)
    elif len(vv) > 2:
        u, indices = np.unique(vv, return_index=True)
        curve = np.interp(GRID, u, qq[indices], left=np.nan, right=np.nan)
    good = np.isfinite(curve)
    deriv = np.full(len(GRID), np.nan)
    if good.sum() >= 15:
        deriv[good] = np.gradient(savgol_filter(curve[good], 15, 2), GRID[good])
    peak = np.nanargmax(abs(deriv)) if good.sum() >= 15 else None
    stats = dict(voltage_mean=np.mean(vv) if len(vv) else np.nan,
                 voltage_min=np.min(vv) if len(vv) else np.nan,
                 voltage_max=np.max(vv) if len(vv) else np.nan,
                 discharge_min=np.ptp(tt) if len(tt) else np.nan,
                 energy_Wh=np.trapz(vv, qq) if len(qq) > 1 else np.nan,
                 peak_V=GRID[peak] if peak is not None else np.nan,
                 peak_Ah_V=abs(deriv[peak]) if peak is not None else np.nan)
    return curve, deriv, stats


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    cells, frames, quality = [], [], []
    published = pd.read_csv(ROOT/'configs/published_labels.csv').set_index('cell')
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(ROOT/'data/raw'/s['path'])) for s in SOURCES]
        sizes = [f['batch/summary'].size for f in handles]
        for batch_no, idx, split in cohort(sizes):
            h = handles[batch_no-1]
            b = h['batch']
            cell = f'b{batch_no}c{idx}'
            frame = summary_frame(h, b, idx)
            life = int(np.ravel(referenced(h, b, 'cycle_life', idx))[0])
            policy = ''.join(chr(int(x)) for x in np.ravel(referenced(h,b,'policy_readable',idx)))
            if batch_no == 1 and idx in CONTINUE:
                channel, extra = CONTINUE[idx]
                tail = summary_frame(handles[1], handles[1]['batch'], channel)
                tail.cycle += len(frame)
                frame = pd.concat([frame, tail], ignore_index=True)
                life += extra
            frame['cell'] = cell
            raw_missing = frame[SUMMARY].isna().sum()
            # The first recorded cycle is frequently an empty startup record.
            for col in ['QDischarge','QCharge']:
                frame.loc[~frame[col].between(0.05, 2), col] = np.nan
            for col in ['Tavg','Tmax','Tmin']:
                frame.loc[~frame[col].between(-30, 100), col] = np.nan
            frame.loc[~frame.IR.between(0.00001, 1), 'IR'] = np.nan
            frame.loc[~frame.chargetime.between(0.01, 300), 'chargetime'] = np.nan
            for name in SUMMARY:
                quality.append(dict(cell=cell,field=name,rows=len(frame),
                                    missing=int(raw_missing[name]),
                                    invalid=int(frame[name].isna().sum()-raw_missing[name])))
            if published.loc[cell,'split'] != split:
                raise ValueError(f'Published partition mismatch for {cell}')
            source_life = life
            life = int(published.loc[cell,'life'])
            voltage_grid = np.ravel(referenced(h,b,'Vdlin',idx))
            if not np.allclose(voltage_grid,GRID,atol=1e-6):
                raise ValueError(f'Unexpected release voltage grid: {voltage_grid[[0,-1]]}')
            group = referenced(h,b,'cycles',idx)
            curves, dqdv, offsets, traces, statistics = [], [], [0], [], []
            invalid_traces = []
            for j in range(min(100, len(frame))):
                raw = {k: np.ravel(referenced(h,group,k,j)) for k in TRACE + ['Qdlin','discharge_dQdV']}
                raw['I'] = 1.1 * raw['I']  # MATR I is normalized to the 1.1 Ah rating.
                trace = np.column_stack([raw[k] for k in TRACE]).astype('float32')
                traces.append(trace)
                offsets.append(offsets[-1]+len(trace))
                invalid = (not np.isfinite(frame.QDischarge.iloc[j])
                           or np.any((raw['V'] < 1.5) | (raw['V'] > 4.2)))
                curve, deriv, stats = derive(raw['V'],raw['I'],raw['t'],raw['Qd'],raw['Qdlin'])
                measured = raw['discharge_dQdV']
                differential = measured if len(measured)==len(GRID) else deriv
                if invalid:
                    curve = np.full(len(GRID), np.nan)
                    differential = curve.copy()
                    stats = dict.fromkeys(stats,np.nan)
                    invalid_traces.append(j)
                curves.append(curve)
                dqdv.append(differential)
                statistics.append(stats)
            frame = frame.join(pd.DataFrame(statistics))
            frame['invalid_early_trace'] = frame.index.isin(invalid_traces)
            quality.append(dict(cell=cell,field='early_trace',rows=len(statistics),
                                missing=0,invalid=len(invalid_traces)))
            np.savez_compressed(DATA/f'{cell}.npz', curve=np.float32(curves), dqdv=np.float32(dqdv),
                                trace=np.vstack(traces), offsets=offsets)
            cells.append(dict(cell=cell, batch=batch_no, split=split, policy=policy, life=life, raw_merged_life=source_life))
            frames.append(frame)
            print(cell, life, flush=True)
    cycles = pd.concat(frames,ignore_index=True).replace([np.inf,-np.inf], np.nan)
    metadata = pd.DataFrame(cells)
    assert not cycles.duplicated(['cell','cycle']).any() and metadata.cell.is_unique
    assert metadata.split.value_counts().to_dict() == {'primary':43,'train':41,'secondary':40}
    pd.DataFrame(quality).to_csv(ROOT/'artifacts/metrics/measurement_quality.csv',index=False)
    metadata.to_parquet(DATA/'cells.parquet', index=False)
    cycles.to_parquet(DATA/'cycles.parquet', index=False)
    info = dict(raw_counts=sizes,cells=len(metadata), cycles=len(cycles), partitions=metadata.split.value_counts().to_dict(),
                missing_or_invalid_summaries=cycles[SUMMARY].isna().sum().to_dict(), duplicate_cell_cycles=0,
                invalid_early_traces=int(cycles.invalid_early_trace.sum()), raw_label_differences=int((metadata.life!=metadata.raw_merged_life).sum()), sources=SOURCES)
    (ROOT/'artifacts/metrics/dataset_summary.json').write_text(json.dumps(info,indent=2))


if __name__ == '__main__':
    prepare()
