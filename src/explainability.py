"""Post-fit attributions on held-out batteries using the saved training transforms."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .data_loader import ART, DATA, SUMMARY, load_tables


def explain_forest(window=100):
    """Interventional TreeSHAP in the fitted forest's natural-log lifetime space."""
    import shap

    key = f'forest-{window}-all-life'
    pipeline = joblib.load(ART / f'models/{key}.joblib').regressor_
    metadata = json.loads((ART / f'models/{key}.json').read_text())
    names = metadata['columns']
    table = pd.read_parquet(DATA / 'features.parquet').query('window == @window')
    train = table[table.split == 'train']
    held = table[table.split != 'train']
    transform, forest = pipeline[:-1], pipeline[-1]
    background = transform.transform(train[names])
    observations = transform.transform(held[names])
    explainer = shap.TreeExplainer(forest, data=background, feature_perturbation='interventional')
    attributions = explainer(observations)
    # Interventional TreeSHAP accumulates small numerical errors across trees.
    np.testing.assert_allclose(attributions.base_values + attributions.values.sum(axis=1),
                               forest.predict(observations), rtol=0, atol=2e-4)
    ids = held[['cell', 'split']].reset_index(drop=True)
    parts = []
    for j, name in enumerate(names):
        frame = ids.assign(feature=name, feature_value=held[name].to_numpy(),
                           standardized_value=observations[:, j],
                           shap_value=attributions.values[:, j], base=attributions.base_values)
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True).assign(model='forest', window=window)
    frame.to_csv(ART / 'metrics/shap_values.csv', index=False)
    importance = (frame.assign(mean_abs_shap=lambda x: x.shap_value.abs())
                  .groupby(['model', 'window', 'split', 'feature'], as_index=False)
                  .agg(mean_abs_shap=('mean_abs_shap', 'mean'), n_cells=('cell', 'nunique'))
                  .sort_values(['split', 'mean_abs_shap'], ascending=[True, False]))
    importance['output_scale'] = 'ln(cycles)'
    importance.to_csv(ART / 'metrics/feature_importance.csv', index=False)


def explain_hybrid(window=100):
    """Occlude one physical input group to its training mean, preserving masks."""
    import torch
    from .deep_models import BatteryNet, inputs, normalize

    key = f'hybrid-small-{window}-all-multi'
    checkpoint = torch.load(ART / f'models/{key}.pt', map_location='cpu', weights_only=True)
    model = BatteryNet(checkpoint['kind'], checkpoint['small'])
    model.load_state_dict(checkpoint['state'])
    model.eval()
    torch.set_num_threads(1)
    cells, cycles = load_tables()
    held = cells[cells.split != 'train']
    rows = []
    groups = {name: [j] for j, name in enumerate(SUMMARY)}
    groups['Q(V)'] = slice(2*len(SUMMARY), None)
    for cell in held.itertuples():
        with np.load(DATA / f'{cell.cell}.npz') as archive:
            raw = inputs(cycles[cycles.cell == cell.cell], archive['curve'], window)
        sample = normalize(raw[None, :], checkpoint['xm'].numpy(), checkpoint['xs'].numpy())
        baseline = torch.from_numpy(sample)
        variants = [baseline]
        for indices in groups.values():
            variant = baseline.clone()
            variant[:, :, indices] = 0
            variants.append(variant)
        with torch.inference_mode():
            output = model(torch.cat(variants))[:, 0]
            life = torch.exp(output * checkpoint['ys'][0] + checkpoint['ym'][0]).numpy()
        for feature, predicted in zip(groups, life[1:], strict=True):
            rows.append(dict(cell=cell.cell, split=cell.split, feature=feature, window=window,
                             model='hybrid-small', predicted_life_cycles=life[0],
                             occluded_life_cycles=predicted, shift_cycles=predicted-life[0]))
    pd.DataFrame(rows).to_csv(ART / 'metrics/deep_occlusion.csv', index=False)


def explain(window=100):
    explain_forest(window)
    explain_hybrid(window)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window', type=int, default=100, choices=[10, 25, 50, 100])
    parser.add_argument('--model', choices=['both', 'forest', 'hybrid'], default='both')
    args = parser.parse_args()
    if args.model in ('both', 'forest'):
        explain_forest(args.window)
    if args.model in ('both', 'hybrid'):
        explain_hybrid(args.window)
