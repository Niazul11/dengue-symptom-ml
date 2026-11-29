"""Summarise nested CV out-of-fold predictions: per-fold metrics (mean, SD), pooled AUC, net benefit."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, precision_score, recall_score, f1_score

OUT = str(Path(__file__).resolve().parents[1] / 'results' / 'additional') + '/'
SETS = ['full', 'no_outcome_aware', 'no_outcome_aware_no_pain', 'context_only']
MODELS = ['ann', 'lightgbm', 'xgboost', 'random_forest', 'decision_tree']


def metrics(y, p):
    yh = (p >= .5).astype(int)
    tn = ((yh == 0) & (y == 0)).sum()
    fp = ((yh == 1) & (y == 0)).sum()
    return dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh), f1=f1_score(y, yh), specificity=tn / (tn + fp),
                auc=roc_auc_score(y, p), brier=brier_score_loss(y, p))


rows, nb_rows, params = [], [], []
for fs in SETS:
    try:
        d = pd.read_csv(OUT + f'oof_{fs}.csv')
    except FileNotFoundError:
        continue
    meta = json.load(open(OUT + f'meta_{fs}.json'))
    for m in MODELS:
        dm = d[d.model == m]
        per = pd.DataFrame([metrics(g.y.values, g.p.values) for _, g in dm.groupby(['repeat', 'outer_fold'])])
        pooled = [roc_auc_score(g.y, g.p) for _, g in dm.groupby('repeat')]
        r = {'feature_set': fs, 'n_features': meta['n_features'], 'model': m}
        for c in per.columns:
            r[c + '_mean'] = per[c].mean()
            r[c + '_sd'] = per[c].std(ddof=1)
        r['pooled_auc_mean'] = float(np.mean(pooled))
        rows.append(r)
        params.append({'feature_set': fs, 'model': m, 'selected': dm.groupby(['repeat', 'outer_fold']).params.first().value_counts().to_dict()})
        if m == 'ann':
            for _, g in dm.groupby('repeat'):
                y, p = g.y.values, g.p.values
                n = len(y)
                for t in np.arange(0.05, 0.96, 0.05):
                    tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum()
                    nb_rows.append({'feature_set': fs, 'threshold': round(t, 2), 'nb_model': tp / n - fp / n * t / (1 - t),
                                    'nb_all': y.mean() - (1 - y.mean()) * t / (1 - t)})
res = pd.DataFrame(rows)
res.to_csv(OUT + 'nested_summary.csv', index=False)
nb = pd.DataFrame(nb_rows).groupby(['feature_set', 'threshold']).mean().reset_index()
nb.to_csv(OUT + 'net_benefit.csv', index=False)
json.dump(params, open(OUT + 'nested_params.json', 'w'), indent=1)
pd.set_option('display.width', 250)
show = res[['feature_set', 'n_features', 'model']].copy()
for c in ['accuracy', 'precision', 'recall', 'f1', 'specificity']:
    show[c] = res.apply(lambda r: f"{100 * r[c + '_mean']:.2f} ± {100 * r[c + '_sd']:.2f}", axis=1)
show['auc'] = res.apply(lambda r: f"{r['auc_mean']:.3f} ± {r['auc_sd']:.3f}", axis=1)
show['brier'] = res.apply(lambda r: f"{r['brier_mean']:.3f}", axis=1)
print(show.to_string(index=False))
