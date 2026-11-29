"""Nested, repeated grouped CV on all 1,018 responses, for the full feature set and sensitivity subsets.

Usage: python analysis/nested.py <feature_set> [repeats] [out_dir]
Feature sets: full (22), no_outcome_aware (S1, 18), no_outcome_aware_no_pain (S2, 14), context_only (S3, 7).
Defaults: 3 repeats, results/additional.
Same grids, pipelines, seed and grouping as run.py; preprocessing and tuning are inside each outer-training split.
"""
import os
for n in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(n, '1')
import sys, json, csv, hashlib, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'data'
SEED = 20261012
ALL_NUMERIC = ['age', 'fever_days', 'max_temperature_f', 'headache_severity', 'retro_orbital_pain', 'muscle_pain', 'joint_pain', 'vomiting_per_day']
GROUP_FIELDS = ['age', 'gender', 'early_nausea', 'early_rash', 'early_bleeding', 'early_abdominal_pain', 'early_fatigue', 'early_appetite_loss', 'early_chills', 'early_diarrhea']
TARGET = {'Dengue Negative (ডেঙ্গু নেগেটিভ)': 0, 'Dengue Positive (ডেঙ্গু পজিটিভ)': 1}
DROP = {
    'full': [],
    'no_outcome_aware': ['early_fatigue', 'early_appetite_loss', 'fever_days', 'max_temperature_f'],
    'no_outcome_aware_no_pain': ['early_fatigue', 'early_appetite_loss', 'fever_days', 'max_temperature_f',
                                 'headache_severity', 'retro_orbital_pain', 'muscle_pain', 'joint_pain'],
    'context_only': None,  # demographics, residence, exposure only
}
CONTEXT = ['age', 'gender', 'district', 'area_type', 'ever_dengue', 'household_dengue_exposure_14d', 'stagnant_water']


def load():
    frame = pd.read_csv(DATA / 'Dengue_Cleaned_Research_Data_v1.csv', encoding='utf-8-sig')
    y = frame['dengue_result'].map(TARGET).to_numpy(int)
    X = frame.drop(columns='dengue_result').copy()
    with (DATA / 'Cleaning_Log.csv').open(encoding='utf-8-sig', newline='') as f:
        log = list(csv.DictReader(f))
    restored = []
    for e in log:
        if e['entry_type'] == 'value_change' and 'median_imputation' in e['operation']:
            restored.extend(int(p) for p in e['response_positions'].split('|'))
    assert len(restored) == 14
    X.loc[np.array(restored) - 1, 'max_temperature_f'] = np.nan
    groups = frame[GROUP_FIELDS].astype(str).apply(lambda r: hashlib.sha256(
        json.dumps(r.tolist(), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(), axis=1).to_numpy()
    return X, y, groups


def specs():
    return {
        'decision_tree': (DecisionTreeClassifier(random_state=SEED),
                          {'model__max_depth': [3, 5, 8, None], 'model__min_samples_leaf': [3, 10]}),
        'random_forest': (RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=SEED),
                          {'model__max_depth': [6, None], 'model__min_samples_leaf': [2, 8], 'model__max_features': ['sqrt', 1.0]}),
        'xgboost': (XGBClassifier(objective='binary:logistic', eval_metric='logloss', tree_method='hist', n_jobs=1,
                                  random_state=SEED, min_child_weight=3, reg_lambda=5, subsample=.9, colsample_bytree=.9),
                    {'model__n_estimators': [150, 300], 'model__max_depth': [2, 4], 'model__learning_rate': [.03, .1]}),
        'lightgbm': (LGBMClassifier(objective='binary', n_jobs=1, random_state=SEED, verbosity=-1, deterministic=True,
                                    force_col_wise=True, min_child_samples=20, reg_lambda=5),
                     {'model__n_estimators': [150, 300], 'model__num_leaves': [7, 15], 'model__learning_rate': [.03, .1]}),
        'ann': (MLPClassifier(solver='lbfgs', activation='relu', random_state=SEED, early_stopping=False, max_iter=2000,
                              max_fun=50000, tol=1e-4),
                {'model__hidden_layer_sizes': [(32,), (64, 32)], 'model__alpha': [.01, .1, 1.]})}


def pipeline(model, cols, is_ann):
    num = [c for c in ALL_NUMERIC if c in cols]
    cat = [c for c in cols if c not in num]
    steps = [('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))]
    if is_ann:
        steps.append(('scale', StandardScaler()))
    tr = []
    if num:
        tr.append(('numeric', Pipeline(steps), num))
    if cat:
        tr.append(('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat))
    return Pipeline([('preprocess', ColumnTransformer(tr)), ('model', model)])


def f1_half(est, X, y):
    return f1_score(y, est.predict_proba(X)[:, 1] >= .5, zero_division=0)


def one_outer(rep, k, tr, te, X, y, g, cols):
    Xt, yt, gt = X.iloc[tr][cols], y[tr], g[tr]
    inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1).split(Xt, yt, gt))
    out = []
    for key, (model, grid) in specs().items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            s = GridSearchCV(pipeline(model, cols, key == 'ann'), grid, scoring=f1_half, cv=inner, refit=True,
                             n_jobs=1, error_score='raise').fit(Xt, yt)
        p = s.predict_proba(X.iloc[te][cols])[:, 1]
        for i, pi in zip(te, p):
            out.append({'repeat': rep, 'outer_fold': k, 'model': key, 'row': int(i), 'y': int(y[i]), 'p': float(pi),
                        'params': json.dumps(s.best_params_, sort_keys=True), 'inner_f1': float(s.best_score_)})
    return out


def main():
    fs = sys.argv[1]
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / 'results' / 'additional'
    if fs not in DROP:
        sys.exit(f'unknown feature set {fs!r}; choose from {list(DROP)}')
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, g = load()
    cols = CONTEXT if DROP[fs] is None else [c for c in X.columns if c not in DROP[fs]]
    jobs = []
    for rep in range(repeats):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 100 + rep)
        for k, (tr, te) in enumerate(outer.split(X, y, g), 1):
            assert not set(g[tr]) & set(g[te])
            jobs.append((rep, k, tr, te))
    t = time.time()
    res = Parallel(n_jobs=2)(delayed(one_outer)(rep, k, tr, te, X, y, g, cols) for rep, k, tr, te in jobs)
    df = pd.DataFrame([r for chunk in res for r in chunk])
    df.to_csv(out_dir / f'oof_{fs}.csv', index=False)
    json.dump({'feature_set': fs, 'n_features': len(cols), 'features': cols, 'repeats': repeats,
               'outer_folds': len(jobs), 'seconds': round(time.time() - t, 1)}, open(out_dir / f'meta_{fs}.json', 'w', encoding='utf-8'), indent=1)
    print(fs, len(cols), 'features', len(jobs), 'outer folds', round(time.time() - t, 1), 's')


if __name__ == '__main__':
    main()
