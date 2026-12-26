"""Remaining numbers quoted in the article: held-out intervals, McNemar tests, thresholds, Spearman correlations,
graded versus yes/no pain, calibration, results by gender and permutation importance.

Run after run.py (needs models/ and results/holdout_predictions.csv) and nested.py (needs results/additional/oof_*.csv).
Usage: python analysis/extra.py
Writes results/additional/extra_*.csv.
"""
import sys
import warnings
from itertools import combinations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'analysis')]
from nested import SEED, load
from run import f1_at_half

warnings.filterwarnings('ignore')
OUT = REPO / 'results' / 'additional'
MODELS = ['ann', 'lightgbm', 'xgboost', 'random_forest', 'decision_tree']
PAIN = ['headache_severity', 'retro_orbital_pain', 'muscle_pain', 'joint_pain']
X, y, groups = load()
split = pd.read_csv(REPO / 'data' / 'fixed_split.csv')
train = np.flatnonzero(split.partition == 'train')
held = np.flatnonzero(split.partition != 'train')


def save(rows, name):
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f'extra_{name}.csv', index=False)
    print(f'\n{name}\n{t.to_string(index=False)}', flush=True)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


# 1. groups of near-identical respondents
size = pd.Series(groups).value_counts()
save([dict(groups=len(size), training=len(set(groups[train])), held_out=len(set(groups[held])),
           single_response=int((size == 1).sum()), largest=int(size.max()))], 'groups')

# 2. held-out performance; Wilson interval for accuracy, stratified percentile bootstrap (2,000) for ROC-AUC
P = pd.read_csv(REPO / 'results' / 'holdout_predictions.csv')
yt = P.dengue_positive.to_numpy()
rng = np.random.default_rng(SEED)
rows, label = [], {}
for m in MODELS:
    p = P[m + '_probability'].to_numpy()
    h = label[m] = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, h).ravel()
    boot = []
    for _ in range(2000):
        i = np.r_[rng.choice(np.flatnonzero(yt == 1), (yt == 1).sum()), rng.choice(np.flatnonzero(yt == 0), (yt == 0).sum())]
        boot.append(roc_auc_score(yt[i], p[i]))
    lo, hi = wilson((h == yt).sum(), len(yt))
    alo, ahi = np.percentile(boot, [2.5, 97.5])
    rows.append(dict(model=m, accuracy=accuracy_score(yt, h), accuracy_low=lo, accuracy_high=hi, precision=precision_score(yt, h),
                     recall=recall_score(yt, h), f1=f1_score(yt, h), specificity=tn / (tn + fp), auc=roc_auc_score(yt, p),
                     auc_low=alo, auc_high=ahi, brier=brier_score_loss(yt, p), log_loss=log_loss(yt, p),
                     mcc=matthews_corrcoef(yt, h), false_negatives=fn, false_positives=fp))
save(rows, 'heldout')

# 3. exact McNemar test for every pair of models
rows = []
for a, b in combinations(MODELS, 2):
    only_a = int(((label[a] == yt) & (label[b] != yt)).sum())
    only_b = int(((label[a] != yt) & (label[b] == yt)).sum())
    n = only_a + only_b
    rows.append(dict(model_a=a, model_b=b, only_a_right=only_a, only_b_right=only_b,
                     p=binomtest(min(only_a, only_b), n).pvalue if n else 1.0))
save(rows, 'mcnemar')

# 4. thresholds on the held-out set
rows = []
for m in MODELS:
    p = P[m + '_probability'].to_numpy()
    for t in np.arange(1, 20) / 20:
        h = p >= t
        rows.append(dict(model=m, threshold=t, recall=h[yt == 1].mean(), specificity=(~h)[yt == 0].mean()))
save(rows, 'thresholds')

# 5. Spearman correlation of numeric and yes/no predictors with the outcome
rows = []
for c in X.columns:
    v = X[c]
    if set(v.dropna().unique()) <= {'yes', 'no'}:
        v = (v == 'yes').astype(int)
    if pd.api.types.is_numeric_dtype(v):
        ok = v.notna().to_numpy()
        rows.append(dict(predictor=c, n=int(ok.sum()), rho=spearmanr(v[ok], y[ok])[0]))
save(sorted(rows, key=lambda r: -abs(r['rho'])), 'spearman')

# 6. graded pain rating against a yes/no version (any pain)
rows = []
for c in PAIN:
    v = X[c].astype(float).to_numpy()
    rows.append(dict(rating=c, any_pain_positive=(v[y == 1] > 0).mean(), any_pain_negative=(v[y == 0] > 0).mean(),
                     auc_graded=roc_auc_score(y, v), auc_yes_no=roc_auc_score(y, v > 0)))
save(rows, 'pain_graded_vs_binary')

# 7. calibration of the nested out-of-fold predictions (slope: logistic regression of outcome on logit of prediction)
rows = []
oof = pd.read_csv(OUT / 'oof_full.csv')
for (m, r), q in oof.groupby(['model', 'repeat']):
    p = q.p.clip(1e-6, 1 - 1e-6).to_numpy()
    fit = LogisticRegression(C=1e9, max_iter=5000).fit(np.log(p / (1 - p)).reshape(-1, 1), q.y)
    rows.append(dict(model=m, repeat=r, observed_to_expected=q.y.mean() / q.p.mean(), slope=fit.coef_[0][0]))
save(rows, 'calibration')

# 8. ANN results by gender, nested predictions, all 22 predictors
rows = []
ann = oof[oof.model == 'ann']
sex = X.gender.to_numpy()[ann.row.to_numpy()]
for s in ['male', 'female']:
    q = ann[sex == s]
    h = q.p >= .5
    rows.append(dict(gender=s, n=int((X.gender == s).sum()), accuracy=(h == q.y).mean(), recall=h[q.y == 1].mean(),
                     specificity=(~h)[q.y == 0].mean(), auc=roc_auc_score(q.y, q.p)))
save(rows, 'gender')

# 9. permutation importance on the training responses (drop in F1, 10 repeats)
rows = []
for m in MODELS:
    r = permutation_importance(joblib.load(REPO / 'models' / f'{m}.joblib'), X.iloc[train], y[train], scoring=f1_at_half,
                               n_repeats=10, random_state=SEED, n_jobs=1)
    order = np.argsort(-r.importances_mean)
    rows += [dict(model=m, rank=k + 1, predictor=X.columns[i], mean_drop_f1=r.importances_mean[i], sd=r.importances_std[i])
             for k, i in enumerate(order)]
save(rows, 'permutation_importance')
