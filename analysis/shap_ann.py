"""Kernel SHAP for the primary ANN (fitted by run.py on the 820 training responses), computed on the 198 held-out responses.
Run run.py first so that models/ann.joblib exists.
One-hot and indicator columns are summed back to their source questionnaire field."""
import json
import warnings
import numpy as np, pandas as pd, joblib, shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'results' / 'additional'
from nested import load

warnings.filterwarnings('ignore', message='X does not have valid feature names')
X, y, g = load()
split = pd.read_csv(REPO / 'data' / 'fixed_split.csv')
tr = np.flatnonzero(split.partition == 'train'); te = np.flatnonzero(split.partition != 'train')
pipe = joblib.load(REPO / 'models' / 'ann.joblib')  # written by run.py
prep, mlp = pipe.named_steps['preprocess'], pipe.named_steps['model']
Zt = prep.transform(X.iloc[tr]); Ze = prep.transform(X.iloc[te])
names = list(prep.get_feature_names_out())
f = lambda z: mlp.predict_proba(z)[:, 1]
bg = shap.kmeans(np.asarray(Zt, float), 25)
ex = shap.KernelExplainer(f, bg)
sv = ex.shap_values(np.asarray(Ze, float), nsamples=600, silent=True)
src = {}
for i, n in enumerate(names):
    base = n.split('__', 1)[1]
    field = None
    for c in X.columns:
        if base == c or base.startswith(c + '_') or base == 'missingindicator_' + c:
            if field is None or len(c) > len(field):
                field = c
    src.setdefault(field, []).append(i)
agg = pd.DataFrame({k: sv[:, v].sum(axis=1) for k, v in src.items()})
imp = agg.abs().mean().sort_values(ascending=False)
imp.to_csv(OUT / 'shap_ann_importance.csv', header=['mean_abs_shap'])
agg.assign(response_position=te + 1, y=y[te], p=f(np.asarray(Ze, float))).to_csv(OUT / 'shap_ann_values.csv', index=False)
print(imp.round(4).to_string())
for pos in [377, 894]:
    r = agg[(te + 1) == pos].iloc[0].sort_values(key=abs, ascending=False).head(6)
    print(pos, r.round(3).to_dict())
