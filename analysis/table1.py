"""Table 3 of the manuscript: participant characteristics by recorded outcome (released data; 14 imputed temperatures treated as missing)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency, fisher_exact
sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
from nested import load

X, y, g = load()
df = X.copy()
df['y'] = y
pos, neg = df[df.y == 1], df[df.y == 0]
rows = []


def num(col, label):
    a, b = pos[col].dropna(), neg[col].dropna()
    p = mannwhitneyu(a, b).pvalue
    f = lambda s: f"{s.median():g} ({s.quantile(.25):g}-{s.quantile(.75):g})"
    rows.append([label, f(a), f(b), p])


def cat(col, label, level):
    a, b = (pos[col] == level).sum(), (neg[col] == level).sum()
    t = np.array([[a, len(pos) - a], [b, len(neg) - b]])
    p = fisher_exact(t)[1] if t.min() < 5 else chi2_contingency(t)[1]
    rows.append([label, f"{a} ({100 * a / len(pos):.1f})", f"{b} ({100 * b / len(neg):.1f})", p])


num('age', 'Age, years')
cat('gender', 'Male', 'male')
cat('area_type', 'Urban residence', 'urban')
cat('district', 'Dhaka district', 'Dhaka')
for c, l in [('ever_dengue', 'Previous dengue'), ('household_dengue_exposure_14d', 'Household or nearby case, past 14 days'),
             ('stagnant_water', 'Stagnant water near home')]:
    cat(c, l, 'yes')
num('fever_days', 'Fever duration, days')
num('max_temperature_f', 'Maximum temperature, F')
for c, l in [('headache_severity', 'Headache (0-10)'), ('retro_orbital_pain', 'Retro-orbital pain (0-10)'),
             ('muscle_pain', 'Muscle pain (0-10)'), ('joint_pain', 'Joint pain (0-10)'), ('vomiting_per_day', 'Vomiting, episodes/day')]:
    num(c, l)
for c in ['early_nausea', 'early_rash', 'early_bleeding', 'early_abdominal_pain', 'early_fatigue', 'early_appetite_loss',
          'early_chills', 'early_diarrhea']:
    cat(c, c.replace('early_', '').replace('_', ' ').capitalize() + ', days 1-3', 'yes')
t = pd.DataFrame(rows, columns=['Characteristic', f'Positive (n={len(pos)})', f'Negative (n={len(neg)})', 'p'])
t['p'] = t['p'].map(lambda v: '<0.001' if v < .001 else f'{v:.3f}')
t.to_csv(REPO / 'results' / 'additional' / 'table1.csv', index=False)
print(t.to_string(index=False))
for c in ['gender', 'area_type', 'ever_dengue', 'household_dengue_exposure_14d', 'stagnant_water']:
    print(c, dict(X[c].value_counts()))
