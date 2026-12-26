"""Draw the manuscript figures (vector PDF and PNG) from the CSV files in results/.

Colour scheme: blue for the primary model and the negative group, terracotta for dengue-positive, greys otherwise.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score

G = "/usr/share/texmf/fonts/opentype/public/tex-gyre/"  # TeX Gyre Heros if available, otherwise default sans
FONT = "DejaVu Sans"
if os.path.exists(G + "texgyreheros-regular.otf"):
    for f in ["texgyreheros-regular.otf", "texgyreheros-bold.otf"]:
        font_manager.fontManager.addfont(G + f)
    FONT = "TeX Gyre Heros"
plt.rcParams.update({
    "font.family": FONT, "font.size": 7.5, "mathtext.fontset": "dejavusans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#555555", "axes.labelcolor": "#222222", "xtick.color": "#555555", "ytick.color": "#555555",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": "#EEEEEE", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})
REPO = Path(__file__).resolve().parents[1]
OUT = str(REPO / "figures") + "/"
A = str(REPO / "results" / "additional") + "/"
os.makedirs(OUT, exist_ok=True)

BLUE = "#2563A8"        # primary model / negative group
POS = "#D1603D"         # dengue positive
GREY = "#A7ADB4"        # other models, context
LINE = "#9AA3AD"        # connectors and box borders
INK, SOFT = "#222222", "#5F6670"
BLUE_T, POS_T = "#EAF1F9", "#FBEDE8"
RAMP = ["#163E6E", "#2563A8", "#7FA6D6", "#C3C8CF"]   # all 22, S1, S2, S3 (control)


def save(fig, name):
    fig.savefig(OUT + name, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT + name.replace(".pdf", ".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- diagram helpers
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub=None, fc="white", ec=LINE, tc=INK, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    if sub:
        ax.text(x + w / 2, y + h / 2 + 0.085, title, ha="center", va="center", fontsize=7.8,
                fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h / 2 - 0.1, sub, ha="center", va="center", fontsize=6.9, color=SOFT, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.8, fontweight="bold",
                color=tc, zorder=3)


def arrow(ax, pts):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LINE, lw=0.8, zorder=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, color=LINE, lw=0.8,
                                 shrinkA=0, shrinkB=0, zorder=1))


# ---------------------------------------------------------------- Fig. 1 participant flow
def fig1():
    W, H = 6.4, 3.3
    fig, ax = canvas(W, H)
    cx, bh = W / 2, 0.44
    box(ax, cx - 1.6, 2.82, 3.2, bh, "Dhaka Medical College Hospital", "28 collection days, 30 July to 12 October 2026")
    bw = 2.6
    lx, rx = cx - 0.15 - bw, cx + 0.15
    box(ax, lx, 2.05, bw, bh, "Dengue Ward inpatients: n = 630", "all dengue-positive", fc=POS_T, ec=POS, tc=POS)
    box(ax, rx, 2.05, bw, bh, "Testing-area outpatients: n = 388", "all dengue-negative", fc=BLUE_T, ec=BLUE, tc=BLUE)
    for x in (lx, rx):
        arrow(ax, [(cx, 2.82), (cx, 2.67), (x + bw / 2, 2.67), (x + bw / 2, 2.05 + bh)])
    box(ax, cx - 2.75, 1.28, 5.5, bh, "Same interview for everyone, after the test result was known",
        "consent first, then 22 predictors; the test result was asked last")
    for x in (lx, rx):
        arrow(ax, [(x + bw / 2, 2.05), (x + bw / 2, 1.9), (cx, 1.9), (cx, 1.28 + bh)])
    box(ax, cx - 1.6, 0.68, 3.2, 0.38, "1,018 responses, open on Mendeley Data")
    arrow(ax, [(cx, 1.28), (cx, 0.68 + 0.38)])
    box(ax, lx, 0.0, bw, bh, "Training set: 820", "512 positive; tuned on 5 grouped folds")
    box(ax, rx, 0.0, bw, bh, "Held-out set: 198", "118 positive; scored after tuning")
    for x in (lx, rx):
        arrow(ax, [(cx, 0.68), (cx, 0.56), (x + bw / 2, 0.56), (x + bw / 2, bh)])
    save(fig, "fig1_design.pdf")


# ---------------------------------------------------------------- Fig. 2 workflow
def fig2():
    W, H = 6.4, 1.9
    fig, ax = canvas(W, H)
    rows = [
        (1.05, "Development", "820 responses", [
            ("In-fold pipeline", "impute, encode, scale"), ("Grid search", "5 grouped folds, F1"),
            ("ANN fixed", "before held-out test"), ("Held-out test", "198 responses")]),
        (0.0, "Robustness", "1,018 responses", [
            ("Nested CV", "5 folds × 3 repeats"), ("Predictor subsets", "S1, S2, S3 (control)"),
            ("SHAP", "ANN, 198 held-out"), ("Decision curves", "net benefit")]),
    ]
    lw, bw, gap, bh = 1.05, 1.24, 0.11, 0.62
    for y, name, sub, steps in rows:
        ax.text(0.0, y + bh / 2 + 0.09, name, fontsize=8, fontweight="bold", color=INK, va="center")
        ax.text(0.0, y + bh / 2 - 0.1, sub, fontsize=6.9, color=SOFT, va="center")
        xs = [lw + i * (bw + gap) for i in range(4)]
        for i, ((t, d), x) in enumerate(zip(steps, xs)):
            hl = t == "ANN fixed"
            box(ax, x, y, bw, bh, t, d, fc=BLUE_T if hl else "white", ec=BLUE if hl else LINE,
                tc=BLUE if hl else INK, lw=1.0 if hl else 0.8)
            if i:
                arrow(ax, [(xs[i - 1] + bw, y + bh / 2), (x, y + bh / 2)])
    save(fig, "fig2_workflow.pdf")


# ---------------------------------------------------------------- Fig. 3 CV vs held-out
CV = [("ANN", 97.96, 0.51, 99.15), ("LightGBM", 97.68, 1.16, 99.15), ("XGBoost", 97.49, 1.33, 99.15),
      ("Random forest", 97.38, 0.87, 97.89), ("Decision tree", 96.76, 0.70, 96.58)]


def fig3():
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    ys = np.arange(len(CV))[::-1]
    for (m, cv, sd, held), y in zip(CV, ys):
        c = BLUE if m == "ANN" else GREY
        ax.plot([cv - sd, cv + sd], [y, y], color=c, lw=1.4, solid_capstyle="round")
        ax.plot(cv, y, "o", color=c, ms=5)
        ax.plot(held, y, "D", mfc="white", mec=c, mew=1.1, ms=4.5)
    ax.set_yticks(ys, [m for m, *_ in CV])
    for lab in ax.get_yticklabels():
        if lab.get_text() == "ANN":
            lab.set_color(BLUE)
    ax.set_xlim(95.5, 100)
    ax.set_xlabel("F1-score (%)")
    ax.grid(axis="y", visible=False)
    h = [Line2D([], [], color=SOFT, marker="o", lw=1.4, ms=4.5, label="CV mean $\\pm$ SD"),
         Line2D([], [], color=SOFT, marker="D", mfc="white", lw=0, ms=4.5, label="Held-out")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.8, borderaxespad=0.1)
    save(fig, "fig3_cv_heldout.pdf")


# ---------------------------------------------------------------- Fig. 4 AUC across predictor sets
SETS = [("full", "All 22"), ("no_outcome_aware", "S1 (18)"), ("no_outcome_aware_no_pain", "S2 (14)"),
        ("context_only", "S3 (7)")]
OTHER = ["lightgbm", "xgboost", "random_forest", "decision_tree"]


def fig4():
    s = pd.read_csv(A + "nested_summary.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(SETS))
    ax.axhline(0.5, color=SOFT, lw=0.6, ls=(0, (3, 2)))
    ax.text(-0.15, 0.515, "chance", fontsize=6.5, color=SOFT, ha="left")
    for i, m in enumerate(OTHER):
        v = [s[(s.feature_set == k) & (s.model == m)].auc_mean.iloc[0] for k, _ in SETS]
        ax.plot(x, v, color=GREY, lw=0.9, marker="o", ms=3, label="Other four models" if i == 0 else None)
    v = [s[(s.feature_set == k) & (s.model == "ann")].auc_mean.iloc[0] for k, _ in SETS]
    ax.plot(x, v, color=BLUE, lw=1.8, marker="o", ms=5, label="ANN", zorder=5)
    for xi, vi in zip(x, v):
        ax.text(xi + 0.08, vi + 0.02, f"{vi:.3f}", fontsize=6.8, color=BLUE, ha="left")
    ax.set_xticks(x, [l for _, l in SETS])
    ax.set_xlim(-0.2, 3.35); ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("ROC-AUC (nested CV)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=6.8)
    save(fig, "fig4_sensitivity_auc.pdf")


# ---------------------------------------------------------------- Fig. 5 ROC
def fig5():
    fig, ax = plt.subplots(figsize=(3.1, 2.9))
    for (k, lab), c in zip(SETS, RAMP):
        d = pd.read_csv(A + f"oof_{k}.csv"); d = d[d.model == "ann"]
        f, t, _ = roc_curve(d.y, d.p)
        ax.plot(f, t, color=c, lw=1.4, label=f"{lab}, AUC {roc_auc_score(d.y, d.p):.3f}")
    ax.plot([0, 1], [0, 1], color=GREY, ls=(0, (3, 2)), lw=0.6)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=6.6)
    save(fig, "fig5_roc_sets.pdf")


# ---------------------------------------------------------------- Fig. 6 decision curves
def fig6():
    n = pd.read_csv(A + "net_benefit.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for (k, lab), c in zip(SETS, RAMP):
        d = n[n.feature_set == k]
        ax.plot(d.threshold, d.nb_model, color=c, lw=1.4, label=lab)
    d = n[n.feature_set == "full"]
    ax.plot(d.threshold, d.nb_all, color=INK, lw=0.8, ls=(0, (3, 2)), label="Test everyone")
    ax.axhline(0, color=INK, lw=0.6, label="Test no one")
    ax.set_ylim(-0.1, 0.7); ax.set_xlim(0, 1)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6.4, borderaxespad=0.1, columnspacing=1.0)
    save(fig, "fig6_decision_curves.pdf")


# ---------------------------------------------------------------- Fig. 7 SHAP
NAMES = {"max_temperature_f": "Maximum temperature", "early_appetite_loss": "Appetite loss, days 1-3",
         "headache_severity": "Headache severity", "early_fatigue": "Fatigue, days 1-3", "muscle_pain": "Muscle pain",
         "retro_orbital_pain": "Retro-orbital pain", "vomiting_per_day": "Vomiting per day", "gender": "Gender",
         "early_nausea": "Nausea, days 1-3", "household_dengue_exposure_14d": "Household or nearby case",
         "early_abdominal_pain": "Abdominal pain, days 1-3", "area_type": "Area type", "district": "District",
         "stagnant_water": "Stagnant water", "fever_days": "Fever duration", "joint_pain": "Joint pain",
         "early_chills": "Chills, days 1-3", "age": "Age", "early_rash": "Rash, days 1-3",
         "early_diarrhea": "Diarrhoea, days 1-3", "early_bleeding": "Bleeding, days 1-3", "ever_dengue": "Previous dengue"}
CTX = {"gender", "household_dengue_exposure_14d", "area_type", "district", "stagnant_water", "age", "ever_dengue"}


def fig7():
    s = pd.read_csv(A + "shap_ann_importance.csv", index_col=0).iloc[:, 0].sort_values()
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ys = np.arange(len(s))
    for y, (k, v) in zip(ys, s.items()):
        c = GREY if k in CTX else BLUE
        ax.plot([0, v], [y, y], color=c, lw=0.9)
        ax.plot(v, y, "o", color=c, ms=4)
    ax.set_yticks(ys, [NAMES[k] for k in s.index])
    ax.tick_params(axis="y", length=0, labelsize=6.8)
    ax.set_xlim(0, 0.095); ax.set_ylim(-0.7, len(s) - 0.3)
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    h = [Line2D([], [], color=BLUE, marker="o", lw=0, ms=4, label="Symptoms, pain, temperature"),
         Line2D([], [], color=GREY, marker="o", lw=0, ms=4, label="Demographics, residence, exposure")]
    ax.legend(handles=h, loc="lower right", fontsize=6.4)
    save(fig, "fig7_shap.pdf")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    print("ok")
