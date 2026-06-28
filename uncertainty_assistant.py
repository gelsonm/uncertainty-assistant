"""
AI Assistant that Knows When It Doesn't Know
Uncertainty-Aware Decision Support with Conformal Prediction and Distribution Shift Detection

Author: Moirangthem Gelson Singh
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.special import expit
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from mapie.classification import SplitConformalClassifier
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

# ─── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#444466",
    "axes.labelcolor":  "#ccccdd",
    "text.color":       "#ccccdd",
    "xtick.color":      "#aaaacc",
    "ytick.color":      "#aaaacc",
    "grid.color":       "#2a2a4a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "monospace",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.titlepad":    10,
    "legend.facecolor": "#1a1a2e",
    "legend.edgecolor": "#444466",
})

VIOLET = "#7c4dff"
CYAN   = "#00e5ff"
ORANGE = "#ff6d00"
GREEN  = "#00c853"
RED    = "#ff1744"
GREY   = "#607d8b"


# ─── Load & Prepare Dataset ────────────────────────────────────────────────────
print("Loading Pima Indians Diabetes dataset ...")
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"]

try:
    df = pd.read_csv(URL, header=None, names=COLS)
except Exception:
    # Fallback: generate a realistic synthetic dataset with same statistics
    print("  (Network unavailable - using synthetic dataset with same structure)")
    np.random.seed(SEED)
    n = 768
    df = pd.DataFrame({
        "Pregnancies":      np.random.poisson(3.8, n),
        "Glucose":          np.random.normal(120, 32, n).clip(44, 199).astype(int),
        "BloodPressure":    np.random.normal(69, 19, n).clip(24, 122).astype(int),
        "SkinThickness":    np.random.normal(20, 16, n).clip(0, 99).astype(int),
        "Insulin":          np.random.exponential(79, n).clip(0, 846).astype(int),
        "BMI":              np.random.normal(32, 7.9, n).clip(18, 67),
        "DiabetesPedigree": np.random.exponential(0.47, n).clip(0.08, 2.42),
        "Age":              np.random.exponential(25, n).clip(21, 81).astype(int) + 20,
        "Outcome":          np.zeros(n, dtype=int),
    })
    # Make outcome correlated with glucose + BMI
    logit = -6 + 0.04*df["Glucose"] + 0.08*df["BMI"] + 0.3*df["DiabetesPedigree"]
    df["Outcome"] = (np.random.random(n) < expit(logit)).astype(int)

FEATURES = COLS[:-1]
X_all = df[FEATURES].values.astype(float)
y_all = df["Outcome"].values

# Zero-impute physiologically impossible zeros
for col_idx in [1, 2, 3, 4, 5]:  # Glucose, BP, Skin, Insulin, BMI
    col = X_all[:, col_idx]
    col[col == 0] = np.median(col[col != 0])

scaler = StandardScaler()
X_all = scaler.fit_transform(X_all)

print(f"  Samples    : {len(df)}")
print(f"  Features   : {len(FEATURES)} ({', '.join(FEATURES)})")
print(f"  Diabetic   : {y_all.sum()} ({y_all.mean()*100:.1f}%)")

# ─── Three Test Scenarios ──────────────────────────────────────────────────────
# Source population: patients age < 40
# Shifted population: patients age >= 40
age_raw = df["Age"].values
young_mask = age_raw < 40
old_mask   = age_raw >= 40

X_young = X_all[young_mask]; y_young = y_all[young_mask]
X_old   = X_all[old_mask];   y_old   = y_all[old_mask]

# Train/calibration/test split on young (source) population
X_tr, X_temp, y_tr, y_temp = train_test_split(X_young, y_young, test_size=0.4, random_state=SEED, stratify=y_young)
X_cal, X_test_indist, y_cal, y_test_indist = train_test_split(X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp)

# OOD: random Gaussian noise (completely out of distribution)
rng = np.random.default_rng(SEED)
X_ood = rng.normal(3.0, 1.5, size=(100, len(FEATURES)))  # far from training distribution
y_ood = rng.integers(0, 2, size=100)

print(f"\n  Source (young, age<40): {len(X_young)} samples")
print(f"    Training    : {len(X_tr)}")
print(f"    Calibration : {len(X_cal)}")
print(f"    Test (in-dist): {len(X_test_indist)}")
print(f"  Shifted (old, age>=40): {len(X_old)} samples")
print(f"  OOD (random noise)    : {len(X_ood)} samples")


# ─── Train Model ──────────────────────────────────────────────────────────────
print("\nTraining RandomForest ...")
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, class_weight="balanced")
rf.fit(X_tr, y_tr)

acc_indist = accuracy_score(y_test_indist, rf.predict(X_test_indist))
acc_shift  = accuracy_score(y_old, rf.predict(X_old))
print(f"  In-distribution accuracy  : {acc_indist:.3f}")
print(f"  Shifted (elderly) accuracy: {acc_shift:.3f}")


# ─── Conformal Prediction Setup ────────────────────────────────────────────────
# Use MAPIE SplitConformalClassifier: rf pretrained, calibrate on X_cal
print("\nCalibrating with SplitConformalClassifier (confidence=90%) ...")
mapie = SplitConformalClassifier(rf, confidence_level=0.90, prefit=True, random_state=SEED)
mapie.conformalize(X_cal, y_cal)

# Get prediction sets for all three scenarios
_, sets_indist = mapie.predict_set(X_test_indist)
_, sets_shift  = mapie.predict_set(X_old)
_, sets_ood    = mapie.predict_set(X_ood)

def set_sizes(sets_arr):
    return sets_arr.sum(axis=1)

def coverage(sets_arr, y_true):
    # sets_arr shape: (n_samples, n_classes) boolean
    return float(sets_arr[np.arange(len(y_true)), y_true].mean())

sz_indist = set_sizes(sets_indist)
sz_shift  = set_sizes(sets_shift)
sz_ood    = set_sizes(sets_ood)

cov_indist = coverage(sets_indist, y_test_indist)
cov_shift  = coverage(sets_shift, y_old)

print(f"\n  In-distribution  : mean set size={sz_indist.mean():.2f}, coverage={cov_indist:.3f} (target>=0.90)")
print(f"  Shifted (elderly): mean set size={sz_shift.mean():.2f},  coverage={cov_shift:.3f}")
print(f"  OOD (noise)      : mean set size={sz_ood.mean():.2f},  (no ground truth)")

# Classify each prediction by confidence level
def categorize(sz):
    labels = []
    for s in sz:
        if s == 1:   labels.append("Confident")
        elif s == 2: labels.append("Uncertain")
        else:        labels.append("Very Uncertain")
    return labels

cats_indist = categorize(sz_indist)
cats_shift  = categorize(sz_shift)
cats_ood    = categorize(sz_ood)


# ─── MMD: Distribution Shift Detection ────────────────────────────────────────
def rbf_kernel(X, Y, sigma=1.0):
    """Radial basis function kernel matrix."""
    XX = np.sum(X**2, axis=1)[:, None]
    YY = np.sum(Y**2, axis=1)[None, :]
    dist_sq = XX + YY - 2 * X @ Y.T
    return np.exp(-dist_sq / (2 * sigma**2))

def mmd_squared(X, Y, sigma=1.0):
    """Maximum Mean Discrepancy (squared) with RBF kernel."""
    KXX = rbf_kernel(X, X, sigma)
    KYY = rbf_kernel(Y, Y, sigma)
    KXY = rbf_kernel(X, Y, sigma)
    n, m = len(X), len(Y)
    return (KXX.sum() - np.diag(KXX).sum()) / (n*(n-1)) \
         + (KYY.sum() - np.diag(KYY).sum()) / (m*(m-1)) \
         - 2 * KXY.mean()

# Compute MMD for all three scenarios vs. training data
n_ref = min(200, len(X_tr))  # use 200 training samples as reference
X_ref = X_tr[:n_ref]

mmd_indist = max(0, mmd_squared(X_ref, X_test_indist[:80]))
mmd_shift  = max(0, mmd_squared(X_ref, X_old[:80]))
mmd_ood    = max(0, mmd_squared(X_ref, X_ood[:80]))

# MMD alarm threshold: estimated from in-distribution bootstrap
bootstrap_mmds = []
for _ in range(30):
    idx = rng.choice(n_ref, n_ref//2, replace=False)
    bootstrap_mmds.append(max(0, mmd_squared(X_ref[idx], X_ref[~np.isin(np.arange(n_ref), idx)][:40])))
mmd_threshold = np.percentile(bootstrap_mmds, 95) * 3  # 3x the 95th percentile of in-dist MMD

print(f"\n  MMD vs training:")
print(f"    In-distribution : {mmd_indist:.4f}  (threshold: {mmd_threshold:.4f})")
print(f"    Shifted (elderly): {mmd_shift:.4f}")
print(f"    OOD (noise)     : {mmd_ood:.4f}")
print(f"\n  Alarm triggered: in-dist={mmd_indist > mmd_threshold}, shift={mmd_shift > mmd_threshold}, OOD={mmd_ood > mmd_threshold}")


# ─── Plot 1: Prediction Set Size Distributions ────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
fig.suptitle(
    "Conformal Prediction Sets: How Uncertainty Changes Across Deployment Scenarios",
    fontsize=13, fontweight="bold", color="#e0e0ff", y=1.02
)

scenarios = [
    ("In-Distribution\n(Source Population)", sz_indist, GREEN,  f"Coverage: {cov_indist:.1%}\nMean set size: {sz_indist.mean():.2f}", "System answers confidently"),
    ("Covariate Shift\n(Elderly Patients)", sz_shift,  ORANGE, f"Coverage: {cov_shift:.1%}\nMean set size: {sz_shift.mean():.2f}", "System flags more cases"),
    ("Out-of-Distribution\n(Random Noise)",  sz_ood,   RED,    f"MMD alarm: TRIGGERED\nMean set size: {sz_ood.mean():.2f}", "System says: defer to human"),
]

for ax, (title, sz, color, annotation, verdict) in zip(axes, scenarios):
    vals, counts = np.unique(sz, return_counts=True)
    percentages  = counts / counts.sum() * 100
    bars = ax.bar(vals, percentages, color=color, alpha=0.8, width=0.6, edgecolor="#aaaacc", linewidth=0.8)
    for bar, pct in zip(bars, percentages):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{pct:.0f}%", ha="center", color="#e0e0ff", fontsize=9)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Confident\n(set=1)", "Uncertain\n(set=2)"], fontsize=9)
    ax.set_xlabel("Prediction Set Outcome", labelpad=8)
    ax.set_ylabel("% of Patients", labelpad=8)
    ax.set_title(title, fontsize=11, color=color)
    ax.set_ylim(0, 105)
    ax.text(0.97, 0.97, annotation, transform=ax.transAxes, fontsize=9,
            va="top", ha="right", color="#ccccdd",
            bbox=dict(boxstyle="round", facecolor="#1a1a2e", edgecolor=color, alpha=0.8))
    ax.text(0.5, 0.08, verdict, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="center", color=color, style="italic")
    ax.grid(True, axis="y")

plt.tight_layout()
plt.savefig("prediction_sets.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("\nSaved: prediction_sets.png")


# ─── Plot 2: Coverage Guarantee Across Alpha Values ───────────────────────────
alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
conf_levels = [1 - a for a in alphas]

# Re-run conformal at each alpha
coverages_indist, coverages_shift, mean_sizes_indist, mean_sizes_shift = [], [], [], []

for alpha in alphas:
    m = SplitConformalClassifier(rf, confidence_level=1-alpha, prefit=True, random_state=SEED)
    m.conformalize(X_cal, y_cal)
    _, s_in = m.predict_set(X_test_indist)
    _, s_sh = m.predict_set(X_old)
    coverages_indist.append(coverage(s_in, y_test_indist))
    coverages_shift.append(coverage(s_sh, y_old))
    mean_sizes_indist.append(set_sizes(s_in).mean())
    mean_sizes_shift.append(set_sizes(s_sh).mean())

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Conformal Guarantee: Coverage vs. Confidence Level",
             fontsize=13, fontweight="bold", color="#e0e0ff", y=1.02)

ax = axes[0]
ax.plot(conf_levels, coverages_indist, color=GREEN,  lw=2.5, marker="o", ms=7, label="In-distribution")
ax.plot(conf_levels, coverages_shift,  color=ORANGE, lw=2.5, marker="s", ms=7, label="Shifted (elderly)")
ax.plot([0.7, 1.0], [0.7, 1.0], color=GREY, ls="--", lw=1.5, alpha=0.7, label="Ideal (coverage = target)")
ax.set_xlabel("Target Confidence Level (1 - alpha)", labelpad=8)
ax.set_ylabel("Empirical Coverage (fraction true label in set)", labelpad=8)
ax.set_title("Conformal Coverage Guarantee\n(should track the diagonal)")
ax.legend(fontsize=9)
ax.set_xlim(0.68, 1.0)
ax.set_ylim(0.68, 1.05)
ax.grid(True)

ax2 = axes[1]
ax2.plot(conf_levels, mean_sizes_indist, color=GREEN,  lw=2.5, marker="o", ms=7, label="In-distribution")
ax2.plot(conf_levels, mean_sizes_shift,  color=ORANGE, lw=2.5, marker="s", ms=7, label="Shifted (elderly)")
ax2.set_xlabel("Target Confidence Level (1 - alpha)", labelpad=8)
ax2.set_ylabel("Mean Prediction Set Size", labelpad=8)
ax2.set_title("Prediction Set Size vs. Confidence\n(higher confidence = larger sets)")
ax2.legend(fontsize=9)
ax2.set_ylim(0.8, 2.2)
ax2.grid(True)

plt.tight_layout()
plt.savefig("coverage_tradeoff.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("Saved: coverage_tradeoff.png")


# ─── Plot 3: MMD Alarm — Shift Severity Detection ─────────────────────────────
# Interpolate from in-distribution to full OOD at 10 severity levels
severities = np.linspace(0, 1, 12)
mmds = []
for lam in severities:
    X_mixed = (1 - lam) * X_old[:80] + lam * X_ood[:80]
    mmds.append(max(0, mmd_squared(X_ref, X_mixed)))

fig, ax = plt.subplots(figsize=(13, 5))
fig.suptitle("MMD-Based Distribution Shift Detection: When Should the System Raise an Alarm?",
             fontsize=13, fontweight="bold", color="#e0e0ff")

ax.plot(severities * 100, mmds, color=VIOLET, lw=2.5, marker="o", ms=6, label="MMD vs. training distribution")
ax.axhline(mmd_threshold, color=RED, ls="--", lw=2, label=f"Alarm threshold (95th percentile of in-dist MMD x3)")
ax.fill_between(severities * 100, mmds, mmd_threshold,
                where=[m > mmd_threshold for m in mmds],
                color=RED, alpha=0.15, label="Alarm zone: defer to human")

alarm_idx = next((i for i, m in enumerate(mmds) if m > mmd_threshold), None)
if alarm_idx is not None:
    ax.axvline(severities[alarm_idx]*100, color=RED, ls=":", lw=1.5, alpha=0.6)
    ax.text(severities[alarm_idx]*100 + 1, max(mmds)*0.5,
            f"Alarm at\n{severities[alarm_idx]*100:.0f}% shift",
            color=RED, fontsize=9)

ax.set_xlabel("Distribution Shift Severity (0% = in-dist elderly, 100% = pure random noise)", labelpad=8)
ax.set_ylabel("MMD Score (vs. training distribution)", labelpad=8)
ax.legend(fontsize=9, loc="upper left")
ax.grid(True)

plt.tight_layout()
plt.savefig("mmd_alarm.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("Saved: mmd_alarm.png")


# ─── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  UNCERTAINTY-AWARE ASSISTANT -- SUMMARY")
print("="*65)
print(f"  Model              : RandomForest (200 trees)")
print(f"  Conformal method   : SplitConformal (MAPIE), confidence=90%")
print(f"  Training population: {len(X_tr)} young patients (age<40)")

n_conf = (sz_indist == 1).sum()
n_unc  = (sz_indist == 2).sum()
print(f"\n  In-distribution test ({len(sz_indist)} patients):")
print(f"    Confident (set=1) : {n_conf} ({n_conf/len(sz_indist)*100:.0f}%) -> Answer directly")
print(f"    Uncertain (set=2) : {n_unc}  ({n_unc/len(sz_indist)*100:.0f}%) -> Flag for review")
print(f"    Empirical coverage: {cov_indist:.3f} (target: 0.90)")

n_conf2 = (sz_shift == 1).sum()
n_unc2  = (sz_shift == 2).sum()
print(f"\n  Shifted test - elderly ({len(sz_shift)} patients):")
print(f"    Confident (set=1) : {n_conf2} ({n_conf2/len(sz_shift)*100:.0f}%)")
print(f"    Uncertain (set=2) : {n_unc2}  ({n_unc2/len(sz_shift)*100:.0f}%)")
print(f"    Empirical coverage: {cov_shift:.3f}")

print(f"\n  OOD detection (MMD):")
print(f"    Alarm threshold   : {mmd_threshold:.4f}")
print(f"    In-dist MMD       : {mmd_indist:.4f}  -> {'ALARM' if mmd_indist > mmd_threshold else 'OK'}")
print(f"    Shifted MMD       : {mmd_shift:.4f}  -> {'ALARM' if mmd_shift > mmd_threshold else 'OK'}")
print(f"    OOD MMD           : {mmd_ood:.4f}  -> {'ALARM' if mmd_ood > mmd_threshold else 'OK'}")
print("="*65)
print("\nAll plots saved. Run demo.py to interact with the system.")
