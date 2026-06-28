"""
demo.py — Interactive CLI Demo: AI Assistant that Knows When It Doesn't Know

This script loads the trained model and demonstrates three scenarios:
  1. A confident prediction (system answers directly)
  2. An uncertain prediction (system flags for physician review)
  3. An OOD input (system raises a distribution shift alarm)

Run: python demo.py
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from mapie.classification import SplitConformalClassifier
from scipy.special import expit
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigree", "Age"]
CLASSES  = ["No Diabetes", "Diabetic"]

# ─── Rebuild model (same as uncertainty_assistant.py) ─────────────────────────
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLS = FEATURES + ["Outcome"]

try:
    df = pd.read_csv(URL, header=None, names=COLS)
except Exception:
    rng2 = np.random.default_rng(SEED)
    n = 768
    df = pd.DataFrame({
        "Pregnancies":      rng2.poisson(3.8, n),
        "Glucose":          rng2.normal(120, 32, n).clip(44, 199).astype(int),
        "BloodPressure":    rng2.normal(69, 19, n).clip(24, 122).astype(int),
        "SkinThickness":    rng2.normal(20, 16, n).clip(0, 99).astype(int),
        "Insulin":          rng2.exponential(79, n).clip(0, 846).astype(int),
        "BMI":              rng2.normal(32, 7.9, n).clip(18, 67),
        "DiabetesPedigree": rng2.exponential(0.47, n).clip(0.08, 2.42),
        "Age":              (rng2.exponential(25, n).clip(0, 61) + 20).astype(int),
        "Outcome":          np.zeros(n, dtype=int),
    })
    logit = -6 + 0.04*df["Glucose"] + 0.08*df["BMI"] + 0.3*df["DiabetesPedigree"]
    df["Outcome"] = (np.random.random(n) < expit(logit)).astype(int)

X_all = df[FEATURES].values.astype(float)
y_all = df["Outcome"].values
for col_idx in [1, 2, 3, 4, 5]:
    col = X_all[:, col_idx]
    col[col == 0] = np.median(col[col != 0])

scaler = StandardScaler()
X_all  = scaler.fit_transform(X_all)

age_raw   = df["Age"].values
X_young   = X_all[age_raw < 40]
y_young   = y_all[age_raw < 40]
X_tr, X_temp, y_tr, y_temp = train_test_split(X_young, y_young, test_size=0.4, random_state=SEED, stratify=y_young)
X_cal, _, y_cal, _ = train_test_split(X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp)

rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, class_weight="balanced")
rf.fit(X_tr, y_tr)

mapie = SplitConformalClassifier(rf, confidence_level=0.90, prefit=True, random_state=SEED)
mapie.conformalize(X_cal, y_cal)

# MMD threshold (same as main script)
def rbf_kernel(X, Y, sigma=1.0):
    XX = np.sum(X**2, axis=1)[:, None]; YY = np.sum(Y**2, axis=1)[None, :]
    return np.exp(-(XX + YY - 2*X @ Y.T) / (2*sigma**2))

def mmd_squared(X, Y, sigma=1.0):
    KXX = rbf_kernel(X, X, sigma); KYY = rbf_kernel(Y, Y, sigma); KXY = rbf_kernel(X, Y, sigma)
    n, m = len(X), len(Y)
    return (KXX.sum() - np.diag(KXX).sum())/(n*(n-1)) + (KYY.sum() - np.diag(KYY).sum())/(m*(m-1)) - 2*KXY.mean()

rng = np.random.default_rng(SEED)
X_ref = X_tr[:200]
bootstrap_mmds = [max(0, mmd_squared(X_ref[idx := rng.choice(200, 100, replace=False)], X_ref[~np.isin(np.arange(200), idx)][:40])) for _ in range(30)]
MMD_THRESHOLD = np.percentile(bootstrap_mmds, 95) * 3


# ─── Prediction function ───────────────────────────────────────────────────────
def mahalanobis_ood(x_scaled: np.ndarray, X_ref: np.ndarray, threshold_pct: float = 99.0) -> tuple:
    """
    OOD detection via Mahalanobis distance from training distribution.
    More reliable than MMD for single data points.
    """
    mu  = X_ref.mean(axis=0)
    cov = np.cov(X_ref.T) + np.eye(X_ref.shape[1]) * 1e-6
    diff = x_scaled[0] - mu
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.eye(cov.shape[0])
    dist = float(np.sqrt(diff @ inv_cov @ diff))
    # Compute threshold from training data
    train_dists = [float(np.sqrt((r - mu) @ inv_cov @ (r - mu))) for r in X_ref[:200]]
    threshold   = np.percentile(train_dists, threshold_pct)
    return dist, threshold, dist > threshold


def assess_patient(raw_features: dict) -> dict:
    """
    Given a patient's raw feature values, return:
    - prediction: most likely class
    - prediction_set: list of possible classes (conformal)
    - confidence: 'High' / 'Low'
    - ood_alarm: True if input looks out-of-distribution
    - recommendation: what the system advises
    """
    x_raw = np.array([[raw_features[f] for f in FEATURES]], dtype=float)
    x_scaled = scaler.transform(x_raw)

    # OOD detection via Mahalanobis distance (reliable for single points)
    maha_dist, maha_thresh, ood = mahalanobis_ood(x_scaled, X_ref)

    # Conformal prediction
    _, sets = mapie.predict_set(x_scaled)
    set_classes = [CLASSES[i] for i in range(2) if sets[0, i]]
    pred_class  = CLASSES[rf.predict(x_scaled)[0]]
    confidence  = "High" if len(set_classes) == 1 else "Low"

    if ood:
        recommendation = "ALERT: Input pattern is significantly outside training distribution. Prediction unreliable -- refer to clinical expert."
    elif confidence == "High":
        recommendation = f"System predicts: {pred_class}. High confidence -- prediction set contains only this class."
    else:
        recommendation = f"System is uncertain between: {set_classes}. Recommend physician review before acting on this prediction."

    return {
        "prediction":       pred_class,
        "prediction_set":   set_classes,
        "confidence":       confidence,
        "mahal_distance":   round(maha_dist, 3),
        "mahal_threshold":  round(maha_thresh, 3),
        "ood_alarm":        ood,
        "recommendation":   recommendation,
    }


def print_result(patient_name: str, features: dict, result: dict):
    width = 65
    print("\n" + "="*width)
    print(f"  PATIENT: {patient_name}")
    print("-"*width)
    for k, v in features.items():
        print(f"  {k:20s}: {v}")
    print("-"*width)
    alarm_icon = "[!!]" if result["ood_alarm"] else "[OK]"
    conf_icon  = "[HIGH]" if result["confidence"] == "High" else "[LOW] "
    print(f"  Prediction          : {result['prediction']}")
    print(f"  Prediction Set (90%): {result['prediction_set']}")
    print(f"  Confidence          : {conf_icon} {result['confidence']}")
    print(f"  Mahal. Distance     : {result['mahal_distance']:.3f}  (threshold: {result['mahal_threshold']:.3f})  {alarm_icon}")
    print()
    print(f"  RECOMMENDATION:")
    for line in result["recommendation"].split(". "):
        if line.strip():
            print(f"    {line.strip()}.")
    print("="*width)


# ─── Three Demonstration Scenarios ────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*65)
    print("  AI ASSISTANT: KNOWS WHEN IT DOESN'T KNOW")
    print("  Uncertainty-Aware Clinical Decision Support Demo")
    print("="*65)

    # Scenario 1: Confident prediction (textbook low-risk patient)
    patient_1 = {
        "Pregnancies":      1,
        "Glucose":          85,
        "BloodPressure":    66,
        "SkinThickness":    29,
        "Insulin":          0,
        "BMI":              26.6,
        "DiabetesPedigree": 0.351,
        "Age":              31,
    }
    r1 = assess_patient(patient_1)
    print_result("Patient A (Low Risk — Expected High Confidence)", patient_1, r1)

    # Scenario 2: Uncertain prediction (borderline case)
    patient_2 = {
        "Pregnancies":      5,
        "Glucose":          116,
        "BloodPressure":    74,
        "SkinThickness":    0,
        "Insulin":          0,
        "BMI":              25.6,
        "DiabetesPedigree": 0.201,
        "Age":              30,
    }
    r2 = assess_patient(patient_2)
    print_result("Patient B (Borderline — Expected Uncertainty)", patient_2, r2)

    # Scenario 3: OOD patient (extreme values — outside training distribution)
    patient_3 = {
        "Pregnancies":      18,
        "Glucose":          210,
        "BloodPressure":    140,
        "SkinThickness":    99,
        "Insulin":          846,
        "BMI":              67.1,
        "DiabetesPedigree": 2.42,
        "Age":              81,
    }
    r3 = assess_patient(patient_3)
    print_result("Patient C (Extreme Values — Expected OOD Alarm)", patient_3, r3)

    print("\nSystem behaviour summary:")
    print(f"  Patient A: {r1['confidence']} confidence, OOD={r1['ood_alarm']}")
    print(f"  Patient B: {r2['confidence']} confidence, OOD={r2['ood_alarm']}")
    print(f"  Patient C: {r3['confidence']} confidence, OOD={r3['ood_alarm']}")
    print("\nThis demonstrates selective prediction with human deferral:")
    print("  -> The system knows WHEN to answer and WHEN to step back.")
