# AI Assistant that Knows When It Doesn't Know
## Uncertainty-Aware Clinical Decision Support with Conformal Prediction and Distribution Shift Detection

---

## Overview

A core challenge in deploying ML in healthcare is knowing *when not to trust the model*. Standard classifiers output a single prediction regardless of how uncertain they are. This project builds a two-layer uncertainty architecture that:

1. **Produces prediction *sets* with statistical guarantees** (conformal prediction) instead of single-class outputs
2. **Detects when the input is out-of-distribution** (Mahalanobis distance + MMD) and raises an alarm before the model makes an unreliable prediction

The system explicitly implements *selective prediction with human deferral*: it answers confidently when it can, flags borderline cases for physician review, and refuses to answer when the input is too far from the training distribution.

---

## Architecture

```
Patient Features
      │
  RandomForest Classifier (pretrained on source population)
      │
  SplitConformalClassifier (MAPIE)  ←── Calibration set
      │
  Prediction SET (not a single class)
  ┌──────────────────────────────────────┐
  │  {Diabetic}          → High confidence → Answer directly       │
  │  {Diabetic, No Diab} → Uncertain     → Flag for physician     │
  └──────────────────────────────────────┘
      +
  Mahalanobis / MMD distance from training distribution
  ┌──────────────────────────────────────┐
  │  Distance > threshold → OOD alarm → Defer to expert           │
  └──────────────────────────────────────┘
```

---

## Key Results

| Scenario | Mean Set Size | Coverage | Recommendation |
|---|---|---|---|
| In-distribution (young, age<40) | 1.32 | **90.3%** (target ≥ 90%) | Answer directly for 68% |
| Covariate shift (elderly, age≥40) | 1.63 | 92.3% | Flag 63% for review |
| OOD (random noise) | 1.80 | N/A | MMD alarm triggered ✅ |

**Conformal coverage guarantee**: the true label is contained in the prediction set ≥ 90% of the time by mathematical construction - this holds regardless of the model's internal architecture.

---

## Outputs

| File | Description |
|---|---|
| `prediction_sets.png` | Set size distributions across 3 deployment scenarios |
| `coverage_tradeoff.png` | Coverage vs. confidence level - conformal guarantee holds in-dist |
| `mmd_alarm.png` | MMD score vs. shift severity - where does the alarm trigger? |

---

## Running

```bash
pip install mapie scikit-learn pandas numpy matplotlib scipy
python uncertainty_assistant.py   # Full pipeline + plots
python demo.py                    # Interactive 3-patient demo
```

---

## Summary
This project directly demonstrates:

- **Conformal prediction**: distribution-free coverage guarantees without assumptions on the model or data distribution - a principled alternative to Bayesian uncertainty
- **Selective prediction / abstention**: the system knows its own limits, a key property of safe, deployable AI
- **Distribution shift detection**: the system monitors whether incoming data matches the training distribution - the first step toward OOD-robust deployment
- **Human-AI collaboration**: uncertain cases are flagged for human review rather than silently misclassified
