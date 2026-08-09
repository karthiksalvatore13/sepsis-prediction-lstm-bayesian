# Early Sepsis Prediction using LSTM with Bayesian Optimisation

A deep learning framework for early prediction of sepsis in ICU patients, built using an LSTM network enhanced with a Multi-Head Attention mechanism to capture temporal patterns in multivariate clinical time-series data. Bayesian Optimisation is used for automated hyperparameter tuning, and the model supports multi-horizon early-warning prediction (3-hour, 6-hour, and 12-hour windows).

## Overview

Sepsis is a life-threatening condition and a leading cause of death in ICUs. Traditional scoring systems like SOFA and qSOFA struggle to capture the complex, nonlinear, time-dependent nature of patient vitals. This project proposes a deep learning approach that models temporal dependencies in patient health signals to enable earlier, more reliable sepsis detection.

**Key components:**
- **LSTM + Multi-Head Attention** — captures sequential dependencies and focuses on the most relevant time steps in patient data
- **Bayesian Optimisation** — efficiently tunes hyperparameters (learning rate, regularization, class weights) instead of manual trial-and-error
- **Class imbalance handling** — class weighting, false-positive penalty, and Focal Loss to improve minority-class (sepsis) detection
- **Multi-horizon prediction** — separate models for 3-hour, 6-hour, and 12-hour early-warning windows

## Dataset

[PhysioNet 2019 Challenge](https://physionet.org/content/challenge-2019/1.0.0/) dataset — combined Training Sets A & B (~40,000+ ICU patient records), each containing hourly vital signs, lab values, and demographic data in PSV format.

## Repository Contents

| Notebook | Description |
|---|---|
| `LSTM & GA LSTM.ipynb` | Baseline LSTM model and LSTM tuned with Genetic Algorithm |
| `LSTM with Bayes Optimization.ipynb` | LSTM model tuned using Bayesian Optimisation |
| `Time Based Using LSTM.ipynb` | Multi-horizon (3hr/6hr/12hr) prediction using baseline LSTM |
| `Time Based Using Bayes LSTM.ipynb` | Multi-horizon prediction using the Bayesian-optimised LSTM |

## Tech Stack

Python · TensorFlow / Keras · Bayesian Optimization · NumPy · Pandas · Scikit-learn · Matplotlib · Seaborn

## Results

| Model | Accuracy | Precision (Sepsis) | Recall (Sepsis) | Metric | Score |
|---|---|---|---|---|---|
| Baseline LSTM | 0.71 | 0.05 | 0.76 | AUROC | 0.81 |
| LSTM + GA | 0.77 | 0.05 | 0.68 | AUROC | 0.80 |
| LSTM + Bayesian Optimisation | 0.65 | 0.63 | 0.81 | AUC-PR | 0.82 |

The Bayesian-optimised model achieved the most balanced and clinically reliable performance on the minority (sepsis) class compared to the baseline, which was heavily biased toward the majority class.

**Multi-horizon results (LSTM + Bayesian Optimisation):**

| Horizon | Accuracy | AUROC | Recall (Sepsis) |
|---|---|---|---|
| 3-hour | 0.95 | 0.93 | 0.84 |
| 6-hour | 0.93 | 0.91 | 0.79 |
| 12-hour | 0.88 | 0.88 | 0.77 |

The 3-hour prediction model achieved the strongest overall performance, showing strong potential for real-time ICU early-warning systems.

## Team

- S. Yasaswini
- V. Vamsi Karthik
- M. Pavani
- P. Koushik

**Guide:** Dr. G. Padma, Associate Professor, Dept. of ECE, GVPCE (A)

B.Tech Final Year Project, Electronics and Communication Engineering, Gayatri Vidya Parishad College of Engineering (Autonomous), Visakhapatnam — 2025–2026
