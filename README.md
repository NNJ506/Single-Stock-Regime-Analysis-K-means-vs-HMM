# Can Machine Learning Spot Market Stress Better Than Volatility Alone?
### K-means vs Gaussian HMM Regime Detection on AXP (1990–2026)

## 📝 TL;DR
K-means found stress days that a volatility ranking missed, with a strong edge in training data. On unseen data, most of that edge disappeared. The HMM was steadier but added little beyond volatility.

## ❓ Problem Statement
Markets move through calm, trending and stressed periods. Can unsupervised models detect these from price and volume alone, and do their labels say anything extra about future risk?

## 🔍 Overview
Daily American Express data is described by three features: 20-day trend, volatility z-score and relative volume. K-means (5 clusters) and a Gaussian HMM (5 states) are fitted on 1990–2019, then applied unchanged to 2020 through November 2026.

## 📊 Key Results

| Model | Train vol edge | Test vol edge | Median stress episode (train) |
|---|---|---|---|
| K-means | **+36.8%** | **+4.7%** | 2 days |
| HMM | +8.0% | +0.6% | 19 days |

*Edge = forward 10-day volatility after stress days, compared with the same number of highest volatility z-score days.*

## 🧠 Core Findings

**1. Volatility does most of the work.** Both stress labels are largely high-volatility detectors.

**2. An edge in training is not an edge on new data.** The K-means test result could not be distinguished from chance.

**3. Steadier is not the same as more informative.** The HMM holds longer regimes, but its stress days overlap 93–96% with a volatility ranking.

**4. Feature choice matters.** Swapping raw volatility for its z-score changed the clusters substantially.

## 📈 Visuals

### Where Each Model Sees Stress
![Stress periods on price](PASTE_FIGURE_6_LINK)

### Stress vs Volatility Baseline
![Stress vs matched baseline](PASTE_FIGURE_9_LINK)

## 📄 Want the Full Story?
The **[Detailed Project Report](Detailed%20Project%20Report.md)** covers what each regime looks like, where the two models disagree, which market events they flagged, and how results change without COVID or the 2008 crisis.

*This studies risk regimes on a single stock. It is not a return predictor or trading signal.*

## 🛠️ Technologies Used
Python • Pandas • NumPy • yfinance • scikit-learn • hmmlearn • Matplotlib • Seaborn

## 📂 Repository Structure

| File | Description |
|---|---|
| [`Market_Regime_Detection.ipynb`](Market_Regime_Detection.ipynb) | Code and analysis |
| [`Detailed Project Report.md`](Detailed%20Project%20Report.md) | Methodology, results and limitations |
| `README.md` | Project rundown |
