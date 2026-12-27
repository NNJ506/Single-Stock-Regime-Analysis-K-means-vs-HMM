# Market Regime Detection on AXP: K-means vs Gaussian HMM
### K-means vs Gaussian HMM Regime Detection on AXP (1990–2026)

## 📝 TL;DR
Machine learning can flag market stress, but beating a simple volatility ranking on new data is much harder. This project tests whether K-means and a Hidden Markov Model can tell us more about future risk than volatility alone. K-means showed a strong edge in training that mostly disappeared on unseen data, while the HMM was steadier but added little.

## ❓ Problem Statement
Markets move through calm, trending and stressed periods, and each carries a different level of risk. Unsupervised models promise to detect these from price and volume alone, without being told what a crisis looks like. But matching known crashes is not enough, since high volatility already points to many of them. The real question is whether the model's labels say anything extra about the next 10 days, and whether that holds on data it has never seen.

## 🔍 Overview
This project uses daily American Express (AXP) price and volume data from 1990 to November 2026. Each day is described by three backward-looking features: 20-day trend, volatility z-score and relative volume.

K-means (5 clusters) groups each day independently, while the Gaussian HMM (5 states) also accounts for how regimes persist and switch. Both are fitted on 1990–2019, then applied unchanged to 2020–2026.

Since there are no "true" regime labels, each model is judged by what happens in the next 10 days: how volatile the stock is and how far it falls. The stress groups are also compared with a simple volatility ranking and checked against known market events.

## 📊 Key Results

| Model | Train vol edge | Test vol edge | Median stress episode (train) | Overlap with ranking (train / test) |
|---|---|---|---|---|
| K-means | **+36.8%** | **+4.7%** | 2 days | 48% / 62% |
| HMM | +8.0% | +0.6% | 19 days | 93% / 96% |

*Edge = forward 10-day volatility after stress days, compared with the same number of highest volatility z-score days. Overlap = share of those days that the model also labels as stress.*
## 🧠 Core Findings

### 1. Volatility does most of the work
Both models' stress labels are largely high-volatility detectors. Trend and volume added little. Since volatility tends to persist, part of this result is expected.

### 2. An edge in training is not an edge on new data
K-means beat the volatility baseline by 36.8% in training, but only 4.7% on unseen data. Its deeper-dip edge disappeared completely. With just 151 test stress days, the remaining gap could easily be chance.

### 3. Steadier is not the same as more informative
The HMM's median regime lasted 7 to 19 days, against 1 to 2 for K-means. But 93–96% of its stress days matched a simple volatility ranking. It gave more stable labels with little extra information.

### 4. Feature choice mattered more than cluster count
Raw volatility and its z-score have a correlation of only 0.34. Swapping one for the other changed the clusters substantially, even with the same number of clusters. One measures how volatile the stock is, the other how unusual that is compared with recent months.

## 📈 Visuals

### Where Each Model Sees Stress
> <img width="1389" height="790" alt="image" src="https://github.com/user-attachments/assets/92a51af1-0d49-479d-bf2d-38a6a2af2ea1" />

### Stress vs Volatility Baseline
> <img width="990" height="490" alt="image" src="https://github.com/user-attachments/assets/493a380a-2e14-4219-9731-7e4e1242643c" />

## 📄 Want the Full Story?
The **[Detailed Project Report](Detailed%20Project%20Report.md)** covers what each regime looks like, where the two models disagree, which market events they flagged, and how results change without COVID or the 2008 crisis.

*This studies risk regimes on a single stock. It is not a return predictor or trading signal.*

## 🛠️ Technologies Used
Python • Pandas • NumPy • yfinance • scikit-learn • hmmlearn • Matplotlib • Seaborn

## 📂 Repository Structure

| File | Description |
|---|---|
| `README.md` | Project rundown |
| [`Detailed Project Report.md`](Detailed_report.md) | Methodology, results and limitations |
| [`Amex(2).ipynb`](Amex(2).ipynb) | Code,analysis and side notes|
| [`Amex(code only).py`](Amex_script.py) | Script version of the code |
