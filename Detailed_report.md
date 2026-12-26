# Market Regime Detection on AXP: K-means vs Gaussian HMM

## 1. Problem Statement

A stock moves through different market conditions, and these can be described with measures such as volatility, trend and volume. Persistent states of market behaviour are called **market regimes**. This project tests whether unsupervised machine learning can detect such regimes from price and volume data alone, and whether the regimes say anything about future risk beyond what a simple volatility ranking already says.

Two models are compared on daily OHLCV data for American Express (AXP): **K-means**, which groups days into clusters, and a **Gaussian Hidden Markov Model (HMM)**, which assigns days to hidden states that persist over time. Neither model is told what a crisis is, and there is no target variable to score them against. Each is therefore judged by what happens afterwards: how volatile the stock is, and how far it falls, in the 10 days after a day is assigned to a regime. A time-based out-of-sample test then checks whether the results hold on unseen data.

K-means and the Gaussian HMM approach regime detection from different directions. K-means groups days by similarity in feature space and treats each day independently. The HMM assumes hidden states that persist over time and estimates them using transition probabilities, so sequence and persistence are built into the model. This makes the HMM look better suited to financial time series. Whether that holds in practice is what the comparison tests.

## 2. Overview

1. Daily AXP data is downloaded with yfinance, and 1990 onward is used.
2. Three scale-free features (trend, volatility z-score, relative volume) are built, along with two supporting flags.
3. Data is split by time: **train 1990 to 2019, test 2020 to 2026**, with a 10-row gap at the boundary.
4. K-means (k=5) and a Gaussian HMM (5 states) are fitted on the train set only.
5. Each model is checked with episode analysis, forward-looking analysis, matched baselines and a date check against known market events.
6. The trained models are then applied, unchanged, to the test set, and the checks are repeated.

## 3. Data and Feature Build

### 3.1 Data

The data has Date, Close, High, Low, Open and Volume. Real intraday ranges only begin in 1973, and the project uses 1990 onward (9,296 rows). After rows lost to rolling windows and the 10-row gap are removed, the train set has **7,431 rows** and the test set has **1,737 rows**.

### 3.2 Features

Three features describe a day, one for each idea: trend, volatility and volume.

| Feature | Definition | Purpose |
|---|---|---|
| `trend_20` | 20-day rolling sum of (intraday + overnight) log returns, which equals log(Close_t / Close_{t-20}) | Captures direction, including the overnight gap. Log returns are symmetric and add exactly across a window. |
| `Volatility_20_%` | 20-day mean of true range / Close × 100. True range is the max of H−L, \|H−prevClose\| and \|L−prevClose\| | Measures the size of daily movement, including gaps. The max is used because the three pieces overlap. |
| `volatlity_z_Score`| `Volatility_20_%` z-scored against its own rolling 100-day mean and std | Measures how unusual current volatility is relative to the recent past. |
| `Relative_Volume` | log(Volume / 20-day mean volume, shifted by 1) | Today's volume as a log multiple of normal volume. |

Two flags support interpretation but are **not** model inputs, because they are thresholded copies of the continuous features: `high_volatlity_flag` (z-score above 1) and `High_Volume_Flag` (volume above 1.5 times its 20-day mean).

Every feature looks backward only, so no future information leaks into a day's features.

### 3.3 Why the z-score and not `Volatility_20_%`

This is the most important design choice in the project. Raw `Volatility_20_%` is strongly right-skewed: most days sit between 1 and 4, with a thin tail out to 13. After standardization, the few crash days sit far from everything else, so K-means gives them their own cluster. The z-score is flatter and roughly centred, so K-means splits the bulk of days more evenly. The two features correlate at only **0.34**, so they carry different information: "how volatile is it" versus "how unusual is it for now."

> **[FIGURE 1: Distributions of `Volatility_20_%` and `volatlity_z_Score`, side by side]**
> <img width="571" height="433" alt="image" src="https://github.com/user-attachments/assets/cb0803d2-0699-4bf6-9d35-5788ee4aac42" />
> <img width="571" height="433" alt="image" src="https://github.com/user-attachments/assets/9ee83461-c152-4057-af91-595df6bcc943" />


> Shows the skew difference. The raw version has a long right tail, while the z-score is compact with a mild right skew. This is why the scaler affects the two features differently.

To compare the two versions, an overlap test was run. The top 170 days by each variable were checked against the stress cluster of each model.

| Model built on | Top 170 by z-score | Top 170 by raw % | Gap |
|---|---|---|---|
| Z-score (final model) | 63.5% | 47.6% | 16 points |
| Raw % (earlier model) | 19% | 76% | 57 points |


The raw-built model mostly captures raw-volatility days and misses z-score days almost completely, while the z-score model is more balanced across both. Balance is not the same as predictive power, though. Raw volatility is less smoothed and less normalized, so it tracks the absolute level of movement and tends to pick out the most extreme days. That makes it more nuanced about severity but less stable across eras, since it mostly flags whichever periods were broadly volatile. Raw volatility is therefore not ruled out as a feature, and the raw-built model is kept as a robustness check. The z-score was chosen because it gives the more balanced and steadier picture across both definitions of high volatility, and because it is relative to the last 100 days, so it is not tied to any one era.

## 4. K-means

### 4.1 Setup

The inputs are `trend_20`, `volatlity_z_Score` and `Relative_Volume`, standardized with `StandardScaler`. K-means++ initialization is used, with `n_init=10` and a fixed random seed. Spearman correlations between the features are weak (trend vs volatility −0.20, trend vs volume −0.08, volatility vs volume −0.01), so the features are not redundant.

### 4.2 Choosing k

Silhouette is highest at k=2 (0.305). From k=3 to 10 it stays within a narrow band (0.238, 0.239, **0.245**, 0.241, 0.235, 0.228, 0.232, 0.229), and k=5 is only marginally the best of that group. The inertia curve falls smoothly, with no sharp elbow. Neither measure proves that 5 is correct.

k=2 mainly separates calm, rising days from volatile, falling ones (31% of days), with volume barely differing. This is the single most obvious split in the data, which is why silhouette favours it. It is too coarse to distinguish stress from elevated volatility without direction, steady uptrends or heavy-volume days, which is the reason for using k=5

**k=5 is a judgment call**, made mainly for interpretability (enough clusters to separate calm, uptrend, volume-driven and stress conditions), with silhouette and inertia as loose support.

> **[FIGURE 2: Silhouette vs k and inertia vs k, side by side]**
> <img width="576" height="455" alt="image" src="https://github.com/user-attachments/assets/27fec9d3-241c-4dc2-b0eb-6f5f77af4e84" />

> <img width="589" height="455" alt="image" src="https://github.com/user-attachments/assets/1c570337-8b20-4e93-a6b0-e0220ffb6f45" />

> Silhouette peaks at k=2 and is flat afterwards, and inertia has no clear elbow. The figure shows why k=5 rests on judgment.

### 4.3 Cluster profiles (train)

A groupby on the three features shows what each cluster represents.

| Cluster | trend_20 | vol z-score | Rel. volume | Days | Reading |
|---|---|---|---|---|---|
| 0 | 0.011 | −1.02 | −0.27 | 2,636 | Calmest |
| 1 | −0.001 | 1.32 | −0.26 | 1,525 | Elevated volatility, no direction |
| 2 | 0.125 | 0.11 | −0.12 | 966 | Steady uptrend |
| 3 | 0.006 | −0.53 | 0.38 | 1,686 | Calm, heavy volume |
| 4 | −0.153 | 1.91 | 0.16 | 618 | **Stress** |

Cluster labels are arbitrary numbers assigned at each fit, so clusters are identified by profile and never by number. Cluster 4 is the stress cluster because it combines the highest volatility z-score with a clearly falling trend.

> **[FIGURE 3: K-means cluster profiles (line chart of standardized feature means per cluster)]**
> <img width="875" height="604" alt="image" src="https://github.com/user-attachments/assets/cda87c3c-9a24-4cc3-9eb7-6c9d120b279c" />

> Each cluster's average feature values are shown on a common scale. Each feature is standardized across the five cluster means, so values show relative position between clusters, not original units, and they are not comparable with the table above. Cluster 4 stands out with the lowest trend and the highest volatility, cluster 3 stands out on volume, and cluster 2 on trend.

### 4.4 Episode analysis

An episode is one uninterrupted run of days in the same cluster. Episode lengths show whether a regime lasts or flickers.

| Cluster | Episodes | Avg days | Median | Max |
|---|---|---|---|---|
| 0 | 749 | 3.52 | 2 | 20 |
| 1 | 373 | 4.09 | 2 | 29 |
| 2 | 285 | 3.39 | 2 | 40 |
| 3 | 862 | 1.96 | 1 | 11 |
| 4 | 145 | 4.26 | 2 | 31 |

The overall average run is about 3.1 days (2,414 label switches across 7,431 days). K-means treats each day on its own, with no memory of the previous day, so labels flicker. The stress cluster has the fewest episodes but still reaches 31 days at its longest. The uptrend cluster (2) has the longest run overall, at 40 days.

### 4.5 Forward-looking analysis

With no target variable, the regimes are validated by what follows them. For each day, **forward volatility** is the standard deviation of the next 10 daily returns, and **forward downside** is the lowest close over the next 10 days relative to today's close. If a cluster really represents stress, days in it should be followed by higher volatility and deeper dips.

| Cluster | Days | Fwd vol | Fwd downside |
|---|---|---|---|
| 0 | 2,631 | 0.0148 | −2.5% |
| 1 | 1,525 | 0.0177 | −3.4% |
| 2 | 966 | 0.0213 | −3.4% |
| 3 | 1,681 | 0.0167 | −2.8% |
| 4 | 618 | **0.0323** | **−5.5%** |

Cluster 4 has the highest forward volatility and the deepest downside, at about 2.2 times the calmest cluster. Cluster 0 has the lowest on both. The regimes therefore behave as expected.

### 4.6 Stress cluster validation

The next question is whether cluster 4 is doing anything beyond ranking days by volatility z-score. Two tests address this.

**Overlap test.** The top-N days by `vol_z` (N = 618, the cluster size) are compared with cluster 4. The overlap is **47.7%**, so K-means picks a different set of days than a plain ranking would. Overlap alone does not show that those days are *better*. That requires the matched baseline.

**Matched baseline.** The top 618 days by `vol_z` serve as the comparison group.

| | Fwd vol | Fwd downside |
|---|---|---|
| Stress cluster (618 days) | 0.0323 | −5.5% |
| Top 618 by `vol_z` | 0.0236 | −4.2% |
| Edge | +36.8% | +31.7% |

**Trend-matched baseline.** A stricter baseline takes the top-N days by `vol_z` among days with a falling trend, which gives the plain ranking the same trend information as the cluster.

| | Fwd vol | Fwd downside |
|---|---|---|
| Stress cluster | 0.0323 | −5.5% |
| Top 618 by `vol_z`, falling trend only | 0.0258 | −5.0% |

The edge shrinks (to roughly +25% in vol and +12% in dip) but remains positive in train. The trend-matched baseline was run for K-means only. Bucket analysis is in the appendix.

## 5. Hidden Markov Model

### 5.1 Setup

A Gaussian HMM assumes the market is in one of several hidden states that last for a while, and that each state produces features around its own average. The same three features and the same scaling approach are used, with diagonal covariance and the best of 20 random seeds.

BIC falls at every number of states (53,769 at k=2 down to 39,256 at k=10), so it cannot select k by itself. The curve shows only a soft elbow around 5 to 6. **5 states** were used, to match K-means and allow a like-for-like comparison.

> **[FIGURE 4: BIC vs number of states]**
> 
> <img width="589" height="432" alt="image" src="https://github.com/user-attachments/assets/6b319bb9-584f-464d-81b9-0995425fb8e4" />

> BIC decreases continuously and has no minimum, so it does not pick k. Only a soft bend appears around 5 to 6.

### 5.2 State profiles (train)

| State | trend_20 | vol z-score | Rel. volume | Days | Reading |
|---|---|---|---|---|---|
| 0 | 0.013 | 0.90 | −0.08 | 1,450 | Elevated |
| 1 | 0.021 | −1.55 | −0.07 | 1,669 | Calmest |
| 2 | 0.022 | −0.77 | −0.06 | 1,795 | Calm |
| 3 | 0.023 | −0.01 | −0.06 | 1,488 | Middle |
| 4 | −0.062 | 2.33 | −0.04 | 1,029 | Stress |

The states form close to a pure volatility ladder (1, 2, 3, 0, 4 from calm to stress). Trend separates only in the stress state, and volume barely differs across states. Compared with K-means, the HMM has no equivalent of the "heavy volume" or "steady uptrend" profiles.

> **[FIGURE 5: HMM state profiles (line chart of standardized feature means per state)]**
>
> <img width="875" height="604" alt="image" src="https://github.com/user-attachments/assets/12f13667-df4c-41e2-b1bd-442f8132493f" />

> Same layout as the K-means profile chart. The state means are mostly spread along the volatility axis, with only state 4 showing a clearly falling trend. Values are standardized across states.

### 5.3 Transitions and persistence

The diagonal of the transition matrix is 0.910, 0.951, 0.902, 0.885 and 0.942 for states 0 to 4, so every state is sticky. These correspond to expected stays of about 11, 20, 10, 9 and 17 days. Moves happen almost entirely between neighbours on the ladder. Stress (state 4) is entered mainly from state 0 (0.036, with a negligible 0.006 from state 3) and exits only back to state 0 (0.058).

### 5.4 Episode analysis


| State | Episodes | Avg days | Median | Max |
|---|---|---|---|---|
| 0 | 124 | 11.7 | 8 | 40 |
| 1 | 75 | 22.3 | 19 | 67 |
| 2 | 164 | 10.9 | 7 | 58 |
| 3 | 163 | 9.1 | 7 | 38 |
| 4 | 57 | 18.1 | 19 | 48 |

Median runs are 7 to 19 days, compared with 1 to 2 for K-means, so the HMM is far steadier. Part of this comes from how the model is built. Its transition probabilities discourage switching, so the persistence is partly a design property and not proof of more accurate regimes.

### 5.5 Forward-looking analysis

| State | Days | Fwd vol | Fwd downside |
|---|---|---|---|
| 0 | 1,450 | 0.0190 | −3.2% |
| 1 | 1,669 | 0.0143 | −2.3% |
| 2 | 1,795 | 0.0161 | −2.8% |
| 3 | 1,488 | 0.0199 | −3.4% |
| 4 | 1,029 | 0.0240 | −4.6% |

The stress state has the highest forward volatility and deepest downside, and the calmest state has the lowest. The ordering is as expected, but the gap between stress and calm (about 1.7 times) is smaller than for K-means.

### 5.6 Stress state validation

The same two tests were run on the HMM stress state, using the top 1,029 days by `vol_z`.

- **Overlap: 93%.** The stress state is almost the same set of days as a plain volatility ranking.
- **Matched baseline:** stress 0.0240 / −4.6% against baseline 0.0222 / −4.3%, an edge of about +8% in vol and +5% in dip.

Where K-means picked a different set of days, the HMM mostly rebuilt a smoothed volatility threshold.

## 6. K-means vs HMM

### 6.1 Agreement (cross-tab, train)

A cross-tab counts how many days fall into each combination of K-means cluster and HMM state. It shows where the two models agree, even though their labels differ.

| State \ Cluster | 0 | 1 | 2 | 3 | 4 | Total |
|---|---|---|---|---|---|---|
| 0 | 0 | 840 | 273 | 232 | 105 | 1,450 |
| 1 | 1,182 | 0 | 33 | 454 | 0 | 1,669 |
| 2 | 1,011 | 0 | 214 | 569 | 1 | 1,795 |
| 3 | 443 | 141 | 414 | 412 | 78 | 1,488 |
| 4 | 0 | 544 | 32 | 19 | 434 | 1,029 |
| Total | 2,636 | 1,525 | 966 | 1,686 | 618 | 7,431 |

Cluster 4 and state 4 describe the same idea (stress) but agree on only **434 days**. The union of the two is 1,213 days (618 + 1,029 − 434), so the agreement is about 36%. The largest share of HMM stress that K-means does not call stress sits in cluster 1 (544 days), the "elevated volatility, no direction" cluster. In other words, the HMM stress state includes both the falling-trend and the flat-trend halves of the high-volatility zone, while K-means separates them.

### 6.2 Selectivity

K-means cluster 4 flags 618 days (8.3% of the data), and HMM state 4 flags 1,029 days (13.8%). Of the K-means stress days, 70.2% (434 of 618) sit inside HMM stress. Of the HMM stress days, only 42.2% (434 of 1,029) sit inside K-means stress. K-means is therefore the more selective stress label, and this selectivity may be a source of its edge in train.

### 6.3 Date check (train)

The date check lists the longest stress episodes from each model and compares them with known market events. It shows whether the models flag real periods of stress, and for how long.

| | Largest episodes (top 10) |
|---|---|
| K-means | Aug to Sep 1998 (31 days), Jan to Feb 2016, Oct 2008, Aug 1990, Oct to Nov 1991, Sep to Oct 2001, Jan to Feb 2001, Feb to Mar 2000, Jun to Jul 2002, Aug 2011 |
| HMM | Jun to Aug 2002 (48 days), Sep to Nov 2008 (45), Sep to Nov 2005, Aug to Oct 1998, May to Jul 2013, Aug to Sep 1990, Aug to Sep 2015, Jul to Aug 2007, Sep to Nov 1990, Jan to Mar 2018 |

Both models flag the 1998 Russia/LTCM crisis, the 2008 crisis, the 1990 selloff and the 2002 selloff. The HMM episodes are longer, while K-means catches sharper spikes. [CONFIRM: the Sep to Nov 2005 HMM episode is not an obvious market-wide event. Explain it or leave it out.]

> **[FIGURE 6: Price chart (log scale) with K-means stress and HMM stress highlighted in two panels, train and test, with the train/test boundary marked]**
>
> <img width="1389" height="790" alt="image" src="https://github.com/user-attachments/assets/92a51af1-0d49-479d-bf2d-38a6a2af2ea1" />

> This is the clearest picture of the difference between the models. K-means stress appears as many thin flickering bands, while HMM stress appears as fewer, wider blocks.

## 7. Out-of-Sample Test (2020 to 2026)

### 7.1 Design

The out-of-sample test applies the **frozen** scaler, K-means and HMM, fitted on 1990 to 2019, to unseen data from 2020 to 2026 (1,737 rows). Nothing is refitted. Rolling features were calculated on the full history first, so the first test rows keep their 100-day baseline. This is not leakage, because the features look backward only. The test period includes COVID, 2022, the 2025 selloff and Feb to December 2026. With no target variable, the test checks two things: whether the regimes keep their meaning on new data, and whether the edges seen in train still hold.The test period includes COVID, 2022, the 2025 selloff and 2026 data through November 30.

> **[FIGURE 7: `Volatility_20_%` over the test period (2020 to 2026)]**
>
> <img width="1151" height="624" alt="image" src="https://github.com/user-attachments/assets/4dc6ad48-d7b7-4696-8139-e2c2c6f91971" />

> Shows the stress periods the models face: the large COVID spike in early 2020 and the smaller spike in 2025. [FIX before use: the y-axis is labelled "Trend Value" in the notebook and should read "Volatility (%)".]

### 7.2 Forward analysis (test)

**K-means**

| State | Days | Fwd vol | Fwd downside |
|---|---|---|---|
| 0 | 342 | 0.0178 | −3.5% |
| 1 | 240 | 0.0164 | −3.7% |
| 2 | 550 | 0.0166 | −2.5% |
| 3 | 396 | 0.0191 | −3.3% |
| 4 | 209 | 0.0293 | −5.8% |

**HMM**

| State | Days | Fwd vol | Fwd downside |
|---|---|---|---|
| 0 | 396 | 0.0191 | −3.3% |
| 1 | 243 | 0.0164 | −3.8% |
| 2 | 342 | 0.0178 | −3.5% |
| 3 | 547 | 0.0166 | −2.5% |
| 4 | 209 | **0.0293** | **−5.8%** |

The stress cluster and stress state both keep their meaning, with the highest forward volatility and the deepest downside. The HMM's persistence also holds: its stress state has 11 episodes with a mean run of 19 days and a median of 16, in line with train.

> **[FIGURE 8: Forward 10-day vol and worst dip by cluster/state, train vs test (four bar charts)]**
> <img width="1189" height="690" alt="image" src="https://github.com/user-attachments/assets/44aa59cc-f528-47a3-9662-ab6e9725d0d5" />

> Compares the forward metrics of each cluster and state between train and test. The stress cluster and state stay at the top in both periods, so their core meaning is retained by the frozen models.

### 7.3 Matched baseline: train vs test

The same matched baseline (top-N days by `vol_z`, N = stress size) is applied in both periods. "Dip edge" is positive when the stress days fall deeper than the baseline.

| | Stress days | Stress vol / dip | Baseline vol / dip | Vol edge | Dip edge | Overlap |
|---|---|---|---|---|---|---|
| K-means train | 618 | 0.0323 / −5.5% | 0.0236 / −4.2% | +36.8% | +31.7% | 47.7% |
| K-means test | 151 | 0.0346 / −6.4% | 0.0331 / −6.4% | +4.7% | −0.8% | 62.3% |
| HMM train | 1,029 | 0.0240 / −4.6% | 0.0222 / −4.3% | +8.0% | +5.3% | 93.0% |
| HMM test | 209 | 0.0293 / −5.8% | 0.0291 / −5.7% | +0.6% | +2.1% | 96.2% |

K-means kept a clear edge in train and lost most of it out of sample. The HMM never had much of an edge, and its test overlap of 96% shows that its stress state is close to a volatility threshold. The trend-matched baseline tells the same story for K-means: 0.0346 / −6.4% against 0.0347 / −7.0% in test.

> **[FIGURE 9: Stress vs matched baseline for K-means and HMM, train and test (bars for forward vol and worst dip)]**
> <img width="990" height="490" alt="image" src="https://github.com/user-attachments/assets/493a380a-2e14-4219-9731-7e4e1242643c" />

> This is the headline result. The K-means stress bars clear the baseline in train but sit level with it in test, and the HMM bars are level with the baseline in both periods.

### 7.4 Robustness checks

**Excluding COVID (test from 2021).** This checks whether the 2020 crash drives the test results.

| | Stress days | Vol edge | Dip edge | Overlap |
|---|---|---|---|---|
| K-means | 116 | +9.7% | −3.1% | 56.0% |
| HMM | 155 | +1.3% | +4.7% | 96.1% |

Without COVID, K-means keeps a small volatility edge but no dip edge, and the HMM shows almost nothing. K-means stays more selective than the HMM (56% against 96% overlap).

**Excluding the GFC (train, 2008 to 2009).** [CONFIRM: the output was cut off in the notebook export. Rerun and fill in the K-means and HMM edge numbers.]

| **Model** | **Stress days** | **Vol edge** | **Dip edge** | **Overlap** |
|-----------|---------------:|------------:|------------:|-----------:|
| K-Means   | 516            | +27.3%      | +33.2%      | 49.2%      |
| HMM       | 928            | +2.2%       | +2.3%       | 94.5%      |


Without the GFC, K-means retains a stronger volatility and dip edge, while HMM shows almost nothing. K-means also remains more selective than HMM (49.2% against 94.5% overlap)

**Block bootstrap.** Because forward windows overlap and stress days cluster in time, a block bootstrap (blocks of 20 days, 2,000 resamples) was used to estimate how much the stress-minus-baseline gap in forward volatility could vary by chance.

| Test set | Mean gap | 95% interval |
|---|---|---|
| K-means | +0.0017 | [−0.0010, +0.0047] |
| HMM | +0.0001 | [−0.0002, +0.0004] |

The K-means interval includes zero, so its test edge cannot be distinguished from chance. The HMM gap is tiny and tightly estimated, which indicates essentially no edge over the baseline.

> **[FIGURE 10: Bootstrap gap with 95% intervals for K-means and HMM, with a reference line at zero (to be created)]**

> <img width="690" height="440" alt="image" src="https://github.com/user-attachments/assets/6ba33c2e-836e-44b4-86c4-6da87714c69f" />

> Shows each model's mean gap as a point with error bars. The K-means interval crosses zero, and the HMM sits on it with a very narrow interval.

### 7.5 Date check (test)

| | Largest stress episodes |
|---|---|
| K-means | COVID (Feb 24 to Apr 7, 2020, 32 days), Mar 2025 (15), May and Mar 2022 (10 each), Feb 27 to Mar 12, 2026 (10) |
| HMM | Mar to May 2025 (45 days), COVID (Feb 21 to Apr 15, 2020, 38), Oct to Nov 2025 (20), Feb 23 to Mar 20, 2026 (20), Dec 2021 (17) |

Both models flag the major events. The HMM holds each as a longer block, and K-means breaks events into shorter pieces.

## 8. Conclusions

1. **Volatility does most of the work.** Both stress labels are largely high-`vol_z` detectors. Volatility persists, so part of the result is built in, and trend and volume added little.
2. **K-means is more selective but less persistent.** It picks different days than a volatility ranking (48% overlap in train) and beat the matched baselines clearly in train (+37% vol, +32% dip, still positive against the trend-matched baseline). Out of sample, the edge mostly disappeared (+4.7% vol, no dip edge, and a bootstrap interval that includes zero). A small volatility edge remained when COVID was excluded (+9.7%).
3. **The HMM is steadier but adds little beyond volatility.** Median runs are 7 to 19 days against 1 to 2 for K-means, and persistence held out of sample. Its stress state overlaps 93% to 96% with a simple `vol_z` ranking and shows almost no edge in either period.
4. **Both models detect major events.** The 1998 crisis, 2008, COVID, 2025 and Feb to Mar 2026 are all flagged. K-means shows more varied, shorter stress episodes, while the HMM holds a smaller number of persistent regimes and may overlook shorter events.
5. **Neither model is consistently better.** K-means is better at finding something beyond volatility, and the HMM is better at giving a stable label.
6. **Neither model discovered a genuinely new regime.** Both produced clusters and states with similar meanings (calm, uptrend, stress), partly because both used 5.
7. **Feature definition mattered more than k.** Swapping `Volatility_20_%` for its z-score (correlation 0.34) changed the clusters substantially, while k=5 stayed the same.

### Limitations

- A single stock, with only 151 (K-means) and 209 (HMM) stress days in the test set.
- Forward windows overlap, so precision is overstated.
- The models are fitted in-sample on train, and the HMM's `predict` uses the whole sequence, so it is not usable live.
- Part of the result is built in because volatility persists.
- The result describes regimes and risk. It is not a return predictor.

## Appendix: Supporting Analysis

### A.1 Bucket analysis

**Forward outcomes by `vol_z` quintile.** Forward volatility and downside rise steadily with the z-score, which supports the point that volatility drives most of the signal.

| `vol_z` quintile | Fwd vol | Fwd dip |
|---|---|---|
| 0 (lowest) | 0.0146 | −2.4% |
| 1 | 0.0159 | −2.7% |
| 2 | 0.0177 | −3.1% |
| 3 | 0.0204 | −3.3% |
| 4 (highest) | 0.0220 | −4.0% |

**Forward dip by raw-volatility quintile and cluster.** This table buckets `Volatility_20_%` (not the z-score the models use). Within the highest bucket, cluster 4 has the deepest dip (−6.8%), but cluster 1 is close (−6.4%), so the trend effect is smaller than it first appears. In the lower buckets, cluster 4 has few days and is not distinct.

[CONFIRM: the volume bucket (`Z_bucket`, built on `Relative_Volume`) was truncated in the notebook export. Rerun it, rename it, or drop it.]

### A.2 Feature time series

> **[FIGURE A1: `trend_20` over time (train)]**
> <img width="1167" height="624" alt="image" src="https://github.com/user-attachments/assets/656a20bd-30ad-415e-a27b-064a464634d4" />

> The 20-day log return. Large negative swings mark the 1998, 2001 to 2002 and 2008 selloffs, with the largest positive swing in the 2009 rebound.

> **[FIGURE A2: `Relative_Volume` over time (train)]**
><img width="1154" height="624" alt="image" src="https://github.com/user-attachments/assets/8fec4841-b786-4673-80fc-1c3860e0c1dd" />

>Relative volume is noisy, swinging around its recent average with frequent short spikes and no clear long-term trend.

> Daily volume relative to its 20-day average, shown on a log scale.

## Figure map

| Figure | Content | Section |
|---|---|---|
| 1 | Raw vs z-score volatility distributions (side by side) | 3.3 |
| 2 | Silhouette and inertia (side by side) | 4.2 |
| 3 | K-means cluster profiles | 4.3 |
| 4 | BIC vs k | 5.1 |
| 5 | HMM state profiles | 5.2 |
| 6 | K-means vs HMM stress on price | 6.3 |
| 7 | Test-period volatility | 7.1 |
| 8 | Train vs test forward metrics | 7.2 |
| 9 | Stress vs matched baseline | 7.3 |
| 10 | Bootstrap gap with intervals (**to create**) | 7.4 |
| A1, A2 | `trend_20` and `Relative_Volume` lines | Appendix |

**Fixes before the figures go in:** retitle the HMM profile chart (it currently says "K-Means state Profiles"), relabel the test-volatility y-axis, add a "standardized" caption to both profile charts, and move the legend off the data on the cluster profile chart.

**Open [CONFIRM] items:** the ex-GFC output, the raw-built model's 19% and 76% on the final split, the Sep to Nov 2005 HMM episode, and the volume bucket output.
