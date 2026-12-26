# Market Regime Detection on AXP: K-means vs Gaussian HMM
# pip install yfinance pandas numpy scikit-learn hmmlearn matplotlib seaborn

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ['trend_20', 'volatlity_z_Score', 'Relative_Volume']


# 1. Download AXP historical stock data
df = yf.download("AXP", start="1972-06-01", end="2026-12-01", auto_adjust=True)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df.reset_index()
df.columns.name = None
df.info()
print(df.head(10))
print(df.tail(10))
print(df.isnull().sum())

df['Date'] = pd.to_datetime(df['Date'], utc=True)

# First year with real intraday ranges
year_marker = df[
    (df['High'] != df['Low']) | (df['Open'] != df['Close'])
]['Date'].dt.year.min()
print(year_marker)

# Using data 1990s and beyond for this project
df = df[df['Date'].dt.year >= 1990].copy()
Project_Focus = df  # same object, so new columns show up in both

# Intraday Trend + Overnight across 20 day window
log_open = np.log(df["Open"])
log_close = np.log(df["Close"])

intraday = log_close - log_open              # open -> close
overnight = log_open - log_close.shift(1)    # prev close -> open

df["trend_20"] = (intraday + overnight).rolling(20).sum()

# true range: includes the overnight gap
prev_close = df["Close"].shift(1)
true_range = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - prev_close).abs(),
    (df["Low"] - prev_close).abs(),
], axis=1).max(axis=1)  # Compares all 3 intraday overnight

df["Volatility_20_%"] = (true_range / df["Close"] * 100).rolling(20).mean()

# high-vol flag: is current vol unusually high vs its own past 100 days?
vol = df["Volatility_20_%"]
roll_mean = vol.rolling(100).mean()
roll_std = vol.rolling(100).std()
df["volatlity_z_Score"] = (vol - roll_mean) / roll_std
df["high_volatlity_flag"] = (df["volatlity_z_Score"] > 1).astype(int)

# Using Log to better capture truer market movements
Project_Focus['Volume_20'] = Project_Focus['Volume'].rolling(20).mean().shift(1)  # Rolling avg

Project_Focus['High_Volume_Flag'] = (
    Project_Focus['Volume'] > 1.5 * Project_Focus['Volume_20']
).astype(int)

Project_Focus['Relative_Volume'] = np.log(
    Project_Focus['Volume'] / Project_Focus['Volume_20'])  # log form multiple

print(Project_Focus['high_volatlity_flag'].value_counts())

bins = [0, 1, 2, 3, 4, 5]
label = ['0-1', '1.1-2', '2.1-3', '3.1-4', '4.1-5']
z_counts = pd.cut(Project_Focus['volatlity_z_Score'], bins=bins, labels=label).value_counts()
print(z_counts)

# Split: train 1990-2019 (last 10 rows dropped as the gap), test 2020 onward
Project_Focus = df[df['Date'].dt.year < 2020]
Project_Focus = Project_Focus.iloc[:-10]
fd = df[df['Date'].dt.year >= 2020].copy()
Project_Focus = Project_Focus.dropna().reset_index(drop=True)
print(Project_Focus.isnull().sum())


# ---------------- K means ----------------

# scale features
scaler = StandardScaler()
PF_Scaled = scaler.fit_transform(Project_Focus[FEATURES])

# Distributions of raw volatility vs z-score
for col in ['Volatility_20_%', 'volatlity_z_Score']:
    sns.histplot(data=Project_Focus, x=col, kde=True)
    plt.show()

# Choosing k: silhouette and inertia
k = []
sc = []
inertia = []

for i in range(2, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10, init="k-means++")
    labels = kmeans.fit_predict(PF_Scaled)
    score = silhouette_score(PF_Scaled, labels)
    print(f"k={i}, Score={score}")
    k.append(i)
    sc.append(score)
    inertia.append(kmeans.inertia_)

plt.plot(k, sc, marker="o")
plt.title("K-Means Silhouette Score Analysis")
plt.xlabel("k")
plt.ylabel("silhouette")
plt.show()

plt.plot(k, inertia, marker="o")
plt.title("K-Means Inertia Analysis")
plt.xlabel("k")
plt.ylabel("inertia")
plt.show()

feats = Project_Focus[FEATURES]
print(feats.corr(method="spearman"))

# k = 2 cluster profiles
km2 = KMeans(n_clusters=2, random_state=42, n_init=10).fit(PF_Scaled)
print(Project_Focus.groupby(km2.labels_)[FEATURES].mean().round(3))
print(pd.Series(km2.labels_).value_counts())

# KMeans model
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10, init="k-means++")
kmeans.fit(PF_Scaled)

# assign clusters
Project_Focus['Cluster'] = kmeans.labels_

cluster_profile = Project_Focus.groupby('Cluster')[FEATURES].mean()
cluster_profile = cluster_profile.join(Project_Focus['Cluster'].value_counts())
print(cluster_profile)
print(Project_Focus.groupby('Cluster')[['High_Volume_Flag', 'high_volatlity_flag']].mean())


def plot_profiles(labels, title, legend):
    kdata = feats.groupby(labels).mean()
    kdata = (kdata - kdata.mean()) / kdata.std()  # Zscore to ensure scale free

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=kdata.T, markers=True)
    plt.title(title)
    plt.xlabel("Features")
    plt.ylabel("Average Feature Value")
    plt.legend(title=legend)
    plt.xticks(rotation=30)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


plot_profiles(Project_Focus['Cluster'], "K-Means Cluster Profiles", "Cluster")

# Episode duration
c = Project_Focus['Cluster']
switches = (c != c.shift(1)).sum()
print(f"Label switches: {switches}")
print(f"The avg run length across clusters: {len(c) / switches}")


def episode_summary(col):
    runs = (Project_Focus[col] != Project_Focus[col].shift()).cumsum()
    ep = Project_Focus.groupby(runs).agg(
        label=(col, "first"),
        days=("Date", "size")
    )
    return ep.groupby("label")["days"].agg(
        episodes="count",
        avg_duration="mean",
        median_duration="median",
        max_duration="max"
    ).round(2)


print(episode_summary("Cluster"))


# Forward-looking analysis
def add_forward(data):
    ret_cc = np.log(data["Close"] / data["Close"].shift(1))

    data["fwd_vol_10"] = ret_cc.shift(-1).rolling(10).std().shift(-9)

    future_closes = pd.concat(
        [data["Close"].shift(-i) for i in range(1, 11)],
        axis=1
    )
    data["fwd_dd_10"] = np.log(future_closes.min(axis=1) / data["Close"])


def forward_summary(data, col):
    d = data.dropna(subset=[col, "fwd_vol_10", "fwd_dd_10"])
    return d.groupby(col).agg(
        observations=(col, "size"),
        future_volatility=("fwd_vol_10", "mean"),
        future_downside=("fwd_dd_10", "mean")
    ).round(4)


add_forward(Project_Focus)
print(forward_summary(Project_Focus, "Cluster"))

highest_volatlity = cluster_profile['volatlity_z_Score'].idxmax()

d = Project_Focus.dropna(subset=["Cluster", "fwd_vol_10", "fwd_dd_10"]).copy()

# Top 170 days by each volatility measure vs the stress cluster
for col in ["volatlity_z_Score", "Volatility_20_%"]:
    top170 = d.nlargest(170, col)
    print(col)
    print(top170[["fwd_vol_10", "fwd_dd_10"]].mean().round(4))
    print(top170.index.isin(d[d["Cluster"] == highest_volatlity].index).mean())

# How future volatility and drawdowns change across volatility z-score quintiles
d["vz_bucket"] = pd.qcut(d["volatlity_z_Score"], 5, labels=False)
print(d.groupby("vz_bucket")[["fwd_vol_10", "fwd_dd_10"]].mean().round(4))

d["Z_bucket"] = pd.qcut(d["Relative_Volume"], 5, labels=False)
print(d.groupby(["Z_bucket", "Cluster"])[["fwd_vol_10", "fwd_dd_10"]].agg(["mean", "size"]).round(4))

d["rolling_bucket"] = pd.qcut(d["Volatility_20_%"], 5, labels=False)
print(d.groupby(["rolling_bucket", "Cluster"])["fwd_dd_10"].agg(["size", "mean"]).round(4))


# Feature time series (train)
def plot_series(data, col, title, ylabel):
    plt.figure(figsize=(14, 7))
    sns.lineplot(x=data['Date'], y=data[col])
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.show()


plot_series(Project_Focus, 'Relative_Volume', 'Relative_Volume', 'Log relative volume')
plot_series(Project_Focus, 'trend_20', '20-day log return', 'Trend Value')
plot_series(Project_Focus, 'Volatility_20_%', '20-Day Rolling Volatility Percentage', 'Volatility (%)')

print(Project_Focus['Volatility_20_%'].corr(Project_Focus['volatlity_z_Score']))

# Matched baseline: top N days by z-score, N = stress cluster size
n = (Project_Focus["Cluster"] == highest_volatlity).sum()
top = Project_Focus.nlargest(n, "volatlity_z_Score")
print(top[["fwd_vol_10", "fwd_dd_10"]].mean().round(4))
print(top.index.isin(Project_Focus[Project_Focus["Cluster"] == highest_volatlity].index).mean())


# ---------------- HMM ----------------

X = Project_Focus[FEATURES].dropna()  # keep date order, never shuffle
Xs = StandardScaler().fit_transform(X)


def fit_best(k, n_seeds=10):
    best = None
    for seed in range(n_seeds):
        m = GaussianHMM(n_components=k, covariance_type="diag",
                        n_iter=300, random_state=seed).fit(Xs)
        ll = m.score(Xs)
        if best is None or ll > best[0]:
            best = (ll, m)
    return best


score = []
hmmK_s = []

for k in range(2, 11):
    ll, m = fit_best(k)
    n_params = k*(k-1) + (k-1) + 2*k*Xs.shape[1]  # transitions + start + means + diag variances
    bic = -2*ll + n_params*np.log(len(Xs))
    print(f"k={k}, loglik={ll:.0f}, BIC={bic:.0f}")
    score.append(bic)
    hmmK_s.append(k)

plt.plot(hmmK_s, score, marker="o")
plt.xlabel("k")
plt.ylabel("BIC")
plt.show()

ll, hmm5 = fit_best(5, n_seeds=20)
Project_Focus["state"] = hmm5.predict(Xs)

# state means in original units, then transitions
print(pd.DataFrame(scaler.inverse_transform(hmm5.means_), columns=FEATURES).round(3))
print(pd.DataFrame(hmm5.transmat_).round(3))

state_profile = Project_Focus.groupby('state')[FEATURES].mean()
state_profile = state_profile.join(Project_Focus['state'].value_counts())
print(state_profile)

plot_profiles(Project_Focus['state'], "HMM State Profiles", "state")

Highvolt_St = state_profile['volatlity_z_Score'].idxmax()

print(episode_summary("state"))
print(forward_summary(Project_Focus, "state"))

n = (Project_Focus["state"] == Highvolt_St).sum()
top = Project_Focus.nlargest(n, "volatlity_z_Score")
print(top[["fwd_vol_10", "fwd_dd_10"]].mean().round(4))
print(top.index.isin(Project_Focus[Project_Focus["state"] == Highvolt_St].index).mean())

print(pd.crosstab(Project_Focus["state"], Project_Focus["Cluster"],
                  margins=True, margins_name="Total"))


# Episode dates
def episodes(mask, dates):
    run = (mask != mask.shift()).cumsum()
    g = pd.DataFrame({"date": dates, "on": mask, "run": run})
    g = g[g["on"]].groupby("run")["date"].agg(start="min", end="max", days="count")
    return g.sort_values("days", ascending=False)


dates = Project_Focus["Date"]
km = episodes(Project_Focus["Cluster"] == highest_volatlity, dates)
hm = episodes(Project_Focus["state"] == Highvolt_St, dates)
print(km.head(10))
print(hm.head(10))


# ---------------- Testing ----------------

plot_series(fd, 'Volatility_20_%', '20-Day Rolling Volatility Percentage', 'Volatility (%)')

fd = fd.sort_values('Date').reset_index(drop=True)

# scaler, K-means and HMM are all frozen from train
FD_Scaled = scaler.transform(fd[FEATURES])
fd['Cluster'] = kmeans.predict(FD_Scaled)
fd['State'] = hmm5.predict(FD_Scaled)

# Forward-looking analysis
add_forward(fd)
print(forward_summary(fd, "Cluster"))
print(forward_summary(fd, "State"))

state_profile_fd = fd.groupby('State')[FEATURES].mean()
state_profile_fd = state_profile_fd.join(fd['State'].value_counts())
print(state_profile_fd)

# Single-knob baseline: stress days vs the top N highest-volatility days
for col, stress in [("Cluster", highest_volatlity), ("State", Highvolt_St)]:
    n = (fd[col] == stress).sum()
    top = fd.nlargest(n, "volatlity_z_Score")
    print(top[["fwd_vol_10", "fwd_dd_10"]].mean().round(4))
    print(top.index.isin(fd[fd[col] == stress].index).mean())

# HMM episode lengths on test
runs = (fd['State'] != fd['State'].shift(1)).cumsum()
x = fd.groupby(runs)['State'].agg(state='first', duration='count')
print(x.groupby('state')['duration'].agg(['count', 'mean', 'median', 'max']))

cols = ["fwd_vol_10", "fwd_dd_10"]


def compare(df, mask, col="volatlity_z_Score"):
    n = int(mask.sum())
    top = df.nlargest(n, col)
    s, b = df[mask][cols].mean(), top[cols].mean()
    return {"n": n,
            "stress_vol": s.iloc[0], "base_vol": b.iloc[0],
            "stress_dd": s.iloc[1], "base_dd": b.iloc[1],
            "vol_edge_%": 100 * (s.iloc[0] / b.iloc[0] - 1),
            "dd_edge_%": 100 * (s.iloc[1] / b.iloc[1] - 1),
            "overlap": top.index.isin(df[mask].index).mean()}


# Ex-COVID: removes 2020 to check whether COVID drives the results
tr = Project_Focus.dropna(subset=cols)
te = fd.dropna(subset=cols)
te21 = te[te["Date"].dt.year >= 2021]

res = pd.DataFrame({
    "KM train": compare(tr, tr["Cluster"] == highest_volatlity),
    "HMM train": compare(tr, tr["state"] == Highvolt_St),
    "KM test": compare(te, te["Cluster"] == highest_volatlity),
    "HMM test": compare(te, te["State"] == Highvolt_St),
    "KM test ex-2020": compare(te21, te21["Cluster"] == highest_volatlity),
    "HMM test ex-2020": compare(te21, te21["State"] == Highvolt_St),
}).T
print(res.round(4).to_string())


# Block bootstrap of the stress-minus-baseline gap in forward vol
# If the 95% interval includes 0, the gap may be due to chance
def block_boot(df, mask, B=2000, L=20, seed=0):
    rng = np.random.default_rng(seed)
    df, mask = df.reset_index(drop=True), mask.reset_index(drop=True)
    N, nb, out = len(df), int(np.ceil(len(df) / L)), []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.integers(0, N - L + 1, nb)])[:N]
        d_, m_ = df.iloc[idx].reset_index(drop=True), mask.iloc[idx].reset_index(drop=True)
        if m_.sum() < 5:
            continue
        top = d_.nlargest(int(m_.sum()), "volatlity_z_Score")
        out.append(d_[m_]["fwd_vol_10"].mean() - top["fwd_vol_10"].mean())
    out = np.array(out)
    return round(out.mean(), 4), np.percentile(out, [2.5, 97.5]).round(4)


boot = {
    "K-means": block_boot(te, te["Cluster"] == highest_volatlity),
    "HMM": block_boot(te, te["State"] == Highvolt_St),
}
for name, result in boot.items():
    print(f"{name} test gap:", result)

# Ex-GFC: removes 2008-2009 to check whether the financial crisis drives the results
tr_no_gfc = tr[~tr["Date"].dt.year.isin([2008, 2009])]
results = pd.DataFrame({
    "K-Means": compare(tr_no_gfc, tr_no_gfc["Cluster"] == highest_volatlity),
    "HMM": compare(tr_no_gfc, tr_no_gfc["state"] == Highvolt_St)
}).T
print(results.round(4).to_string())

# Episode validation: do the dates line up with historical events?
km_te = episodes(fd["Cluster"] == highest_volatlity, fd["Date"])
hm_te = episodes(fd["State"] == Highvolt_St, fd["Date"])
print(km_te.head(10))
print(hm_te.head(10))


# Trend-matched baseline: top N highest-volatility days with falling trends
def trend_baseline(df, mask):
    n = mask.sum()
    base = df[df["trend_20"] < 0].nlargest(n, "volatlity_z_Score")
    print("stress  :", df[mask][cols].mean().round(4).tolist())
    print("baseline:", base[cols].mean().round(4).tolist())


trend_baseline(tr, tr["Cluster"] == highest_volatlity)  # train
trend_baseline(te, te["Cluster"] == highest_volatlity)  # test


# ---------------- Figures ----------------

# Stress periods on price
full = pd.concat([Project_Focus.rename(columns={"state": "State"}), fd], ignore_index=True)
full["km_stress"] = full["Cluster"] == highest_volatlity
full["hmm_stress"] = full["State"] == Highvolt_St

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
for ax, col, title in zip(axes, ["km_stress", "hmm_stress"], ["K-means stress", "HMM stress"]):
    ax.plot(full["Date"], full["Close"], lw=0.8, color="black")
    ax.set_yscale("log")
    ax.fill_between(full["Date"], 0, 1, where=full[col],
                    transform=ax.get_xaxis_transform(), color="red", alpha=0.3)
    ax.axvline(pd.Timestamp("2020-01-01", tz="UTC"), ls="--", color="blue")  # train | test
    ax.set_title(title)
plt.tight_layout()
plt.show()

# Forward metrics, train vs test
panels = [("K-means", tr, "Cluster", te, "Cluster"), ("HMM", tr, "state", te, "State")]
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for i, (name, a, ca, b, cb) in enumerate(panels):
    ga, gb = a.groupby(ca)[cols].mean(), b.groupby(cb)[cols].mean()
    for j, (c, lab) in enumerate(zip(cols, ["Forward 10d vol", "Forward 10d worst dip"])):
        pd.DataFrame({"train": ga[c], "test": gb[c]}).plot.bar(ax=axes[i, j], rot=0)
        axes[i, j].set_title(f"{name}: {lab}")
plt.tight_layout()
plt.show()

# Stress vs matched baseline
r = res.astype(float).loc[["KM train", "KM test", "HMM train", "HMM test"]]
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, (s, b, t) in zip(axes, [("stress_vol", "base_vol", "Forward 10d vol"),
                                ("stress_dd", "base_dd", "Forward 10d worst dip")]):
    r[[s, b]].rename(columns={s: "stress", b: "matched baseline"}).plot.bar(ax=ax, rot=0)
    ax.set_title(t)
plt.tight_layout()
plt.show()

# Bootstrap gap with 95% intervals
fig, ax = plt.subplots(figsize=(7, 4.5))
for i, (name, (mean, ci)) in enumerate(boot.items()):
    low, high = ci
    ax.errorbar(i, mean, yerr=[[mean - low], [high - mean]],
                fmt="o", capsize=8, markersize=8, lw=2)
ax.axhline(0, color="black", ls="--", lw=1)
ax.set_xticks(range(len(boot)), list(boot.keys()))
ax.set_xlim(-0.5, len(boot) - 0.5)
ax.set_ylabel("Stress minus baseline (forward 10d vol)")
ax.set_title("Test set: block bootstrap gap with 95% intervals")
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/fig10_bootstrap_gap.png", dpi=200)
plt.show()
