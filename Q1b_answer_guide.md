# Question 1(b) — Answer Guide
**Task:** What's a minimum disruption to your data set that will make some methods perform worse? Implement a disruption technique and illustrate how some methods fail and others are more resilient. Motivate why you chose this specific disruption for your data.

**Must discuss:**
1. How you chose your disruption approach and why
2. Effect on method performance and explain why this is the expected effect
3. Rerun multiple times to make sure your assessment is stable

---

## 1. Choosing the Disruption

### Why targeted feature corruption is the right disruption for this dataset
The choice of disruption must be specific to **your** data — not generic noise added to all features. The key properties identified in Q1(a) that motivate this specific disruption:

- Signal is **extremely sparse** — ~20 out of 820 features (~2.4%) drive all classification
- All three methods converge on the **same 20 features** via independent selection mechanisms
- Decision boundary is **largely linear** — methods depend directly on these features' values
- The remaining 800 features are confirmed noise — corrupting them would have no effect

**Therefore:** Adding Gaussian noise to exactly those 20 informative features is the most targeted possible disruption — it attacks the precise signal all three methods depend on, with minimal collateral damage to the rest of the feature space.

**Why this is more targeted than generic noise:**
- Generic noise (all 820 features) would dilute the signal but the F-test filter would still identify the top 20 as relatively most discriminative — partial resilience built in
- Targeted noise (only the top 20) removes the ability to distinguish signal from noise within the selected feature set — the filter cannot help
- This is "minimum disruption" in the sense that only 20/820 = 2.4% of features are touched

### What targeted noise does to each method
| Method | Why sensitive | Why potentially resilient |
|---|---|---|
| **LDA** | Decision boundary = linear combination of all 20 features; noise destroys discriminant directions directly | None — all 20 features corrupted, no fallback |
| **Logistic L2** | Same reasoning as LDA; L2 spreads weight across all 20 features so all are affected | None — same situation |
| **RF** | Uses `max_features=sqrt` → samples ~4-5 features per split; averaging across 200 trees dampens individual corrupted splits | Random subsampling means some trees draw relatively less corrupted feature combinations |

**Expected outcome:** LDA and Logistic degrade faster than RF as noise increases. At high noise all three degrade since there are no uncorrupted features to fall back on.

---

## 2. Implementation

### Step 1 — Identify the top 20 features
```python
import pandas as pd
import numpy as np

# Load RF feature importances (most stable, no filter dependency)
df_fi = pd.read_csv("outputs/randomforest_sample1_featimp.csv")
avg_imp = df_fi.groupby("feature_name")["importance"].mean().sort_values(ascending=False)
top20_features = avg_imp.head(20).index.tolist()

print(f"Top 20 features to corrupt: {top20_features}")
```

### Step 2 — Disruption pipeline
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import numpy as np

# noise_scale = multiplier of each feature's std
noise_scales = [0.0, 0.5, 1.0, 2.0, 5.0]
N_REPEATS    = 10   # rerun 10 times per noise level for stability
K            = 5
random_state = 42

# Best pipelines from Q1(a) — fixed hyperparameters
pipelines = {
    "LDA": Pipeline([
        ("scaler", StandardScaler()),
        ("filter", SelectKBest(f_classif, k=20)),
        ("clf",    LinearDiscriminantAnalysis(solver="lsqr", n_components=6, shrinkage=0.1)),
    ]),
    "Logistic": Pipeline([
        ("scaler", StandardScaler()),
        ("filter", SelectKBest(f_classif, k=20)),
        ("clf",    LogisticRegression(solver="lbfgs", penalty="l2", C=0.05,
                                      class_weight="balanced", max_iter=200)),
    ]),
    "RF": Pipeline([
        ("filter", SelectKBest(f_classif, k=20)),
        ("clf",    RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                          class_weight="balanced", random_state=random_state)),
    ]),
}

X = X_TR.values
y = y_TR.values.ravel()
feature_names = X_TR.columns.tolist()
top20_idx = [feature_names.index(f) for f in top20_features]

results = []

for noise_scale in noise_scales:
    for rep in range(N_REPEATS):
        rng = np.random.default_rng(seed=rep)

        # Apply targeted noise to top 20 features only
        X_disrupted = X.copy()
        for idx in top20_idx:
            feat_std = X[:, idx].std()
            X_disrupted[:, idx] += rng.normal(0, noise_scale * feat_std, size=len(X))

        # Evaluate each method via CV
        cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=rep)
        for method_name, pipe in pipelines.items():
            fold_scores = []
            for train_idx, test_idx in cv.split(X_disrupted, y):
                pipe.fit(X_disrupted[train_idx], y[train_idx])
                y_pred = pipe.predict(X_disrupted[test_idx])
                fold_scores.append(balanced_accuracy_score(y[test_idx], y_pred))

            results.append({
                "noise_scale": noise_scale,
                "repetition":  rep + 1,
                "method":      method_name,
                "bal_accuracy": np.mean(fold_scores),
                "std_accuracy": np.std(fold_scores),
            })

        print(f"noise={noise_scale}, rep={rep+1} done")

df_disruption = pd.DataFrame(results)
df_disruption.to_csv("outputs/disruption_results.csv", index=False)
print("Saved disruption_results.csv")
```

### Step 3 — Baseline comparison
```python
# Compute delta from clean baseline (noise_scale=0)
baseline = (
    df_disruption[df_disruption["noise_scale"] == 0.0]
    .groupby("method")["bal_accuracy"]
    .mean()
)
print("Baseline balanced accuracy (no noise):")
print(baseline.round(4))

df_disruption["delta"] = df_disruption.apply(
    lambda row: row["bal_accuracy"] - baseline[row["method"]], axis=1
)
```

---

## 3. Plots

### Plot 1 — Disruption curve (performance vs noise level)
```python
import matplotlib.pyplot as plt
import seaborn as sns

summary = (
    df_disruption
    .groupby(["method", "noise_scale"])["bal_accuracy"]
    .agg(["mean", "std"])
    .reset_index()
)

colors = {"LDA": "#2196F3", "Logistic": "#FF9800", "RF": "#4CAF50"}

plt.figure(figsize=(9, 5))
for method, group in summary.groupby("method"):
    group = group.sort_values("noise_scale")
    color = colors.get(method, "grey")
    plt.plot(group["noise_scale"], group["mean"],
             marker="o", label=method, color=color)
    plt.fill_between(
        group["noise_scale"],
        group["mean"] - group["std"],
        group["mean"] + group["std"],
        alpha=0.15, color=color
    )

plt.axhline(y=1/7, color="grey", linestyle="--", alpha=0.5, label="Random chance (1/7)")
plt.xlabel("Noise scale (× feature std)")
plt.ylabel("Balanced Accuracy")
plt.title("Figure 1: Disruption curve — performance vs targeted noise level\n"
          "Noise applied to top 20 informative features only")
plt.legend()
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("outputs/fig_disruption_curve.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Plot 2 — Delta from baseline (performance drop)
```python
delta_summary = (
    df_disruption
    .groupby(["method", "noise_scale"])["delta"]
    .agg(["mean", "std"])
    .reset_index()
)

plt.figure(figsize=(9, 5))
for method, group in delta_summary.groupby("method"):
    group = group.sort_values("noise_scale")
    color = colors.get(method, "grey")
    plt.plot(group["noise_scale"], group["mean"],
             marker="o", label=method, color=color)
    plt.fill_between(
        group["noise_scale"],
        group["mean"] - group["std"],
        group["mean"] + group["std"],
        alpha=0.15, color=color
    )

plt.axhline(y=0, color="black", linestyle="-", alpha=0.3)
plt.xlabel("Noise scale (× feature std)")
plt.ylabel("Δ Balanced Accuracy (vs clean baseline)")
plt.title("Figure 2: Performance drop vs noise level\n"
          "More negative = more sensitive to disruption")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/fig_disruption_delta.png", dpi=150, bbox_inches="tight")
plt.show()
```

### Plot 3 — Stability across repetitions (boxplot at key noise levels)
```python
key_noise = [0.5, 1.0, 2.0, 5.0]
df_key = df_disruption[df_disruption["noise_scale"].isin(key_noise)]

fig, axes = plt.subplots(1, len(key_noise), figsize=(16, 5), sharey=True)

for ax, noise in zip(axes, key_noise):
    sns.boxplot(
        data=df_key[df_key["noise_scale"] == noise],
        x="method", y="bal_accuracy",
        order=["LDA", "Logistic", "RF"],
        palette=colors, ax=ax
    )
    ax.set_title(f"Noise scale = {noise}×")
    ax.set_xlabel("")
    ax.set_ylabel("Balanced Accuracy" if noise == key_noise[0] else "")
    ax.set_ylim(0, 1)
    ax.axhline(y=1/7, color="grey", linestyle="--", alpha=0.4)

plt.suptitle("Figure 3: Performance distribution across 10 repetitions at key noise levels\n"
             "Boxplots show stability of disruption effect", y=1.02)
plt.tight_layout()
plt.savefig("outputs/fig_disruption_stability.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

## 4. Stability Assessment

```python
# Print mean ± std per method per noise level
print("\nStability summary — mean ± std balanced accuracy across 10 repetitions:")
print(
    df_disruption
    .groupby(["method", "noise_scale"])["bal_accuracy"]
    .agg(["mean", "std"])
    .round(4)
)

# Check if differences between methods are significant at each noise level
from scipy import stats

for noise in noise_scales[1:]:  # skip 0
    subset = df_disruption[df_disruption["noise_scale"] == noise]
    lda_scores = subset[subset["method"] == "LDA"]["bal_accuracy"].values
    lr_scores  = subset[subset["method"] == "Logistic"]["bal_accuracy"].values
    rf_scores  = subset[subset["method"] == "RF"]["bal_accuracy"].values

    t_lda_rf, p_lda_rf = stats.ttest_ind(lda_scores, rf_scores)
    t_lr_rf,  p_lr_rf  = stats.ttest_ind(lr_scores,  rf_scores)

    print(f"\nnoise={noise}:")
    print(f"  LDA vs RF:      t={t_lda_rf:.3f}, p={p_lda_rf:.4f}")
    print(f"  Logistic vs RF: t={t_lr_rf:.3f},  p={p_lr_rf:.4f}")
```

---

## 5. Expected Findings & How to Discuss Them

### If LDA and Logistic degrade faster than RF (expected outcome):
*"Targeted Gaussian noise applied to the 20 informative features caused LDA and Logistic Regression to degrade substantially faster than RF. At noise scale 2×std, LDA dropped from 0.92 to X.XX and Logistic from 0.92 to X.XX, while RF retained X.XX balanced accuracy. This is consistent with the theoretical difference between the methods: LDA and Logistic construct decision boundaries as direct linear combinations of input features — corrupting all 20 features simultaneously destroys these boundaries completely. RF's resilience stems from its `max_features=sqrt` subsampling — at each split only ~4-5 features are considered, so the averaging across 200 trees dampens the effect of individual corrupted splits. However, since all 20 features are corrupted and RF has no uncorrupted fallback, RF also degrades at high noise scales — just more slowly."*

### If all methods degrade similarly:
*"All three methods showed similar sensitivity to targeted feature corruption, suggesting RF's random subsampling provides insufficient resilience when all informative features are corrupted simultaneously. This is consistent with the fact that RF's feature set is also restricted to the top 20 — there are no uncorrupted features to substitute. The differential resilience of RF would be more pronounced if some informative features remained uncorrupted."*

### On stability (10 repetitions):
*"The disruption effect was assessed across 10 random noise realisations. The standard deviation across repetitions was small relative to the mean performance drop (report actual values), confirming that the observed degradation is a systematic effect of the disruption rather than a consequence of a particular random seed."*

### On minimum disruption:
*"This disruption is minimal in two senses: (1) only 2.4% of features (20/820) are corrupted, leaving 800 features untouched; (2) the noise is calibrated to the feature's own standard deviation — at scale 1×, the signal-to-noise ratio is reduced to approximately 1:1. Generic noise applied to all 820 features would require a much larger scale to achieve equivalent performance degradation, since the F-test filter would still identify the top 20 as relatively most discriminative."*

---

## 6. Key Figures for the Report (max 4)

| Figure | Content | What it shows |
|---|---|---|
| **Fig 1** | Disruption curve — balanced accuracy vs noise scale | Differential sensitivity across methods |
| **Fig 2** | Delta from baseline — performance drop vs noise scale | Cleaner view of relative degradation |
| **Fig 3** | Boxplots at key noise levels across 10 repetitions | Stability of disruption effect |

For the report pick Fig 1 and Fig 3 — the curve shows the story, the boxplots confirm stability.

---

## 7. Key Sentences for the Report

**On disruption choice:**
"The disruption was motivated by the key finding from Q1(a): signal is concentrated in exactly 20 features, identified consistently by all three methods. Adding Gaussian noise scaled to the feature's own standard deviation to only those 20 features constitutes a minimum disruption — 97.6% of the feature space is untouched — that directly targets the signal all methods depend on."

**On differential resilience:**
"LDA and Logistic Regression are more sensitive than RF because their decision boundaries are direct linear combinations of the corrupted features with no fallback. RF's resilience stems from random feature subsampling at each split, which dampens but does not eliminate the effect of corruption since all informative features are affected."

**On stability:**
"The disruption effect was stable across 10 random noise realisations (std < X.XX across repetitions), confirming the observed performance degradation is systematic rather than seed-dependent."

**On minimum disruption:**
"This is targeted rather than generic: corrupting all 820 features would require a much larger noise scale to achieve equivalent degradation, since the F-test filter would still identify the top 20 as relatively most discriminative. By corrupting only the informative features, we achieve maximum impact with minimum intervention."
