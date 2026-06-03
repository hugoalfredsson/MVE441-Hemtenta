# Question 1(a) — Answer Guide
**Task:** Construct a pipeline to analyze X_TR, y_TR. Motivate choices. Investigate effect of sample size.

**Must discuss:**
1. Overall and class-specific performance of methods and how you assess this
2. Why some methods perform better than others on this data set and for different sample sizes
3. Particular challenges in this data set that your analysis identified and how you addressed them
4. How many features were informative and if this depended on the method and how you assessed this

---

## 1. Pipeline Construction & Motivation

### Data characteristics (from EDA — motivates all pipeline decisions)
- **7 classes**, counts: 1197, 1195, 478, 1214, 1080, 1195, 1321 — mild imbalance, Class 3 smallest (478 obs)
- **820 features**, n~p regime — collinearity and noise features expected
- **Sparse signal** — F-score plot showed most features cluster near F-score ≈ 0; only ~20 features strongly discriminative
- **Strong linear separability** — LDA pairplot showed clean class separation across all 6 discriminant components; PCA pairplot showed much weaker separation, confirming discriminative signal is not aligned with variance-maximising directions
- **Low-variance features can be discriminative** — Variance vs. F-score plot confirmed features with variance ~7-9 had F-scores up to 2700; variance filtering would have discarded genuinely informative features

### Feature selection — why F-test with k=20
- Supervised F-test (`SelectKBest(f_classif)`) used instead of variance filter — uses class labels, strictly more informative
- k=20 validated through **convergent evidence** from three independent approaches:
  - F-test + Logistic L2: k=20 wins at every sample size fraction (0.1 to 1.0)
  - RF without any filter: clear elbow in importance after feature ~20, flatline near zero for remaining 800 features
  - Same ~20 features selected regardless of sample size — signal is stable and strong
- Same feature ordering between RF and Logistic — two fundamentally different selection mechanisms agree not just on which features but on their relative importance
- Occasional selection of k=15 or k=25 reflects a "grey zone" of boundary features with similar F-scores — core ~10-15 features are rock solid, features 15-25 fluctuate slightly between folds
- **k=20 is fixed for all classifiers** based on this convergent evidence; tuning k adds no insight since the answer is already established

### Why these three classifiers
| Method | Paradigm | Motivation |
|---|---|---|
| **LDA** | Generative (X\|y) | LDA pairplot showed excellent linear separation across all 6 discriminant components — directly maximises between vs. within class variance; theoretically optimal for linearly separable data; interpretable |
| **Logistic L2** | Discriminative (y\|X) | Complements LDA — same linear boundary, different estimation paradigm; directly optimises log loss → well-calibrated probabilities; L2 appropriate given correlated features among top 20 |
| **RF** | Nonlinear ensemble (y\|X) | Covers nonlinear case; built-in feature subsampling robust to 820 features; independent validation of feature importance via splitting criterion |

**What was excluded and why:**
- **kNN** — curse of dimensionality with 820 features; distance metrics unreliable in n~p regime
- **SVM** — computationally heavy for n=7680; adds little over LDA/Logistic given observed linear separability
- **XGBoost** — considered but excluded; data is largely linearly separable so nonlinear boosting adds little; RF already covers the nonlinear ensemble paradigm

### Preprocessing decisions
- **StandardScaler** — applied for LDA and Logistic (scale-sensitive); omitted for RF (tree-based, scale-invariant)
- **No PCA** — LDA showed discriminative signal in directions PCA cannot find; PCA would discard discriminative structure. SelectKBest handles dimensionality reduction in a supervised, interpretable way
- **`class_weight='balanced'`** — fixed for RF and Logistic based on observed Class 3 imbalance; not a tuning parameter since imbalance is confirmed from EDA
- **Log1p transform** — applied to 145/820 high-skew features (|skew|>1) inside pipeline; majority of features already approximately symmetric suggesting upstream preprocessing

### CV structure
- **Outer loop:** R=5 repetitions × K=5 folds = 25 outer evaluations per method
- **Inner loop:** 5-fold CV for hyperparameter tuning
- **Stratified splits** throughout — preserves class proportions especially for Class 3
- **Stratified subsampling** for sample size experiment (`StratifiedShuffleSplit`) — prevents accidental undersampling of Class 3
- **Inner scoring:** `balanced_accuracy` — prevents tuning from ignoring Class 3
- **Outer metrics:** balanced accuracy, log loss, per-class precision/recall/F1

### Hyperparameter grids
```
LDA:      shrinkage ∈ [auto, 0.1, 0.3, 0.5, 0.7]  — only genuine tuning parameter
          solver=lsqr fixed (p~n numerical stability), n_components=6 fixed (all carry signal)
          k fixed at 20 — also satisfies p < n_class3 (~380) theoretical requirement

Logistic: C ∈ [0.01, 0.05, 0.1, 0.5, 1.0], penalty=L2, solver=lbfgs
          k fixed at 20

RF:       max_features ∈ [sqrt, 0.1], n_estimators=200 fixed, max_depth=None
          k fixed at 20
```

---

## 2. Overall and Class-Specific Performance

### Key results
- All three methods achieve **~0.92 balanced accuracy** at full sample size
- Performance is remarkably similar across methods — consistent with strong linear separability
- **Log loss differs substantially:** Logistic (0.22) < RF (0.27) < LDA (0.35) at full sample size

### How performance was assessed
- **Balanced accuracy** — primary metric; weights each class equally; appropriate given Class 3 imbalance
- **Log loss** — measures probability calibration; important for Q1(d) confidence estimation
- **Confusion matrices** — normalised by true class; reveals where misclassifications occur
- **Per-class precision, recall, F1** — identifies class-specific weaknesses
- Results reported as mean ± std across R×K=25 outer folds — reflects genuine variability, not just a single run

### Class-specific findings
- Class 3 achieves ~0.92 F1 despite being the smallest class (478 obs) — **not actually hard to classify**
- This contradicts initial expectation from PCA where Class 3 appeared in the centre of the overlap
- Explanation: PCA was looking in wrong directions; in the true discriminant space (LDA) Class 3 is well-separated
- Confusion matrix shows which class pairs are most confused — report specific findings here from your actual confusion matrix

---

## 3. Why Methods Perform Better/Worse

### Why all methods perform similarly on balanced accuracy
- Data has strong **linear discriminative structure** — LDA pairplot confirmed clean separation across all 6 LD components
- Signal concentrated in ~20 features — all methods converge on same solution
- No nonlinear structure for RF to exploit beyond what LDA already captures
- Even at 10% sample size (~600 obs), all methods achieve ~0.92 — signal is so strong it's detectable from very few observations
- The review: "It's always a question of bias vs variance" — here even simple linear models have low enough bias because the true boundary is approximately linear

### Why methods differ on log loss
- **Logistic best:** directly optimises log loss as training objective → well-calibrated probabilities by design; improves with more data as boundary estimate becomes more precise
- **RF worse than Logistic:** probabilities are vote fractions — not true probabilities; tend to be overconfident near 0/1 and underconfident near 0.5; well-known RF calibration limitation
- **LDA highest log loss, flat curve:** probabilities derived from Gaussian assumptions via Bayes' theorem — if assumptions slightly violated, probability estimates are wrong even when classification boundary is correct; flat curve because Gaussian geometry is fixed regardless of n; fundamental difference between generative (LDA) and discriminative (Logistic) models

### Why sample size has minimal effect on balanced accuracy
- Signal is extremely strong and concentrated — detectable from as few as ~38 Class 3 observations
- All methods plateau near ~0.92 even at frac=0.1
- **Only log loss shows meaningful improvement with sample size** — more data → more confident correct predictions → lower log loss, especially for Logistic

### LDA theoretical constraint at small sample sizes
- Class 3 has ~478 total observations → ~380 in training fold at full sample size
- With k=20 features: p=20 << n=380 — valid at full sample size
- At frac=0.1: Class 3 has ~38 observations, p=20 < n=38 — technically valid but marginal
- This is why shrinkage is necessary for LDA — regularises the within-class covariance matrix which becomes poorly conditioned as n decreases
- LDA was run at all sample sizes; shrinkage value picked by CV tends toward higher values at smaller fractions — consistent with theoretical prediction

---

## 4. Particular Challenges & How They Were Addressed

### Challenge 1 — High dimensionality (820 features, n~p)
- **Identified:** 820 features with n=7680 creates n~p regime where covariance estimation is unreliable
- **Addressed:** Supervised F-test filter (k=20) reduces dimensionality before modeling; validated by convergent evidence; LDA uses shrinkage for covariance regularisation; Logistic uses L2 penalty

### Challenge 2 — Variance filtering would discard informative features
- **Identified:** Variance vs. F-score plot showed low-variance features (variance ~7-9) with F-scores up to 2700
- **Addressed:** Used supervised F-test filter instead of variance threshold; feature importance validated across methods

### Challenge 3 — Class 3 imbalance (478 obs vs ~1200 for other classes)
- **Identified:** Class distribution plot; Class 3 ~40% of average class size
- **Addressed:** `class_weight='balanced'` for RF and Logistic; stratified CV throughout; balanced accuracy as primary metric; Class 3 performance monitored separately
- **Finding:** Class 3 was not actually a challenge — achieved ~0.92 F1 due to strong discriminative signal in correct feature space

### Challenge 4 — PCA misses discriminative signal
- **Identified:** PCA F-score plot showed discrimination vanishes after PC3; LDA pairplot showed clean separation in all 6 components — discriminative directions not aligned with variance directions
- **Addressed:** Used LDA as both reducer and classifier; F-test for supervised feature selection; no PCA in any pipeline

### Challenge 5 — LDA p>n for Class 3
- **Identified:** With 820 features and ~380 Class 3 training observations, standard LDA breaks down (singular within-class scatter matrix)
- **Addressed:** F-test filter brings p to 20 << 380; shrinkage regularises remaining covariance estimation; k=20 chosen partly to satisfy this theoretical constraint

---

## 5. Feature Informativeness

### How many features were informative
- Approximately **20 features** out of 820 (~2.4%) drive classification
- A "grey zone" of features ranked 15-25 shows selection frequency 30-70% across folds — not always selected but genuinely informative
- Core ~10-15 features selected in >90% of folds — unambiguously informative
- Features beyond rank ~25 selected in <10% of folds — confirmed noise

### Did this depend on the method
- **No — all three methods converge on the same ~20 features**
- F-test + Logistic: k=20 wins, same features at all sample sizes
- RF without filter: clear elbow at feature ~20 by its own splitting criterion
- Feature identity overlap between RF and Logistic: very high (check exact overlap from stability analysis)
- This convergence across fundamentally different selection mechanisms is strong evidence these are the true discriminative features

### How this was assessed
- CV grid search with `filter__k ∈ [15, 20, 25, 50, "all"]` — let data decide
- Bootstrap stability: selection frequency per feature across R×K=25 folds
- Cross-method comparison: overlap between stable feature sets
- RF importance bar chart: visual elbow confirms ~20 features, flatline for remaining 800
- Feature importance heatmap: normalised importance across all three methods shows same features dominating

### Stability findings
```
Core features (>70% selection frequency):  ~10-15 features
Grey zone (30-70% selection frequency):    ~5-10 features  
Noise (<30% selection frequency):          ~800 features
```

---

## 6. Key Figures for the Report (max 4)

| Figure | Content | Question answered |
|---|---|---|
| **Fig 1** | Confusion matrices (all 3 methods) | Class-specific performance, where misclassifications occur |
| **Fig 2** | Log loss learning curve + Class 3 F1 curve | Sample size effect; why methods differ |
| **Fig 3** | Feature importance heatmap (top 20, all methods) | How many features informative; method agreement |
| **Fig 4** | Feature stability bar chart (selection frequency) | Reproducibility of feature selection |

---

## 7. Key Sentences for the Report

**On pipeline motivation:**
"Pipeline decisions were motivated by EDA findings: the supervised F-test identified sparse discriminative signal concentrated in ~20 features, the LDA pairplot confirmed strong linear separability, and the variance vs. F-score plot showed variance filtering would discard genuinely informative features."

**On method similarity:**
"All three methods achieved comparable balanced accuracy (~0.92) at all sample sizes, consistent with the strong linear discriminative structure identified in EDA — the true decision boundary is approximately linear, meaning even simple linear models have sufficient capacity and additional data provides diminishing returns on classification accuracy."

**On log loss differences:**
"The primary differentiator between methods was probability calibration: Logistic Regression, which directly optimises log loss, produced the best calibrated probabilities and improved substantially with sample size (0.35 → 0.22). LDA's log loss remained relatively flat — its Gaussian-based probability estimates are determined by the covariance geometry rather than direct probability fitting, a fundamental difference between generative and discriminative models."

**On feature informativeness:**
"Approximately 20 features out of 820 (~2.4%) were identified as informative, confirmed by convergent evidence across three independent selection mechanisms — univariate F-test, L2-regularised Logistic Regression, and Random Forest splitting criterion — all converging on the same feature set in the same order."

**On Class 3:**
"Despite being the smallest class (n=478), Class 3 achieved ~0.92 F1 across all methods and sample sizes. The apparent difficulty suggested by PCA — where Class 3 appeared in the centre of the overlap — was an artefact of PCA looking in variance-maximising rather than discriminative directions. In the true discriminant space, Class 3 is well-separated."

**On sample size:**
"Sample size had minimal effect on balanced accuracy, with all methods plateauing near 0.92 even at 10% of training data (~600 observations). This reflects the extreme strength and stability of the discriminative signal — the same 20 features were selected at every sample size fraction, detectable even from ~38 Class 3 observations."
