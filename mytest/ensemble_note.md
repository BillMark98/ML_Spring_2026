
# Majority Vote Ensembles — Empirical Verification

## Overview

This notebook demonstrates and empirically verifies a fundamental theoretical property of ensemble learning:

> **A majority-vote ensemble improves performance only if each individual classifier is better than random guessing.**

If individual models perform worse than random guessing, the ensemble will amplify errors and become increasingly incorrect as more models are added.

The experiment connects machine learning practice with the classical probability result:


$$P(\text{ensemble correct})
=
\sum_{m=\lceil M/2\rceil}^{M}
\binom{M}{m} A^m (1-A)^{M-m}$$

where

* (A) = accuracy of a single classifier
* (M) = number of voters

As (M \to \infty):

| Base Learner Accuracy | Ensemble Accuracy |
| --------------------- | ----------------- |
| (A > 0.5)             | → 1               |
| (A = 0.5)             | → 0.5             |
| (A < 0.5)             | → 0               |

This notebook provides both a **mathematical illustration** and a **machine learning experiment** verifying this phase transition.

---

## What the Notebook Contains

### 1) Theoretical Visualization (Interactive Widget)

An interactive widget allows the user to vary the base model accuracy (p) and observe:

$
P(\text{majority correct for } M \text{ voters})
$

for increasing (M).

This shows:

* If (p > 0.5), the curve approaches 1
* If (p < 0.5), the curve approaches 0
* If (p = 0.5), the curve remains flat

This directly visualizes the **limit behavior as (M \to \infty)** predicted by probability theory.

---

### 2) Empirical Machine Learning Experiment

We train many weak classifiers on a real dataset (Breast Cancer classification):

Each base learner:

* Decision stump (depth=1 tree)
* Bootstrap sampling (bagging)
* Random feature subset

This approximates the theoretical assumption of independent voters.

We test two scenarios:

---

#### Scenario A — Weak but useful learners ((A > 0.5))

Models perform slightly better than chance.

Result:

**The ensemble accuracy increases as more models are added.**

This demonstrates the *wisdom of crowds* effect.

---

#### Scenario B — Misleading learners ((A < 0.5))

Predictions are flipped so each model is slightly worse than chance.

Result:

**The ensemble accuracy decreases as more models are added.**

This demonstrates the *amplification of bias*.

---

## Key Insight

Ensembling does not magically fix bad models.

It only aggregates weak but positively informative signals.

$
\boxed{
\text{Majority voting amplifies signal — but also amplifies systematic error.}
}
$

---

## Why This Matters

This explains the core principle behind:

* Bagging
* Random Forests
* Boosting (AdaBoost)
* Wisdom-of-crowds phenomena
* Condorcet Jury Theorem

All rely on the same condition:

> Individual predictors must be **better than random**.

---

## Takeaway

The effectiveness of ensemble methods comes from combining many small correct tendencies — not from averaging arbitrary models.

If base learners contain useful information → ensemble converges to correct decision.

If base learners contain systematic bias → ensemble converges to wrong decision.

---

## Files Included

* `ensemble_study.py`
    provide widge code for illustrating the effect of probability on the ensemble prediction

* `ensemble_visual.ipynb`
  Empirical demonstration using real ML classifiers

---

## Future Extensions

Possible extensions include:

* Effect of correlated errors
* Boosting vs bagging comparison
* Multi-class voting behavior
* Noise injection experiments


Good — this is a classic place where wording in ML slides is a bit sloppy 🙂

You correctly computed

[
\left(1-\frac{1}{m}\right)^m ;\longrightarrow; e^{-1}\approx 0.368
]

This number is **NOT** the fraction of duplicates.

It is the fraction of points that **never appear at all** in the bootstrap sample.

---

# Step-by-step: what bootstrap sampling actually does

We start with a dataset of size (m).

We draw **m samples with replacement**.

So we generate a new dataset of size (m), but some points repeat and some never appear.

We want:

> How many *distinct* datapoints appear?

---

## Probability a particular point is missing

For a fixed datapoint (i):

Probability it is NOT chosen in one draw:
[
1-\frac{1}{m}
]

After (m) independent draws:
[
P(\text{never selected})
========================

\left(1-\frac{1}{m}\right)^m
\approx e^{-1} \approx 0.368
]

So:

[
36.8% \text{ of training points are absent}
]

---

## Therefore: how many appear at least once?

[
P(\text{appears at least once})
===============================

1 - e^{-1}
\approx 0.632
]

So about:

[
63.2% \text{ of the dataset are unique examples in the bootstrap set}
]

---

# Where the “63% duplicates” statement comes from

Here is the subtle language issue:

The bootstrap sample contains **m total entries**, but only about **63% are unique points**.

So:

| Quantity          | Meaning           |
| ----------------- | ----------------- |
| 63%               | unique datapoints |
| 37%               | never used        |
| remaining entries | duplicates        |

Because we sampled **m times but only 0.632m unique points exist**, the remaining slots must be filled by repeated points.

Number of duplicate entries:

[
m - 0.632m = 0.368m
]

So about **36.8% of the bootstrap sample are repeated copies**.

---

# The slide’s statement

> “Thus about 63% of the examples in the bootstrapped set are duplicates”

This is actually **incorrect wording**.

Correct statement:

[
\boxed{
\text{About 63% of the original dataset appears in a bootstrap sample}
}
]

and equivalently

[
\boxed{
\text{About 37% of the training examples are missing}
}
]

and

[
\boxed{
\text{About 37% of the bootstrap entries are duplicates}
}
]

---

# Why this matters for bagging

Each model:

* sees only ~63% of the data
* misses ~37% of the data
* contains repeated samples

Therefore different models train on different effective datasets → decorrelation → variance reduction.

---

# Intuition (important)

Bootstrapping does NOT mainly create duplicates.

Bootstrapping mainly creates **different training subsets**.

That’s why bagging works — not because of repetition, but because of *random exclusion*.

---

If you'd like, I can also derive the exact expected number of unique datapoints using indicator variables — it’s a neat short proof often asked in exams.



Excellent question — this goes to the **core mechanism** of bagging.

We know averaging helps only if models are **not perfectly correlated**.
So the real purpose of bootstrapping is to **reduce correlation ( \rho )** between models.

Let’s understand *why*.

---

# Why Bootstrapping Reduces Correlation

Imagine a highly unstable learner (decision tree).

Its prediction depends heavily on which points it sees.

---

## Case 1 — Train all models on the SAME dataset

All models see identical information.

So they learn almost the same decision boundary:

[
f_1(x) \approx f_2(x) \approx \dots \approx f_B(x)
]

Therefore

[
\rho \approx 1
]

Averaging does nothing:

[
\text{Var}(\bar f) \approx \sigma^2
]

No variance reduction → no ensemble benefit.

---

## Case 2 — Bootstrapping (sampling WITH replacement)

Each model:

* misses ~37% of points
* duplicates some points
* sees a different training distribution

Thus each tree splits on different features / thresholds.

Now:

[
f_b(x) = f(x) + \varepsilon_b(x)
]

but the errors ( \varepsilon_b ) differ across models.

So

[
\rho < 1
]

Averaging cancels noise:

[
\text{Var}(\bar f) = \frac{1}{B}\sigma^2 + \frac{B-1}{B}\rho\sigma^2
]

Smaller ( \rho \Rightarrow ) big variance reduction.

---

# Intuition

Bootstrapping injects **data noise**.

Different trees make mistakes in different places.

Averaging removes those mistakes.

This is identical to:

> independent measurement noise averages out.

---

# What if Sampling WITHOUT Replacement?

Now we sample subsets of size (m) **without replacement**.

But wait — if we sample size (m) from (m) without replacement…

we just recover the original dataset.

So every model trains on the same data.

[
\rho \approx 1
]

Bagging fails.

---

## More interesting: subsampling without replacement (size < m)

Suppose each model gets 70% of data, no replacement.

Now:

* models differ somewhat
* but overlap heavily

Every pair of datasets shares most points.

So trees remain similar.

[
\rho \text{ decreases slightly but not much}
]

Bootstrapping is better because:

| Method              | Overlap between datasets |
| ------------------- | ------------------------ |
| Without replacement | very high                |
| With replacement    | significantly lower      |

Because replacement allows:

* some points repeated many times
* some points missing entirely

This produces stronger randomness.

---

# Key Insight

Bagging needs models to disagree.

Bootstrapping maximizes disagreement while keeping dataset size constant.

It is basically **maximum randomness under same sample size constraint**.

---

# One Sentence Summary

[
\boxed{
\text{Bootstrapping works because it makes each model learn a different reality.}
}
]

Without replacement → models see almost the same world → correlated errors → averaging useless.

With replacement → models see different worlds → uncorrelated errors → averaging powerful.

---

If you want, I can also show a quick experiment measuring empirical error correlation between trees with vs without replacement — it’s very illuminating.


