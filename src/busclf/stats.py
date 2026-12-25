"""Statistics used to interpret the experiments: power analysis of seed
noise, comparison of configurations, confidence intervals, and metrics at a
fixed decision threshold."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

Z_ALPHA = 1.96  # two-sided 5%
Z_POWER = 0.84  # 80% power


def runs_needed(sd, difference):
    """Runs per arm needed to detect a difference with 80% power."""
    return int(np.ceil(2 * sd ** 2 * (Z_ALPHA + Z_POWER) ** 2 / difference ** 2))


def detectable_difference(sd, runs_per_arm):
    """Smallest difference that runs_per_arm runs per arm can detect."""
    return float(np.sqrt(2 * sd ** 2 * (Z_ALPHA + Z_POWER) ** 2 / runs_per_arm))


def compare_runs(left, right):
    """Difference of means of two sets of runs with a t-based 95% CI.
    Uses the conservative min(n) - 1 degrees of freedom."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    assert len(left) > 1 and len(right) > 1, "both arms need at least two runs"
    difference = left.mean() - right.mean()
    standard_error = np.sqrt(left.var(ddof=1) / len(left) + right.var(ddof=1) / len(right))
    degrees = min(len(left), len(right)) - 1
    p_value = 2 * (1 - stats.t.cdf(abs(difference / standard_error), degrees))
    margin = stats.t.ppf(0.975, degrees) * standard_error
    return {"difference": difference, "ci_low": difference - margin,
            "ci_high": difference + margin, "p_value": p_value}


def hanley_standard_error(auc, n_positive, n_negative):
    """Hanley & McNeil standard error of an AUC. n_positive and n_negative
    must be INDEPENDENT units -- groups, not images -- otherwise the
    interval comes out falsely narrow."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    numerator = (auc * (1 - auc) + (n_positive - 1) * (q1 - auc * auc)
                 + (n_negative - 1) * (q2 - auc * auc))
    return float(np.sqrt(numerator / (n_positive * n_negative)))


def bootstrap_interval(table, statistic, n_repeats=2000, seed=0):
    """95% percentile interval, resampling GROUPS with replacement, not images.
    Images of the same patient are dependent; resampling images would count
    the same information several times and give a falsely narrow interval."""
    rng = np.random.default_rng(seed)
    groups = table["group"].unique()
    by_group = {name: part for name, part in table.groupby("group")}

    values = []
    for _ in range(n_repeats):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        sample = pd.concat([by_group[name] for name in sampled])
        if sample["y"].nunique() < 2:
            continue
        values.append(statistic(sample))
    return np.percentile(values, [2.5, 97.5])


def threshold_for_sensitivity(y_true, probabilities, target):
    """The highest threshold whose sensitivity is still >= target, i.e. the
    one with the best specificity at the required sensitivity."""
    _, true_positive_rate, thresholds = roc_curve(y_true, probabilities)
    reaching = np.where(true_positive_rate >= target)[0]
    return float(thresholds[reaching[0]]) if len(reaching) else 0.0


def metrics_at_threshold(y_true, probabilities, threshold):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def subset_auc_gap(predictions, mask):
    """AUC on two subsets of the same validation set and the difference.
    Returns None when either subset has only one class."""
    left, right = predictions[mask], predictions[~mask]
    if left["y"].nunique() < 2 or right["y"].nunique() < 2:
        return None
    auc_left = roc_auc_score(left["y"], left["p"])
    auc_right = roc_auc_score(right["y"], right["p"])
    return {"n_left": len(left), "auc_left": auc_left,
            "n_right": len(right), "auc_right": auc_right, "gap": auc_left - auc_right}
