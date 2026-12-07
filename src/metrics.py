"""Evaluation metrics for a rare positive class.

Includes operating-point metrics, patient-level bootstrap confidence intervals (images of one
patient are resampled together), paired ROC-AUC differences, calibration error, Platt
calibration and Wilson intervals for subgroup sensitivity and specificity.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve

from .config import N_BOOTSTRAP, SEED, TARGET_SENSITIVITY, TARGET_SPECIFICITY
from .utils import sigmoid


def sensitivity_at_specificity(y_true, y_score, specificity=TARGET_SPECIFICITY):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(tpr[fpr <= 1 - specificity].max())


def select_threshold(y_true, y_score, sensitivity=TARGET_SENSITIVITY):
    """Return the highest threshold whose sensitivity reaches the target."""
    _, tpr, thresholds = roc_curve(y_true, y_score, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr >= sensitivity)])


def threshold_metrics(y_true, y_score, threshold):
    predicted = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {'threshold': threshold, 'accuracy': (tp + tn) / len(y_true),
            'sensitivity': sensitivity, 'specificity': specificity, 'precision': precision,
            'f1': f1, 'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn)}


def patient_rows(groups):
    """Row indices of each patient, so that bootstrap samples keep patients together."""
    _, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def bootstrap_samples(y_true, groups, n_boot=N_BOOTSTRAP, seed=SEED):
    """Yield row indices of patient-level bootstrap samples that contain both classes."""
    rng = np.random.default_rng(seed)
    rows_by_patient = patient_rows(groups)
    for _ in range(n_boot):
        rows = np.concatenate([rows_by_patient[i] for i in
                               rng.integers(0, len(rows_by_patient), len(rows_by_patient))])
        if y_true[rows].min() != y_true[rows].max():
            yield rows


def patient_bootstrap(y_true, y_score, groups):
    """95% patient-bootstrap intervals for ROC-AUC, PR-AUC and sensitivity at specificity 0.70."""
    samples = {'roc_auc': [], 'pr_auc': [], 'sens_at_spec70': []}
    for rows in bootstrap_samples(y_true, groups):
        samples['roc_auc'].append(roc_auc_score(y_true[rows], y_score[rows]))
        samples['pr_auc'].append(average_precision_score(y_true[rows], y_score[rows]))
        samples['sens_at_spec70'].append(sensitivity_at_specificity(y_true[rows], y_score[rows]))
    return {key: np.percentile(values, [2.5, 97.5]).tolist() for key, values in samples.items()}


def paired_auc_delta(y_true, score_a, score_b, groups):
    """ROC-AUC(a) - ROC-AUC(b) on the same images, with a patient-bootstrap 95% CI."""
    deltas = [roc_auc_score(y_true[rows], score_a[rows]) - roc_auc_score(y_true[rows], score_b[rows])
              for rows in bootstrap_samples(y_true, groups)]
    point = roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b)
    return float(point), np.percentile(deltas, [2.5, 97.5]).tolist()


def expected_calibration_error(y_true, probability, n_bins=10):
    """ECE over equal-count bins (equal-width bins would be almost empty at 1.8% prevalence)."""
    edges = np.unique(np.quantile(probability, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, probability, side='right') - 1, 0, len(edges) - 2)
    return float(sum(abs(y_true[bins == b].mean() - probability[bins == b].mean()) * (bins == b).mean()
                     for b in np.unique(bins)))


def ranking_entry(y_true, y_score, groups):
    return {'roc_auc': float(roc_auc_score(y_true, y_score)),
            'pr_auc': float(average_precision_score(y_true, y_score)),
            'sens_at_spec70': sensitivity_at_specificity(y_true, y_score),
            'brier': float(brier_score_loss(y_true, y_score)),
            'ci95': patient_bootstrap(y_true, y_score, groups)}


def fit_platt(logits, y_true):
    """Platt scaling: a logistic regression on the model logit (fitted on out-of-fold data)."""
    model = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(logits).reshape(-1, 1), y_true)
    return {'coef': float(model.coef_[0, 0]), 'intercept': float(model.intercept_[0])}


def calibrate(logits, platt):
    return sigmoid(platt['coef'] * np.asarray(logits) + platt['intercept'])


def wilson_interval(successes, total, z=1.96):
    """95% Wilson score interval for a proportion (stable for small subgroups)."""
    if total == 0:
        return float('nan'), float('nan')
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return centre - half, centre + half
