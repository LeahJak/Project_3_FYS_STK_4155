# Project 2 metrics (unchanged, from https://github.com/LeahJak/Project_2_FYS_STK_4155) + Project 3 additions at the bottom.
# Evaluation metrics: MSE, R2, accuracy, confusion matrix.
# Owner: Person 3

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def accuracy(predictions, targets):
    return np.mean(np.argmax(predictions, axis=1) == np.argmax(targets, axis=1))

def confusion_matrix_multiclass(y_true, y_pred, n_classes):
    """C[i, j] = number of samples of true class i predicted as class j."""
    C = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(C, (np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)), 1)
    return C

def per_class_from_confusion(C):
    """Precision and recall of every class from the K x K matrix: each class against the rest."""
    tp = np.diag(C).astype(float)
    precision = tp / np.maximum(C.sum(axis=0), 1)
    recall = tp / np.maximum(C.sum(axis=1), 1)
    return precision, recall

def standard_error(p, n):
    "An accuracy p̂ on n test images is a binomial proportion with standard error: "
    return np.sqrt(p * (1 - p) / n)

def r2(predict, target):
    """R2 score: 1 - sum_i(y_i - y_tudl_i)^2 / sum_i(y_i - mean(y))^2"""
    predict = np.asarray(predict).ravel()
    target = np.asarray(target).ravel()
    return r2_score(target, predict)

# --------------------------------------------------------------------------
# Project 3 additions. Owner: comparison person.
# To do: implement, and test against scikit-learn in tests/test_metrics.py.
# All functions take integer labels y_true (n,) and probabilities proba (n, 11)
# as saved by src.evaluation.save_results.
# --------------------------------------------------------------------------

def f1_per_class(C):
    """
    F1 score of every class from the K x K confusion matrix:
    F1 = 2 * precision * recall / (precision + recall), the harmonic mean of the two.
    A class with precision = recall = 0 gets F1 = 0.

    LLM-assisted
    ------------
    Tool: Claude (Claude Opus 5.5, claude.ai, December 2026)
    Role: Built on per_class_from_confusion from Project 2.
    """
    precision, recall = per_class_from_confusion(C)
    denom = precision + recall
    return np.where(denom > 0, 2 * precision * recall / np.maximum(denom, 1e-300), 0.0)

def _roc_binary(y_bin, score):
    """ROC curve of one class against the rest: false/true positive rates at every threshold, and the area under it."""
    order = np.argsort(-score, kind="mergesort")          # highest score first
    score, y_bin = score[order], y_bin[order]
    # one point per distinct score: tied scores are moved past the threshold together
    last = np.r_[np.where(np.diff(score) != 0)[0], len(score) - 1]
    tp = np.cumsum(y_bin)[last]                            # true positives above each threshold
    fp = (last + 1) - tp                                   # false positives above each threshold
    tpr = np.r_[0.0, tp / max(tp[-1], 1)]                  # start the curve in (0, 0)
    fpr = np.r_[0.0, fp / max(fp[-1], 1)]
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)  # trapezoidal rule
    return fpr, tpr, auc

def roc_one_vs_rest(y_true, proba):
    """
    One-versus-rest ROC curve of every class.
    Returns a list of (fpr, tpr, auc), one per class.
    Check the AUCs against sklearn.metrics.roc_auc_score(..., multi_class="ovr", average=None).

    For class k, the images of class k are "positive", all others "negative", and the score is the
    predicted probability of class k. Lowering the threshold step by step gives one (fpr, tpr) point
    per distinct score; the AUC is the area under these points.

    LLM-assisted
    ------------
    Tool: Claude (Claude Opus 5.5, claude.ai, December 2026)
    Role: Wrote the function.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    proba = np.asarray(proba, dtype=float)
    return [_roc_binary((y_true == k).astype(int), proba[:, k]) for k in range(proba.shape[1])]

def mcnemar(y_true, pred_a, pred_b):
    """
    McNemar's test for two classifiers evaluated on the SAME test set.
    Returns the statistic and the p-value. Tells whether the difference in
    accuracy between method a and b is larger than chance.

    Only images where the two methods disagree count:
      b = a right, b wrong;  c = a wrong, b right.
    If the methods are equally good, b and c should be about equal. The statistic, with
    continuity correction, is (|b - c| - 1)^2 / (b + c), approximately chi-squared with
    1 degree of freedom; p-value = P(chi2_1 > statistic) = erfc(sqrt(statistic / 2)).
    Assumes independent test images (see the report: images from the same patient are not).

    LLM-assisted
    ------------
    Tool: Claude (Claude Opus 5.5, claude.ai, December 2026)
    Role: Wrote the function.
    """
    from math import erfc, sqrt
    y_true = np.asarray(y_true).ravel()
    right_a = np.asarray(pred_a).ravel() == y_true
    right_b = np.asarray(pred_b).ravel() == y_true
    b = int(np.sum(right_a & ~right_b))
    c = int(np.sum(~right_a & right_b))
    if b + c == 0:                                         # the methods never disagree
        return 0.0, 1.0
    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    return statistic, erfc(sqrt(statistic / 2))
