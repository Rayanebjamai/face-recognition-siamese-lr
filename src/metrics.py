"""Verification and identification metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def best_threshold(score, same):
    """Threshold with the highest accuracy for 'score >= t means same person'."""
    order = np.argsort(-score, kind="stable")
    s, y = score[order], same[order]
    correct = np.concatenate([[0], np.cumsum(y)]) + (len(y) - y.sum()) - np.concatenate([[0], np.cumsum(1 - y)])
    valid = np.concatenate([[True], s[1:] != s[:-1], [True]])   # cut only between distinct scores
    k = int(np.argmax(np.where(valid, correct, -1)))
    if k == 0:
        return s[0] + 1e-6
    if k == len(s):
        return s[-1] - 1e-6
    return (s[k - 1] + s[k]) / 2


def tar_at_far(score, same, far):
    """Share of same pairs accepted when at most `far` of different pairs are."""
    neg = np.sort(score[same == 0])[::-1]
    k = int(np.floor(far * len(neg) + 1e-9))
    return float((score[same == 1] > neg[k]).mean())


def eer(score, same):
    fpr, tpr, _ = roc_curve(same, score)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def verification(score, pred, same, fold):
    acc = np.array([(pred[fold == f] == same[fold == f]).mean() for f in np.unique(fold)])
    return dict(acc=float(acc.mean()), acc_se=float(acc.std(ddof=1) / np.sqrt(len(acc))),
                auc=float(roc_auc_score(same, score)), eer=eer(score, same),
                tar_far_1e2=tar_at_far(score, same, 1e-2),
                tar_far_1e3=tar_at_far(score, same, 1e-3))


def threshold_cv(score, same, fold, score_test=None):
    """10-fold protocol: threshold from 9 clean folds, applied to the 10th."""
    score_test = score if score_test is None else score_test
    pred = np.zeros(len(same), int)
    for f in np.unique(fold):
        t = best_threshold(score[fold != f], same[fold != f])
        pred[fold == f] = score_test[fold == f] >= t
    return pred


def mcnemar(pred_a, pred_b, same):
    """Exact two-sided McNemar test: do two systems err on different pairs?"""
    from scipy.stats import binomtest
    a_only = int(((pred_a == same) & (pred_b != same)).sum())
    b_only = int(((pred_a != same) & (pred_b == same)).sum())
    n = a_only + b_only
    return a_only, b_only, 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)


def rank1(sim, gallery_id, probe_id):
    return (np.asarray(gallery_id)[sim.argmax(1)] == np.asarray(probe_id))
