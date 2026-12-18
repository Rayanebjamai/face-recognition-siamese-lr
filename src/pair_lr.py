"""Siamese network with frozen twin branches and a logistic-regression head.

P(same | x1, x2) = sigmoid(w . phi(f(x1), f(x2)) + b),  phi symmetric.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .status import say

C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def phi(a, b, kind):
    d, p = np.abs(a - b), a * b
    cos = p.sum(1, keepdims=True)
    return {"cos": lambda: cos, "absdiff": lambda: d, "sqdiff": lambda: d ** 2,
            "product": lambda: p, "absdiff+product": lambda: np.hstack([d, p]),
            "all": lambda: np.hstack([cos, d, p])}[kind]()


FEATURES = ["cos", "absdiff", "sqdiff", "product", "absdiff+product", "all"]


def fit(X, y, groups, grid=C_GRID, inner=3):
    """C is chosen by inner cross-validation on log-loss, grouped by LFW fold."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    g = GridSearchCV(pipe, {"logisticregression__C": grid}, scoring="neg_log_loss",
                     cv=GroupKFold(inner), n_jobs=-1)
    g.fit(X, y, groups=groups)
    return g.best_estimator_, float(g.best_params_["logisticregression__C"]), float(g.best_score_)


def fit_all_folds(Ea, Eb, same, fold, kind):
    """One model per outer fold, trained on the other nine (other people).
    Returns {fold: (model, C, inner log-loss score)}."""
    X, fits = phi(Ea, Eb, kind), {}
    for f in np.unique(fold):
        fits[int(f)] = fit(X[fold != f], same[fold != f], fold[fold != f])
    say(f"logistic regression on '{kind}' features: 10 folds trained")
    return fits


def predict_folds(fits, Ea, Eb, fold, kind):
    X, p = phi(Ea, Eb, kind), np.zeros(len(fold))
    for f, m in fits.items():
        te = fold == f
        p[te] = m[0].predict_proba(X[te])[:, 1]
    return p


def nested_select(fits_by_kind):
    """For each outer fold, the feature set with the best inner CV log-loss.
    The held-out fold plays no part in the choice."""
    folds = next(iter(fits_by_kind.values())).keys()
    return {f: max(fits_by_kind, key=lambda k: fits_by_kind[k][f][2]) for f in folds}


def linear_form(model):
    """Weights and bias in raw feature space."""
    sc, lr = model[0], model[-1]
    w = lr.coef_[0] / sc.scale_
    return w, float(lr.intercept_[0] - (w * sc.mean_).sum())


def score_matrix(model, probes, gallery, kind, bs=64):
    """Logit for every probe x gallery pair, computed on GPU when available."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w, b = model if isinstance(model, tuple) else linear_form(model)
    w = torch.tensor(w, dtype=torch.float32, device=dev)
    P, G = (torch.tensor(np.asarray(z), dtype=torch.float32, device=dev) for z in (probes, gallery))
    out = []
    for i in range(0, len(P), bs):
        q = P[i:i + bs, None]
        d, p = (q - G[None]).abs(), q * G[None]
        X = {"absdiff": lambda: d, "sqdiff": lambda: d ** 2, "product": lambda: p,
             "cos": lambda: p.sum(-1, keepdim=True),
             "absdiff+product": lambda: torch.cat([d, p], -1),
             "all": lambda: torch.cat([p.sum(-1, keepdim=True), d, p], -1)}[kind]()
        out.append((X @ w + b).cpu())
    return torch.cat(out).numpy()
