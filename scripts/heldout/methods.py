"""Ranking methods. Each takes a Task (plus the STRING adjacency) and returns a genes x diseases score matrix."""
import math

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.stats import hypergeom


def degree_of(A):
    return np.asarray(A.sum(1)).ravel()


def string_enrichment(task, A):
    """The shipped scorer: -log10 hypergeometric p of seeds among a gene's STRING partners."""
    n, deg, K = A.shape[0], degree_of(A), task.S.sum(0)
    cnt = A @ task.S
    E = np.zeros_like(cnt)
    i, j = np.nonzero(cnt)
    E[i, j] = -hypergeom.logsf(cnt[i, j] - 1, n, K[j], deg[i]) / math.log(10)
    return np.minimum(np.nan_to_num(E, nan=0.0, posinf=300.0), 300.0)


def random_walk(task, A, restart=0.5, iters=60):
    W = A @ diags(1.0 / np.maximum(degree_of(A), 1))
    P0 = task.S / np.maximum(task.S.sum(0, keepdims=True), 1)
    P = P0.copy()
    for _ in range(iters):
        P = (1 - restart) * (W @ P) + restart * P0
    return P


def _profiles(X):
    """IDF-weighted, L2-normalised trait vector per gene."""
    idf = np.log(X.shape[0] / np.maximum(np.asarray(X.sum(0)).ravel(), 1))
    Xw = X @ diags(idf)
    norm = np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel())
    return diags(1.0 / np.maximum(norm, 1e-12)) @ Xw


def trait_profile(task, A=None):
    """Cosine between a gene's trait vector and the mean trait vector of the disease's seed genes."""
    P = _profiles(task.X)
    C = np.asarray(P.T @ task.S)
    C[task.dcols, np.arange(len(task.dcols))] = 0          # the disease's own column says nothing about candidates
    C /= np.maximum(np.linalg.norm(C, axis=0, keepdims=True), 1e-12)
    return np.asarray(P @ C)


def neighbour_profile(task, A):
    """Trait-profile score averaged over a gene's STRING partners: do my interactors look like disease genes?"""
    return diags(1.0 / np.maximum(degree_of(A), 1)) @ (A @ trait_profile(task))


def ease(task, A=None, lam=None):
    """EASE (Steck 2019) over traits, computed by the solver the app ships (src/utils/discovery.py)."""
    from src.utils.discovery import EASE_LAMBDA, ease_weights
    return np.asarray(task.X @ ease_weights(task.X, task.dcols, lam=EASE_LAMBDA if lam is None else lam))


def study_matrix(task):
    """task.X with every pair weighted as the app weights it: by the number of visible studies that reported it."""
    from src.utils.discovery import study_weight
    a, n_traits = task.assoc, task.X.shape[1]
    pair = a.gene.astype(np.int64) * n_traits + a.trait
    reports = np.unique(pair * (int(a.pmid.max()) + 1) + a.pmid) // (int(a.pmid.max()) + 1)   # one entry per pair and study
    pairs, studies = np.unique(reports, return_counts=True)
    weight = np.array([0.0] + [study_weight(n) for n in range(1, studies.max() + 1)])[studies]
    W = csr_matrix((weight, (pairs // n_traits, pairs % n_traits)), shape=task.X.shape)
    assert W.nnz == task.X.nnz and (W.astype(bool) != task.X.astype(bool)).nnz == 0, "weights must cover exactly the visible pairs"
    return W


def ease_shipped(task, A=None):
    """The trait model as the app computes it: study-count weights, ridge strength and solver of src/utils/discovery.py."""
    from src.utils.discovery import EASE_LAMBDA_WEIGHTED, ease_weights
    W = study_matrix(task)
    return np.asarray(W @ ease_weights(W, task.dcols, lam=EASE_LAMBDA_WEIGHTED))


def app_order(trait_scores):
    """The primary key predict_gene_disease_links sorts by: the trait score rounded to six decimals.

    Ties are then decided by STRING enrichment (pass it to evaluate() as `secondary`).
    """
    return np.round(trait_scores, 6)


def ease_dense(task, A=None, lam=100.0):
    """Reference implementation with the explicit traits x traits inverse (about 3 GB for 14K traits)."""
    X = task.X
    G = np.asarray((X.T @ X).todense())
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = -P[:, task.dcols] / P[task.dcols, task.dcols][None, :]
    B[task.dcols, np.arange(len(task.dcols))] = 0.0
    return np.asarray(X @ B)


def trait_count(task, A=None):
    """Popularity baseline: genes with more GWAS traits first, the same order for every disease."""
    return np.repeat(np.asarray(task.X.sum(1)), task.S.shape[1], axis=1)


def item_knn(task, A=None, shrink=10.0):
    """Trait-trait cosine with shrinkage, summed over the gene's traits (classic item-based CF)."""
    X = task.X
    size = np.asarray(X.sum(0)).ravel()
    co = np.asarray((X.T @ X[:, task.dcols]).todense())
    sim = co / (np.sqrt(size[:, None] * size[task.dcols][None, :]) + shrink)
    sim[task.dcols, np.arange(len(task.dcols))] = 0.0
    return np.asarray(X @ sim)


# ---- learned combination of the scores above -----------------------------------------------------------------

def _z(M, S):
    """Standardise each disease column over its candidates (non-seeds)."""
    cand = S == 0
    cnt = cand.sum(0)
    mu = (M * cand).sum(0) / cnt
    sd = np.sqrt((((M - mu) ** 2) * cand).sum(0) / cnt)
    return (M - mu) / np.maximum(sd, 1e-12)


def features(task, A, scores):
    """Stack per-(gene, disease) features. `scores` maps name -> genes x diseases matrix."""
    n, D = task.S.shape
    cols = {f"z_{k}": _z(v, task.S) for k, v in scores.items()}
    cols["log_degree"] = np.repeat(np.log1p(degree_of(A))[:, None], D, 1)
    cols["log_traits"] = np.repeat(np.log1p(np.asarray(task.X.sum(1)).ravel())[:, None], D, 1)
    cols["log_seeds"] = np.repeat(np.log(np.maximum(task.S.sum(0), 1))[None, :], n, 0)
    names = list(cols)
    return np.stack([cols[k] for k in names], axis=-1).astype(np.float32), names


def training_rows(task, F, neg_per_pos=30, seed=0):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for j in range(task.S.shape[1]):
        pos = np.flatnonzero(task.H[:, j])
        ok = (task.S[:, j] == 0) & (task.H[:, j] == 0)
        if task.exclude is not None:
            ok &= ~task.exclude[:, j]
        neg = rng.choice(np.flatnonzero(ok), size=min(int(ok.sum()), neg_per_pos * len(pos)), replace=False)
        rows.append(F[np.r_[pos, neg], j]); labels.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))])
    return np.concatenate(rows), np.concatenate(labels)


def fit_combiner(kind, Xtr, ytr):
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          random_state=0).fit(Xtr, ytr)


def apply_combiner(model, F):
    n, D, k = F.shape
    if hasattr(model, "coef_"):
        return (F.reshape(-1, k) @ model.coef_[0]).reshape(n, D)
    return model.predict_proba(F.reshape(-1, k))[:, 1].reshape(n, D)
