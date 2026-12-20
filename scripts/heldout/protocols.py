"""Held-out protocols. Each returns a Task: what a method may see (X, S) and what it is scored on (H)."""
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.sparse import csr_matrix

WINDOW = 1_000_000


@dataclass
class Task:
    name: str
    X: csr_matrix                 # gene x trait, everything a method may use
    dcols: np.ndarray             # trait columns that are evaluated
    S: np.ndarray                 # genes x diseases, 1 = seed (known to the method)
    H: np.ndarray                 # genes x diseases, 1 = hidden positive
    exclude: Optional[np.ndarray] = None   # genes x diseases, True = neither candidate nor positive
    Xweak: Optional[csr_matrix] = None     # gene x trait, sub-threshold associations a method may also use
    assoc: Optional[object] = field(default=None, repr=False)   # the Associations rows behind X (strength, dates)
    inner: Optional[Callable] = field(default=None, repr=False)  # () -> Task built only from X, for fitting combiners


class Loci:
    """Gene positions, used to group genes into loci and to find genes near a seed."""

    def __init__(self, node_list, pos):
        self.n = len(node_list)
        self.chrom = np.array([pos[g][0] if g in pos else "" for g in node_list])
        self.bp = np.array([pos[g][1] if g in pos else -1 for g in node_list], dtype=np.int64)
        self.by_chrom = {}
        for c in set(self.chrom) - {""}:
            idx = np.flatnonzero(self.chrom == c)
            self.by_chrom[c] = idx[np.argsort(self.bp[idx])]

    def groups(self, genes: np.ndarray) -> list:
        """Chain genes into loci: same chromosome, consecutive genes at most WINDOW apart. Unplaced genes stay alone."""
        placed = [g for g in genes if self.bp[g] >= 0]
        out, last = [], None
        for g in sorted(placed, key=lambda g: (self.chrom[g], self.bp[g])):
            if last is not None and self.chrom[last] == self.chrom[g] and self.bp[g] - self.bp[last] <= WINDOW:
                out[-1].append(g)
            else:
                out.append([g])
            last = g
        return out + [[g] for g in genes if self.bp[g] < 0]

    def near(self, S: np.ndarray) -> np.ndarray:
        """genes x diseases: True where a seed of that disease lies within WINDOW of the gene (seeds included)."""
        out = np.zeros(S.shape, dtype=bool)
        for idx in self.by_chrom.values():
            bp = self.bp[idx]
            lo, hi = np.searchsorted(bp, bp - WINDOW, "left"), np.searchsorted(bp, bp + WINDOW, "right")
            csum = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S[idx], axis=0)])
            out[idx] = (csum[hi] - csum[lo]) > 0
        return out


def _diseases(X, categories, min_genes):
    size = np.asarray(X.sum(0)).ravel()
    return np.flatnonzero((np.array(categories) == "disease") & (size >= min_genes))


def _hide(X, dcols, loci, kind, seed, frac):
    rng = np.random.default_rng(seed)
    Xd = np.asarray(X[:, dcols].todense())
    H = np.zeros_like(Xd)
    for j in range(len(dcols)):
        genes = np.flatnonzero(Xd[:, j])
        if kind == "random":
            hid = rng.choice(genes, size=max(1, int(round(frac * len(genes)))), replace=False)
        else:
            groups, hid = loci.groups(genes), []
            for i in rng.permutation(len(groups)):
                if len(hid) >= frac * len(genes):
                    break
                hid += groups[i]
        H[hid, j] = 1.0
    return Xd, H


def _without(X, dcols, H):
    X = X.tolil()
    g, j = np.nonzero(H)
    X[g, dcols[j]] = 0
    X = X.tocsr(); X.eliminate_zeros()
    return X


def split_task(X, categories, loci, kind, seed, frac=0.2, min_genes=10, name=None, assoc=None) -> Task:
    """Hide `frac` of each disease's genes: single genes (kind='random') or whole loci (kind='locus').

    `assoc` (optional) are the rows behind X; the task then carries the rows of the pairs that stay visible,
    so that methods can count the studies behind each visible pair.
    """
    dcols = _diseases(X, categories, min_genes)
    Xd, H = _hide(X, dcols, loci, kind, seed, frac)
    Xtr = _without(X, dcols, H)
    visible = None if assoc is None else assoc.subset(np.asarray(Xtr[np.array(assoc.gene), np.array(assoc.trait)]).ravel() > 0)
    return Task(name or f"{kind} split", Xtr, dcols, Xd - H, H, assoc=visible,
                inner=lambda: split_task(Xtr, categories, loci, kind, seed + 1000, frac, min_genes, name="inner", assoc=visible))


def study_task(assoc, loci, seed, frac=0.2, min_genes=10, weak=None) -> Task:
    """Locus split that also hides everything else the same studies reported for the hidden gene.

    A paper that finds a locus for a disease usually reports it for several closely related labels as well; those
    rows are the same evidence as the hidden pair, so they are removed from the inputs too.
    """
    X = assoc.matrix()
    dcols = _diseases(X, assoc.categories, min_genes)
    Xd, H = _hide(X, dcols, loci, "locus", seed, frac)
    col_of = {t: j for j, t in enumerate(dcols)}
    hidden = {(g, dcols[j]) for g, j in zip(*np.nonzero(H))}
    tainted = {(g, p) for g, t, p in zip(assoc.gene, assoc.trait, assoc.pmid) if (g, t) in hidden}
    keep = np.array([(g, p) not in tainted for g, p in zip(assoc.gene, assoc.pmid)])
    Xtr = assoc.matrix(keep)
    S = np.asarray(Xtr[:, dcols].todense())
    task = Task("locus split, study-aware", Xtr, dcols, S, H, exclude=(Xd > 0) & (S == 0) & (H == 0), assoc=assoc.subset(keep))
    if weak is None:
        task.inner = lambda: split_task(Xtr, assoc.categories, loci, "locus", seed + 1000, frac, min_genes, name="inner",
                                        assoc=task.assoc)
        return task
    # sub-threshold rows from the same studies are the same evidence, so they go too
    weak_kept = weak.subset(np.array([(g, p) not in tainted for g, p in zip(weak.gene, weak.pmid)]))
    task.Xweak = weak_kept.matrix()

    def inner():   # study-aware as well: a plain locus split would leave the hidden pair's own sub-threshold rows in
        t = study_task(task.assoc, loci, seed + 1000, frac, min_genes, weak=weak_kept)
        t.name, t.inner = "inner", None
        return t
    task.inner = inner
    return task


def time_task(assoc, loci, cutoff, min_genes=10, min_new=3, new_loci_only=False, inner_gap=2.0, weak=None) -> Task:
    """Inputs: associations published before `cutoff`. Positives: disease genes first reported afterwards.

    With `new_loci_only`, every gene within WINDOW of a seed is left out, as a candidate and as a positive: which
    genes compete is then decided by the inputs alone, not by which of them turn out to be positives.
    A pair with an undated report and no dated one before the cutoff has no known side of the cutoff; it is
    neither an input nor a positive nor a candidate.
    """
    dated = np.isfinite(assoc.date)
    before = dated & (assoc.date < cutoff)
    Xtr = assoc.matrix(before)
    dcols = _diseases(Xtr, assoc.categories, min_genes)
    S = np.asarray(Xtr[:, dcols].todense())
    H = np.asarray(assoc.matrix(dated)[:, dcols].todense()) - S
    exclude = None
    if not dated.all():
        exclude = (np.asarray(assoc.matrix(~dated)[:, dcols].todense()) > 0) & (S == 0)
        H = H * ~exclude
    if new_loci_only:
        near = loci.near(S)
        exclude = near if exclude is None else exclude | near
        H = H * ~near
    keep = H.sum(0) >= min_new
    task = Task(f"time split {cutoff:g}" + (", new loci only" if new_loci_only else ""), Xtr, dcols[keep], S[:, keep], H[:, keep],
                exclude=None if exclude is None else exclude[:, keep],
                Xweak=None if weak is None else weak.matrix(weak.date < cutoff), assoc=assoc.subset(before))

    def inner():
        past = assoc.subset(assoc.date < cutoff)
        t = time_task(past, loci, cutoff - inner_gap, min_genes, min_new, new_loci_only,
                      weak=None if weak is None else weak.subset(weak.date < cutoff))
        t.inner = None
        return t
    task.inner = inner
    return task
