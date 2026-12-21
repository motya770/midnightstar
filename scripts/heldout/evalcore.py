import csv, io, math, zipfile
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom
from common import *


def adjacency(G, node_list, n2i):
    r, c = [], []
    for u, v in G.edges():
        if u != v:
            r += [n2i[u], n2i[v]]; c += [n2i[v], n2i[u]]
    n = len(node_list)
    return csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))

def indicator(split, diseases, n2i, which):
    M = np.zeros((len(n2i), len(diseases)))
    for j, d in enumerate(diseases):
        M[[n2i[g] for g in split[d][which]], j] = 1.0
    return M

def enrichment(A, S):
    """Same statistic as src.utils.discovery: -log10 hypergeom sf(k-1; N genes, K seeds, degree)."""
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    K = S.sum(0)
    cnt = A @ S
    E = np.zeros_like(cnt)
    i, j = np.nonzero(cnt)
    E[i, j] = -hypergeom.logsf(cnt[i, j] - 1, n, K[j], deg[i]) / math.log(10)
    return np.minimum(np.nan_to_num(E, nan=0.0, posinf=300.0), 300.0), cnt, deg

def rwr(A, S, restart=0.5, iters=60):
    deg = np.asarray(A.sum(1)).ravel()
    W = A @ csr_matrix((1.0 / np.maximum(deg, 1), (range(len(deg)), range(len(deg)))), shape=A.shape)  # column-stochastic
    P0 = S / S.sum(0, keepdims=True)
    P = P0.copy()
    for _ in range(iters):
        P = (1 - restart) * (W @ P) + restart * P0
    return P

def centroid_scores(z, S, mode):
    zn = z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-12)
    if mode == "cos":      # the readout the commit replaced
        C = zn.T @ S / S.sum(0, keepdims=True)
        C /= np.linalg.norm(C, axis=0, keepdims=True).clip(1e-12)
        return zn @ C
    if mode == "dot":      # the model's own decoder: mean link logit to the seed genes
        return z @ (z.T @ S / S.sum(0, keepdims=True))
    raise ValueError(mode)

def evaluate(primary, S, H, secondary=None, k=50, rng_seed=1, exclude=None):
    """Per-disease ranking metrics over candidates (= genes that are not seeds and not excluded)."""
    rng = np.random.default_rng(rng_seed)
    n, D = S.shape
    out = {"recall": [], "hits": [], "mrr": [], "auc": [], "rank_hidden": []}
    for j in range(D):
        ok = S[:, j] == 0
        if exclude is not None:
            ok &= ~exclude[:, j]
        cand = np.flatnonzero(ok)
        sec = secondary[cand, j] if secondary is not None else rng.random(cand.size)
        order = cand[np.lexsort((-sec, -primary[cand, j]))]
        rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(1, order.size + 1)
        hid = np.flatnonzero(H[:, j])
        r = rank[hid]
        out["recall"].append((r <= k).mean()); out["hits"].append((r <= k).sum())
        out["mrr"].append(1.0 / r.min())
        m, N = len(r), order.size
        out["auc"].append(1 - (r.sum() - m * (m + 1) / 2) / (m * (N - m)))
        out["rank_hidden"].append(r)
    return {k_: (np.array(v) if k_ != "rank_hidden" else v) for k_, v in out.items()}

def gene_positions(node_list):
    pos = {}
    with zipfile.ZipFile(f"{RAW}/proteinatlas.tsv.zip") as zf:
        name = [x for x in zf.namelist() if x.endswith(".tsv")][0]
        for row in csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8"), delimiter="\t"):
            try:
                pos[row["Gene"]] = (row["Chromosome"], int(row["Position"].split("-")[0]))
            except (ValueError, KeyError):
                pass
    return pos

def near_seed(split, diseases, pos, window=1_000_000):
    """For every hidden gene: does a seed of the same disease lie within `window` bp on the same chromosome?"""
    flags = []
    for d in diseases:
        seeds, hid = split[d]
        by_chr = {}
        for g in seeds:
            if g in pos:
                by_chr.setdefault(pos[g][0], []).append(pos[g][1])
        f = []
        for g in sorted(hid):  # same order as np.flatnonzero over sorted node_list
            if g not in pos:
                f.append(np.nan); continue
            c, p = pos[g]
            f.append(float(any(abs(p - q) <= window for q in by_chr.get(c, []))))
        flags.append(np.array(f))
    return flags

def locus_split(index, diseases, pos, seed=0, frac=0.2, gap=1_000_000):
    """Hide whole loci: a disease's genes are chained into loci (same chromosome, neighbours <= gap apart)."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in diseases:
        genes = sorted(index[d]["genes"])
        located = sorted((pos[g][0], pos[g][1], g) for g in genes if g in pos)
        loci, last = [], None
        for c, p, g in located:
            if last and last[0] == c and p - last[1] <= gap:
                loci[-1].append(g)
            else:
                loci.append([g])
            last = (c, p)
        loci += [[g] for g in genes if g not in pos]
        target = frac * len(genes)
        hid = []
        for i in rng.permutation(len(loci)):
            if len(hid) >= target:
                break
            hid += loci[i]
        hid = set(hid)
        out[d] = ([g for g in genes if g not in hid], [g for g in genes if g in hid])
    return out

def summarize(name, res, base=None):
    s = f"{name:<44} recall@50 {100*res['recall'].mean():5.2f}%  hits@50 {res['hits'].mean():5.2f}  MRR {res['mrr'].mean():.3f}  AUROC {res['auc'].mean():.3f}"
    if base is not None:
        diff = res["recall"] - base["recall"]
        rng = np.random.default_rng(0)
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        s += f"   Δrecall vs enrichment {100*diff.mean():+5.2f} [{100*np.percentile(bs,2.5):+.2f}, {100*np.percentile(bs,97.5):+.2f}]"
    return s
