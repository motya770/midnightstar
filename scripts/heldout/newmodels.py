"""Candidate improvements over the shipped EASE ranking. Each returns a genes x diseases score matrix.

Classical: association strength, sub-threshold hits, traits of physically neighbouring genes, a three-step
walk (P3 / RP3beta). Deep: a denoising autoencoder (Mult-DAE, Liang et al. 2018) and a masked-trait set
transformer. experiments.py tunes and scores them.
"""
import numpy as np
from scipy.sparse import csr_matrix, diags, hstack


# ---- ridge item-item models with extra input blocks ------------------------------------------------------------

def ridge_columns(X, cols, lam=100.0, tol=1e-7, max_iter=300):
    """Columns `cols` of (X'X + lam I)^-1 by Jacobi-preconditioned conjugate gradient (as in src/utils/discovery)."""
    cols = np.asarray(cols, dtype=np.int64)
    X = X.tocsr(); Xt = X.T.tocsr()
    m, k = X.shape[1], len(cols)
    diag = np.asarray(X.multiply(X).sum(axis=0)).ravel() + lam
    R = np.zeros((m, k)); R[cols, np.arange(k)] = 1.0
    P = np.zeros((m, k)); Z = R / diag[:, None]; Q = Z.copy(); rz = (R * Z).sum(axis=0)
    for _ in range(max_iter):
        AQ = Xt @ (X @ Q) + lam * Q
        alpha = rz / np.maximum((Q * AQ).sum(axis=0), 1e-300)
        P += alpha * Q; R -= alpha * AQ
        if np.abs(R).max() < tol:
            break
        Z = R / diag[:, None]; rz_new = (R * Z).sum(axis=0)
        Q = Z + (rz_new / np.maximum(rz, 1e-300)) * Q; rz = rz_new
    return P


def ease_blocks(task, extra=(), forbid_own=(), lam=100.0, base=None, tol=1e-7):
    """EASE over [X | extra blocks]: each disease is regressed on every column of every block.

    `extra` are gene x trait matrices with the same trait numbering as task.X (scale one to change how strongly
    it is shrunk); `base` replaces task.X, e.g. with a strength-weighted copy. For blocks listed in `forbid_own`
    (indices into `extra`) the disease's own column in that block gets a zero weight too, like its column in X.
    With F = the forbidden columns of disease j, the ridge solution is b = -P[:, F] inv(P[F, F]) e_j, zero on F.
    """
    blocks = [task.X if base is None else base, *extra]
    Xe = hstack(blocks).tocsr()
    m, D = task.X.shape[1], len(task.dcols)
    groups = [task.dcols] + [task.dcols + m * (1 + b) for b in forbid_own]
    P = [ridge_columns(Xe, g, lam, tol) for g in groups]     # each: columns x D
    B = np.zeros((Xe.shape[1], D))
    for j in range(D):
        F = [g[j] for g in groups]
        PF = np.column_stack([p[:, j] for p in P])            # columns x |F|
        coef = np.linalg.solve(PF[F, :], np.eye(len(F))[:, 0])
        b = -PF @ coef
        b[F] = 0.0
        B[:, j] = b
    return np.asarray(Xe @ B)


def strength_matrix(assoc, kind="pvalue", floor=0.5, cap=30.0):
    """Gene x trait matrix with entries in [floor, 1] instead of 1.

    kind="pvalue": grows with the pair's best -log10 p (floor at 5e-8, 1 from p = 10^-cap on).
    kind="studies": grows with the number of studies that reported the pair (floor for one, 1 from four on).
    """
    n_traits = len(assoc.traits)
    key = assoc.gene.astype(np.int64) * n_traits + assoc.trait
    order = np.argsort(key, kind="stable")
    uniq, start, count = np.unique(key[order], return_index=True, return_counts=True)
    if kind == "pvalue":
        best = np.maximum.reduceat(assoc.mlog[order], start)
        frac = np.clip((best - 7.3) / (cap - 7.3), 0, 1)
    else:
        frac = np.clip(np.log2(count) / 2, 0, 1)
    return csr_matrix((floor + (1 - floor) * frac, (uniq // n_traits, uniq % n_traits)), shape=(assoc.n_genes, n_traits))


def position_neighbours(loci, window=250_000):
    """Gene x gene: 1 where two different genes start within `window` bp of each other."""
    rows, cols = [], []
    for idx in loci.by_chrom.values():
        bp = loci.bp[idx]
        lo, hi = np.searchsorted(bp, bp - window, "left"), np.searchsorted(bp, bp + window, "right")
        for i in range(len(idx)):
            for j in range(lo[i], hi[i]):
                if j != i:
                    rows.append(idx[i]); cols.append(idx[j])
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(loci.n, loci.n))


def neighbour_traits(W, X):
    """Gene x trait: 1 where a physically neighbouring gene has the trait."""
    M = (W @ X).tocsr()
    M.data[:] = 1.0
    return M


def neighbour_best(W, scores):
    """Genes x diseases: the best score among the genes within the window of each gene (0 where there is none)."""
    out = np.zeros_like(scores)
    for g in np.flatnonzero(np.diff(W.indptr)):
        out[g] = scores[W.indices[W.indptr[g]:W.indptr[g + 1]]].max(axis=0)
    return out


def three_step_walk(task, gene_exp=1.0, trait_exp=1.0, seed_exp=1.0):
    """Gene -> trait -> gene -> disease walk, as in P3 / RP3beta (Paudel et al. 2017), with tunable normalisation.

    score(g, d) = sum_t X[g,t] / deg(g)^gene_exp * 1 / deg(t)^trait_exp * sum_g' X[g',t] X[g',d] / deg(g')^seed_exp.
    All exponents 1 is the plain three-step random walk. RP3beta's own penalty divides by the popularity of the
    target item; here that is the disease, so it is constant within a ranking of genes and changes nothing, and
    the exponents that matter are the three above.
    """
    X = task.X
    gdeg = np.maximum(np.asarray(X.sum(1)).ravel(), 1)
    tdeg = np.maximum(np.asarray(X.sum(0)).ravel(), 1)
    W = np.asarray((X.T @ (diags(gdeg ** -seed_exp) @ X[:, task.dcols])).todense()) / tdeg[:, None] ** trait_exp
    W[task.dcols, np.arange(len(task.dcols))] = 0.0          # the disease's own column says nothing about candidates
    return np.asarray((diags(gdeg ** -gene_exp) @ X) @ W)


# ---- deep models ------------------------------------------------------------------------------------------------
#
# Both are trained to complete a gene's trait set and are read out for the disease columns. They return
# {(epoch, readout): scores}; readout "logit" is the raw output, "logp" the log-probability under the softmax
# (which divides a gene's mass over its traits). Which one ranks genes better is decided on the inner split.

def _targets(task, min_genes):
    """Traits a model is asked to predict: those with at least `min_genes` genes, plus the evaluated diseases."""
    size = np.asarray(task.X.sum(0)).ravel()
    keep = np.union1d(np.flatnonzero(size >= min_genes), task.dcols)
    out_pos = np.full(task.X.shape[1], -1)
    out_pos[keep] = np.arange(len(keep))
    return keep, out_pos


def mult_dae(task, extra=(), epochs=(40,), hidden=600, drop=0.5, lr=1e-3, weight_decay=0.0, batch=512, seed=0,
             min_genes=2, loss="multinomial"):
    """Denoising autoencoder (Mult-DAE, Liang et al. 2018): drop some of a gene's traits, reconstruct all of them.

    One tanh hidden layer; inputs are the L2-normalised rows of [X | extra], outputs the target traits of X.
    loss="multinomial" is the paper's softmax likelihood, "bce" an independent logistic loss per trait.
    """
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed)
    X = task.X.tocsr()
    keep, out_pos = _targets(task, min_genes)
    Xin = hstack([X, *extra]).tocsr()
    norm = np.sqrt(np.asarray(Xin.multiply(Xin).sum(1)).ravel())
    Xin = (diags(1.0 / np.maximum(norm, 1e-12)) @ Xin).tocsr()
    Y = X[:, keep].tocsr()
    train = np.flatnonzero(np.asarray(Y.sum(1)).ravel() > 0)
    enc, dec = nn.Linear(Xin.shape[1], hidden), nn.Linear(hidden, len(keep))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=lr, weight_decay=weight_decay)

    def forward(rows, training):
        xb = Xin[rows].tocoo()
        vals = torch.from_numpy(xb.data.astype(np.float32))
        if training:
            vals = vals * (torch.rand(vals.shape) > drop) / (1 - drop)
        sp = torch.sparse_coo_tensor(np.vstack([xb.row, xb.col]), vals, xb.shape, check_invariants=False)
        return dec(torch.tanh(torch.sparse.mm(sp, enc.weight.T) + enc.bias))

    out, rng = {}, np.random.default_rng(seed)
    dpos = out_pos[task.dcols]
    for epoch in range(1, max(epochs) + 1):
        perm = rng.permutation(train)
        for s in range(0, len(perm), batch):
            rows = np.sort(perm[s:s + batch])
            target = torch.from_numpy(Y[rows].toarray().astype(np.float32))
            logits = forward(rows, True)
            if loss == "multinomial":
                value = -(F.log_softmax(logits, dim=1) * target).sum(1).mean()
            else:
                value = F.binary_cross_entropy_with_logits(logits, target, reduction="sum") / len(rows)
            opt.zero_grad(); value.backward(); opt.step()
        if epoch in epochs:
            raw, logp = [], []
            with torch.no_grad():
                for s in range(0, X.shape[0], 2048):
                    logits = forward(np.arange(s, min(s + 2048, X.shape[0])), False)
                    raw.append(logits[:, dpos].numpy()); logp.append(F.log_softmax(logits, dim=1)[:, dpos].numpy())
            out[(epoch, "logit")], out[(epoch, "logp")] = np.vstack(raw), np.vstack(logp)
    return out


def set_transformer(task, epochs=(20,), dim=128, heads=4, layers=2, mask=0.3, max_tokens=96, lr=1e-3, batch=256,
                    seed=0, min_genes=2, loss="multinomial", dropout=0.1, infer_tokens=256):
    """Masked-trait modelling: a gene is a set of trait tokens; hide some and predict them from the rest.

    A standard pre-norm transformer encoder reads the kept tokens plus a [CLS] token. There are no positions, so
    the gene is a set, and no hand-built features: the only input is which traits the gene has. The [CLS] output
    goes through a linear layer to one score per target trait. loss="multinomial" is a softmax over the traits
    the model cannot see (the kept ones are removed from it); "bce" scores each unseen trait independently.
    At prediction time the gene's whole trait set is the input.
    """
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed)
    X = task.X.tocsr()
    n, m = X.shape
    keep, out_pos = _targets(task, min_genes)
    PAD, CLS = m, m + 1
    emb = nn.Embedding(m + 2, dim, padding_idx=PAD)
    layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=dropout, batch_first=True, norm_first=True)
    encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, len(keep)))
    params = [*emb.parameters(), *encoder.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    traits_of = [X.indices[X.indptr[i]:X.indptr[i + 1]] for i in range(n)]
    train = np.array([i for i in range(n) if (out_pos[traits_of[i]] >= 0).any()])
    rng = np.random.default_rng(seed)

    def encode(token_lists):
        L = max(len(t) for t in token_lists) + 1
        ids = np.full((len(token_lists), L), PAD); ids[:, 0] = CLS
        for r, t in enumerate(token_lists):
            ids[r, 1:1 + len(t)] = t
        ids = torch.from_numpy(ids)
        return head(encoder(emb(ids), src_key_padding_mask=ids == PAD)[:, 0])

    def set_mode(training):
        for mod in (emb, encoder, head):
            mod.train(training)

    def ban(token_lists):
        banned = np.zeros((len(token_lists), len(keep)), dtype=bool)
        for r, t in enumerate(token_lists):
            k = out_pos[t]; banned[r, k[k >= 0]] = True
        return torch.from_numpy(banned)

    out = {}
    dpos = out_pos[task.dcols]
    for epoch in range(1, max(epochs) + 1):
        set_mode(True)
        order = train[np.argsort([len(traits_of[i]) + rng.random() * 8 for i in train])]   # similar lengths together
        chunks = [order[s:s + batch] for s in range(0, len(order), batch)]
        for ci in rng.permutation(len(chunks)):
            kept, target = [], np.zeros((len(chunks[ci]), len(keep)), dtype=np.float32)
            for r, g in enumerate(chunks[ci]):
                t = traits_of[g]
                if len(t) > max_tokens:
                    full, t = t, rng.choice(t, max_tokens, replace=False)
                    if not (out_pos[t] >= 0).any():      # the sample must keep a trait the model can be asked for
                        t[0] = rng.choice(full[out_pos[full] >= 0])
                hide = rng.random(len(t)) < mask
                predictable = out_pos[t] >= 0
                if not (hide & predictable).any():
                    hide[rng.choice(np.flatnonzero(predictable))] = True
                kept.append(t[~hide])
                target[r, out_pos[t[hide & predictable]]] = 1.0
            banned, tgt = ban(kept), torch.from_numpy(target)
            logits = encode(kept)
            if loss == "multinomial":
                logp = F.log_softmax(logits.masked_fill(banned, -1e9), dim=1)
                value = -((logp * tgt).sum(1) / tgt.sum(1)).mean()
            else:
                value = (F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * ~banned).sum() / len(kept)
            opt.zero_grad(); value.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if epoch in epochs:
            set_mode(False)
            raw = np.zeros((n, len(task.dcols)), dtype=np.float32); logp = np.zeros_like(raw)
            sub = np.random.default_rng(0)
            tokens = [t if len(t) <= infer_tokens else np.sort(sub.choice(t, infer_tokens, replace=False)) for t in traits_of]
            order = np.argsort([len(t) for t in tokens])
            with torch.no_grad():
                for s in range(0, n, 512):
                    rows = order[s:s + 512]
                    logits = encode([tokens[g] for g in rows])
                    raw[rows] = logits[:, dpos].numpy()
                    logp[rows] = F.log_softmax(logits.masked_fill(ban([tokens[g] for g in rows]), -1e9), dim=1)[:, dpos].numpy()
            out[(epoch, "logit")], out[(epoch, "logp")] = raw, logp
    return out
