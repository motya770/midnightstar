"""Gene features for a PoPS-style model (Weeks et al. 2023): rank genes for a disease by a ridge regression of
its known genes on what is known about every gene, instead of on the other traits of the gene.

Blocks (each gene x features, rows in node_list order, a gene without data gets zeros):

    gtex         GTEx v8 median expression in 54 tissues: log2(1 + TPM), and the same centred per gene
                 (which tissues the gene prefers), from the app's database
    hpa          Human Protein Atlas: subcellular location, tissue specificity class, expression cluster and
                 protein class as indicators. Classes that restate disease knowledge are left out.
    constraint   gnomAD constraint (observed/expected for loss-of-function, missense, synonymous), Open Targets
    string_notm  256 dimensions of the STRING network without its text-mining channel (score >= 0.4)
    string       256 dimensions of the STRING network used by the app (combined score >= 0.8, text mining included)
    go           GO terms and Reactome pathways (Open Targets target table), 800 dimensions
    literature   Open Targets literature embedding of the gene, 100 dimensions. Trained on papers up to the
                 2026 release, GWAS papers included, so on a time split it has seen the answers.

AlphaFold-family blocks (`alphafold_blocks`, data fetched by fetch_alphafold.py):

    alphamissense  AlphaMissense mean pathogenicity of the gene's canonical transcript (how tolerant the protein
                   is predicted to be of missense changes). Licensed CC BY-NC-SA 4.0: non-commercial.
    af_structure   AlphaFold Database v6 model of the protein: mean pLDDT, the shares of residues in the four
                   confidence bands, longest low-confidence stretch, number of confident segments, length.
                   The first six are what the app's `alphafold` table holds.
    af_complexes   128 dimensions of the network of predicted human heterodimers in the AlphaFold Database
                   (interface score ipSAE >= 0.3, weighted by it)

CellGemma blocks (`cellgemma_blocks`): the gene vectors of Google DeepMind's single-cell model, extracted from the
released weights (google/cellgemma-e4b, Apache 2.0) into $MS_EVAL_DIR/raw/cellgemma/:

    cg_tok_K     K principal components of the input token embedding of each gene (2,560 dimensions)
    cg_layer_K   K principal components of the per-layer embeddings (42 layers x 256, each layer scaled to the
                 same total variance)

A feature set is a list of blocks. Each block is standardised per column and scaled to the same total variance,
so a block with many columns does not outweigh a small one. `Basis` holds the singular value decomposition of a
feature set, which makes the ridge fit for every disease and every penalty a matrix product.
"""
import os, pickle, sqlite3

import numpy as np
from scipy.sparse import csr_matrix, diags

from common import DATA, RAW

OT = os.path.join(RAW, "opentargets_26.12")
CACHE = os.path.join(DATA, "experiments", "features")
# HPA protein classes that are themselves lists of known disease genes or drug targets
KNOWLEDGE_CLASSES = ("Disease related genes", "Human disease related genes", "Cancer-related genes", "Potential drug targets",
                     "FDA approved drug targets", "Candidate cardiovascular disease genes", "Biomarker genes")


def _db():
    return sqlite3.connect(os.path.join(DATA, "datasets.db"))


def _standardise(F):
    F = np.asarray(F, dtype=np.float64)
    F = (F - F.mean(0)) / np.maximum(F.std(0), 1e-12)
    return F[:, F.std(0) > 0]


def gtex(node_list):
    n2i = {g: i for i, g in enumerate(node_list)}
    rows = _db().execute("select gene_symbol, tissue, median_tpm from gtex").fetchall()
    tissues = sorted({t for _, t, _ in rows})
    t2i = {t: j for j, t in enumerate(tissues)}
    E = np.zeros((len(node_list), len(tissues)))
    for g, t, v in rows:                       # a symbol listed under several Ensembl ids keeps its highest value
        i = n2i.get(g)
        if i is not None and v is not None:
            E[i, t2i[t]] = max(E[i, t2i[t]], v)
    L = np.log2(1 + E)
    have = (E.sum(1) > 0).astype(float)[:, None]
    rel = (L - L.mean(1, keepdims=True)) * have
    return np.hstack([L, rel, L.mean(1, keepdims=True), L.max(1, keepdims=True), have])


def hpa(node_list, min_genes=20):
    n2i = {g: i for i, g in enumerate(node_list)}
    cols, r, c = {}, [], []
    q = "select gene, subcellular_location, rna_tissue_specificity, tissue_expression_cluster, protein_class from hpa"
    for gene, loc, spec, cluster, cls in _db().execute(q):
        i = n2i.get(gene)
        if i is None:
            continue
        labels = [f"loc:{x.strip()}" for x in (loc or "").split(",") if x.strip()]
        labels += [f"spec:{spec}"] if spec else []
        labels += [f"cluster:{cluster.split(':')[0]}"] if cluster else []
        labels += [f"class:{x.strip()}" for x in (cls or "").split(",") if x.strip() and x.strip() not in KNOWLEDGE_CLASSES]
        for lab in set(labels):
            r.append(i); c.append(cols.setdefault(lab, len(cols)))
    M = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(node_list), len(cols))).toarray()
    return M[:, M.sum(0) >= min_genes]


def _targets(columns):
    import pandas as pd
    t = pd.read_parquet(os.path.join(OT, "target.parquet"), columns=["id", "approvedSymbol", "biotype", *columns])
    return t[t.biotype == "protein_coding"]


def constraint(node_list):
    n2i = {g: i for i, g in enumerate(node_list)}
    F = np.zeros((len(node_list), 7))
    for sym, cons in _targets(["constraint"])[["approvedSymbol", "constraint"]].itertuples(index=False):
        i = n2i.get(sym)
        if i is None or cons is None or len(cons) == 0:
            continue
        by = {c["constraintType"]: c for c in cons}
        vals = [by.get(k, {}).get("oe") for k in ("lof", "mis", "syn")] + [by.get("lof", {}).get("oeUpper"), by.get("lof", {}).get("score"),
                                                                        by.get("mis", {}).get("score")]
        F[i, :6] = [0.0 if v is None or not np.isfinite(v) else v for v in vals]
        F[i, 6] = 1.0
    return F


def _svd_embedding(A, k, seed=0):
    """k dimensions of a symmetric weighted network: left singular vectors of D^-1/2 A D^-1/2, scaled by sqrt(s)."""
    from sklearn.utils.extmath import randomized_svd
    d = np.asarray(A.sum(1)).ravel()
    Dm = diags(1.0 / np.sqrt(np.maximum(d, 1e-12)))
    U, s, _ = randomized_svd(Dm @ A @ Dm, n_components=k, n_iter=6, random_state=seed)
    return U * np.sqrt(s)


def notm_adjacency(node_list, min_score=0.4):
    """STRING without text mining: the other six channels combined as 1 - prod(1 - s), edges with at least min_score."""
    n2i = {g: i for i, g in enumerate(node_list)}
    db = _db()
    prot = {p: n2i[g] for p, g, _ in db.execute("select * from string_aliases") if g in n2i}
    expr = "1 - " + "*".join(f"(1 - {c}/1000.0)" for c in ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database_score"))
    r, c, w = [], [], []
    for p1, p2, s in db.execute(f"select protein1, protein2, {expr} as s from string where s >= ?", (min_score,)):
        i, j = prot.get(p1), prot.get(p2)
        if i is not None and j is not None and i != j:
            r.append(i); c.append(j); w.append(s)
    A = csr_matrix((w, (r, c)), shape=(len(node_list),) * 2)
    return A.maximum(A.T)


def string_notm(node_list, k=256):
    A = notm_adjacency(node_list)
    return _svd_embedding(A, k), {"edges": int(A.nnz // 2), "genes_with_edges": int((A.getnnz(1) > 0).sum())}


def string_combined(A, k=256):
    return _svd_embedding(A, k)


def go_reactome(node_list, k=800, min_genes=5, max_frac=0.2):
    from sklearn.utils.extmath import randomized_svd
    n2i = {g: i for i, g in enumerate(node_list)}
    cols, r, c = {}, [], []
    for sym, go, pw in _targets(["go", "pathways"])[["approvedSymbol", "go", "pathways"]].itertuples(index=False):
        i = n2i.get(sym)
        if i is None:
            continue
        terms = {x["id"] for x in (go if go is not None else [])} | {x["pathwayId"] for x in (pw if pw is not None else [])}
        for t in terms:
            r.append(i); c.append(cols.setdefault(t, len(cols)))
    M = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(node_list), len(cols)))
    size = np.asarray(M.sum(0)).ravel()
    M = M[:, (size >= min_genes) & (size <= max_frac * len(node_list))]
    idf = np.log(len(node_list) / np.asarray(M.sum(0)).ravel())
    Mw = M @ diags(idf)
    Mw = diags(1.0 / np.maximum(np.sqrt(np.asarray(Mw.multiply(Mw).sum(1)).ravel()), 1e-12)) @ Mw
    U, s, _ = randomized_svd(Mw, n_components=k, n_iter=5, random_state=0)
    return U * s, {"terms": int(M.shape[1]), "genes_with_terms": int((M.getnnz(1) > 0).sum())}


def literature(node_list):
    import pandas as pd
    n2i = {g: i for i, g in enumerate(node_list)}
    sym = dict(_targets([])[["id", "approvedSymbol"]].itertuples(index=False))
    v = pd.read_parquet(os.path.join(OT, "literature_vector.parquet"))
    v = v[v.category == "target"]
    F = np.zeros((len(node_list), len(v.vector.iloc[0])))
    for word, vec in v[["word", "vector"]].itertuples(index=False):
        i = n2i.get(sym.get(word))
        if i is not None:
            F[i] = np.asarray(vec) / max(np.linalg.norm(vec), 1e-12)
    return F


def blocks(node_list, A):
    """All blocks, built once and cached. Returns ({name: standardised matrix}, notes)."""
    path = os.path.join(CACHE, "blocks.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    os.makedirs(CACHE, exist_ok=True)
    notes, raw = {}, {}
    raw["gtex"], raw["hpa"], raw["constraint"] = gtex(node_list), hpa(node_list), constraint(node_list)
    raw["string_notm"], notes["string_notm"] = string_notm(node_list)
    raw["string"] = string_combined(A)
    raw["go"], notes["go"] = go_reactome(node_list)
    raw["literature"] = literature(node_list)
    out = {}
    for name, F in raw.items():
        Z = _standardise(F)
        out[name] = (Z / np.sqrt((Z ** 2).sum() / len(node_list))).astype(np.float32)     # mean squared row norm 1
        notes.setdefault(name, {}).update(columns=int(Z.shape[1]), genes_with_data=int((np.abs(F).sum(1) > 0).sum()))
    pickle.dump((out, notes), open(path, "wb"))
    return out, notes


# ---- AlphaFold family -----------------------------------------------------------------------------------------

AM_DIR, GENCODE_DIR = os.path.join(RAW, "alphamissense"), os.path.join(RAW, "gencode_v32")
PLDDT_DIR, COMPLEX_DIR = os.path.join(RAW, "afdb_plddt"), os.path.join(RAW, "afdb_complexes")


_memo = {}


def _protein_to_symbol():
    """UniProt accession -> gene symbol, reviewed entries first (Open Targets target table)."""
    if "p2s" in _memo:
        return _memo["p2s"]
    out = _memo.setdefault("p2s", {})
    for source in ("uniprot_trembl", "uniprot_swissprot"):          # reviewed accessions overwrite unreviewed ones
        for sym, ids in _targets(["proteinIds"])[["approvedSymbol", "proteinIds"]].itertuples(index=False):
            for p in (ids if ids is not None else []):
                if p["source"] == source:
                    out[p["id"]] = sym
    return out


def _with_indicator(vals, n):
    """{gene index: feature vector} -> matrix with missing genes at the column mean, plus a has-data column."""
    idx = np.array(sorted(vals))
    V = np.array([vals[i] for i in idx], dtype=np.float64)
    F = np.tile(V.mean(0), (n, 1))
    F[idx] = V
    has = np.zeros((n, 1)); has[idx] = 1.0
    return np.hstack([F, has])


def alphamissense(node_list):
    import pandas as pd
    n2i = {g: i for i, g in enumerate(node_list)}
    am = pd.read_csv(os.path.join(AM_DIR, "AlphaMissense_gene_hg38.tsv.gz"), sep="\t", comment="#")
    g = pd.read_csv(os.path.join(GENCODE_DIR, "gencode.v32.metadata.HGNC.gz"), sep="\t", header=None)
    t2g = dict(zip(g[0].str.split(".").str[0], g[1]))
    vals = {}
    for tid, v in am.itertuples(index=False):
        i = n2i.get(t2g.get(tid.split(".")[0]))
        if i is not None:
            vals[i] = [max(v, vals.get(i, [0.0])[0])]
    return _with_indicator(vals, len(node_list))


def af_structure(node_list):
    """Per-gene summaries of the AlphaFold DB model; a protein predicted in fragments is averaged over its residues."""
    import pandas as pd
    n2i, p2s = {g: i for i, g in enumerate(node_list)}, _protein_to_symbol()
    t = pd.read_csv(os.path.join(PLDDT_DIR, "plddt_summary.tsv"), sep="\t")
    t["acc"] = t.file.str.split("/").str[-1].str.split("-").str[1]
    cols = ["mean_plddt", "frac_very_high", "frac_confident", "frac_low", "frac_very_low", "longest_low_run_frac"]
    vals, length = {}, {}
    for acc, grp in t.groupby("acc"):
        i = n2i.get(p2s.get(acc))
        if i is None:
            continue
        w = grp.n_res.values / grp.n_res.sum()
        n_res = grp.n_res.max() if len(grp) == 1 else 1400 + 200 * (len(grp) - 1)       # fragments overlap
        if i in vals and length[i] >= n_res:                                              # several proteins: keep the longest
            continue
        length[i] = n_res
        vals[i] = [float((grp[c].values * w).sum()) for c in cols] + [np.log1p(grp.ordered_segments.sum()), np.log10(n_res)]
    return _with_indicator(vals, len(node_list))


def complex_pairs(node_list):
    """Predicted human heterodimers as (gene index, gene index, ipSAE, passes the database's quality threshold)."""
    import pandas as pd
    if "pairs" in _memo:
        return _memo["pairs"]
    n2i, p2s = {g: i for i, g in enumerate(node_list)}, _protein_to_symbol()
    t = pd.read_csv(os.path.join(COMPLEX_DIR, "human_heterodimers.tsv"), sep="\t", keep_default_na=False)
    best = {}
    for a1, a2, g1, g2, ok, s in t[["uniprot_ac_1", "uniprot_ac_2", "gene_name_1", "gene_name_2", "passes_quality_threshold",
                                    "max_ipSAE"]].itertuples(index=False):
        i = n2i.get(p2s.get(a1), n2i.get(g1))
        j = n2i.get(p2s.get(a2), n2i.get(g2))
        if i is None or j is None or i == j:
            continue
        key = (min(i, j), max(i, j))
        s, ok = float(s), str(ok).lower() == "true"
        prev_s, prev_ok = best.get(key, (s, False))
        best[key] = (max(s, prev_s), ok or prev_ok)       # best score and "any row passes", whatever the row order
    _memo["pairs"] = [(i, j, s, ok) for (i, j), (s, ok) in best.items()]
    return _memo["pairs"]


def complex_adjacency(node_list, min_ipsae=0.3, passing_only=False, weighted=True):
    r, c, w = [], [], []
    for i, j, s, ok in complex_pairs(node_list):
        if s >= min_ipsae and (ok or not passing_only):
            r.append(i); c.append(j); w.append(s if weighted else 1.0)
    A = csr_matrix((w, (r, c)), shape=(len(node_list),) * 2)
    return A.maximum(A.T)


def kinase_adjacency(node_list, min_score=0.5):
    """AlphaFold Kinome: an edge between a kinase and a protein it is predicted to phosphorylate."""
    import pandas as pd
    n2i, p2s = {g: i for i, g in enumerate(node_list)}, _protein_to_symbol()
    t = pd.read_csv(os.path.join(RAW, "afk", "human_kinase_substrate.tsv"), sep="\t")
    t = t[t.max_score >= min_score]
    r, c = [], []
    for kin, sub in t[["kinase", "substrate"]].itertuples(index=False):
        i, j = n2i.get(p2s.get(kin)), n2i.get(p2s.get(sub))
        if i is not None and j is not None and i != j:
            r.append(i); c.append(j)
    A = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(node_list),) * 2)
    A = A.maximum(A.T)
    A.data[:] = 1.0
    return A


def alphafold_blocks(node_list):
    """The AlphaFold-family blocks, standardised like the others and cached. Returns ({name: matrix}, notes)."""
    path = os.path.join(CACHE, "alphafold_blocks.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    os.makedirs(CACHE, exist_ok=True)
    A = complex_adjacency(node_list)
    raw = {"alphamissense": alphamissense(node_list), "af_structure": af_structure(node_list),
           "af_complexes": _svd_embedding(A, 128)}
    notes = {"af_complexes": {"edges": int(A.nnz // 2), "genes_with_edges": int((A.getnnz(1) > 0).sum())}}
    out = {}
    for name, F in raw.items():
        Z = _standardise(F)
        out[name] = (Z / np.sqrt((Z ** 2).sum() / len(node_list))).astype(np.float32)
        have = F[:, -1] > 0 if name != "af_complexes" else np.abs(F).sum(1) > 0
        notes.setdefault(name, {}).update(columns=int(Z.shape[1]), genes_with_data=int(have.sum()))
    pickle.dump((out, notes), open(path, "wb"))
    return out, notes


# ---- CellGemma gene embeddings ----------------------------------------------------------------------------------

CELLGEMMA_DIR = os.path.join(RAW, "cellgemma")


def cellgemma_pca(node_list, k=256):
    """The leading k principal components of each embedding table, rows in node_list order, zeros for genes
    without a token. Returns ({"cg_tok": matrix, "cg_layer": matrix}, notes). Cached."""
    import json
    from sklearn.utils.extmath import randomized_svd
    path = os.path.join(CACHE, "cellgemma_pca.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    os.makedirs(CACHE, exist_ok=True)
    tokens = json.load(open(os.path.join(CELLGEMMA_DIR, "gene_tokens.json")))
    n2i = {g: i for i, g in enumerate(node_list)}
    rows = [(n2i[t], r) for r, t in enumerate(tokens) if not t.startswith("<") and t in n2i]
    gi, ri = np.array([a for a, _ in rows]), np.array([b for _, b in rows])
    out = {}
    notes = {"gene_tokens": sum(not t.startswith("<") for t in tokens), "genes_with_token": len(rows), "genes": len(node_list)}
    for name, fname, layers in (("cg_tok", "gene_tok_emb.npy", 1), ("cg_layer", "gene_layer_emb.npy", 42)):
        E = np.load(os.path.join(CELLGEMMA_DIR, fname), mmap_mode="r", allow_pickle=False)[ri].astype(np.float32)
        E -= E.mean(0)
        if layers > 1:                                   # one layer's scale should not decide the components
            width = E.shape[1] // layers
            for a in range(0, E.shape[1], width):
                E[:, a:a + width] /= max(float(np.sqrt((E[:, a:a + width] ** 2).sum() / len(E))), 1e-12)
        U, s, _ = randomized_svd(E, n_components=k, n_iter=5, random_state=0)
        P = np.zeros((len(node_list), k), dtype=np.float32)
        P[gi] = U * s
        out[name] = P
        notes[name] = {"dimensions": int(E.shape[1]), "variance_in_256": float((s ** 2).sum() / (E ** 2).sum()),
                       "variance_in_32": float((s[:32] ** 2).sum() / (E ** 2).sum())}
    pickle.dump((out, notes), open(path, "wb"))
    return out, notes


def cellgemma_blocks(node_list, ks=(32, 64, 128, 256)):
    """{"cg_tok_K": block, "cg_layer_K": block} for each K, standardised like the other blocks."""
    P, _ = cellgemma_pca(node_list)
    out = {}
    for name, M_ in P.items():
        for k in ks:
            Z = _standardise(M_[:, :k])
            out[f"{name}_{k}"] = (Z / np.sqrt((Z ** 2).sum() / len(node_list))).astype(np.float32)
    return out


class Basis:
    """Singular value decomposition of a feature set; ridge fits for all diseases and penalties come from it."""

    def __init__(self, F):
        F = np.asarray(F, dtype=np.float64)
        self.U, self.s, self.Vt = np.linalg.svd(F - F.mean(0), full_matrices=False)
        self.s2 = self.s ** 2

    def scores(self, Y, c=1.0, loo=True):
        """Ridge prediction for every gene and column of Y. The penalty is c times the mean squared singular value.

        loo=True returns what the fit would have predicted had the gene been left out of it (exact for ridge):
        a hidden gene is fitted as a non-member, which pulls its in-sample prediction towards zero.
        """
        shrink = self.s2 / (self.s2 + c * self.s2.mean())
        P = (self.U * shrink) @ (self.U.T @ (Y - Y.mean(0)))
        if loo:
            h = ((self.U ** 2) * shrink).sum(1) + 1.0 / len(self.U)
            P = (P - h[:, None] * (Y - Y.mean(0))) / (1.0 - h[:, None])
        return P

    def components(self, r):
        """The r leading principal components (genes x r), for use as extra columns of another model."""
        return self.U[:, :r] * self.s[:r]
