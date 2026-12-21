"""Gene–disease discovery helpers.

Pure functions over the NetworkX graph (and, optionally, a trained model's node
embeddings). Used by the Results page and its export so the logic can be tested
without Streamlit.

Candidates for a disease are ranked by what their other GWAS traits say about
it: a closed-form item-item model (EASE, Steck 2019) regresses every trait on
all the other traits across genes, and a gene's score for a disease is the sum
of the learned weights of the traits it already has, where a trait reported
for the gene by several studies counts for more than one reported once. Genes with no informative
trait fall back to guilt-by-association on the STRING network (hypergeometric
enrichment of known disease genes among a gene's interaction partners), and
embedding similarity to the disease signature only breaks the remaining ties.
scripts/heldout/benchmark.py measures all of these on held-out genes.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom

MAX_ENRICHMENT = 300.0  # cap for -log10 p when the p-value underflows
EASE_LAMBDA = 100.0     # ridge strength of the trait model on a 0/1 matrix (graphs without study counts)
# With study counts the matrix is weighted: one study counts STUDY_WEIGHT_FLOOR, four or more count 1.
# Both settings were chosen together on one held-out split that uses nothing published from 2023 on: inputs before
# 2021, disease genes first reported in 2021-2022 (scripts/heldout/eval_fixed_weighting.py).
STUDY_WEIGHT_FLOOR = 0.3
EASE_LAMBDA_WEIGHTED = 30.0


def index_disease_genes(graph, node_list) -> dict[str, dict]:
    """Map each GWAS trait to its category and the known genes with their scores.

    Only gene nodes contribute. A gene listed under the same trait more than once
    keeps its highest score. Trait names are matched exactly. Graphs built since the
    builder started counting them also give, under "studies", the number of studies
    that reported each gene for the trait; older graphs leave that mapping empty.
    """
    index: dict[str, dict] = {}
    for node in node_list:
        data = graph.nodes[node]
        if data.get("node_type") != "gene":
            continue
        for category, entries in data.get("gwas", {}).items():
            for entry in entries:
                record = index.setdefault(entry["trait"], {"category": category, "genes": {}, "studies": {}})
                score = entry["score"]
                previous = record["genes"].get(node)
                if previous is None or score > previous:
                    record["genes"][node] = score
                if "studies" in entry:
                    record["studies"][node] = max(entry["studies"], record["studies"].get(node, 0))
    return index


def has_study_counts(index: dict[str, dict]) -> bool:
    """Whether the graph behind the index records how many studies reported each association."""
    return any(record.get("studies") for record in index.values())


def study_weight(n_studies: int) -> float:
    """Weight of an association reported by n studies: the floor for one, rising with log2(n) to 1 at four."""
    return STUDY_WEIGHT_FLOOR + (1 - STUDY_WEIGHT_FLOOR) * min(math.log2(max(n_studies, 1)) / 2, 1.0)


def select_diseases(index: dict[str, dict], categories, min_known_genes: int) -> list[str]:
    """Traits in the chosen categories with enough known genes, most genes first."""
    wanted = set(categories)
    chosen = [
        trait for trait, record in index.items()
        if record["category"] in wanted and len(record["genes"]) >= min_known_genes
    ]
    return sorted(chosen, key=lambda trait: (-len(index[trait]["genes"]), trait))


def _gene_adjacency(graph, node_list, node_to_idx, gene_mask: np.ndarray) -> csr_matrix:
    """Symmetric adjacency over gene–gene edges only, indexed like node_list."""
    rows, cols = [], []
    for u, v in graph.edges():
        iu, iv = node_to_idx.get(u), node_to_idx.get(v)
        if iu is None or iv is None or iu == iv or not (gene_mask[iu] and gene_mask[iv]):
            continue
        rows += [iu, iv]
        cols += [iv, iu]
    n = len(node_list)
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def trait_matrix(index: dict[str, dict], node_to_idx: dict, n_nodes: int) -> tuple[csr_matrix, list[str]]:
    """Gene x trait matrix over every GWAS trait in the index, and the trait of each column.

    An entry is the association's study weight (see study_weight): associations that
    several studies reported count for more than ones reported once. An index
    without study counts (a graph saved before they were recorded) gives a 0/1 matrix.
    """
    traits = sorted(index)
    weighted = has_study_counts(index)
    rows, cols, values = [], [], []
    for col, trait in enumerate(traits):
        studies = index[trait].get("studies", {})
        for gene in index[trait]["genes"]:
            row = node_to_idx.get(gene)
            if row is not None:
                rows.append(row)
                cols.append(col)
                values.append(study_weight(studies.get(gene, 1)) if weighted else 1.0)
    X = csr_matrix((values, (rows, cols)), shape=(n_nodes, len(traits)))
    return X, traits


def _column_sums(M: np.ndarray) -> np.ndarray:
    """Sum of each column, added in row order.

    M.sum(axis=0) adds pairwise or row by row depending on the number of columns and the
    memory layout, and the two round differently; a fixed order keeps a column's result
    the same alone or in a batch.
    """
    return np.add.accumulate(M, axis=0)[-1]


def ease_weights(X: csr_matrix, cols, lam: float = EASE_LAMBDA, tol: float = 1e-7, max_iter: int = 500) -> np.ndarray:
    """Columns `cols` of the EASE item-item weight matrix for the gene x trait matrix X (0/1 or weighted).

    EASE solves min ||X - XB||^2 + lam ||B||^2 with diag(B) = 0, which gives
    B[:, j] = -P[:, j] / P[j, j] for P = (X'X + lam I)^-1. Only the requested
    columns are computed, by Jacobi-preconditioned conjugate gradient on the
    sparse operator, so the traits x traits inverse is never formed. X @ B then
    scores every gene for those traits; column j has a zero weight for trait j
    itself, so a gene is scored from its other traits only. Each column is
    iterated until its own residual is below `tol`, independently of the others.
    """
    cols = np.asarray(cols, dtype=np.int64)
    m, k = X.shape[1], len(cols)
    X = X.tocsr()
    Xt = X.T.tocsr()
    arange = np.arange(k)
    diag = np.asarray(X.multiply(X).sum(axis=0)).ravel() + lam
    P = np.zeros((m, k))
    live = arange                 # the columns still iterating; S, R, Q and rz hold only these
    S = np.zeros((m, k))          # their solution so far
    R = np.zeros((m, k))
    R[cols, arange] = 1.0
    Q = R / diag[:, None]
    rz = _column_sums(R * Q)
    for _ in range(max_iter):
        AQ = Xt @ (X @ Q) + lam * Q
        alpha = rz / np.maximum(_column_sums(Q * AQ), 1e-300)
        S += alpha * Q
        R -= alpha * AQ
        # A column stops as soon as its own residual is small enough, so what it converges to
        # does not depend on which other columns are solved in the same call.
        unfinished = np.abs(R).max(axis=0) >= tol
        if not unfinished.all():
            P[:, live[~unfinished]] = S[:, ~unfinished]
            if not unfinished.any():
                break
            live, rz = live[unfinished], rz[unfinished]
            S, R, Q = (np.ascontiguousarray(M[:, unfinished]) for M in (S, R, Q))
        Z = R / diag[:, None]
        rz_new = _column_sums(R * Z)
        Q = Z + (rz_new / np.maximum(rz, 1e-300)) * Q
        rz = rz_new
    else:
        P[:, live] = S            # not converged within max_iter: return what there is
    B = -P / P[cols, arange][None, :]
    B[cols, arange] = 0.0
    return B


def string_enrichment(adjacency: csr_matrix, degree: np.ndarray, known_idx: np.ndarray, n_genes: int) -> np.ndarray:
    """-log10 hypergeometric p that a gene with its degree has at least its observed number of known partners."""
    indicator = np.zeros(adjacency.shape[0])
    indicator[known_idx] = 1.0
    known_neighbours = adjacency @ indicator
    enrichment = np.zeros(adjacency.shape[0])
    hit = known_neighbours > 0
    if hit.any():
        log_p = hypergeom.logsf(known_neighbours[hit] - 1, n_genes, len(known_idx), degree[hit])
        enrichment[hit] = -log_p / math.log(10)
    enrichment = np.nan_to_num(enrichment, nan=0.0, posinf=MAX_ENRICHMENT)
    return np.minimum(enrichment, MAX_ENRICHMENT)


def predict_gene_disease_links(z_norm, node_list, node_to_idx, graph, index, diseases,
                               top_k: int, max_listed_interactors: int = 10,
                               max_listed_traits: int = 5, batch_size: int = 128) -> list[dict]:
    """Rank candidate genes for each disease. One row per (disease, gene).

    Primary score (`trait_score`): the EASE trait model, i.e. the summed weight
    of the gene's other GWAS traits for this disease, each trait counted by its
    study weight when the graph records study counts. Second key
    (`enrichment_score`): -log10 of the hypergeometric probability that a gene
    with its degree has at least its observed number of known disease genes
    among its STRING partners (population = gene nodes). Last key
    (`similarity`): cosine similarity to the disease signature, the normalised
    mean embedding of the known genes; pass z_norm=None to leave it out.
    Known genes and non-gene nodes are never returned.
    """
    n = len(node_list)
    if z_norm is not None:
        z_norm = z_norm.detach().cpu()
    gene_mask = np.array([graph.nodes[v].get("node_type") == "gene" for v in node_list], dtype=bool)
    n_genes = int(gene_mask.sum())
    adjacency = _gene_adjacency(graph, node_list, node_to_idx, gene_mask)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    X, traits = trait_matrix(index, node_to_idx, n)
    lam = EASE_LAMBDA_WEIGHTED if has_study_counts(index) else EASE_LAMBDA
    trait_col = {trait: col for col, trait in enumerate(traits)}
    X_csr = X.tocsr()

    rows: list[dict] = []
    wanted = [d for d in diseases if any(g in node_to_idx for g in index[d]["genes"])]
    for start in range(0, len(wanted), batch_size):
        batch = wanted[start:start + batch_size]
        weights = ease_weights(X, [trait_col[d] for d in batch], lam=lam)
        trait_scores = np.asarray(X @ weights)
        for j, disease in enumerate(batch):
            record = index[disease]
            known = [g for g in record["genes"] if g in node_to_idx]
            known_idx = np.array([node_to_idx[g] for g in known])
            trait_score = np.round(trait_scores[:, j], 6)  # solver noise must not decide the order
            enrichment = string_enrichment(adjacency, degree, known_idx, n_genes)
            if z_norm is not None:
                signature = F.normalize(z_norm[torch.from_numpy(known_idx)].mean(dim=0, keepdim=True), dim=-1)
                similarity = (z_norm @ signature.T).squeeze(1).numpy()
            else:
                similarity = np.zeros(n)

            allowed = gene_mask.copy()
            allowed[known_idx] = False
            candidates = np.flatnonzero(allowed)
            if candidates.size == 0:
                continue
            order = candidates[np.lexsort((
                -similarity[candidates], -enrichment[candidates], -trait_score[candidates],
            ))][:top_k]

            known_set = set(known)
            for rank, idx in enumerate(order.tolist(), start=1):
                gene = node_list[idx]
                interactors = sorted(set(graph.neighbors(gene)) & known_set) if gene in graph else []
                own = slice(X_csr.indptr[idx], X_csr.indptr[idx + 1])
                support = sorted(((value * weights[c, j], traits[c])   # each trait's share of the trait score
                                  for c, value in zip(X_csr.indices[own], X_csr.data[own]) if weights[c, j] > 0),
                                 reverse=True)
                rows.append({
                    "disease": disease,
                    "category": record["category"],
                    "gene": gene,
                    "gene_description": graph.nodes[gene].get("name", ""),
                    "trait_score": round(float(trait_score[idx]), 4),
                    "supporting_traits": ";".join(name for _, name in support[:max_listed_traits]),
                    "enrichment_score": round(float(enrichment[idx]), 4),
                    "similarity": round(float(similarity[idx]), 4),
                    "rank": rank,
                    "n_known_genes": len(known),
                    "known_interactors": len(interactors),
                    "degree": int(degree[idx]),
                    "known_interactor_genes": ";".join(interactors[:max_listed_interactors]),
                })
    return rows


def known_links_rows(index: dict[str, dict], diseases) -> list[dict]:
    """The known gene–disease associations that seeded each disease."""
    rows: list[dict] = []
    for disease in diseases:
        record = index[disease]
        for gene in sorted(record["genes"]):
            rows.append({
                "disease": disease,
                "category": record["category"],
                "gene": gene,
                "gwas_score": record["genes"][gene],
            })
    return rows
