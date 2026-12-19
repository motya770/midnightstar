"""Gene–disease discovery helpers.

Pure functions over the NetworkX graph (and, optionally, a trained model's node
embeddings). Used by the Results page and its export so the logic can be tested
without Streamlit.

Candidates for a disease are ranked by what their other GWAS traits say about
it: a closed-form item-item model (EASE, Steck 2019) regresses every trait on
all the other traits across genes, and a gene's score for a disease is the sum
of the learned weights of the traits it already has. Genes with no informative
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
EASE_LAMBDA = 100.0     # ridge strength of the trait model, chosen on an inner held-out split


def index_disease_genes(graph, node_list) -> dict[str, dict]:
    """Map each GWAS trait to its category and the known genes with their scores.

    Only gene nodes contribute. A gene listed under the same trait more than once
    keeps its highest score. Trait names are matched exactly.
    """
    index: dict[str, dict] = {}
    for node in node_list:
        data = graph.nodes[node]
        if data.get("node_type") != "gene":
            continue
        for category, entries in data.get("gwas", {}).items():
            for entry in entries:
                record = index.setdefault(entry["trait"], {"category": category, "genes": {}})
                score = entry["score"]
                previous = record["genes"].get(node)
                if previous is None or score > previous:
                    record["genes"][node] = score
    return index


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
    """Binary gene x trait matrix over every GWAS trait in the index, and the trait of each column."""
    traits = sorted(index)
    rows, cols = [], []
    for col, trait in enumerate(traits):
        for gene in index[trait]["genes"]:
            row = node_to_idx.get(gene)
            if row is not None:
                rows.append(row)
                cols.append(col)
    X = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, len(traits)))
    return X, traits


def ease_weights(X: csr_matrix, cols, lam: float = EASE_LAMBDA, tol: float = 1e-7, max_iter: int = 500) -> np.ndarray:
    """Columns `cols` of the EASE item-item weight matrix for the binary gene x trait matrix X.

    EASE solves min ||X - XB||^2 + lam ||B||^2 with diag(B) = 0, which gives
    B[:, j] = -P[:, j] / P[j, j] for P = (X'X + lam I)^-1. Only the requested
    columns are computed, by Jacobi-preconditioned conjugate gradient on the
    sparse operator, so the traits x traits inverse is never formed. X @ B then
    scores every gene for those traits; column j has a zero weight for trait j
    itself, so a gene is scored from its other traits only.
    """
    cols = np.asarray(cols, dtype=np.int64)
    m, k = X.shape[1], len(cols)
    X = X.tocsr()
    Xt = X.T.tocsr()
    arange = np.arange(k)
    diag = np.asarray(X.multiply(X).sum(axis=0)).ravel() + lam
    R = np.zeros((m, k))
    R[cols, arange] = 1.0
    P = np.zeros((m, k))
    Z = R / diag[:, None]
    Q = Z.copy()
    rz = (R * Z).sum(axis=0)
    for _ in range(max_iter):
        AQ = Xt @ (X @ Q) + lam * Q
        alpha = rz / np.maximum((Q * AQ).sum(axis=0), 1e-300)
        P += alpha * Q
        R -= alpha * AQ
        if np.abs(R).max() < tol:
            break
        Z = R / diag[:, None]
        rz_new = (R * Z).sum(axis=0)
        Q = Z + (rz_new / np.maximum(rz, 1e-300)) * Q
        rz = rz_new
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
    of the gene's other GWAS traits for this disease. Second key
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
    trait_col = {trait: col for col, trait in enumerate(traits)}
    X_csr = X.tocsr()

    rows: list[dict] = []
    wanted = [d for d in diseases if any(g in node_to_idx for g in index[d]["genes"])]
    for start in range(0, len(wanted), batch_size):
        batch = wanted[start:start + batch_size]
        weights = ease_weights(X, [trait_col[d] for d in batch])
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
                own = X_csr.indices[X_csr.indptr[idx]:X_csr.indptr[idx + 1]]
                support = sorted(((weights[c, j], traits[c]) for c in own if weights[c, j] > 0), reverse=True)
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
