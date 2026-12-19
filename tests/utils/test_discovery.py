# tests/utils/test_discovery.py
import math

import networkx as nx
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from src.utils.discovery import (
    ease_weights,
    index_disease_genes,
    known_links_rows,
    predict_gene_disease_links,
    select_diseases,
    trait_matrix,
)


def make_graph():
    """Seven genes plus one disease node.

    Asthma genes: A, B. Height genes: B, C.
    C shares a trait (Height) with a known asthma gene; D has no trait but
    neighbours a known asthma gene (B); G is the closest gene to the asthma
    signature in embedding space but has neither.
    """
    G = nx.Graph()
    for g in ["A", "B", "C", "D", "E", "F", "G"]:
        G.add_node(g, node_type="gene", name=f"{g} protein")
    G.add_node("DIS:1", node_type="disease")
    G.nodes["A"]["gwas"] = {"disease": [{"trait": "Asthma", "score": 0.9}]}
    G.nodes["B"]["gwas"] = {"disease": [{"trait": "Asthma", "score": 0.8}],
                            "trait": [{"trait": "Height", "score": 0.5}]}
    G.nodes["C"]["gwas"] = {"trait": [{"trait": "Height", "score": 0.7}]}
    G.add_edges_from([("A", "B"), ("B", "D"), ("C", "E"), ("D", "F"), ("G", "F"), ("A", "DIS:1")])
    return G


def make_embeddings(node_list):
    vectors = {
        "A": (1.0, 0.0), "B": (1.0, 0.1), "D": (0.9, 0.1), "G": (1.0, 0.05),
        "E": (0.0, 1.0), "F": (-1.0, 0.0), "C": (0.0, 1.0),
        "DIS:1": (1.0, 0.0),  # as similar as it gets, but not a gene
    }
    z = torch.tensor([vectors[n] for n in node_list])
    return F.normalize(z, dim=-1)


def setup():
    G = make_graph()
    node_list = sorted(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    return G, node_list, node_to_idx, make_embeddings(node_list)


def neg_log10_p_at_least_one(population, known, draws):
    """P(X >= 1) for a hypergeometric draw, as -log10."""
    p_none = math.comb(population - known, draws) / math.comb(population, draws)
    return -math.log10(1 - p_none)


def test_index_disease_genes_groups_genes_by_trait():
    G, node_list, _, _ = setup()
    index = index_disease_genes(G, node_list)
    assert index["Asthma"] == {"category": "disease", "genes": {"A": 0.9, "B": 0.8}}
    assert index["Height"]["genes"] == {"B": 0.5, "C": 0.7}


def test_select_diseases_filters_by_category_and_min_genes():
    G, node_list, _, _ = setup()
    index = index_disease_genes(G, node_list)
    assert select_diseases(index, categories=["disease"], min_known_genes=2) == ["Asthma"]
    assert select_diseases(index, categories=["disease", "trait"], min_known_genes=2) == ["Asthma", "Height"]
    assert select_diseases(index, categories=["disease"], min_known_genes=3) == []


def test_trait_matrix_has_one_column_per_trait():
    G, node_list, node_to_idx, _ = setup()
    index = index_disease_genes(G, node_list)
    X, traits = trait_matrix(index, node_to_idx, len(node_list))
    assert traits == ["Asthma", "Height"]
    assert X.shape == (len(node_list), 2)
    assert X.toarray()[[node_to_idx[g] for g in "ABC"]].tolist() == [[1, 0], [1, 1], [0, 1]]


def test_ease_weights_match_the_closed_form():
    rng = np.random.default_rng(0)
    X = csr_matrix((rng.random((60, 12)) < 0.3).astype(float))
    lam, cols = 5.0, [0, 4, 11]
    P = np.linalg.inv((X.T @ X).toarray() + lam * np.eye(12))
    expected = -P[:, cols] / P[cols, cols][None, :]
    expected[cols, range(len(cols))] = 0.0
    assert np.allclose(ease_weights(X, cols, lam=lam), expected, atol=1e-6)


def test_ease_weights_score_a_gene_from_its_other_traits_only():
    rng = np.random.default_rng(1)
    X = csr_matrix((rng.random((40, 6)) < 0.4).astype(float))
    B = ease_weights(X, [2, 5])
    assert B[2, 0] == 0.0 and B[5, 1] == 0.0


def test_predict_links_ranks_trait_model_then_enrichment_then_cosine():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma"], top_k=5)
    assert [r["gene"] for r in rows] == ["C", "D", "G", "E", "F"]
    assert [r["rank"] for r in rows] == [1, 2, 3, 4, 5]
    c, d, g = rows[0], rows[1], rows[2]
    # C: its Height association co-occurs with Asthma (gene B)
    assert c["trait_score"] > 0
    assert c["supporting_traits"] == "Height"
    assert c["enrichment_score"] == 0
    # D: no trait at all, so the STRING enrichment decides. 7 genes in the population,
    # 2 known, D has 2 gene neighbours, 1 of them known
    assert d["trait_score"] == 0 and d["supporting_traits"] == ""
    assert d["enrichment_score"] == pytest.approx(neg_log10_p_at_least_one(7, 2, 2), abs=1e-3)
    assert d["degree"] == 2
    # G: neither, so cosine decides; cosine alone would have put G first
    assert g["trait_score"] == 0 and g["enrichment_score"] == 0
    assert g["similarity"] > d["similarity"] and g["similarity"] > c["similarity"]


def test_predict_links_breaks_enrichment_ties_by_similarity():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma"], top_k=5)
    by_gene = {r["gene"]: r for r in rows}
    # E, F and G have no trait and no known neighbour; they are ordered by similarity
    assert [r["gene"] for r in rows if r["gene"] in "EFG"] == ["G", "E", "F"]
    assert by_gene["G"]["similarity"] > by_gene["E"]["similarity"] > by_gene["F"]["similarity"]


def test_predict_links_work_without_embeddings():
    G, node_list, node_to_idx, _ = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(None, node_list, node_to_idx, G, index, ["Asthma"], top_k=2)
    assert [r["gene"] for r in rows] == ["C", "D"]
    assert all(r["similarity"] == 0 for r in rows)


def test_predict_links_degree_counts_gene_neighbours_only():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Height"], top_k=5)
    a = next(r for r in rows if r["gene"] == "A")
    assert a["degree"] == 1  # the edge to DIS:1 is not a gene neighbour
    assert a["enrichment_score"] == pytest.approx(neg_log10_p_at_least_one(7, 2, 1), abs=1e-3)
    assert rows[0]["gene"] == "A"  # the only candidate that shares a trait with a known Height gene


def test_predict_links_excludes_known_and_non_gene_nodes():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma"], top_k=10)
    assert {r["gene"] for r in rows} == {"C", "D", "E", "F", "G"}
    assert all(r["disease"] == "Asthma" and r["category"] == "disease" for r in rows)
    assert all(r["n_known_genes"] == 2 for r in rows)
    assert rows[0]["gene_description"] == "C protein"


def test_predict_links_counts_known_interactors():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma"], top_k=2)
    assert rows[1]["gene"] == "D"
    assert rows[1]["known_interactors"] == 1
    assert rows[1]["known_interactor_genes"] == "B"


def test_predict_links_batches_give_the_same_rows():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    together = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma", "Height"], top_k=5)
    one_by_one = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma", "Height"], top_k=5,
                                            batch_size=1)
    assert together == one_by_one


def test_predict_links_respects_top_k_per_disease():
    G, node_list, node_to_idx, z_norm = setup()
    index = index_disease_genes(G, node_list)
    rows = predict_gene_disease_links(z_norm, node_list, node_to_idx, G, index, ["Asthma", "Height"], top_k=3)
    per_disease = {}
    for r in rows:
        per_disease[r["disease"]] = per_disease.get(r["disease"], 0) + 1
    assert per_disease == {"Asthma": 3, "Height": 3}


def test_known_links_rows_lists_seed_genes_with_scores():
    G, node_list, _, _ = setup()
    index = index_disease_genes(G, node_list)
    rows = known_links_rows(index, ["Asthma"])
    assert rows == [
        {"disease": "Asthma", "category": "disease", "gene": "A", "gwas_score": 0.9},
        {"disease": "Asthma", "category": "disease", "gene": "B", "gwas_score": 0.8},
    ]
