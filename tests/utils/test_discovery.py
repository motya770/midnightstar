# tests/utils/test_discovery.py
import math

import networkx as nx
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from src.utils.discovery import (
    EASE_LAMBDA,
    EASE_LAMBDA_WEIGHTED,
    STUDY_WEIGHT_FLOOR,
    ease_weights,
    has_study_counts,
    index_disease_genes,
    known_links_rows,
    predict_gene_disease_links,
    select_diseases,
    study_weight,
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
    assert index["Asthma"] == {"category": "disease", "genes": {"A": 0.9, "B": 0.8}, "studies": {}}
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


def with_study_counts(G, counts):
    """Add the builder's study count to every GWAS entry; `counts` gives the ones that are not 1."""
    for gene, data in G.nodes(data=True):
        for entries in data.get("gwas", {}).values():
            for entry in entries:
                entry["studies"] = counts.get((gene, entry["trait"]), 1)
    return G


def test_index_collects_study_counts_when_the_graph_has_them():
    G, node_list, _, _ = setup()
    assert not has_study_counts(index_disease_genes(G, node_list))
    index = index_disease_genes(with_study_counts(G, {("B", "Asthma"): 3}), node_list)
    assert has_study_counts(index)
    assert index["Asthma"]["studies"] == {"A": 1, "B": 3}
    assert index["Asthma"]["genes"] == {"A": 0.9, "B": 0.8}


def test_study_weight_rises_from_the_floor_to_one_at_four_studies():
    assert study_weight(1) == STUDY_WEIGHT_FLOOR
    assert study_weight(2) == pytest.approx(STUDY_WEIGHT_FLOOR + (1 - STUDY_WEIGHT_FLOOR) / 2)
    assert study_weight(4) == 1.0
    assert study_weight(40) == 1.0
    assert study_weight(1) < study_weight(2) < study_weight(3) < study_weight(4)


def test_trait_matrix_weights_entries_by_study_count():
    G, node_list, node_to_idx, _ = setup()
    index = index_disease_genes(with_study_counts(G, {("B", "Asthma"): 2, ("C", "Height"): 9}), node_list)
    X, traits = trait_matrix(index, node_to_idx, len(node_list))
    assert traits == ["Asthma", "Height"]
    rows = X.toarray()[[node_to_idx[g] for g in "ABC"]]
    assert np.allclose(rows, [[study_weight(1), 0], [study_weight(2), study_weight(1)], [0, 1.0]])
    assert (X != 0).sum() == 4  # the same cells as the 0/1 matrix


def test_trait_matrix_is_binary_for_a_graph_saved_without_study_counts():
    G, node_list, node_to_idx, _ = setup()
    X, _ = trait_matrix(index_disease_genes(G, node_list), node_to_idx, len(node_list))
    assert set(X.data.tolist()) == {1.0}


def test_predict_links_use_the_weighted_setting_only_when_counts_exist(monkeypatch):
    import src.utils.discovery as discovery
    used = []
    real = discovery.ease_weights
    monkeypatch.setattr(discovery, "ease_weights", lambda X, cols, lam: used.append((lam, X.data.min())) or real(X, cols, lam=lam))
    G, node_list, node_to_idx, _ = setup()
    predict_gene_disease_links(None, node_list, node_to_idx, G, index_disease_genes(G, node_list), ["Asthma"], top_k=3)
    index = index_disease_genes(with_study_counts(G, {("B", "Asthma"): 3}), node_list)
    rows = predict_gene_disease_links(None, node_list, node_to_idx, G, index, ["Asthma"], top_k=3)
    assert used == [(EASE_LAMBDA, 1.0), (EASE_LAMBDA_WEIGHTED, STUDY_WEIGHT_FLOOR)]
    # known genes and their count are the same whatever the weights
    assert {r["gene"] for r in rows}.isdisjoint({"A", "B"})
    assert {r["n_known_genes"] for r in rows} == {2}


def test_weighted_trait_score_is_the_weighted_sum_of_the_other_traits():
    rng = np.random.default_rng(3)
    G = nx.Graph()
    genes = [f"G{i:02d}" for i in range(40)]
    traits = ["T0", "T1", "T2", "T3"]
    for g in genes:
        G.add_node(g, node_type="gene")
        entries = [{"trait": t, "score": 0.5, "studies": int(rng.integers(1, 6))} for t in traits if rng.random() < 0.4]
        if entries:
            G.nodes[g]["gwas"] = {"disease": entries}
    node_list = sorted(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    index = index_disease_genes(G, node_list)
    X, names = trait_matrix(index, node_to_idx, len(node_list))
    W = X.toarray()
    P = np.linalg.inv(W.T @ W + EASE_LAMBDA_WEIGHTED * np.eye(len(names)))
    j = names.index("T0")
    b = -P[:, j] / P[j, j]
    b[j] = 0.0
    expected = W @ b
    rows = predict_gene_disease_links(None, node_list, node_to_idx, G, index, ["T0"], top_k=len(genes))
    assert rows, "some gene must be a candidate"
    for r in rows:
        assert r["trait_score"] == pytest.approx(expected[node_to_idx[r["gene"]]], abs=1e-4)
        assert r["gene"] not in index["T0"]["genes"]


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


def weighted_fixture(n_genes=500, n_traits=200, seed=0):
    """A weighted gene x trait matrix with uneven trait sizes, like a catalogue."""
    rng = np.random.default_rng(seed)
    rows, cols, values = [], [], []
    for trait, size in enumerate(rng.integers(5, 120, n_traits)):
        rows += list(rng.choice(n_genes, size, replace=False))
        cols += [trait] * size
        values += [study_weight(int(n)) for n in rng.integers(1, 6, size)]
    return csr_matrix((values, (rows, cols)), shape=(n_genes, n_traits))


def test_ease_weights_for_a_trait_do_not_depend_on_what_else_is_solved_with_it():
    # Columns converge at different iterations. A solver that keeps iterating every column until
    # the slowest one is done gives a trait slightly different weights alone and in a batch
    # (5e-8 on this matrix), enough to reorder candidates whose scores are nearly tied.
    X = weighted_fixture()
    batch = list(range(30))
    together = ease_weights(X, batch, lam=EASE_LAMBDA_WEIGHTED)
    for position, trait in enumerate(batch):
        alone = ease_weights(X, [trait], lam=EASE_LAMBDA_WEIGHTED)[:, 0]
        assert np.array_equal(alone, together[:, position]), f"trait {trait}"
    other_batch = ease_weights(X, [29, 150, 3, 199], lam=EASE_LAMBDA_WEIGHTED)
    assert np.array_equal(other_batch[:, 0], together[:, 29]) and np.array_equal(other_batch[:, 2], together[:, 3])


def test_ease_weights_of_a_batch_match_the_closed_form():
    X = weighted_fixture()
    cols = list(range(0, 200, 7))
    P = np.linalg.inv((X.T @ X).toarray() + EASE_LAMBDA_WEIGHTED * np.eye(200))
    expected = -P[:, cols] / P[cols, cols][None, :]
    expected[cols, range(len(cols))] = 0.0
    assert np.allclose(ease_weights(X, cols, lam=EASE_LAMBDA_WEIGHTED), expected, atol=1e-6)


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
