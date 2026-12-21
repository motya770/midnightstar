"""Shared helpers for the held-out disease-gene ranking check. See README.md in this folder."""
import os, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.discovery import index_disease_genes, select_diseases

WORK = os.environ.get("MS_EVAL_DIR", str(Path(__file__).resolve().parents[2] / ".datasets" / "heldout_eval"))
RAW, DATA = os.path.join(WORK, "raw"), os.path.join(WORK, "data")

def load():
    with open(f"{DATA}/full_s800_gwas.pkl", "rb") as f:
        G = pickle.load(f)
    node_list = sorted(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    index = index_disease_genes(G, node_list)
    return G, node_list, node_to_idx, index

def make_split(index, diseases, seed=0, frac=0.2):
    """Hide `frac` of each disease's known genes. Returns {disease: (seeds, hidden)}."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in diseases:
        genes = sorted(index[d]["genes"])
        k = max(1, int(round(frac * len(genes))))
        hid = set(rng.choice(len(genes), size=k, replace=False).tolist())
        out[d] = ([g for i, g in enumerate(genes) if i not in hid], [g for i, g in enumerate(genes) if i in hid])
    return out

def mask_graph(G, split):
    """Copy of G with every hidden (gene, disease) pair removed from the gwas node attribute."""
    hidden = {}
    for d, (_, hid) in split.items():
        for g in hid:
            hidden.setdefault(g, set()).add(d)
    H = G.copy()
    for g, traits in hidden.items():
        gw = {}
        for cat, entries in G.nodes[g].get("gwas", {}).items():
            kept = [e for e in entries if e["trait"] not in traits]
            if kept:
                gw[cat] = kept
        H.nodes[g]["gwas"] = gw
    return H

def sparse_gwas_forward(self, token_ids, scores, cat_ids):
    """Drop-in for GWASEncoder.forward: the same score-weighted mean, computed over the real tokens only.

    The padded forward allocates genes x max_tokens x 41 floats (about 15 GB on the full graph, where 1.2% of
    the slots hold a token); this one needs a few MB and gives the same output.
    """
    import torch
    node, slot = (token_ids != 0).nonzero(as_tuple=True)
    s = scores[node, slot].unsqueeze(-1)
    h = self.proj(torch.cat([self.trait_embed(token_ids[node, slot]), self.cat_embed(cat_ids[node, slot]), s], dim=-1)) * s
    out = torch.zeros(token_ids.size(0), h.size(1), dtype=h.dtype, device=h.device).index_add_(0, node, h)
    denom = torch.zeros(token_ids.size(0), 1, dtype=h.dtype, device=h.device).index_add_(0, node, s).clamp(min=1e-8)
    return out / denom
