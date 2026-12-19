"""Main comparison: every ranking method under a random gene split and a whole-locus split.

Needs the checkpoints from `train_gnn.py full 42 100 0.001 es` and `train_gnn.py full_long 42 500 0.01 noes`."""
import numpy as np, torch
from scipy.sparse import csr_matrix
from evalcore import *
from src.models import gnn
from src.models.gnn import GNNLinkPredictor
from src.utils.graph_features import nx_to_pyg_data

gnn.GWASEncoder.forward = sparse_gwas_forward

G, node_list, n2i, index = load()
diseases = select_diseases(index, ["disease"], 10)
A = adjacency(G, node_list, n2i)
pos = gene_positions(node_list)
data, _, _ = nx_to_pyg_data(G)

# (node, slot) of every GWAS token, in the order nx_to_pyg_data fills them
slot_of = {}
traits = {}
for i, n in enumerate(node_list):
    j = 0
    for entries in G.nodes[n].get("gwas", {}).values():
        for e in entries:
            slot_of[(i, e["trait"])] = j; traits.setdefault(e["trait"], len(traits)); j += 1

def masked_data(split):
    d = data.clone()
    ids, sc = data.gwas_token_ids.clone(), data.gwas_scores.clone()
    for dis, (_, hid) in split.items():
        for g in hid:
            ids[n2i[g], slot_of[(n2i[g], dis)]] = 0; sc[n2i[g], slot_of[(n2i[g], dis)]] = 0
    d.gwas_token_ids, d.gwas_scores = ids, sc
    return d

def embed(tag, d):
    m = GNNLinkPredictor(in_channels=data.x.size(1), hidden_channels=64, num_layers=2, aggr="mean",
                         gwas_vocab_size=data.gwas_vocab_size, gwas_num_categories=data.gwas_num_categories)
    m.load_state_dict(torch.load(f"{DATA}/gnn_{tag}.pt")); m.eval()
    with torch.no_grad():
        return m.encode(d).numpy()

def trait_profile(split):
    """Gene x trait matrix over all GWAS traits with the hidden pairs removed, IDF-weighted and L2-normalised."""
    r, c = zip(*[(i, traits[t]) for (i, t) in slot_of])
    T = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(node_list), len(traits))).tolil()
    for dis, (_, hid) in split.items():
        for g in hid:
            T[n2i[g], traits[dis]] = 0
    T = T.tocsr(); T.eliminate_zeros()
    idf = np.log(len(node_list) / np.maximum(np.asarray(T.sum(0)).ravel(), 1))
    T = T @ csr_matrix((idf, (range(len(idf)), range(len(idf)))), shape=(len(idf),) * 2)
    nrm = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel()).clip(1e-12)
    return csr_matrix((1 / nrm, (range(len(nrm)), range(len(nrm)))), shape=(len(nrm),) * 2) @ T

def run(name, split):
    S, H = indicator(split, diseases, n2i, 0), indicator(split, diseases, n2i, 1)
    print(f"\n=== {name}: {int(S.sum())} seed links, {int(H.sum())} hidden links")
    E, cnt, deg = enrichment(A, S)
    dm = masked_data(split)
    res = {}
    z_def, z_long = embed("full", dm), embed("full_long", dm)
    res["enrichment + cosine tie-break (repo)"] = evaluate(E, S, H, secondary=centroid_scores(z_def, S, "cos"))
    base = res["enrichment + cosine tie-break (repo)"]
    res["random walk with restart (r=0.5)"] = evaluate(rwr(A, S), S, H)
    res["seed-neighbour count"] = evaluate(cnt, S, H)
    res["degree only"] = evaluate(np.repeat(deg[:, None], S.shape[1], 1), S, H)
    res["GNN default (early-stopped) cosine centroid"] = evaluate(centroid_scores(z_def, S, "cos"), S, H)
    res["GNN 500 epochs cosine centroid"] = evaluate(centroid_scores(z_long, S, "cos"), S, H)
    res["GNN 500 epochs mean link logit"] = evaluate(centroid_scores(z_long, S, "dot"), S, H)
    T = trait_profile(split)
    C = T.T @ S; C = C / np.linalg.norm(C, axis=0, keepdims=True).clip(1e-12)
    tp = np.asarray(T @ C)
    res["no model: GWAS trait-profile cosine"] = evaluate(tp, S, H)
    x = data.x[:, :54].numpy(); x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    cx = x.T @ S; cx /= np.linalg.norm(cx, axis=0, keepdims=True).clip(1e-12)
    res["no model: GTEx expression cosine"] = evaluate(x @ cx, S, H)
    res["enrichment + trait-profile tie-break"] = evaluate(E, S, H, secondary=tp)
    for k_, v in res.items():
        print(summarize(k_, v, None if v is base else base))
    flags = np.concatenate(near_seed(split, diseases, pos)); ok = ~np.isnan(flags)
    print(f"hidden genes with a same-disease seed within 1 Mb: {100*np.nanmean(flags):.1f}%")
    for k_ in ("enrichment + cosine tie-break (repo)", "random walk with restart (r=0.5)", "GNN default (early-stopped) cosine centroid",
               "GNN 500 epochs cosine centroid", "no model: GWAS trait-profile cosine"):
        r = np.concatenate(res[k_]["rank_hidden"])
        a, b = r[ok & (flags == 1)], r[ok & (flags == 0)]
        print(f"  {k_:<46} top-50 rate: seed within 1Mb {100*(a<=50).mean() if a.size else float('nan'):5.2f}%   no seed nearby {100*(b<=50).mean():5.2f}%")
    return res

out = {"random": run("random gene split (as in the commit)", make_split(index, diseases, seed=0)),
       "locus": run("locus split (whole 1 Mb loci hidden)", locus_split(index, diseases, pos, seed=0))}
np.save(f"{DATA}/res_eval2.npy", {s: {k_: {m: v[m] for m in ("recall", "hits", "mrr", "auc")} for k_, v in r.items()} for s, r in out.items()}, allow_pickle=True)
