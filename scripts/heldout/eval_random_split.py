"""Random-split comparison with the default GNN, including a cross-check of the vectorised scorer against
src.utils.discovery.predict_gene_disease_links. Needs `train_gnn.py full ...` and `train_gnn.py masked ...` (defaults)."""
import numpy as np, torch
from evalcore import *
from src.utils.discovery import predict_gene_disease_links

G, node_list, n2i, index = load()
diseases = select_diseases(index, ["disease"], 10)
split = make_split(index, diseases, seed=0)
A = adjacency(G, node_list, n2i)
S, H = indicator(split, diseases, n2i, 0), indicator(split, diseases, n2i, 1)
print(f"{len(diseases)} diseases, {int(S.sum())} seed links, {int(H.sum())} hidden links, chance recall@50 = {100*50/len(node_list):.2f}%")
E, cnt, deg = enrichment(A, S)
Z = {t: np.load(f"{DATA}/z_{t}.npy") for t in ("full", "full_infmask", "masked")}

# cross-check the vectorised scorer against the repo function on three diseases
for d in (diseases[0], diseases[100], diseases[-1]):
    j = diseases.index(d)
    idx = {d: {"category": "disease", "genes": {g: 1.0 for g in split[d][0]}}}
    zt = torch.from_numpy(Z["full"]); zt = torch.nn.functional.normalize(zt, dim=-1)
    rows = predict_gene_disease_links(zt, node_list, n2i, G, idx, [d], top_k=50)
    cand = np.flatnonzero(S[:, j] == 0)
    cos = centroid_scores(Z["full"], S[:, [j]], "cos")[:, 0]
    mine = [node_list[i] for i in cand[np.lexsort((-cos[cand], -E[cand, j]))][:50]]
    same = sum(a == b["gene"] for a, b in zip(mine, rows))
    print(f"cross-check {d[:30]!r}: {same}/50 positions identical to predict_gene_disease_links")

res = {}
res["enrichment + cosine tie-break (repo)"] = evaluate(E, S, H, secondary=centroid_scores(Z["full"], S, "cos"))
base = res["enrichment + cosine tie-break (repo)"]
res["enrichment, random tie-break"] = evaluate(E, S, H)
res["random"] = evaluate(np.zeros_like(S), S, H)
res["degree only"] = evaluate(np.repeat(deg[:, None], S.shape[1], 1), S, H)
res["seed-neighbour count"] = evaluate(cnt, S, H)
res["random walk with restart (r=0.5)"] = evaluate(rwr(A, S), S, H)
for t, label in (("full", "hidden labels in inputs"), ("full_infmask", "labels masked at inference"), ("masked", "labels masked in training")):
    res[f"GNN cosine centroid [{label}]"] = evaluate(centroid_scores(Z[t], S, "cos"), S, H)
    res[f"GNN mean link logit [{label}]"] = evaluate(centroid_scores(Z[t], S, "dot"), S, H)
for k_, v in res.items():
    print(summarize(k_, v, None if v is base else base))
np.save(f"{DATA}/res_eval1.npy", {k_: {m: v[m] for m in ("recall", "hits", "mrr", "auc")} for k_, v in res.items()}, allow_pickle=True)

# --- same-locus decomposition on the random split
pos = gene_positions(node_list)
flags = np.concatenate(near_seed(split, diseases, pos))
ok = ~np.isnan(flags)
print(f"\nhidden genes with a seed of the same disease within 1 Mb: {100*np.nanmean(flags):.1f}% ({int(ok.sum())} located)")
for name in ("enrichment + cosine tie-break (repo)", "seed-neighbour count", "random walk with restart (r=0.5)", "degree only", "GNN cosine centroid [labels masked at inference]"):
    r = np.concatenate(res[name]["rank_hidden"])
    print(f"  {name:<50} P(rank<=50 | seed within 1Mb) {100*(r[ok & (flags==1)]<=50).mean():5.2f}%   P(rank<=50 | none) {100*(r[ok & (flags==0)]<=50).mean():5.2f}%")
