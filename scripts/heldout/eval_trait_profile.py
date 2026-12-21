"""How much of the trait-profile signal survives when traits that overlap the target disease are removed?"""
import numpy as np
from scipy.sparse import csr_matrix, diags
from evalcore import *

G, node_list, n2i, index = load()
diseases = select_diseases(index, ["disease"], 10)
pos = gene_positions(node_list)
traits = sorted(index); t2i = {t: i for i, t in enumerate(traits)}
r, c = zip(*[(n2i[g], t2i[t]) for t in traits for g in index[t]["genes"]])
Tfull = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(node_list), len(traits)))
size = np.asarray(Tfull.sum(0)).ravel()
dcols = [t2i[d] for d in diseases]
O = np.asarray((Tfull.T @ Tfull[:, dcols]).todense())          # traits x diseases: shared genes
contain = O / np.minimum(size[:, None], size[dcols][None, :]).clip(1)

def run(name, split):
    S, H = indicator(split, diseases, n2i, 0), indicator(split, diseases, n2i, 1)
    T = Tfull.tolil()
    for d, (_, hid) in split.items():
        for g in hid:
            T[n2i[g], t2i[d]] = 0
    T = T.tocsr(); T.eliminate_zeros()
    idf = np.log(len(node_list) / np.maximum(np.asarray(T.sum(0)).ravel(), 1))
    Tw = T @ diags(idf)
    print(f"\n=== {name}")
    for label, thr in (("all other traits", None), ("drop traits sharing >=50% of genes", 0.5), ("drop traits sharing >=20% of genes", 0.2), ("drop traits sharing >=5% of genes", 0.05)):
        keep = np.ones((len(traits), len(diseases)))
        keep[dcols, range(len(diseases))] = 0
        if thr is not None:
            keep[(contain >= thr) & (O >= 2)] = 0
        C = np.asarray((Tw.T @ S)) * keep
        num = np.asarray(Tw @ C)
        norm = np.sqrt(np.asarray(Tw.multiply(Tw) @ keep)).clip(1e-12)
        score = num / norm / np.linalg.norm(C, axis=0, keepdims=True).clip(1e-12)
        res = evaluate(score, S, H)
        print(summarize(f"trait-profile cosine, {label}", res), f"  (median traits dropped per disease: {int(np.median((keep == 0).sum(0)))})")
    return

run("random gene split", make_split(index, diseases, seed=0))
run("locus split", locus_split(index, diseases, pos, seed=0))
ex = "type 2 diabetes mellitus"; j = diseases.index(ex)
top = np.argsort(-contain[:, j] * (O[:, j] >= 2))[:8]
print("\nmost-overlapping traits for", ex, [(traits[i][:50], int(O[i, j]), int(size[i])) for i in top if traits[i] != ex])
