"""Task-trained deep model, following docs/superpowers/specs/2026-03-30-gene-disease-hetero-graph-design.md:
gene + trait nodes, STRING gene-gene edges, GWAS gene-trait edges, HeteroConv-style SAGE layers, dot-product decoder,
trained on gene-trait link prediction with the evaluation's hidden pairs removed from the graph entirely."""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from evalcore import *
from src.utils.graph_features import nx_to_pyg_data

split_kind, seed = sys.argv[1], int(sys.argv[2])
HID = 128
EPOCHS, LR = int(sys.argv[3]), float(sys.argv[4])
torch.manual_seed(seed); np.random.seed(seed)
G, node_list, n2i, index = load()
diseases = select_diseases(index, ["disease"], 10)
pos = gene_positions(node_list)
split = make_split(index, diseases, seed=0) if split_kind == "random" else locus_split(index, diseases, pos, seed=0)
S, H = indicator(split, diseases, n2i, 0), indicator(split, diseases, n2i, 1)
hidden_pairs = {(n2i[g], d) for d, (_, hid) in split.items() for g in hid}

traits = sorted(index)                      # every GWAS trait is a node, as in the spec
t2i = {t: i for i, t in enumerate(traits)}
pairs = np.array([(n2i[g], t2i[t]) for t in traits for g in index[t]["genes"] if (n2i[g], t) not in hidden_pairs])
rng = np.random.default_rng(seed)
perm = rng.permutation(len(pairs)); n_val = len(pairs) // 20
val_pairs, train_pairs = pairs[perm[:n_val]], pairs[perm[n_val:]]
print(f"{len(node_list)} genes, {len(traits)} traits, {len(train_pairs)} train links, {n_val} val links, {len(hidden_pairs)} hidden test links", flush=True)

data, _, _ = nx_to_pyg_data(G)
x_gene = data.x                              # expression + degree (no AlphaFold in this rebuild); no GWAS tokens
pp = data.edge_index
cats = ["disease", "trait", "phenotype", "measurement", "biological_process", "other"]
x_trait = torch.zeros(len(traits), len(cats))
for t in traits:
    x_trait[t2i[t], cats.index(index[t]["category"])] = 1.0

class HeteroGNN(nn.Module):
    def __init__(self, n_traits, layers=2):
        super().__init__()
        self.gene_in = nn.Linear(x_gene.size(1), HID)
        self.trait_in = nn.Linear(x_trait.size(1), HID)
        self.trait_emb = nn.Embedding(n_traits, HID)
        self.gg = nn.ModuleList(SAGEConv(HID, HID) for _ in range(layers))
        self.tg = nn.ModuleList(SAGEConv((HID, HID), HID) for _ in range(layers))
        self.gt = nn.ModuleList(SAGEConv((HID, HID), HID) for _ in range(layers))
        self.ng = nn.ModuleList(nn.LayerNorm(HID) for _ in range(layers - 1))
        self.nt = nn.ModuleList(nn.LayerNorm(HID) for _ in range(layers - 1))
    def forward(self, gt_edges):
        g = self.gene_in(x_gene); t = self.trait_in(x_trait) + self.trait_emb.weight
        tg_edges = gt_edges.flip(0)
        for i in range(len(self.gg)):
            g_new = self.gg[i](g, pp) + self.tg[i]((t, g), tg_edges)
            t_new = self.gt[i]((g, t), gt_edges)
            if i < len(self.gg) - 1:
                g_new, t_new = self.ng[i](F.relu(g_new)), self.nt[i](F.relu(t_new))
            g, t = g_new, t_new
        return g, t

model = HeteroGNN(len(traits))
opt = torch.optim.Adam(model.parameters(), lr=LR)
train_t = torch.from_numpy(train_pairs).T.long()
val_t = torch.from_numpy(val_pairs).T.long()
# Pairs a sampled negative must not be: every link the model may see. The hidden test pairs are deliberately not in
# this list. They are unobserved pairs like any other candidate; keeping them out of the negatives would tell the
# model which unobserved pairs are true.
visible_keys = torch.from_numpy(np.sort(pairs[:, 0].astype(np.int64) * len(traits) + pairs[:, 1]))

def negatives(pos_edges, gen):
    half = pos_edges.size(1) // 2            # corrupt the gene for half, the trait for the other half (spec section 4)
    neg = pos_edges.clone()
    neg[0, :half] = torch.randint(0, len(node_list), (half,), generator=gen)
    neg[1, half:] = torch.randint(0, len(traits), (pos_edges.size(1) - half,), generator=gen)
    for _ in range(50):                      # a corrupted pair that is itself a visible link is drawn again
        clash = torch.isin(neg[0] * len(traits) + neg[1], visible_keys).nonzero().squeeze(1)
        if not len(clash):
            break
        gene_side, trait_side = clash[clash < half], clash[clash >= half]
        neg[0, gene_side] = torch.randint(0, len(node_list), (len(gene_side),), generator=gen)
        neg[1, trait_side] = torch.randint(0, len(traits), (len(trait_side),), generator=gen)
    return neg

gen = torch.Generator().manual_seed(seed)
val_neg = negatives(val_t, gen)
best, best_state, t0 = -1, None, time.time()
for epoch in range(EPOCHS):
    model.train(); opt.zero_grad()
    m = torch.rand(train_t.size(1), generator=gen) < 0.7     # message-passing links; the rest are supervision links
    g, t = model(train_t[:, m])
    sup = train_t[:, ~m]; neg = negatives(sup, gen)
    logits = torch.cat([(g[sup[0]] * t[sup[1]]).sum(-1), (g[neg[0]] * t[neg[1]]).sum(-1)])
    labels = torch.cat([torch.ones(sup.size(1)), torch.zeros(neg.size(1))])
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss.backward(); opt.step()
    if epoch % 10 == 9:
        model.eval()
        with torch.no_grad():
            g, t = model(train_t)
            sc = torch.cat([(g[val_t[0]] * t[val_t[1]]).sum(-1), (g[val_neg[0]] * t[val_neg[1]]).sum(-1)]).numpy()
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(np.r_[np.ones(val_t.size(1)), np.zeros(val_t.size(1))], sc)
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 100 == 99:
            print(f"epoch {epoch+1} loss {loss.item():.4f} val AUC {auc:.4f} ({round(time.time()-t0)}s)", flush=True)
model.load_state_dict(best_state); model.eval()
with torch.no_grad():
    g, t = model(torch.cat([train_t, val_t], dim=1))   # all non-hidden links carry messages at inference
    scores = (g @ t[[t2i[d] for d in diseases]].T).numpy()
np.save(f"{DATA}/hetero_{split_kind}_{seed}.npy", scores)
gn, tn = F.normalize(g, dim=-1), F.normalize(t[[t2i[d] for d in diseases]], dim=-1)
print(summarize(f"hetero GNN, cosine readout [{split_kind} split]", evaluate((gn @ tn.T).numpy(), S, H)))
res = evaluate(scores, S, H)
print(summarize(f"hetero GNN (task-trained) [{split_kind} split, seed {seed}] best val AUC {best:.3f}", res))
flags = np.concatenate(near_seed(split, diseases, pos)); ok = ~np.isnan(flags)
r = np.concatenate(res["rank_hidden"]); a, b = r[ok & (flags == 1)], r[ok & (flags == 0)]
print(f"  top-50 rate: seed within 1Mb {100*(a<=50).mean() if a.size else float('nan'):5.2f}%   no seed nearby {100*(b<=50).mean():5.2f}%")
np.save(f"{DATA}/res_hetero_{split_kind}_{seed}.npy", {m: res[m] for m in ("recall", "hits", "mrr", "auc")}, allow_pickle=True)
