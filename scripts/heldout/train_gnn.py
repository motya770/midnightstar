"""Train the repo's GNNLinkPredictor and save full-graph embeddings.

Usage: train_gnn.py <tag> <seed> <epochs> <lr> <es|noes>; a tag starting with "masked" trains with the hidden
labels removed from the inputs. Training page defaults are: 42 100 0.001 es.

The padded GWASEncoder needs ~15 GB on this graph (20K genes x 1350 token slots), so its forward is
replaced by a sparse one that computes the same score-weighted mean over the real tokens only.
"""
import sys, time, json
import numpy as np, torch
from common import *
from src.models import gnn
from src.models.gnn import GNNLinkPredictor
from src.models.trainer import Trainer, TrainConfig
from src.utils.graph_features import nx_to_pyg_data

sparse_forward = sparse_gwas_forward

def check_equivalence():
    torch.manual_seed(0)
    enc = gnn.GWASEncoder(50, 7)
    ids = torch.randint(0, 50, (40, 9)); ids[:, 5:] = 0; ids[3] = 0
    sc = torch.rand(40, 9) * (ids != 0); cats = torch.randint(0, 7, (40, 9))
    dense = gnn.GWASEncoder.forward(enc, ids, sc, cats)
    assert torch.allclose(dense, sparse_forward(enc, ids, sc, cats), atol=1e-5), "sparse encoder differs"

check_equivalence()
gnn.GWASEncoder.forward = sparse_forward

tag, seed = sys.argv[1], int(sys.argv[2])
EPOCHS, LR, ES = int(sys.argv[3]), float(sys.argv[4]), sys.argv[5] == "es"
G, node_list, n2i, index = load()
diseases = select_diseases(index, ["disease"], 10)
split = make_split(index, diseases, seed=0)
Gm = mask_graph(G, split)
train_graph = Gm if tag.startswith("masked") else G
data, nl, _ = nx_to_pyg_data(train_graph)
assert nl == node_list
torch.manual_seed(seed)
model = GNNLinkPredictor(in_channels=data.x.size(1), hidden_channels=64, num_layers=2, aggr="mean",
                         gwas_vocab_size=data.gwas_vocab_size, gwas_num_categories=data.gwas_num_categories)
cfg = TrainConfig(epochs=EPOCHS, lr=LR, early_stopping=ES, patience=10, seed=seed, device="cpu")
trainer = Trainer(model, cfg)
t = time.time()
hist = trainer.train(data)
metrics = trainer.evaluate(data)
print(tag, "epochs run", len(hist["val_auc"]), "best epoch", hist["best_epoch"], "test", metrics, "sec", round(time.time() - t), flush=True)
model.eval()
with torch.no_grad():
    np.save(f"{DATA}/z_{tag}.npy", model.encode(data).numpy())
    if not tag.startswith("masked"):  # same weights, hidden labels removed from the inputs at inference
        dm, _, _ = nx_to_pyg_data(Gm)
        # token ids are assigned in first-seen order, so re-map the masked graph onto the training vocabulary
        vocab = {}
        for n in node_list:
            for entries in G.nodes[n].get("gwas", {}).values():
                for e in entries:
                    vocab.setdefault(e["trait"], len(vocab) + 1)
        ids = torch.zeros_like(data.gwas_token_ids); sc = torch.zeros_like(data.gwas_scores); cats = torch.zeros_like(data.gwas_cat_ids)
        tok2cat = {}
        for i in range(data.gwas_token_ids.size(0)):
            for j in (data.gwas_token_ids[i] != 0).nonzero().flatten().tolist():
                tok2cat[int(data.gwas_token_ids[i, j])] = int(data.gwas_cat_ids[i, j])
        for i, n in enumerate(node_list):
            j = 0
            for entries in Gm.nodes[n].get("gwas", {}).values():
                for e in entries:
                    ids[i, j] = vocab[e["trait"]]; sc[i, j] = e["score"]; cats[i, j] = tok2cat[vocab[e["trait"]]]; j += 1
        d2 = data.clone(); d2.gwas_token_ids, d2.gwas_scores, d2.gwas_cat_ids = ids, sc, cats
        np.save(f"{DATA}/z_{tag}_infmask.npy", model.encode(d2).numpy())
torch.save(model.state_dict(), f"{DATA}/gnn_{tag}.pt")
json.dump({"history": hist, "metrics": metrics}, open(f"{DATA}/gnn_{tag}.json", "w"))
