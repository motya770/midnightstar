"""Where does the default GNN's disease signal come from? Re-encode with the GWAS tokens removed, and with a never-trained network."""
import numpy as np, torch
from evalcore import *
from src.models import gnn
from src.models.gnn import GNNLinkPredictor
from src.utils.graph_features import nx_to_pyg_data
gnn.GWASEncoder.forward = sparse_gwas_forward
G, node_list, n2i, index = load()
diseases = select_diseases(index, ["disease"], 10)
split = make_split(index, diseases, seed=0)
S, H = indicator(split, diseases, n2i, 0), indicator(split, diseases, n2i, 1)
data, _, _ = nx_to_pyg_data(mask_graph(G, split))   # vocabulary differs from the trained one only in ordering of unseen-first traits
dfull, _, _ = nx_to_pyg_data(G)
def model(state=None, seed=0):
    torch.manual_seed(seed)
    m = GNNLinkPredictor(in_channels=dfull.x.size(1), hidden_channels=64, num_layers=2, aggr="mean",
                         gwas_vocab_size=dfull.gwas_vocab_size, gwas_num_categories=dfull.gwas_num_categories)
    if state: m.load_state_dict(torch.load(f"{DATA}/gnn_{state}.pt"))
    return m.eval()
notok = dfull.clone(); notok.gwas_token_ids = torch.zeros_like(dfull.gwas_token_ids); notok.gwas_scores = torch.zeros_like(dfull.gwas_scores)
with torch.no_grad():
    for label, m, d in (("default GNN, GWAS tokens removed from inputs", model("full"), notok),
                        ("500-epoch GNN, GWAS tokens removed from inputs", model("full_long"), notok),
                        ("never-trained GNN (random weights), labels masked", model(None, 1), None)):
        if d is None:
            # random weights: any vocabulary works, so use the masked graph's own tensors
            m = GNNLinkPredictor(in_channels=data.x.size(1), hidden_channels=64, num_layers=2, aggr="mean",
                                 gwas_vocab_size=data.gwas_vocab_size, gwas_num_categories=data.gwas_num_categories).eval()
            d = data
        z = m.encode(d).numpy()
        print(summarize(label + " cosine centroid", evaluate(centroid_scores(z, S, "cos"), S, H)))
