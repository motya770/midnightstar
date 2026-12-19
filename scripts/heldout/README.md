# Held-out check for disease-gene ranking

Scripts that re-run the comparison described in commit `80268b9` (STRING
enrichment vs embedding similarity) on a graph rebuilt from the public bulk
files, and add the baselines and controls that comparison lacked.

Everything is written to `$MS_EVAL_DIR` (default `.datasets/heldout_eval/`,
git-ignored). CPU only; about 45 minutes end to end.

```bash
cd scripts/heldout
python build_graph.py                          # downloads ~250 MB, builds full_s800_gwas
python train_gnn.py full 42 100 0.001 es       # Training page defaults
python train_gnn.py masked 42 100 0.001 es     # same, hidden labels removed from the inputs
python train_gnn.py full_long 42 500 0.01 noes # trained to convergence
python eval_random_split.py                    # default GNN readouts, cross-check against src/utils/discovery.py
python eval_all_methods.py                     # every method, random split and locus split
python eval_trait_profile.py                   # trait-profile baseline with overlapping traits removed
python eval_gnn_signal_source.py               # GNN with GWAS tokens removed / never trained
python train_hetero_gnn.py random 0 1200 0.01  # task-trained gene-trait model (design spec of 2026-03-30)
python train_hetero_gnn.py locus 0 1200 0.01
```

## Protocol

- Graph: `build_full_graph(min_string_score=800)`, 20,306 genes, 160,116 edges.
  AlphaFold features are not included (per-gene API download).
- Diseases: category `disease` with at least 10 known genes (592 with the GWAS
  Catalog release of December 2026).
- **Random split**: hide 20 % of each disease's genes, as in the commit.
- **Locus split**: chain each disease's genes into loci (same chromosome,
  neighbours at most 1 Mb apart, positions from HPA) and hide whole loci until
  20 % of the genes are hidden. No hidden gene then has a seed gene of the same
  disease within 1 Mb.
- Candidates are all genes that are not seeds. Metrics are averaged over
  diseases: recall@50 (share of hidden genes in the top 50), hits@50, MRR of
  the first hidden gene, AUROC.
- GNN embeddings are always computed with the hidden (gene, disease) labels
  removed from the GWAS token inputs unless stated otherwise.

## Results (seed 0)

| Method | Random split recall@50 | MRR | AUROC | Locus split recall@50 | MRR | AUROC |
|---|---|---|---|---|---|---|
| Chance | 0.25 % | | 0.50 | 0.25 % | | 0.50 |
| Degree only | 0.32 % | 0.011 | 0.60 | 0.16 % | 0.011 | 0.59 |
| Seed-neighbour count | 6.61 % | 0.067 | 0.58 | 3.67 % | 0.045 | 0.55 |
| Random walk with restart | 8.30 % | 0.062 | 0.66 | 3.31 % | 0.028 | 0.64 |
| **STRING enrichment + cosine tie-break (shipped)** | **8.10 %** | 0.110 | 0.74 | **3.75 %** | 0.069 | 0.73 |
| GNN (page defaults), cosine to centroid | 5.14 % | 0.060 | 0.74 | 4.45 % | 0.046 | 0.74 |
| GNN (500 epochs), cosine to centroid | 3.90 % | 0.037 | 0.64 | 2.75 % | 0.032 | 0.64 |
| GNN (500 epochs), mean link logit | 1.70 % | 0.013 | 0.65 | 1.37 % | 0.014 | 0.64 |
| GNN never trained (random weights), cosine | 5.22 % | 0.049 | 0.75 | | | |
| GNN (page defaults), GWAS tokens removed | 0.44 % | 0.004 | 0.59 | | | |
| Hetero gene-trait GNN (1200 epochs), cosine readout | 7.15 % | 0.067 | 0.84 | 6.34 % | 0.062 | 0.82 |
| Hetero gene-trait GNN (1200 epochs), dot-product readout | 5.89 % | 0.056 | 0.84 | 5.58 % | 0.044 | 0.82 |
| GWAS trait-profile cosine, no model | 29.19 % | 0.331 | 0.90 | 20.04 % | 0.215 | 0.86 |

Notes:

- On the random split 46.8 % of hidden genes have a seed gene of the same
  disease within 1 Mb. Enrichment ranks 7.1 % of those in the top 50 and 3.0 %
  of the rest; the default GNN's cosine ranks 3.8 % and 3.4 %.
- The Training page defaults stop the GNN at epoch 14 and restore epoch 3
  (test AUC 0.844). Without early stopping at lr 0.01 it reaches 0.959.
- The trait-profile baseline is the cosine between a gene's IDF-weighted
  vector of GWAS traits and the mean vector of the seed genes. Dropping the
  traits that share at least half of their genes with the target disease
  (median 20 traits) keeps about two thirds of its recall; see
  `eval_trait_profile.py`.
- Single split seed, single model seed. The paired bootstrap intervals printed
  by the scripts are over diseases only.
