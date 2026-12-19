# Held-out benchmark for disease-gene ranking

How well does each ranking method recover disease genes it was not shown?
`benchmark.py` is the yardstick; the other scripts back the earlier review of
commit `80268b9` (STRING enrichment vs embedding similarity).

Everything is written to `$MS_EVAL_DIR` (default `.datasets/heldout_eval/`,
git-ignored). CPU only.

```bash
cd scripts/heldout
python build_graph.py        # downloads ~250 MB once, builds full_s800_gwas with the app's own code
python benchmark.py          # all protocols, 5 split seeds, about an hour on 4 cores
python benchmark.py --quick  # one seed per protocol
```

## Data

- Graph: `build_full_graph(min_string_score=800)`, 20,306 genes, 160,116
  STRING edges. Gene-trait pairs are read from the GWAS Catalog file with the
  app's filters (p ≤ 5e-8, every gene in `MAPPED_GENE`), keeping the study and
  its publication date: 341,335 pairs over 13,843 traits (release of December
  2026).
- A trait is an ontology term. A row annotated with several terms counts for
  each of them, which is also how the app now builds its graphs.
- Evaluated diseases: category `disease` with at least 10 known genes (432).

## Protocols

| Protocol | What the method sees | What it must find |
|---|---|---|
| Random split | All pairs except a random 20 % of each disease's genes | Those genes. 47 % of them have a known gene of the same disease within 1 Mb, so this mostly measures same-locus recovery. Kept for continuity only. |
| Locus split | All pairs except whole loci of each disease (genes chained while at most 1 Mb apart), about 20 % of its genes | Those genes; none has a seed gene of the same disease within 1 Mb |
| Locus split, study-aware | As above, and everything else the same studies reported for a hidden gene is removed too | Those genes. Removes the case where one paper reports a locus under several closely related labels |
| Time split | Pairs published before the cutoff (2023 or 2025) | Disease genes first reported afterwards; diseases need 10 genes before and 3 new genes after |
| Time split, new loci only | Same | Only the new genes with no earlier gene of that disease within 1 Mb |

Candidates are all genes that are not seeds. Metrics are averaged over
diseases: hits@50 (hidden genes among the top 50), recall@50 (the same as a
share of the hidden genes), MRR of the first hidden gene, AUROC. Split
protocols are averaged over 5 seeds (3 for the random split); the time split
has no seed.

## Results

Hits in the top 50, mean over diseases (recall@50 in brackets):

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware | Locus | Random |
|---|---|---|---|---|---|---|---|
| Number of GWAS traits (popularity) | 2.33 (4.7 %) | 1.67 (4.5 %) | 1.39 (3.7 %) | 0.99 (2.1 %) | 0.79 (5.9 %) | 0.82 (6.2 %) | 0.78 (6.7 %) |
| STRING enrichment (previous ranking) | 1.34 (2.2 %) | 0.71 (1.4 %) | 1.15 (3.0 %) | 0.69 (1.5 %) | 0.47 (3.3 %) | 0.54 (4.0 %) | 0.85 (7.7 %) |
| Random walk with restart on STRING | 1.02 (2.2 %) | 0.47 (1.3 %) | 0.82 (1.8 %) | 0.47 (0.7 %) | 0.31 (3.1 %) | 0.35 (3.7 %) | 0.66 (7.7 %) |
| STRING neighbours' trait profile | 0.66 (1.2 %) | 0.39 (0.8 %) | 0.53 (0.8 %) | 0.41 (0.7 %) | 0.17 (1.6 %) | 0.19 (1.9 %) | 0.25 (3.2 %) |
| Trait-profile cosine | 4.20 (7.7 %) | 3.35 (6.9 %) | 3.96 (6.1 %) | 3.34 (6.5 %) | 1.85 (12.6 %) | 3.14 (21.8 %) | 3.46 (29.4 %) |
| Item-kNN over traits | 4.57 (9.6 %) | 3.42 (8.8 %) | 2.54 (6.1 %) | 1.93 (3.9 %) | 1.21 (10.1 %) | 1.39 (12.1 %) | 1.43 (15.0 %) |
| **EASE over traits, then STRING enrichment (shipped)** | **6.08 (11.7 %)** | **4.39 (9.8 %)** | **5.38 (10.0 %)** | **3.96 (8.3 %)** | **3.12 (19.2 %)** | **5.44 (33.5 %)** | **6.23 (44.9 %)** |
| Logistic blend of all scores | 6.07 (11.8 %) | 4.50 (9.9 %) | 5.48 (11.2 %) | 4.09 (8.5 %) | 3.17 (19.6 %) | 5.37 (33.5 %) | 6.18 (44.6 %) |
| Boosted blend of all scores | 5.79 (12.1 %) | 4.53 (10.2 %) | 4.93 (10.1 %) | 3.42 (7.2 %) | 3.15 (20.2 %) | 5.42 (34.2 %) | 6.24 (45.1 %) |
| Boosted blend, trait scores only | 5.87 (11.9 %) | 4.45 (10.3 %) | 4.92 (9.8 %) | 3.43 (6.9 %) | 3.15 (20.3 %) | 5.42 (34.2 %) | 6.23 (45.3 %) |

Standard deviation of recall@50 across split seeds is 0.1 to 0.6 points.
Paired bootstrap over diseases, shipped ranking minus STRING enrichment, in
recall@50 points: +9.5 [7.5, 11.5] on the 2023 time split, +8.4 [6.5, 10.4]
on its new-loci subset, +15.9 [15.0, 16.9] on the study-aware locus split.

What the table says:

- The gene × trait matrix carries most of the signal. EASE, a closed-form
  item-item model over traits, is the best single score under every
  protocol.
- STRING adds nothing measurable. A blend fitted without the three STRING
  scores matches the blend with them, and the logistic blend gives the
  standardised STRING scores weights between -0.02 and +0.08, against +0.25
  to +0.37 for the trait-profile cosine and +0.07 to +0.54 for EASE. STRING
  enrichment alone finds fewer genes than simply listing the genes with the
  most traits on every protocol except the random split.
- The blends do not beat EASE in the top 50. They do repair its ordering
  further down the list (AUROC 0.80 to 0.86 against 0.67 to 0.74 on the time
  and study-aware protocols), which matters only if candidates far beyond the
  top are used.
- Stricter protocols cut the numbers a lot. Hiding what the same studies
  reported takes EASE from 33.5 % to 19.2 % on the locus split, so about 40 %
  of its plain locus-split recall came from one paper reporting a locus under
  several labels. Quote the time split or the study-aware split.

EASE's ridge strength (100) was chosen on an inner split of locus seed 0 and
then fixed. The blends are fitted on an inner split of each task's own inputs
(for the time split, an earlier cutoff), never on its hidden genes.

## Files

| File | Purpose |
|---|---|
| `benchmark.py` | Runs every method under every protocol |
| `assoc.py` | Gene-trait pairs with study and date from the raw catalog file |
| `protocols.py` | The splits above |
| `methods.py` | The ranking methods and the blends; EASE calls `src/utils/discovery.ease_weights` |
| `evalcore.py`, `common.py` | Metrics, STRING scores, gene positions, paths |
| `build_graph.py` | Download and graph build |

## Earlier review: enrichment vs embedding similarity

These scripts compare the previous ranking with the GNN embeddings. The
numbers below were produced before the term-level change, on a graph with one
trait per `MAPPED_TRAIT` string (592 diseases), so they are not comparable
with the table above, and a rerun on a graph built today gives different
figures.

```bash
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

Recall@50, split seed 0:

| Method | Random split | Locus split |
|---|---|---|
| STRING enrichment + cosine tie-break | 8.10 % | 3.75 % |
| GNN (page defaults), cosine to centroid | 5.14 % | 4.45 % |
| GNN (500 epochs), cosine to centroid | 3.90 % | 2.75 % |
| GNN never trained (random weights), cosine | 5.22 % | |
| GNN (page defaults), GWAS tokens removed | 0.44 % | |
| Hetero gene-trait GNN (1200 epochs), cosine readout | 7.15 % | 6.34 % |
| GWAS trait-profile cosine, no model | 29.19 % | 20.04 % |

- The Training page defaults stop the GNN at epoch 14 and restore epoch 3
  (test AUC 0.844). Without early stopping at lr 0.01 it reaches 0.959.
- All of the default GNN's disease signal comes from its GWAS token inputs;
  a network with random weights scores the same.
- `eval_random_split.py` cross-checks against the ranking of commit `80268b9`
  and no longer matches the current `predict_gene_disease_links`.
