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

## Experiments: can the ranking be improved?

`experiments.py` scores new inputs and new model families against the shipped
EASE ranking on the protocols that matter: both time splits, their new-loci
subsets, and the study-aware locus split (three split seeds). The catalog is
re-read down to p ≤ 1e-5 so that sub-threshold hits are available: 530,795
genome-wide significant rows (the same 341,335 pairs as above) and 101,418
sub-threshold rows (98,009 pairs, 86,867 of them for a gene-trait pair that
has no significant hit).

```bash
python experiments.py tune-classical   # grids on the inner splits, about 25 minutes on 4 cores
python experiments.py tune-deep        # the same for the two deep models, about 1.5 hours
python experiments.py final            # chosen settings on the real splits, about 1.5 hours, nearly all of it training
python experiments.py report           # the tables below
```

### What was tried

| Candidate | What it changes |
|---|---|
| EASE, weighted by p-value | A gene-trait pair counts between a floor and 1 instead of 1, growing with its best −log10 p |
| EASE, weighted by number of studies | The same, growing with the number of studies that reported the pair (floor for one study, 1 from four on) |
| EASE + sub-threshold columns | Catalog rows with 5e-8 < p ≤ 1e-5 become a second block of input columns, including the disease's own sub-threshold column |
| Own sub-threshold hit first, then EASE | The floor for that information: genes with a sub-threshold hit for the disease go to the top |
| EASE + neighbours' traits | A block of columns "a gene within 250 kb has trait t". The disease's own neighbour column is forced to zero weight, otherwise the model would only learn "sits next to a known gene" |
| EASE + best neighbour's EASE score | The cheap version of the same idea: add a share of the best EASE score among the genes within 250 kb |
| Three-step walk | P3 / RP3β on the gene-trait graph. RP3β's popularity penalty is constant within a ranking of genes, so the tuned version varies the three degree exponents instead |
| Denoising autoencoder | Mult-DAE (Liang et al. 2018): one hidden layer, drop half of a gene's traits, reconstruct all of them |
| Masked-trait set transformer | A gene is the set of its trait tokens. A pre-norm transformer encoder without positions reads the tokens that are left after masking plus a [CLS] token and predicts the masked traits. No hand-built features |
| Blends | Logistic regression or boosted trees over the standardised scores, fitted on the inner split as in `benchmark.py` |

### Results

Hits in the top 50, mean over diseases (recall@50 in brackets). The baseline
row reproduces the benchmark above (6.08 and 4.39 on the 2023 time split;
3.10 on the study-aware split with three seeds, 3.12 there with five).
`*`: trained and scored on one study-aware split (seed 0), where shipped EASE
has 3.13 hits; `–`: not run.

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| **EASE over traits (shipped)** | 6.08 (11.7 %) | 4.39 (9.8 %) | 5.38 (10.0 %) | 3.96 (8.3 %) | 3.10 (18.9 %) |
| EASE, ridge strength re-tuned | 6.08 (11.7 %) | 4.39 (9.8 %) | 5.44 (10.9 %) | 3.81 (8.2 %) | 3.19 (19.3 %) |
| EASE, weighted by p-value | 6.57 (13.0 %) | 4.56 (10.7 %) | 5.56 (11.6 %) | 4.03 (8.7 %) | 3.40 (20.5 %) |
| EASE, weighted by number of studies | 6.93 (13.4 %) | 5.05 (11.3 %) | 5.77 (11.8 %) | 4.21 (8.5 %) | 3.62 (21.6 %) |
| EASE + sub-threshold columns | 6.20 (12.0 %) | 4.40 (9.9 %) | 5.18 (10.9 %) | 3.80 (8.2 %) | 3.15 (19.1 %) |
| EASE, weighted by p-value + sub-threshold columns | 6.60 (13.1 %) | 4.36 (9.8 %) | 5.35 (12.0 %) | 3.82 (7.9 %) | 3.41 (20.5 %) |
| EASE, weighted by number of studies + sub-threshold columns | 6.81 (13.2 %) | 5.10 (11.3 %) | 5.82 (11.5 %) | 4.49 (9.3 %) | 3.63 (21.3 %) |
| EASE + neighbours' traits | 5.91 (11.8 %) | 4.36 (9.7 %) | 5.24 (11.0 %) | 3.80 (8.2 %) | 3.16 (19.2 %) |
| EASE + sub-threshold + neighbours' traits | 6.02 (11.9 %) | 4.37 (9.8 %) | 5.39 (10.9 %) | 3.82 (8.1 %) | 3.12 (18.5 %) |
| EASE + best neighbour's EASE score | 5.90 (11.9 %) | 3.81 (8.6 %) | 5.34 (10.8 %) | 3.52 (7.4 %) | 2.82 (16.9 %) |
| Three-step walk (P3) | 1.48 (3.7 %) | 0.82 (1.8 %) | 1.05 (1.8 %) | 0.78 (1.8 %) | 0.55 (5.0 %) |
| Three-step walk, normalisation tuned | 5.78 (12.2 %) | 4.59 (10.6 %) | 4.19 (9.1 %) | 3.12 (6.1 %) | 2.78 (19.1 %) |
| Own sub-threshold hit first, then EASE | 4.91 (10.9 %) | 3.46 (9.1 %) | 4.09 (8.1 %) | 3.09 (6.2 %) | 2.56 (17.2 %) |
| Denoising autoencoder, mean of its seeds | 5.83 (11.2 %) | 4.06 (9.5 %) | 4.77 (9.5 %) | 3.45 (7.0 %) | 2.79 (15.4 %)* |
| Denoising autoencoder, seeds averaged into one ranking | 5.88 (11.3 %) | 4.14 (9.5 %) | 4.74 (9.4 %) | 3.47 (7.0 %) | 2.82 (15.5 %)* |
| Masked-trait set transformer, mean of its seeds | 4.35 (8.0 %) | 3.11 (6.9 %) | 3.86 (6.2 %) | 2.66 (4.8 %) | 1.97 (9.9 %)* |
| Masked-trait set transformer, seeds averaged into one ranking | 4.94 (9.6 %) | 3.60 (8.6 %) | 4.26 (7.1 %) | 2.98 (5.4 %) | 2.20 (11.6 %)* |
| Blend of the classical scores, logistic | 6.27 (13.1 %) | 5.22 (11.8 %) | 5.69 (12.3 %) | 4.80 (9.2 %) | 3.73 (23.4 %) |
| Blend of the classical scores, boosted trees | 6.36 (13.4 %) | 5.26 (12.0 %) | 5.76 (12.2 %) | 4.73 (8.8 %) | 3.96 (23.9 %) |
| Blend of the classical and deep scores, logistic | 6.25 (13.2 %) | 5.11 (11.5 %) | – | – | – |
| Blend of the classical and deep scores, boosted trees | 6.56 (13.9 %) | 5.33 (12.4 %) | – | – | – |

The same as a paired difference from shipped EASE in hits@50, with a 95 %
bootstrap interval over diseases (a disease is resampled together with its
three split seeds):

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| EASE, ridge strength re-tuned | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.06 [-0.29, +0.41] | -0.14 [-0.79, +0.38] | +0.09 [+0.02, +0.18] |
| EASE, weighted by p-value | +0.49 [+0.11, +0.86] | +0.17 [-0.13, +0.48] | +0.18 [-0.20, +0.55] | +0.08 [-0.24, +0.39] | +0.30 [+0.22, +0.39] |
| EASE, weighted by number of studies | +0.85 [+0.45, +1.28] | +0.66 [+0.41, +0.92] | +0.39 [-0.10, +0.89] | +0.26 [-0.34, +0.73] | +0.52 [+0.34, +0.71] |
| EASE + sub-threshold columns | +0.12 [+0.00, +0.25] | +0.01 [-0.10, +0.11] | -0.21 [-0.85, +0.37] | -0.16 [-0.80, +0.38] | +0.05 [+0.01, +0.10] |
| EASE, weighted by p-value + sub-threshold columns | +0.52 [+0.12, +0.91] | -0.03 [-0.23, +0.18] | -0.03 [-0.61, +0.52] | -0.13 [-0.79, +0.44] | +0.31 [+0.22, +0.40] |
| EASE, weighted by number of studies + sub-threshold columns | +0.73 [+0.45, +1.04] | +0.70 [+0.44, +0.97] | +0.44 [-0.10, +0.94] | +0.53 [-0.33, +1.21] | +0.53 [+0.38, +0.69] |
| EASE + neighbours' traits | -0.17 [-0.39, +0.06] | -0.03 [-0.09, +0.02] | -0.14 [-0.54, +0.20] | -0.16 [-0.81, +0.37] | +0.06 [-0.01, +0.15] |
| EASE + sub-threshold + neighbours' traits | -0.06 [-0.33, +0.21] | -0.03 [-0.13, +0.08] | +0.01 [-0.34, +0.30] | -0.13 [-0.77, +0.40] | +0.02 [-0.07, +0.11] |
| EASE + best neighbour's EASE score | -0.18 [-0.42, +0.05] | -0.59 [-0.81, -0.39] | -0.04 [-0.27, +0.19] | -0.43 [-0.66, -0.24] | -0.27 [-0.32, -0.22] |
| Three-step walk (P3) | -4.60 [-5.61, -3.67] | -3.58 [-4.46, -2.72] | -4.33 [-5.60, -3.19] | -3.18 [-4.39, -2.19] | -2.55 [-2.91, -2.18] |
| Three-step walk, normalisation tuned | -0.30 [-0.82, +0.23] | +0.20 [-0.22, +0.61] | -1.20 [-2.09, -0.45] | -0.83 [-1.87, +0.04] | -0.32 [-0.53, -0.12] |
| Own sub-threshold hit first, then EASE | -1.17 [-1.85, -0.56] | -0.94 [-1.57, -0.37] | -1.29 [-2.13, -0.56] | -0.87 [-1.62, -0.24] | -0.53 [-0.75, -0.31] |
| Denoising autoencoder, mean of its seeds | -0.25 [-0.75, +0.27] | -0.34 [-0.81, +0.21] | -0.61 [-1.41, +0.07] | -0.50 [-1.30, +0.15] | -0.34 [-0.54, -0.15]* |
| Denoising autoencoder, seeds averaged into one ranking | -0.20 [-0.72, +0.35] | -0.25 [-0.76, +0.31] | -0.64 [-1.44, +0.04] | -0.49 [-1.31, +0.21] | -0.31 [-0.51, -0.12]* |
| Masked-trait set transformer, mean of its seeds | -1.73 [-2.20, -1.25] | -1.29 [-1.76, -0.82] | -1.52 [-2.30, -0.85] | -1.29 [-2.13, -0.62] | -1.16 [-1.37, -0.96]* |
| Masked-trait set transformer, seeds averaged into one ranking | -1.14 [-1.55, -0.70] | -0.80 [-1.18, -0.38] | -1.12 [-1.91, -0.46] | -0.98 [-1.80, -0.30] | -0.94 [-1.14, -0.73]* |
| Blend of the classical scores, logistic | +0.19 [-0.33, +0.70] | +0.83 [+0.41, +1.32] | +0.31 [-0.19, +0.78] | +0.84 [+0.04, +1.60] | +0.63 [+0.47, +0.80] |
| Blend of the classical scores, boosted trees | +0.28 [-0.15, +0.67] | +0.87 [+0.50, +1.24] | +0.38 [-0.04, +0.85] | +0.78 [+0.09, +1.49] | +0.86 [+0.69, +1.04] |
| Blend of the classical and deep scores, logistic | +0.17 [-0.36, +0.70] | +0.72 [+0.30, +1.22] | – | – | – |
| Blend of the classical and deep scores, boosted trees | +0.48 [+0.06, +0.87] | +0.94 [+0.57, +1.32] | – | – | – |

What the tables say:

- **Counting how many studies report a pair is the one consistent gain.**
  EASE on a matrix whose entries grow with the number of studies finds 6.93
  instead of 6.08 hidden genes in the top 50 on the 2023 time split (+0.85
  [0.45, 1.28]), +0.66 on its new-loci subset and +0.52 on the study-aware
  split, all with intervals clear of zero. On the 2025 split it is +0.39 and
  +0.26 with intervals that include zero (97 and 90 diseases). It beats
  p-value weighting on every protocol (+0.18 to +0.49 hits, interval clear of
  zero on two of five). The model is the shipped one; only the numbers in the
  matrix change.
- **Sub-threshold hits carry real but small information.** A gene with a
  5e-8 < p ≤ 1e-5 hit for a disease is about 14 times likelier than average
  to be reported for it later, but only 4.7 % of the later genes have such a
  hit. As extra columns they add +0.12, +0.01, −0.21, −0.16 and +0.05 hits;
  on top of study weighting, −0.12 to +0.28 with every interval including
  zero. Putting flagged genes first is clearly worse than EASE (4.91 against
  6.08).
- **Traits of neighbouring genes do not help.** With the disease's own
  neighbour column excluded, the extra block changes hits by −0.17 to +0.06.
  The cheap version (add the best EASE score within 250 kb) loses 0.4 to 0.6
  hits on the new-loci subsets, where by construction no known gene of the
  disease is nearby.
- **The three-step walk needs its normalisation tuned and then roughly ties
  EASE on recall but not on hits.** With the textbook exponents it is far
  behind (1.48 hits). Tuned, it is within the interval of EASE on the 2023
  split, 0.32 hits behind on the study-aware split and 0.8 to 1.2 behind on
  the 2025 split.
- **Neither deep model beats EASE.** The denoising autoencoder comes
  closest: −0.25 and −0.34 hits on the 2023 split, −0.61 and −0.50 on the
  2025 split (intervals include zero), −0.34 [−0.54, −0.15] on the
  study-aware split. The masked-trait set transformer is 1.2 to 1.7 hits
  behind on every protocol, with intervals clear of zero. The standard
  deviation over training seeds is at most 0.05 hits for the autoencoder and
  at most 0.10 for the transformer, so this is not seed noise. Averaging the transformer's three seeds
  into one ranking recovers about a third of the gap (4.94 against 6.08).
- **Blends gain where EASE is weakest.** Boosted trees over the classical
  scores add +0.28 and +0.38 hits on the full time splits (intervals include
  zero) and +0.87, +0.78 and +0.86 on the new-loci subsets and the
  study-aware split. Against study-weighted EASE alone the blend is 0.56
  hits worse on the 2023 split, level on the 2025 split, +0.21 (interval
  includes zero) on the 2023 new-loci subset, and 0.34 to 0.52 better on the
  study-aware split and the 2025 new-loci subset. Adding the
  two deep scores to the boosted blend gives +0.20 [0.07, 0.33] hits on the
  2023 split and +0.07 [−0.06, 0.21] on its new-loci subset; the logistic
  blend does not move.
- Further down the list the picture differs: AUROC is 0.67 to 0.73 for
  EASE, 0.76 to 0.83 for the two deep models and 0.81 to 0.87 for the
  blends. EASE gives no score to a gene without an informative trait; the
  other models rank those genes too. This matters only if candidates far
  beyond the top 50 are used.

### How the settings were chosen

Nothing was tuned on hidden genes. Each task has an inner split made the same
way from its visible data only (time split: a cutoff two years earlier;
study-aware split: a second study-aware split of the remaining rows), and a
setting is the one with the best recall@50 there.

| Candidate | Grid | Chosen |
|---|---|---|
| EASE ridge strength | λ ∈ {30, 100, 300, 1000} | 100 (2023), 300 or 1000 (2025), 300 (study-aware) |
| Weighted by p-value | floor ∈ {0.1, 0.3, 0.6}, λ ∈ {10, 30, 100, 300} | floor 0.3, λ 30 (time); floor 0.6, λ 100 (study-aware) |
| Weighted by number of studies | same | floor 0.3 to 0.6, λ 30 to 300 |
| Sub-threshold columns | λ ∈ {30, 100, 300, 1000}, block scale ∈ {0.25, 0.5, 1, 2} | λ 100, scale 0.5 (2023, study-aware); λ 1000 (2025) |
| Neighbours' traits | λ ∈ {100, 300, 1000}, block scale ∈ {0.1, 0.25, 0.5, 1}; study-aware: λ ∈ {300, 1000}, scale ∈ {0.1, 0.25, 0.5} | scale 0.1 to 0.5 |
| Best neighbour's score | share ∈ {0.1, 0.25, 0.5, 1} | 0.1 everywhere, the smallest offered |
| Three-step walk | gene exponent ∈ {0, 0.25, 0.5, 1}, trait exponent ∈ {0.5, 0.75, 1, 1.5}, seed-gene exponent ∈ {0.5, 1, 1.5} | gene 0 or 0.25, trait 0.5 or 0.75, seed-gene 0.5 or 1 |
| Combinations (weighting + sub-threshold, sub-threshold + neighbours) | the same axes with fewer values, see `CLASSICAL` in `experiments.py` | |
| Denoising autoencoder | hidden 200 or 600, input dropout 0.5 or 0.8, softmax or logistic loss, learning rate 1e-3 or 3e-3 (5 settings); checkpoints at 10, 20, 40, 70, 100 epochs; raw score or log-probability | hidden 600, dropout 0.5, logistic loss, 1e-3, 100 epochs, raw score |
| Set transformer | softmax loss at mask rates 0.15, 0.3, 0.5 and a 64-wide one-layer model; logistic loss at mask rates 0.15, 0.3, 0.5, width 256, dropout 0.3, learning rate 2e-3 (10 settings); checkpoints at 10, 20, 40, 80 epochs; raw score or log-probability | width 128, 2 layers, 4 heads, mask rate 0.5, logistic loss, 80 epochs, raw score |

Things to know when reading the deep-model rows:

- The loss mattered more than the architecture. With the softmax loss both
  models rank genes poorly for a fixed disease (5 to 7 % recall@50 for the
  transformer on the inner 2023 split, against 14 % for EASE), because a
  softmax shares one unit of probability among a gene's traits. With an
  independent logistic loss per trait the six transformer settings all land
  between 8.7 and 10.3 %.
- More training does not close the gap. On the inner study-aware split the
  transformer's recall@50 goes from 7.8 % at 80 epochs to 8.2 % at 160 (EASE:
  15.4 %).
- Everything ran on 4 CPU cores, so the deep models are small (at most 256
  wide, 2 layers) and were tuned on two inner splits (2023 time split and
  study-aware seed 0), the transformer on the study-aware one only for its
  two best settings. One setting per model is used for a split family; the
  checkpoint is chosen per protocol. The final models were trained with three
  seeds on the time splits and two on one study-aware split. The blend with
  deep scores exists for the 2023 time split only. Both chosen checkpoints are
  the last one offered. A 256-wide, 3-layer softmax-loss transformer run was
  stopped unfinished once the softmax loss was clearly behind.
- The classical settings for study-aware seeds 1 and 2 are the ones chosen on
  seed 0's inner split. The block models are solved to a tolerance of 1e-5
  instead of the shipped 1e-7; between 1e-3 and 1e-5 the top 50 changed by 0.1
  genes per disease.
- The blends are fitted on inner-split scores that were themselves tuned on
  that inner split, which favours the more heavily tuned scores a little.

### What shipping the winner would take

Study weighting needs the number of distinct `pubmedid` values per gene-trait
pair. The app's database has that column, but the graph keeps only the best
p-value score per pair, so the graph builder would have to store the count and
saved graphs would need a rebuild. `trait_matrix` in `src/utils/discovery.py`
would then fill the matrix with the weight (a floor of 0.3 to 0.6 for one
study, 1 from four studies on) instead of 1; `ease_weights` already works on
a weighted matrix. P-value weighting, with half the gain or less, needs no
rebuild because the score is already on the graph. Nothing here has been
changed in the app.

## Files

| File | Purpose |
|---|---|
| `benchmark.py` | Runs every method under every protocol |
| `experiments.py` | Tunes and scores the candidate improvements against shipped EASE |
| `newmodels.py` | The candidates: weighted and multi-block EASE, three-step walk, denoising autoencoder, set transformer |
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
