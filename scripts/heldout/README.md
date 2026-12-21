# Held-out benchmark for disease-gene ranking

How well does each ranking method recover disease genes it was not shown?
`benchmark.py` is the yardstick; the other scripts back the earlier review of
commit `80268b9` (STRING enrichment vs embedding similarity).

Everything is written to `$MS_EVAL_DIR` (default `.datasets/heldout_eval/`,
git-ignored). CPU only.

All numbers on this page were measured again after an external review. Five
conclusions moved, most of them on the new-loci subsets; they are listed in
[External review: what held and what it changed](#external-review-what-held-and-what-it-changed).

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
| Time split | Pairs published before the cutoff (2023 or 2025) | Disease genes first reported afterwards; diseases need 10 genes before and 3 new genes after. A report without a date is never counted as a later one (the catalog used here has none) |
| Time split, new loci only | Same | Only the new genes with no earlier gene of that disease within 1 Mb. Every gene within 1 Mb of an earlier gene of the disease leaves the candidates, whether or not it is reported later |

Candidates are all genes that are not seeds; the new-loci subset also drops
the genes near a seed, about 7 % of the genes per disease for 2023 and 11 %
for 2025. Which genes are candidates is decided by the inputs alone. An
earlier version of the new-loci subset removed only the near-seed genes that
turned out to be reported later, which used the answer; see the review
section below. Metrics are averaged over
diseases: hits@50 (hidden genes among the top 50), recall@50 (the same as a
share of the hidden genes), MRR of the first hidden gene, AUROC. Split
protocols are averaged over 5 seeds (3 for the random split); the time split
has no seed.

## Results

Hits in the top 50, mean over diseases (recall@50 in brackets):

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware | Locus | Random |
|---|---|---|---|---|---|---|---|
| Number of GWAS traits (popularity) | 2.33 (4.7 %) | 2.01 (4.8 %) | 1.39 (3.7 %) | 1.13 (2.3 %) | 0.79 (5.9 %) | 0.82 (6.2 %) | 0.78 (6.7 %) |
| STRING enrichment (previous ranking) | 1.34 (2.2 %) | 0.84 (1.6 %) | 1.15 (3.0 %) | 0.84 (1.7 %) | 0.47 (3.3 %) | 0.54 (4.0 %) | 0.85 (7.7 %) |
| Random walk with restart on STRING | 1.02 (2.2 %) | 0.57 (1.5 %) | 0.82 (1.8 %) | 0.58 (1.2 %) | 0.31 (3.1 %) | 0.35 (3.7 %) | 0.66 (7.7 %) |
| STRING neighbours' trait profile | 0.66 (1.2 %) | 0.45 (1.0 %) | 0.53 (0.8 %) | 0.51 (0.7 %) | 0.17 (1.5 %) | 0.19 (1.9 %) | 0.25 (3.2 %) |
| Trait-profile cosine | 4.20 (7.7 %) | 3.99 (8.2 %) | 3.96 (6.0 %) | 3.79 (7.2 %) | 1.85 (12.6 %) | 3.14 (21.8 %) | 3.46 (29.4 %) |
| Item-kNN over traits | 4.57 (9.6 %) | 3.90 (9.7 %) | 2.54 (6.1 %) | 2.28 (4.3 %) | 1.21 (10.1 %) | 1.39 (12.1 %) | 1.43 (15.0 %) |
| EASE over traits, unweighted (baseline) | 6.08 (11.7 %) | 5.30 (11.0 %) | 5.38 (10.0 %) | 4.70 (9.5 %) | 3.12 (19.2 %) | 5.44 (33.5 %) | 6.23 (44.9 %) |
| **Study-weighted EASE, then STRING enrichment (shipped)** | **6.93 (13.4 %)** | **6.12 (12.7 %)** | **5.77 (11.8 %)** | **5.38 (11.5 %)** | **3.59 (21.5 %)** | **5.26 (31.8 %)** | **5.85 (41.8 %)** |
| Logistic blend of all scores | 6.06 (11.8 %) | 5.18 (11.5 %) | 5.48 (11.2 %) | 5.00 (10.8 %) | 3.17 (19.7 %) | 5.37 (33.5 %) | 6.17 (44.6 %) |
| Boosted blend of all scores | 5.79 (12.1 %) | 5.22 (12.3 %) | 4.93 (10.1 %) | 4.54 (9.1 %) | 3.15 (20.2 %) | 5.42 (34.2 %) | 6.24 (45.1 %) |
| Boosted blend, trait scores only | 5.87 (11.9 %) | 5.32 (12.7 %) | 4.92 (9.8 %) | 4.61 (9.6 %) | 3.15 (20.3 %) | 5.42 (34.2 %) | 6.23 (45.3 %) |

The shipped row is what the app runs: the production study weights
(`study_weight`), λ 30, the app's solver, trait scores rounded to six
decimals and ties ordered by STRING enrichment. The baseline row is the same
model on the 0/1 matrix with λ 100, which an earlier version of this table
labelled as shipped. Ordering ties by STRING enrichment changes no figure of
either row at the precision shown, so the two rows without it are left out.

Standard deviation of recall@50 across split seeds is 0.1 to 0.7 points.
Paired bootstrap over diseases, in hits@50 with 95 % intervals:

| Difference | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware | Locus | Random |
|---|---|---|---|---|---|---|---|
| Shipped − STRING enrichment | +5.59 [+4.46, +6.78] | +5.28 [+4.13, +6.50] | +4.62 [+3.34, +6.06] | +4.53 [+3.14, +6.08] | +3.12 [+2.71, +3.55] | +4.73 [+4.09, +5.42] | +5.00 [+4.36, +5.69] |
| Shipped − unweighted baseline | +0.85 [+0.44, +1.28] | +0.82 [+0.41, +1.28] | +0.39 [−0.10, +0.89] | +0.68 [+0.11, +1.22] | +0.47 [+0.34, +0.62] | −0.17 [−0.36, −0.01] | −0.38 [−0.57, −0.20] |

What the table says:

- The gene × trait matrix carries most of the signal. EASE, a closed-form
  item-item model over traits, is the best single score under every
  protocol, weighted or not.
- **Counting studies helps where the test is a forecast and costs a little
  where it is not.** The shipped weighting is ahead of the unweighted
  baseline on both time splits, their new-loci subsets and the study-aware
  split (clear of zero on four of the five). It is behind on the plain locus
  split (−0.17 [−0.36, −0.01]) and the random split (−0.38 [−0.57, −0.20]).
  A likely reason, not tested here: these are the two protocols in which
  the papers that reported a hidden gene still show it under neighbouring
  labels, and a pair from one paper is counted at 0.3 by the weighting. The
  loss was not visible before, because the weighted model had only been
  scored on the first five protocols.
- STRING adds nothing measurable. A blend fitted without the three STRING
  scores matches the blend with them, and the logistic blend gives the
  standardised STRING scores weights between −0.02 and +0.08, against +0.25
  to +0.37 for the trait-profile cosine and +0.09 to +0.54 for EASE. STRING
  enrichment alone finds fewer genes than simply listing the genes with the
  most traits on every protocol except the random split.
- The blends do not beat unweighted EASE in the top 50 (−0.46 to +0.30
  hits), and they are fitted on the unweighted scores, so they sit below the
  shipped row on the time and study-aware protocols. They do repair the
  ordering further down the list (AUROC 0.81 to 0.86 against 0.67 to 0.74 on
  the time and study-aware protocols), which matters only if candidates far
  beyond the top are used.
- Stricter protocols cut the numbers a lot. Hiding what the same studies
  reported takes EASE from 33.5 % to 19.2 % on the locus split, so about 40 %
  of its plain locus-split recall came from one paper reporting a locus under
  several labels. Quote the time split or the study-aware split.

The baseline's ridge strength (100) was chosen on an inner split of locus
seed 0 and then fixed. The shipped setting (floor 0.3, λ 30) was chosen on
the inner split of the 2023 time split; see "The setting that shipped". The
blends are fitted on an inner split of each task's own inputs (for the time
split, an earlier cutoff), never on its hidden genes.

## Experiments: can the ranking be improved?

`experiments.py` scores new inputs and new model families against EASE on the
0/1 matrix (the ranking the app shipped when these experiments were run; it
has since moved to the study-count weighting found here) on the protocols
that matter: both time splits, their new-loci subsets, and the study-aware
locus split (three split seeds). The catalog is
re-read down to p ≤ 1e-5 so that sub-threshold hits are available: 530,795
genome-wide significant rows (the same 341,335 pairs as above) and 101,418
sub-threshold rows (98,009 pairs, 86,867 of them for a gene-trait pair that
has no significant hit).

```bash
python experiments.py tune-classical   # grids on the inner splits, about 25 minutes on 4 cores
python experiments.py tune-deep        # the same for the two deep models, about 1.5 hours
python experiments.py final            # chosen settings on the real splits, about 1.5 hours, nearly all of it training
                                       # (15 minutes when the trained models' score matrices are already there)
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
row reproduces the benchmark above (6.08 and 5.30 on the 2023 time split;
3.10 on the study-aware split with three seeds, 3.12 there with five).
`*`: trained and scored on one study-aware split (seed 0), where unweighted
EASE has 3.13 hits; `–`: not run.

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| **EASE over traits, unweighted (baseline)** | 6.08 (11.7 %) | 5.30 (11.0 %) | 5.38 (10.0 %) | 4.70 (9.5 %) | 3.10 (18.9 %) |
| EASE, ridge strength re-tuned | 6.08 (11.7 %) | 5.30 (11.0 %) | 5.44 (10.9 %) | 4.68 (9.9 %) | 3.19 (19.3 %) |
| EASE, weighted by p-value | 6.57 (13.0 %) | 5.69 (12.4 %) | 5.56 (11.6 %) | 5.06 (10.2 %) | 3.40 (20.5 %) |
| EASE, weighted by number of studies | 6.93 (13.4 %) | 6.12 (12.7 %) | 5.77 (11.8 %) | 5.09 (10.4 %) | 3.62 (21.6 %) |
| EASE + sub-threshold columns | 6.20 (12.0 %) | 5.37 (11.7 %) | 5.18 (10.9 %) | 5.01 (10.0 %) | 3.15 (19.1 %) |
| EASE, weighted by p-value + sub-threshold columns | 6.60 (13.1 %) | 5.67 (12.3 %) | 5.35 (12.0 %) | 4.93 (10.2 %) | 3.41 (20.5 %) |
| EASE, weighted by number of studies + sub-threshold columns | 6.81 (13.2 %) | 5.66 (12.1 %) | 5.82 (11.5 %) | 5.10 (10.2 %) | 3.63 (21.3 %) |
| EASE + neighbours' traits | 5.91 (11.8 %) | 5.22 (11.3 %) | 5.24 (11.0 %) | 4.69 (9.9 %) | 3.16 (19.2 %) |
| EASE + sub-threshold + neighbours' traits | 6.02 (11.9 %) | 5.36 (11.6 %) | 5.39 (10.9 %) | 4.72 (9.3 %) | 3.12 (18.5 %) |
| EASE + best neighbour's EASE score | 5.90 (11.9 %) | 5.29 (11.5 %) | 5.34 (10.8 %) | 4.66 (9.5 %) | 2.82 (16.9 %) |
| Three-step walk (P3) | 1.48 (3.7 %) | 1.16 (2.3 %) | 1.05 (1.8 %) | 1.00 (2.2 %) | 0.55 (5.0 %) |
| Three-step walk, normalisation tuned | 5.78 (12.2 %) | 4.96 (11.3 %) | 4.19 (9.1 %) | 4.52 (9.0 %) | 2.78 (19.1 %) |
| Own sub-threshold hit first, then EASE | 4.91 (10.9 %) | 4.06 (10.3 %) | 4.09 (8.1 %) | 3.71 (7.6 %) | 2.56 (17.2 %) |
| Denoising autoencoder, mean of its seeds | 5.83 (11.2 %) | 4.92 (11.1 %) | 4.77 (9.5 %) | 4.21 (9.0 %) | 2.79 (15.4 %)* |
| Denoising autoencoder, seeds averaged into one ranking | 5.88 (11.3 %) | 4.94 (11.1 %) | 4.74 (9.4 %) | 4.28 (9.0 %) | 2.82 (15.5 %)* |
| Masked-trait set transformer, mean of its seeds | 4.35 (8.0 %) | 3.85 (8.3 %) | 3.86 (6.2 %) | 3.28 (6.6 %) | 1.97 (9.9 %)* |
| Masked-trait set transformer, seeds averaged into one ranking | 4.94 (9.6 %) | 4.52 (10.5 %) | 4.26 (7.1 %) | 3.80 (7.5 %) | 2.20 (11.6 %)* |
| Blend of the classical scores, logistic | 6.27 (13.1 %) | 5.61 (13.0 %) | 5.69 (12.3 %) | 5.17 (10.5 %) | 3.73 (23.4 %) |
| Blend of the classical scores, boosted trees | 6.36 (13.4 %) | 5.57 (12.6 %) | 5.76 (12.2 %) | 5.18 (10.7 %) | 3.96 (23.9 %) |
| Blend of the classical and deep scores, logistic | 6.22 (13.3 %) | 5.66 (12.7 %) | – | – | – |
| Blend of the classical and deep scores, boosted trees | 6.56 (13.9 %) | 5.70 (12.9 %) | – | – | – |

The same as a paired difference from unweighted EASE in hits@50, with a 95 %
bootstrap interval over diseases (a disease is resampled together with its
three split seeds):

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| EASE, ridge strength re-tuned | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.06 [-0.29, +0.41] | -0.02 [-0.67, +0.51] | +0.09 [+0.02, +0.18] |
| EASE, weighted by p-value | +0.49 [+0.11, +0.86] | +0.39 [+0.11, +0.70] | +0.18 [-0.20, +0.55] | +0.36 [-0.18, +0.82] | +0.30 [+0.22, +0.39] |
| EASE, weighted by number of studies | +0.85 [+0.45, +1.28] | +0.82 [+0.41, +1.25] | +0.39 [-0.10, +0.89] | +0.39 [-0.28, +0.90] | +0.52 [+0.34, +0.71] |
| EASE + sub-threshold columns | +0.12 [+0.00, +0.25] | +0.07 [-0.03, +0.18] | -0.21 [-0.85, +0.37] | +0.31 [-0.09, +0.66] | +0.05 [+0.01, +0.10] |
| EASE, weighted by p-value + sub-threshold columns | +0.52 [+0.12, +0.91] | +0.37 [+0.09, +0.68] | -0.03 [-0.61, +0.52] | +0.23 [-0.46, +0.81] | +0.31 [+0.22, +0.40] |
| EASE, weighted by number of studies + sub-threshold columns | +0.73 [+0.45, +1.04] | +0.36 [+0.12, +0.62] | +0.44 [-0.10, +0.94] | +0.40 [-0.27, +0.90] | +0.53 [+0.38, +0.69] |
| EASE + neighbours' traits | -0.17 [-0.39, +0.06] | -0.08 [-0.21, +0.06] | -0.14 [-0.54, +0.20] | -0.01 [-0.67, +0.51] | +0.06 [-0.01, +0.15] |
| EASE + sub-threshold + neighbours' traits | -0.06 [-0.33, +0.21] | +0.06 [-0.04, +0.16] | +0.01 [-0.34, +0.30] | +0.02 [-0.61, +0.56] | +0.02 [-0.07, +0.11] |
| EASE + best neighbour's EASE score | -0.18 [-0.42, +0.05] | -0.01 [-0.10, +0.08] | -0.04 [-0.27, +0.19] | -0.04 [-0.22, +0.13] | -0.27 [-0.32, -0.22] |
| Three-step walk (P3) | -4.60 [-5.61, -3.67] | -4.14 [-5.10, -3.21] | -4.33 [-5.60, -3.19] | -3.70 [-4.98, -2.64] | -2.55 [-2.91, -2.18] |
| Three-step walk, normalisation tuned | -0.30 [-0.82, +0.23] | -0.34 [-0.82, +0.11] | -1.20 [-2.09, -0.45] | -0.18 [-0.84, +0.36] | -0.32 [-0.53, -0.12] |
| Own sub-threshold hit first, then EASE | -1.17 [-1.85, -0.56] | -1.24 [-1.96, -0.62] | -1.29 [-2.13, -0.56] | -0.99 [-1.74, -0.36] | -0.53 [-0.75, -0.31] |
| Denoising autoencoder, mean of its seeds | -0.25 [-0.75, +0.27] | -0.38 [-0.88, +0.13] | -0.61 [-1.41, +0.07] | -0.49 [-1.31, +0.16] | -0.34 [-0.54, -0.15]* |
| Denoising autoencoder, seeds averaged into one ranking | -0.20 [-0.72, +0.35] | -0.36 [-0.88, +0.16] | -0.64 [-1.44, +0.04] | -0.42 [-1.28, +0.27] | -0.31 [-0.51, -0.12]* |
| Masked-trait set transformer, mean of its seeds | -1.73 [-2.20, -1.25] | -1.45 [-1.94, -0.98] | -1.52 [-2.30, -0.85] | -1.42 [-2.25, -0.73] | -1.16 [-1.37, -0.96]* |
| Masked-trait set transformer, seeds averaged into one ranking | -1.14 [-1.55, -0.70] | -0.78 [-1.17, -0.39] | -1.12 [-1.91, -0.46] | -0.90 [-1.71, -0.24] | -0.94 [-1.14, -0.73]* |
| Blend of the classical scores, logistic | +0.19 [-0.33, +0.70] | +0.31 [-0.17, +0.76] | +0.31 [-0.19, +0.78] | +0.47 [-0.22, +1.02] | +0.63 [+0.47, +0.80] |
| Blend of the classical scores, boosted trees | +0.28 [-0.15, +0.67] | +0.27 [-0.17, +0.66] | +0.38 [-0.04, +0.85] | +0.48 [-0.20, +1.07] | +0.86 [+0.69, +1.04] |
| Blend of the classical and deep scores, logistic | +0.14 [-0.40, +0.67] | +0.36 [-0.10, +0.83] | – | – | – |
| Blend of the classical and deep scores, boosted trees | +0.48 [+0.06, +0.87] | +0.40 [-0.02, +0.80] | – | – | – |

What the tables say:

- **Counting how many studies report a pair is the one consistent gain.**
  EASE on a matrix whose entries grow with the number of studies finds 6.93
  instead of 6.08 hidden genes in the top 50 on the 2023 time split (+0.85
  [0.45, 1.28]), +0.82 [0.41, 1.25] on its new-loci subset and +0.52 on the
  study-aware split, all with intervals clear of zero. On the 2025 split and
  its new-loci subset it is +0.39 with intervals that include zero (97 and
  90 diseases). It is ahead of p-value weighting on every protocol (+0.03 to
  +0.43 hits, interval clear of zero on two of five). The model is the same;
  only the numbers in the matrix change. On the plain locus split and the
  random split, which these experiments leave out, the weighting is behind
  (see the first table).
- **Sub-threshold hits carry real but small information.** A gene with a
  5e-8 < p ≤ 1e-5 hit for a disease is about 14 times likelier than average
  to be reported for it later, but only 4.7 % of the later genes have such a
  hit. As extra columns they add +0.12, +0.07, −0.21, +0.31 and +0.05 hits;
  on top of study weighting, −0.46 to +0.05, and the −0.46 (2023 new loci)
  has an interval below zero. Putting flagged genes first is clearly worse
  than EASE (4.91 against 6.08).
- **Traits of neighbouring genes do not help.** With the disease's own
  neighbour column excluded, the extra block changes hits by −0.17 to +0.06.
  The cheap version (add the best EASE score within 250 kb) changes nothing
  on the time splits (−0.18 to −0.01, intervals include zero) and loses 0.27
  [0.22, 0.32] hits on the study-aware split.
- **The three-step walk needs its normalisation tuned and then roughly ties
  EASE on recall but not on hits.** With the textbook exponents it is far
  behind (1.48 hits). Tuned, it is within the interval of EASE on the 2023
  split and on both new-loci subsets (−0.34 to −0.18), 0.32 hits behind on
  the study-aware split and 1.2 behind on the 2025 split.
- **Neither deep model beats EASE.** The denoising autoencoder comes
  closest: −0.25 and −0.38 hits on the 2023 split, −0.61 and −0.49 on the
  2025 split (intervals include zero), −0.34 [−0.54, −0.15] on the
  study-aware split. The masked-trait set transformer is 1.2 to 1.7 hits
  behind on every protocol, with intervals clear of zero. The standard
  deviation over training seeds is at most 0.06 hits for the autoencoder and
  at most 0.15 for the transformer, so this is not seed noise. Averaging the
  transformer's three seeds into one ranking recovers about a third of the
  gap (4.94 against 6.08).
- **Blends gain on the study-aware split and nowhere else with confidence.**
  Boosted trees over the classical scores add +0.86 [0.69, 1.04] hits
  there. On the two time splits and their new-loci subsets the gain is +0.27
  to +0.48, and every interval includes zero. Against study-weighted EASE
  alone the boosted blend is 0.56 and 0.55 hits worse on the 2023 split and
  its new-loci subset (intervals clear of zero), level on the 2025 split and
  its subset (−0.01 and +0.09), and 0.34 [0.25, 0.43] better on the
  study-aware split. Adding the two deep scores to the boosted blend gives
  +0.20 [0.07, 0.33] hits on the 2023 split and +0.13 [−0.01, 0.27] on its
  new-loci subset; the logistic blend does not move.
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
| Weighted by p-value | floor ∈ {0.1, 0.3, 0.6}, λ ∈ {10, 30, 100, 300} | floor 0.3, λ 30 (2023, 2025); floor 0.6, λ 300 (2025 new loci); floor 0.6, λ 100 (study-aware) |
| Weighted by number of studies | same | floor 0.3, λ 30 (2023, its new-loci subset, 2025); floor 0.6, λ 300 (2025 new loci); floor 0.3, λ 100 (study-aware) |
| Sub-threshold columns | λ ∈ {30, 100, 300, 1000}, block scale ∈ {0.25, 0.5, 1, 2} | λ 100, scale 0.5 (2023, study-aware); λ 1000 or 300 (2025) |
| Neighbours' traits | λ ∈ {100, 300, 1000}, block scale ∈ {0.1, 0.25, 0.5, 1}; study-aware: λ ∈ {300, 1000}, scale ∈ {0.1, 0.25, 0.5} | scale 0.1 to 1 |
| Best neighbour's score | share ∈ {0.1, 0.25, 0.5, 1} | 0.1, the smallest offered, on four views; 0.25 on the 2025 new-loci view |
| Three-step walk | gene exponent ∈ {0, 0.25, 0.5, 1}, trait exponent ∈ {0.5, 0.75, 1, 1.5}, seed-gene exponent ∈ {0.5, 1, 1.5} | gene 0.25, trait 0.75, seed-gene 0.5 or 1 |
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
- The deep models were not retrained after the new-loci definition was
  corrected (see the review section below). Their inputs do not depend on
  it, so the new-loci columns were re-scored from the saved score matrices
  of the trained models. The checkpoint for a new-loci view was picked on
  inner-split figures computed under the old definition; it is the same
  checkpoint and readout as for the full view on every split.
- The classical settings for study-aware seeds 1 and 2 are the ones chosen on
  seed 0's inner split. The block models are solved to a tolerance of 1e-5
  instead of the app's 1e-7; between 1e-3 and 1e-5 the top 50 changed by 0.1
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
rebuild because the score is already on the graph.

### The setting that shipped

Study weighting has since shipped with one fixed setting: floor 0.3, λ 30
(`STUDY_WEIGHT_FLOOR`, `EASE_LAMBDA_WEIGHTED`). `eval_fixed_weighting.py`
selects it and scores it. The selection uses one inner split only, that of
the 2023 time split: inputs before 2021, disease genes first reported in
2021–2022. Nothing published from 2023 on enters it, so the setting has seen
no hidden gene of either time split. The other inner splits are printed but
do not vote:

| Inner split | Best of the 12 settings (recall@50) | The shipped setting there |
|---|---|---|
| Time 2023 (decides) | floor 0.3, λ 30 (14.70 %) | rank 1, 14.70 % |
| Time 2023, new loci | floor 0.3, λ 30 (14.99 %) | rank 1, 14.99 % |
| Time 2025 | floor 0.3, λ 30 (14.59 %) | rank 1, 14.59 % |
| Time 2025, new loci | floor 0.6, λ 300 (14.68 %) | rank 5, 13.46 % |
| Study-aware, seed 0 | floor 0.3, λ 100 (17.26 %) | rank 4, 16.99 % |

Hits in the top 50 with that one setting, against the unweighted matrix with
λ 100 (95 % interval of the difference, paired bootstrap over diseases):

| Protocol | Diseases | Unweighted | Shipped weighting | Difference | Recall@50 |
|---|---|---|---|---|---|
| Time 2023 | 163 | 6.08 | 6.93 | +0.85 [+0.45, +1.28] | 11.7 % → 13.4 % |
| Time 2023, new loci | 157 | 5.30 | 6.12 | +0.82 [+0.41, +1.25] | 11.0 % → 12.7 % |
| Time 2025 | 97 | 5.38 | 5.77 | +0.39 [−0.10, +0.89] | 10.0 % → 11.8 % |
| Time 2025, new loci | 90 | 4.70 | 5.38 | +0.68 [+0.02, +1.23] | 9.5 % → 11.5 % |
| Locus, study-aware (3 seeds) | 432 | 3.10 | 3.61 | +0.51 [+0.37, +0.67] | 18.9 % → 21.3 % |

- The weights are built from the visible rows of each task, with the
  production function (`study_weight` in `src/utils/discovery.py`) and the
  app's solver.
- In the app's order (trait score rounded to six decimals, ties broken by
  STRING enrichment) every figure above is the same to two decimals. This is
  the row "study-weighted EASE, then STRING enrichment (shipped)" of the
  first table. That table averages the study-aware split over five seeds
  (3.59) where this one uses three (3.61), and its bootstrap gives interval
  ends that differ in the second decimal; the largest difference is the
  lower end on the 2025 new-loci subset, +0.11 there and +0.02 here.
- The study-aware split hides loci of the full catalog, so the inner split
  that selected the setting contains some of its hidden pairs. The setting
  chosen on that split's own inner split (floor 0.3, λ 100) gives 3.62
  against 3.61, so the choice makes no difference there.
- On the full graph, the app's `predict_gene_disease_links` and this
  benchmark's shipped row return the same 50 genes for each of the 432
  diseases (the same order for 422).

## Follow-up: gene features, and truth sets that are not GWAS

`feature_experiments.py` asks two questions that the experiments above leave
open, and `pretrained_experiments.py` a third: whether the published outputs
of large pretrained models (AlphaFold, CellGemma) add anything. Both come from the literature on gene prioritisation: the strongest
published similarity method (PoPS, Weeks et al. 2023) ranks genes from gene
features such as tissue expression, not from other traits, and gold-standard
sets built from one kind of evidence are known to favour methods that share
its habits.

```bash
python feature_experiments.py tune     # feature-model and blend settings on the inner splits, about 15 minutes
python feature_experiments.py final    # the five protocols, about 10 minutes
python feature_experiments.py truth    # the Open Targets truth sets, about 6 minutes (downloads: see truthsets.py)
python feature_experiments.py report   # every table, including the rows left out below

python fetch_alphafold.py small|plddt|complexes|kinome   # AlphaFold-family data, summaries only, about 20 minutes
python pretrained_experiments.py tune     # about 25 minutes with one process per input set (see the file)
python pretrained_experiments.py final    # about 25 minutes
python pretrained_experiments.py truth    # about 20 minutes
python pretrained_experiments.py report
```

"EASE, 0/1 matrix" is the unweighted baseline of the experiments above.
"EASE, study-count weighted" uses the per-split settings of `experiments.py`
on the five protocols, and the setting the app ships (floor 0.3, λ 30) on
the truth sets.

### 1. Do gene features add to the trait model?

The feature model is a ridge regression of each disease's visible genes on
gene features, one fit per disease, solved for all diseases at once from a
singular value decomposition of the features (`features.py`).

| Block | Content | Columns | Genes with data |
|---|---|---|---|
| Expression (GTEx) | log2(1 + median TPM) in 54 tissues, the same centred per gene, mean and maximum | 111 | 18,536 |
| HPA annotations | Subcellular location, tissue specificity class, expression cluster, protein class. The classes that are lists of known disease genes or drug targets are left out | 151 | 20,151 |
| Constraint (gnomAD) | Observed/expected loss-of-function, missense and synonymous variation | 7 | 19,086 |
| STRING without text mining | 256 dimensions of the network built from the six other channels, combined score ≥ 0.4 (442,928 edges) | 256 | 17,447 |
| STRING with text mining | 256 dimensions of the network the app uses (combined score ≥ 0.8) | 256 | 14,382 |
| GO + Reactome | 8,880 terms and pathways, reduced to 800 dimensions | 800 | 18,057 |
| Literature embedding* | Open Targets' 100-dimensional embedding of each gene from the literature | 100 | 19,052 |

"Measured features" are expression, HPA, constraint and STRING without text
mining. "All features" swaps in STRING with text mining and adds GO and
Reactome. \* The literature embedding was trained on papers up to the 2026
release, GWAS papers included, so it has seen what the time splits hide. It
is there as an upper bound, not as a candidate.

Hits in the top 50, mean over diseases (recall@50 in brackets):

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| EASE, 0/1 matrix | 6.08 (11.7 %) | 5.30 (11.0 %) | 5.38 (10.0 %) | 4.70 (9.5 %) | 3.10 (18.9 %) |
| EASE, study-count weighted | 6.93 (13.4 %) | 6.12 (12.7 %) | 5.77 (11.8 %) | 5.09 (10.4 %) | 3.62 (21.6 %) |
| Feature model: expression (GTEx) | 0.58 (0.8 %) | 0.46 (0.9 %) | 0.56 (1.4 %) | 0.46 (0.6 %) | 0.23 (1.4 %) |
| Feature model: HPA annotations | 0.59 (0.7 %) | 0.45 (0.7 %) | 0.51 (1.1 %) | 0.52 (1.0 %) | 0.16 (0.8 %) |
| Feature model: constraint (gnomAD) | 0.33 (0.6 %) | 0.23 (0.6 %) | 0.32 (0.3 %) | 0.22 (0.2 %) | 0.10 (0.5 %) |
| Feature model: STRING without text mining | 0.61 (0.8 %) | 0.46 (0.7 %) | 0.52 (1.0 %) | 0.37 (0.8 %) | 0.23 (1.5 %) |
| Feature model: STRING with text mining | 0.21 (0.2 %) | 0.14 (0.1 %) | 0.14 (0.1 %) | 0.11 (0.1 %) | 0.04 (0.2 %) |
| Feature model: GO + Reactome | 1.18 (1.8 %) | 0.63 (1.0 %) | 0.98 (2.7 %) | 0.64 (0.9 %) | 0.29 (2.2 %) |
| Feature model: measured features | 1.02 (1.4 %) | 0.76 (0.9 %) | 0.96 (1.8 %) | 0.79 (1.1 %) | 0.31 (1.8 %) |
| Feature model: all features | 1.35 (1.9 %) | 0.81 (1.3 %) | 1.05 (2.5 %) | 0.72 (1.3 %) | 0.33 (2.2 %) |
| Feature model: literature embedding* | 1.61 (3.3 %) | 1.24 (2.9 %) | 1.42 (2.7 %) | 1.16 (2.2 %) | 0.84 (5.9 %) |
| EASE + measured features, z-score sum | 6.16 (11.9 %) | 5.36 (11.5 %) | 5.38 (10.7 %) | 4.74 (10.2 %) | 3.10 (18.8 %) |
| EASE + all features, z-score sum | 6.15 (11.9 %) | 5.42 (11.5 %) | 5.44 (10.4 %) | 4.63 (10.2 %) | 3.07 (18.8 %) |
| EASE + measured features, boosted blend | 5.94 (11.6 %) | 5.17 (11.2 %) | 5.49 (9.9 %) | 4.79 (9.1 %) | 3.12 (19.5 %) |
| EASE alone in the same boosted blend | 5.96 (12.5 %) | 4.97 (11.4 %) | 5.31 (9.4 %) | 4.58 (9.0 %) | 3.10 (19.5 %) |
| EASE + 64 feature columns, one joint ridge | 6.10 (11.7 %) | 5.24 (11.0 %) | 5.42 (10.3 %) | 4.68 (9.5 %) | 3.10 (18.9 %) |
| Weighted EASE + measured features, z-score sum | 6.88 (13.1 %) | 5.77 (11.9 %) | 5.76 (11.8 %) | 5.07 (10.6 %) | 3.61 (21.6 %) |
| Weighted EASE + all features, z-score sum | 6.89 (13.1 %) | 6.11 (12.7 %) | 5.81 (11.7 %) | 5.10 (10.6 %) | 3.61 (21.6 %) |
| Weighted EASE + measured features, boosted blend | 6.62 (12.8 %) | 5.71 (12.3 %) | 5.52 (11.2 %) | 5.16 (11.0 %) | 3.55 (21.4 %) |
| Weighted EASE alone in the same boosted blend | 6.65 (13.0 %) | 5.84 (12.4 %) | 5.49 (11.2 %) | 5.03 (10.4 %) | 3.55 (21.6 %) |

What adding the feature model changes: hits@50 minus the same EASE without it
[95 % interval, paired bootstrap over diseases]:

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| EASE + measured features, z-score sum | +0.08 [−0.05, +0.20] | +0.06 [−0.06, +0.18] | +0.00 [−0.16, +0.15] | +0.04 [−0.11, +0.20] | +0.00 [−0.04, +0.04] |
| EASE + all features, z-score sum | +0.07 [−0.04, +0.17] | +0.12 [+0.02, +0.23] | +0.06 [−0.14, +0.25] | −0.07 [−0.39, +0.17] | −0.03 [−0.06, +0.01] |
| EASE + measured features, boosted blend | −0.14 [−0.44, +0.15] | −0.13 [−0.39, +0.13] | +0.11 [−0.31, +0.57] | +0.09 [−0.36, +0.49] | +0.02 [−0.03, +0.07] |
| EASE + 64 feature columns, one joint ridge | +0.02 [−0.06, +0.09] | −0.06 [−0.13, +0.01] | +0.04 [−0.03, +0.11] | −0.02 [−0.07, +0.01] | +0.01 [−0.01, +0.02] |
| Weighted EASE + measured features, z-score sum | −0.04 [−0.14, +0.05] | −0.35 [−0.55, −0.17] | −0.01 [−0.04, +0.02] | −0.02 [−0.19, +0.17] | −0.00 [−0.02, +0.01] |
| Weighted EASE + all features, z-score sum | −0.04 [−0.16, +0.08] | −0.01 [−0.14, +0.13] | +0.04 [−0.04, +0.11] | +0.01 [−0.04, +0.07] | −0.00 [−0.02, +0.01] |
| Weighted EASE + measured features, boosted blend | −0.31 [−0.61, +0.00] | −0.41 [−0.66, −0.17] | −0.26 [−0.51, −0.03] | +0.07 [−0.11, +0.26] | −0.07 [−0.12, −0.02] |

Share of hidden pairs that reach the top 50, by how many visible traits the
hidden gene has (all five protocols pooled, 62,142 hidden pairs):

| Method | No visible trait (756 pairs, 1.2 %) | 1–2 (2,433, 3.9 %) | 3–9 (10,481, 16.9 %) | 10 or more (48,472, 78.0 %) |
|---|---|---|---|---|
| EASE, 0/1 matrix | 0.0 % | 0.6 % | 2.7 % | 13.4 % |
| EASE, study-count weighted | 0.0 % | 0.5 % | 2.7 % | 15.5 % |
| Feature model: measured features | 0.7 % | 0.7 % | 1.0 % | 1.5 % |
| Feature model: all features | 1.1 % | 0.9 % | 1.3 % | 1.6 % |
| EASE + measured features, z-score sum | 0.0 % | 0.7 % | 2.9 % | 13.4 % |
| Weighted EASE + measured features, z-score sum | 0.1 % | 0.5 % | 2.7 % | 15.3 % |

- **No.** On their own the feature models put 0.04 to 1.35 future genes in
  the top 50, against 3 to 7 for EASE. Added to unweighted EASE by z-score
  sum or joint ridge they change the top 50 by −0.07 to +0.12 of a gene.
  One interval is clear of zero (all features, 2023 new loci, +0.12
  [0.02, 0.23]); under the old new-loci definition the same cell was a loss
  of 0.32. Next to weighted EASE the sum changes nothing on four views
  (−0.04 to +0.04) and loses 0.35 [0.17, 0.55] on the 2023 new-loci subset,
  where the inner split chose the heaviest feature weight offered (1.0).
- **The boosted blends** move unweighted EASE by −0.14 to +0.11 with wide
  intervals. Next to weighted EASE they lose on four of five views (−0.07
  to −0.41).
- **No sign on new loci either.** Inside the boosted blend the measured
  features add +0.20 [−0.01, 0.41] and +0.21 [0.00, 0.43] on the two
  new-loci subsets, compared with the same blend without them. Under the
  old new-loci definition these were +0.32 [0.09, 0.59] and +0.27
  [0.01, 0.59] and were reported here as a narrow sign; the intervals now
  reach zero. Against plain EASE the result is −0.13 and +0.09, and next to
  weighted EASE −0.13 [−0.30, 0.06] and +0.12 [−0.08, 0.32].
- **The cold start is small.** Only 1.2 % of hidden pairs involve a gene with
  no visible trait and 78 % a gene with ten or more. The feature models find
  about 1 % of the pairs in every bucket, so they do rank the genes EASE cannot
  score, but there are too few of those to matter. EASE's hits come from the
  genes with many traits.
- **Further down the list** the features do carry information: AUROC is
  0.60–0.61 for the measured features alone, and adding them raises EASE from
  0.67–0.73 to 0.70–0.75. The boosted blend reaches 0.80–0.86 with or without
  them, from the gene's degree and trait count.
- **Even the literature embedding**, which has read the later papers, finds
  1.2 to 1.6 genes on the time splits and adds at most 0.19 to EASE.
- **STRING with text mining as a feature block** has a fair AUROC but an empty
  top 50. Its setting was the best of a poor grid on the inner split.

### 2. Do the conclusions hold on truth sets that are not GWAS?

Every positive above is a GWAS Catalog mapped gene: a gene next to an
associated variant. `truthsets.py` builds three truth sets from the Open
Targets Platform (release 26.12) evidence that implicates the gene itself. A
gene counts for a trait when the evidence names the trait or one of its
descendants in the Open Targets disease ontology. The methods see all GWAS
data; genes already associated with the trait by GWAS are neither candidates
nor positives; a trait is scored when at least five truth genes remain.

| | Rare-variant burden, benchmark diseases | Rare-variant burden, all traits with 10+ GWAS genes | Curated Mendelian, benchmark diseases | Targets of approved drugs, benchmark diseases |
|---|---|---|---|---|
| Source | Exome burden tests (AstraZeneca PheWAS, Regeneron, Genebass, BRaVa and others) | The same | ClinGen, Gene2Phenotype, PanelApp green, Orphanet, UniProt, at their confident levels | Clinical precedence: approved, pre-approval or phase 4 |
| Gene-trait pairs with evidence | 2,744 | 12,675 | 11,322 | 8,457 |
| Already a GWAS gene for the trait | 11.3 % | 34.6 % | 4.0 % | 2.9 % |
| GWAS genes among all genes (chance) | 0.48 % | 0.44 % | 0.48 % | 0.48 % |
| Traits scored | 98 | 321 | 131 | 196 |
| Truth genes scored | 2,167 | 7,574 | 10,646 | 8,019 |
| Of those, genes without any GWAS trait | 3.7 % | 4.4 % | 5.6 % | 5.6 % |

Hits in the top 50, mean over traits (difference from EASE on the 0/1 matrix
with its 95 % interval):

| Method | Burden, benchmark diseases | Burden, all traits | Curated Mendelian | Approved drug targets |
|---|---|---|---|---|
| EASE, 0/1 matrix | 0.78 | 0.96 | 1.31 | 0.46 |
| EASE, study-count weighted (as shipped) | 0.66 (−0.11 [−0.21, +0.00]) | 1.10 (+0.13 [+0.04, +0.24]) | 1.49 (+0.18 [+0.03, +0.34]) | 0.46 (+0.00 [−0.08, +0.08]) |
| Trait-profile cosine | 0.62 (−0.15 [−0.35, +0.05]) | 0.93 (−0.03 [−0.14, +0.07]) | 0.97 (−0.34 [−0.56, −0.13]) | 0.43 (−0.03 [−0.11, +0.07]) |
| Popularity (trait count) | 0.12 (−0.65 [−0.88, −0.44]) | 0.47 (−0.49 [−0.65, −0.35]) | 0.53 (−0.78 [−1.08, −0.48]) | 0.15 (−0.31 [−0.42, −0.19]) |
| STRING enrichment (the app's network) | 0.36 (−0.42 [−0.63, −0.20]) | 1.46 (+0.50 [+0.31, +0.70]) | 2.05 (+0.73 [+0.29, +1.21]) | 0.82 (+0.36 [+0.16, +0.57]) |
| STRING enrichment, network without text mining | 0.36 (−0.42 [−0.63, −0.22]) | 1.18 (+0.22 [+0.03, +0.40]) | 1.31 (−0.01 [−0.39, +0.41]) | 0.65 (+0.19 [+0.01, +0.38]) |
| Feature model: expression (GTEx) | 0.29 (−0.49 [−0.69, −0.29]) | 0.80 (−0.16 [−0.31, −0.01]) | 1.26 (−0.05 [−0.56, +0.50]) | 0.69 (+0.23 [+0.05, +0.44]) |
| Feature model: GO + Reactome | 0.33 (−0.45 [−0.68, −0.20]) | 1.32 (+0.36 [+0.16, +0.57]) | 1.44 (+0.12 [−0.39, +0.67]) | 0.65 (+0.19 [−0.05, +0.44]) |
| Feature model: measured features | 0.39 (−0.39 [−0.61, −0.14]) | 0.86 (−0.10 [−0.26, +0.05]) | 1.88 (+0.56 [−0.02, +1.21]) | 1.14 (+0.68 [+0.37, +1.04]) |
| Feature model: all features | 0.44 (−0.34 [−0.57, −0.10]) | 1.51 (+0.55 [+0.34, +0.76]) | 1.73 (+0.42 [−0.08, +0.96]) | 1.01 (+0.55 [+0.28, +0.85]) |
| Feature model: literature embedding* | 1.34 (+0.56 [+0.17, +0.95]) | 2.18 (+1.21 [+0.99, +1.44]) | 4.90 (+3.59 [+2.46, +4.82]) | 2.06 (+1.60 [+1.25, +1.97]) |
| EASE + measured features, z-score sum | 0.76 (−0.02 [−0.08, +0.04]) | 1.03 (+0.07 [+0.02, +0.12]) | 1.48 (+0.17 [+0.07, +0.27]) | 0.55 (+0.09 [+0.03, +0.16]) |
| EASE + all features, z-score sum | 0.88 (+0.10 [+0.02, +0.19]) | 1.29 (+0.32 [+0.24, +0.41]) | 1.73 (+0.42 [+0.23, +0.65]) | 0.63 (+0.17 [+0.06, +0.30]) |
| Weighted EASE + all features, z-score sum | 0.69 (−0.08 [−0.19, +0.04]) | 1.21 (+0.24 [+0.14, +0.35]) | 1.56 (+0.24 [+0.06, +0.44]) | 0.49 (+0.03 [−0.06, +0.12]) |

AUROC:

| Method | Burden, benchmark diseases | Burden, all traits | Curated Mendelian | Approved drug targets |
|---|---|---|---|---|
| EASE, 0/1 matrix | 0.607 | 0.667 | 0.580 | 0.556 |
| EASE, study-count weighted (as shipped) | 0.607 | 0.666 | 0.579 | 0.551 |
| Trait-profile cosine | 0.694 | 0.757 | 0.652 | 0.628 |
| Popularity (trait count) | 0.681 | 0.729 | 0.643 | 0.639 |
| STRING enrichment (the app's network) | 0.571 | 0.655 | 0.633 | 0.599 |
| STRING enrichment, network without text mining | 0.544 | 0.625 | 0.580 | 0.574 |
| Feature model: measured features | 0.625 | 0.707 | 0.664 | 0.693 |
| Feature model: all features | 0.592 | 0.702 | 0.638 | 0.633 |
| Feature model: literature embedding* | 0.655 | 0.714 | 0.748 | 0.677 |
| EASE + measured features, z-score sum | 0.653 | 0.733 | 0.655 | 0.655 |
| EASE + all features, z-score sum | 0.629 | 0.731 | 0.646 | 0.625 |

- **Only partly.** EASE's lead holds for rare-variant burden genes of the
  benchmark diseases, the truth set closest to GWAS: 0.78 hits against 0.36
  for STRING enrichment and 0.39–0.44 for the feature models. It does not
  hold for curated Mendelian genes and approved drug targets, where STRING
  enrichment and the feature models are level with EASE or ahead of it.
- **Every method is much weaker here.** EASE puts 0.5 to 1.3 truth genes in
  its top 50, against 3 to 7 future GWAS genes. Predicting where the next GWAS
  hit will be mapped is an easier task than predicting which genes other kinds
  of evidence implicate, and the benchmark above measures the first.
- **STRING enrichment's lead on Mendelian genes is the literature.** On a
  network of similar size without the text-mining channel it is level with
  EASE (1.31 against 1.31). Papers about a disease mention its Mendelian genes
  together with its GWAS genes, and STRING has read them. The literature
  embedding shows the same thing more strongly; neither is a forecast.
- **Gene features help where GWAS knowledge does not reach.** The measured
  features, which contain no literature, beat EASE on approved drug targets
  (+0.68 [0.37, 1.04]) and probably on Mendelian genes (+0.56 [−0.02, 1.21]).
  Adding all features to EASE gains 0.1 to 0.4 hits on all four truth sets,
  intervals clear of zero, where it gained nothing on the GWAS protocols.
- **Study-count weighting is not confirmed here**: −0.11 [−0.21, 0.00] on
  burden genes of the benchmark diseases, +0.13 and +0.18 on two others, 0.00
  on drug targets. Its gain on the GWAS protocols is real, but some of it is
  specific to predicting GWAS hits.
- **The truth sets have their own habits.** Burden tests come from the same
  biobanks as many GWAS. Curated sets cover severe monogenic forms, and the
  ontology descendants make a few broad terms large: "metabolic disease" has
  1,254 curated truth genes, and the five largest terms hold 41 % of the
  curated set (30 % for burden, 19 % for drug targets). The tables are means
  over traits, so each term counts once. Drug targets favour druggable
  protein families. The deep
  models and the boosted blends were not scored on these sets: they were
  trained per split and not on all data.

### 3. Do the outputs of pretrained models help? AlphaFold and CellGemma

Neither model is run here. AlphaFold 3 has gated weights, CellGemma needs
15 GB of memory for its weights, and there is no GPU. What is tested is what
the two model families have published, as gene features and as gene-gene
networks.

| Source | What is used | Coverage of the 20,306 genes | Licence |
|---|---|---|---|
| AlphaMissense | Mean predicted pathogenicity of missense changes in the canonical transcript: one number per gene | 18,743 | CC BY-NC-SA 4.0, non-commercial |
| AlphaFold Database v6, human proteome | 23,586 models reduced to mean pLDDT, the shares of residues in the four confidence bands, the longest low-confidence stretch, the number of confident segments and the length. The first six are what the app's `alphafold` table stores | 18,778 | CC BY 4.0 |
| Predicted complexes (AlphaFold Database, 2026) | 589,821 human heterodimer predictions out of 7,594,357 for all species, with their interface score (ipSAE). 5,791 pass the database's own quality threshold | 17,040 as candidates, 4,176 in a passing pair | CC BY 4.0 |
| AlphaFold Kinome (10 December 2026) | Probability that each of 372 kinases phosphorylates each of 211,888 observed sites, from a model built on AlphaFold 3. Reduced to the best probability per kinase and substrate protein | 7,000 at probability ≥ 0.5 | CC BY-NC 4.0, non-commercial |
| CellGemma (google/cellgemma-e4b) | The model's vector for each gene: the input token embedding (2,560 dimensions) and the per-layer embeddings (42 × 256), each reduced to 32–256 principal components | 19,274 | Apache 2.0 |

**The predicted complexes are not independent of STRING.** 96.9 % of the
583,718 candidate gene pairs are listed in STRING at some score, against 3.7 %
of random pairs, so the pairs that were predicted were taken from STRING. The
structure prediction then keeps few of them. The readme next to the data does
not say which model made the predictions or how the pairs were picked.

| Network | Gene pairs | Genes | Already in the app's STRING network (score ≥ 0.8) | New pairs |
|---|---|---|---|---|
| The app's STRING network | 160,116 | 14,327 | | |
| Predicted complexes, ipSAE ≥ 0.3 | 35,087 | 11,825 | 38.8 % | 21,482 |
| ipSAE ≥ 0.45 | 22,857 | 10,039 | 45.9 % | 12,367 |
| ipSAE ≥ 0.6 | 12,823 | 7,352 | 52.5 % | 6,090 |
| Passes the database's threshold (ipSAE ≥ 0.6 and pDockQ2 ≥ 0.23) | 5,712 | 4,176 | 57.5 % | 2,425 |
| ipSAE ≥ 0.75 | 4,598 | 3,447 | 59.2 % | 1,875 |
| Kinase-substrate pairs, probability ≥ 0.4 | 79,617 | 10,219 | 2.1 % | 77,960 |
| probability ≥ 0.5 | 26,174 | 7,000 | 3.1 % | 25,351 |
| probability ≥ 0.6 | 5,860 | 2,662 | 4.2 % | 5,614 |

The networks are scored the way the app uses STRING: hypergeometric
enrichment of a disease's known genes among a gene's partners, and a random
walk with restart. The cut is chosen on the inner split. Hits in the top 50,
mean over diseases (recall@50 in brackets):

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| EASE, 0/1 matrix | 6.08 (11.7 %) | 5.30 (11.0 %) | 5.38 (10.0 %) | 4.70 (9.5 %) | 3.10 (18.9 %) |
| EASE, study-count weighted | 6.93 (13.4 %) | 6.12 (12.7 %) | 5.77 (11.8 %) | 5.09 (10.4 %) | 3.62 (21.6 %) |
| Popularity (trait count) | 2.32 (4.7 %) | 2.00 (4.8 %) | 1.39 (3.7 %) | 1.13 (2.3 %) | 0.80 (6.2 %) |
| STRING enrichment (the app's network) | 1.34 (2.2 %) | 0.85 (1.6 %) | 1.15 (3.0 %) | 0.86 (1.7 %) | 0.45 (3.1 %) |
| Predicted complexes, enrichment | 0.99 (1.7 %) | 0.37 (0.9 %) | 0.67 (1.9 %) | 0.40 (0.9 %) | 0.17 (1.0 %) |
| STRING + predicted complexes, enrichment | 1.34 (2.3 %) | 0.85 (1.6 %) | 1.16 (3.1 %) | 0.86 (1.7 %) | 0.44 (3.0 %) |
| Predicted kinase-substrate pairs, enrichment | 0.29 (0.3 %) | 0.30 (0.4 %) | 0.29 (1.0 %) | 0.27 (0.9 %) | 0.06 (0.4 %) |
| STRING + kinase-substrate pairs, enrichment | 1.29 (2.1 %) | 0.84 (1.6 %) | 1.06 (2.8 %) | 0.79 (1.6 %) | 0.44 (3.1 %) |
| STRING random walk | 1.02 (2.2 %) | 0.57 (1.5 %) | 0.82 (1.8 %) | 0.58 (1.2 %) | 0.28 (2.7 %) |
| Predicted complexes, random walk | 0.94 (2.0 %) | 0.34 (1.1 %) | 0.70 (2.8 %) | 0.39 (1.0 %) | 0.14 (1.0 %) |
| STRING + predicted complexes, random walk | 0.99 (2.3 %) | 0.57 (1.5 %) | 0.81 (2.1 %) | 0.59 (1.2 %) | 0.27 (2.5 %) |
| Predicted kinase-substrate pairs, random walk | 0.21 (0.2 %) | 0.20 (0.2 %) | 0.21 (0.6 %) | 0.20 (0.5 %) | 0.06 (0.3 %) |
| STRING + kinase-substrate pairs, random walk | 0.98 (2.1 %) | 0.52 (1.4 %) | 0.65 (1.9 %) | 0.54 (1.5 %) | 0.26 (2.5 %) |

The per-gene data go into the feature model of part 1, alone and next to the
other features:

| Method | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| Feature model: expression (GTEx) | 0.58 (0.8 %) | 0.46 (0.9 %) | 0.56 (1.4 %) | 0.46 (0.6 %) | 0.23 (1.4 %) |
| Feature model: CellGemma token embedding | 0.83 (1.0 %) | 0.74 (1.1 %) | 0.77 (1.4 %) | 0.74 (0.7 %) | 0.31 (1.0 %) |
| Feature model: CellGemma per-layer embeddings | 0.94 (1.1 %) | 0.83 (1.0 %) | 0.90 (1.4 %) | 0.82 (1.0 %) | 0.33 (1.3 %) |
| Feature model: CellGemma, both tables | 0.92 (1.2 %) | 0.83 (1.2 %) | 0.93 (1.7 %) | 0.86 (0.9 %) | 0.36 (1.4 %) |
| Feature model: expression (GTEx) + CellGemma | 1.12 (1.5 %) | 0.97 (1.5 %) | 0.97 (1.9 %) | 0.90 (1.1 %) | 0.35 (1.5 %) |
| Feature model: constraint (gnomAD) | 0.33 (0.6 %) | 0.23 (0.6 %) | 0.32 (0.3 %) | 0.22 (0.2 %) | 0.10 (0.5 %) |
| Feature model: AlphaMissense | 0.12 (0.1 %) | 0.06 (0.0 %) | 0.09 (0.2 %) | 0.09 (0.1 %) | 0.03 (0.1 %) |
| Feature model: constraint + AlphaMissense | 0.28 (0.4 %) | 0.20 (0.4 %) | 0.22 (0.3 %) | 0.18 (0.1 %) | 0.09 (0.4 %) |
| Feature model: AlphaFold structure confidence | 0.44 (0.9 %) | 0.42 (0.7 %) | 0.45 (0.8 %) | 0.37 (0.9 %) | 0.14 (0.7 %) |
| Feature model: AlphaMissense + structure confidence | 0.43 (0.6 %) | 0.39 (0.7 %) | 0.44 (0.7 %) | 0.31 (0.3 %) | 0.14 (0.6 %) |
| The same two blocks fitted once for all diseases (a prior over genes) | 0.57 (1.3 %) | 0.55 (1.6 %) | 0.44 (0.5 %) | 0.44 (1.1 %) | 0.14 (1.0 %) |
| Feature model: predicted complexes (network embedding) | 0.21 (0.3 %) | 0.15 (0.1 %) | 0.10 (0.0 %) | 0.07 (0.1 %) | 0.04 (0.2 %) |
| Feature model: measured features | 1.02 (1.4 %) | 0.76 (0.9 %) | 0.96 (1.8 %) | 0.79 (1.1 %) | 0.31 (1.8 %) |
| Feature model: measured + AlphaMissense + structure confidence | 0.97 (1.3 %) | 0.76 (1.0 %) | 0.88 (2.0 %) | 0.82 (1.7 %) | 0.35 (2.0 %) |
| Feature model: measured + predicted complexes | 1.04 (1.4 %) | 0.79 (1.0 %) | 0.94 (1.7 %) | 0.78 (1.1 %) | 0.25 (1.5 %) |
| Feature model: measured + all three AlphaFold blocks | 0.94 (1.3 %) | 0.70 (0.8 %) | 1.03 (1.7 %) | 0.71 (1.7 %) | 0.33 (1.8 %) |
| Feature model: measured + CellGemma | 1.18 (1.5 %) | 0.87 (1.1 %) | 1.37 (2.1 %) | 0.73 (1.0 %) | 0.46 (2.4 %) |
| EASE + measured features, z-score sum | 6.16 (11.9 %) | 5.36 (11.5 %) | 5.38 (10.7 %) | 4.74 (10.2 %) | 3.10 (18.8 %) |
| EASE + measured + AlphaFold blocks, z-score sum | 6.09 (11.9 %) | 5.41 (11.5 %) | 5.28 (9.9 %) | 4.73 (10.0 %) | 3.10 (18.9 %) |
| EASE + measured + CellGemma, z-score sum | 6.04 (11.5 %) | 5.42 (11.6 %) | 5.18 (9.6 %) | 4.78 (10.1 %) | 3.12 (19.0 %) |
| Weighted EASE + measured features, z-score sum | 6.88 (13.1 %) | 5.77 (11.9 %) | 5.76 (11.8 %) | 5.07 (10.6 %) | 3.61 (21.6 %) |
| Weighted EASE + measured + AlphaFold blocks, z-score sum | 6.93 (13.2 %) | 6.04 (12.8 %) | 5.75 (11.5 %) | 5.04 (10.5 %) | 3.62 (21.6 %) |
| Weighted EASE + measured + CellGemma, z-score sum | 6.97 (13.3 %) | 6.17 (12.9 %) | 5.73 (11.6 %) | 5.14 (10.8 %) | 3.62 (21.5 %) |

What each addition changes, with 95 % intervals (paired bootstrap over
diseases):

| Difference in hits@50 | Time 2023 | Time 2023, new loci | Time 2025 | Time 2025, new loci | Locus, study-aware |
|---|---|---|---|---|---|
| STRING + predicted complexes − STRING, enrichment | +0.01 [−0.01, +0.02] | −0.01 [−0.03, +0.01] | +0.01 [−0.07, +0.09] | +0.00 [−0.09, +0.08] | −0.01 [−0.02, −0.00] |
| STRING + predicted complexes − STRING, random walk | −0.04 [−0.08, −0.01] | +0.01 [−0.03, +0.04] | −0.01 [−0.06, +0.03] | +0.01 [−0.02, +0.04] | −0.01 [−0.02, +0.00] |
| Predicted complexes − STRING, enrichment | −0.34 [−0.59, −0.10] | −0.48 [−0.68, −0.29] | −0.48 [−0.79, −0.21] | −0.46 [−0.71, −0.21] | −0.28 [−0.34, −0.22] |
| STRING + kinase-substrate pairs − STRING, enrichment | −0.05 [−0.10, +0.00] | −0.01 [−0.04, +0.02] | −0.09 [−0.20, +0.00] | −0.07 [−0.13, −0.02] | −0.01 [−0.01, +0.00] |
| Constraint + AlphaMissense − constraint | −0.05 [−0.13, +0.04] | −0.03 [−0.11, +0.06] | −0.10 [−0.22, +0.00] | −0.04 [−0.16, +0.06] | −0.01 [−0.02, +0.00] |
| Measured + AlphaMissense + structure − measured | −0.05 [−0.14, +0.04] | +0.00 [−0.10, +0.09] | −0.08 [−0.24, +0.07] | +0.03 [−0.11, +0.20] | +0.04 [+0.02, +0.06] |
| Measured + predicted complexes − measured | +0.02 [−0.09, +0.14] | +0.03 [−0.07, +0.13] | −0.02 [−0.09, +0.06] | −0.01 [−0.08, +0.04] | −0.07 [−0.10, −0.04] |
| AlphaMissense + structure: per-disease fit − prior over genes | −0.14 [−0.24, −0.04] | −0.17 [−0.28, −0.06] | +0.00 [−0.11, +0.10] | −0.13 [−0.26, −0.02] | −0.00 [−0.03, +0.02] |
| AlphaMissense + structure − popularity | −1.89 [−2.31, −1.50] | −1.61 [−2.05, −1.22] | −0.95 [−1.38, −0.58] | −0.82 [−1.30, −0.44] | −0.66 [−0.78, −0.55] |
| CellGemma, both tables − expression (GTEx) | +0.34 [+0.12, +0.58] | +0.37 [+0.18, +0.58] | +0.37 [+0.10, +0.67] | +0.40 [+0.17, +0.68] | +0.13 [+0.06, +0.21] |
| Expression + CellGemma − expression | +0.55 [+0.32, +0.79] | +0.50 [+0.32, +0.71] | +0.41 [+0.18, +0.67] | +0.44 [+0.22, +0.69] | +0.12 [+0.07, +0.18] |
| Measured + CellGemma − measured | +0.16 [+0.01, +0.31] | +0.10 [−0.05, +0.25] | +0.41 [+0.22, +0.62] | −0.06 [−0.23, +0.14] | +0.15 [+0.10, +0.20] |
| EASE + measured + AlphaFold blocks − EASE + measured | −0.07 [−0.15, +0.01] | +0.04 [−0.04, +0.13] | −0.10 [−0.26, +0.05] | −0.01 [−0.12, +0.10] | +0.00 [−0.02, +0.03] |
| EASE + measured + CellGemma − EASE + measured | −0.12 [−0.23, −0.01] | +0.06 [−0.06, +0.18] | −0.21 [−0.48, +0.04] | +0.03 [−0.17, +0.22] | +0.02 [−0.01, +0.05] |
| Weighted EASE + measured + AlphaFold blocks − weighted EASE + measured | +0.05 [−0.02, +0.12] | +0.27 [+0.13, +0.43] | −0.01 [−0.12, +0.10] | −0.02 [−0.14, +0.10] | +0.00 [−0.00, +0.01] |
| Weighted EASE + measured + CellGemma − weighted EASE + measured | +0.09 [−0.02, +0.18] | +0.39 [+0.22, +0.57] | −0.03 [−0.13, +0.06] | +0.08 [−0.08, +0.22] | +0.01 [−0.02, +0.03] |

The same methods on the truth sets of part 2 (difference from EASE on the 0/1
matrix in brackets):

| Method | Burden, benchmark diseases | Burden, all traits | Curated Mendelian | Approved drug targets |
|---|---|---|---|---|
| EASE, 0/1 matrix | 0.78 | 0.96 | 1.31 | 0.46 |
| EASE, study-count weighted | 0.66 (−0.11 [−0.21, +0.00]) | 1.10 (+0.13 [+0.04, +0.24]) | 1.49 (+0.18 [+0.03, +0.34]) | 0.46 (+0.00 [−0.08, +0.08]) |
| Popularity (trait count) | 0.12 (−0.65 [−0.88, −0.44]) | 0.47 (−0.49 [−0.65, −0.35]) | 0.53 (−0.78 [−1.08, −0.48]) | 0.15 (−0.31 [−0.42, −0.19]) |
| STRING enrichment (the app's network) | 0.36 (−0.42 [−0.63, −0.20]) | 1.46 (+0.50 [+0.31, +0.70]) | 2.05 (+0.73 [+0.29, +1.21]) | 0.82 (+0.36 [+0.16, +0.57]) |
| Predicted complexes, enrichment | 0.20 (−0.57 [−0.78, −0.37]) | 0.33 (−0.64 [−0.78, −0.51]) | 0.54 (−0.77 [−1.15, −0.44]) | 0.35 (−0.11 [−0.25, +0.05]) |
| STRING + predicted complexes, enrichment | 0.41 (−0.37 [−0.58, −0.16]) | 1.48 (+0.52 [+0.32, +0.71]) | 2.06 (+0.75 [+0.31, +1.21]) | 0.81 (+0.35 [+0.15, +0.56]) |
| Predicted kinase-substrate pairs, enrichment | 0.17 (−0.60 [−0.81, −0.41]) | 0.14 (−0.82 [−0.96, −0.70]) | 0.38 (−0.93 [−1.28, −0.64]) | 0.19 (−0.27 [−0.39, −0.15]) |
| STRING + kinase-substrate pairs, enrichment | 0.36 (−0.42 [−0.62, −0.22]) | 1.42 (+0.46 [+0.26, +0.65]) | 1.98 (+0.67 [+0.25, +1.11]) | 0.77 (+0.31 [+0.12, +0.51]) |
| STRING random walk | 0.40 (−0.38 [−0.59, −0.15]) | 0.92 (−0.05 [−0.21, +0.11]) | 1.72 (+0.40 [+0.04, +0.81]) | 0.60 (+0.14 [−0.02, +0.32]) |
| Predicted complexes, random walk | 0.19 (−0.58 [−0.79, −0.38]) | 0.13 (−0.83 [−0.98, −0.70]) | 0.51 (−0.80 [−1.16, −0.50]) | 0.28 (−0.18 [−0.31, −0.06]) |
| STRING + predicted complexes, random walk | 0.40 (−0.38 [−0.59, −0.15]) | 0.91 (−0.05 [−0.21, +0.10]) | 1.67 (+0.36 [−0.01, +0.76]) | 0.60 (+0.14 [−0.04, +0.31]) |
| Predicted kinase-substrate pairs, random walk | 0.17 (−0.60 [−0.80, −0.41]) | 0.16 (−0.80 [−0.94, −0.67]) | 0.36 (−0.95 [−1.30, −0.66]) | 0.16 (−0.30 [−0.42, −0.17]) |
| STRING + kinase-substrate pairs, random walk | 0.44 (−0.34 [−0.55, −0.11]) | 0.86 (−0.10 [−0.26, +0.06]) | 1.53 (+0.21 [−0.15, +0.59]) | 0.55 (+0.09 [−0.08, +0.25]) |

| Method | Burden, benchmark diseases | Burden, all traits | Curated Mendelian | Approved drug targets |
|---|---|---|---|---|
| Feature model: expression (GTEx) | 0.29 (−0.49 [−0.69, −0.29]) | 0.80 (−0.16 [−0.31, −0.01]) | 1.26 (−0.05 [−0.56, +0.50]) | 0.69 (+0.23 [+0.05, +0.44]) |
| Feature model: CellGemma token embedding | 0.20 (−0.57 [−0.78, −0.39]) | 0.54 (−0.43 [−0.58, −0.28]) | 0.70 (−0.61 [−0.98, −0.21]) | 0.24 (−0.21 [−0.34, −0.08]) |
| Feature model: CellGemma per-layer embeddings | 0.21 (−0.56 [−0.77, −0.36]) | 0.31 (−0.65 [−0.80, −0.51]) | 0.55 (−0.76 [−1.02, −0.52]) | 0.37 (−0.09 [−0.22, +0.05]) |
| Feature model: CellGemma, both tables | 0.21 (−0.56 [−0.76, −0.38]) | 0.68 (−0.29 [−0.45, −0.13]) | 0.80 (−0.51 [−0.82, −0.16]) | 0.42 (−0.04 [−0.18, +0.12]) |
| Feature model: expression (GTEx) + CellGemma | 0.32 (−0.46 [−0.66, −0.26]) | 0.94 (−0.02 [−0.18, +0.15]) | 1.23 (−0.08 [−0.51, +0.39]) | 0.72 (+0.27 [+0.09, +0.46]) |
| Feature model: constraint (gnomAD) | 0.23 (−0.54 [−0.76, −0.33]) | 0.21 (−0.75 [−0.89, −0.62]) | 0.33 (−0.98 [−1.36, −0.65]) | 0.37 (−0.09 [−0.22, +0.06]) |
| Feature model: AlphaMissense | 0.18 (−0.59 [−0.82, −0.36]) | 0.07 (−0.89 [−1.04, −0.75]) | 0.65 (−0.66 [−0.99, −0.31]) | 0.70 (+0.24 [+0.02, +0.53]) |
| Feature model: constraint + AlphaMissense | 0.32 (−0.46 [−0.68, −0.22]) | 0.26 (−0.70 [−0.85, −0.57]) | 0.35 (−0.96 [−1.31, −0.62]) | 0.29 (−0.17 [−0.30, −0.03]) |
| Feature model: AlphaFold structure confidence | 0.46 (−0.32 [−0.52, −0.10]) | 0.39 (−0.57 [−0.73, −0.42]) | 0.56 (−0.75 [−1.13, −0.43]) | 0.05 (−0.41 [−0.51, −0.31]) |
| Feature model: AlphaMissense + structure confidence | 0.47 (−0.31 [−0.54, −0.05]) | 0.35 (−0.62 [−0.77, −0.46]) | 0.54 (−0.77 [−1.13, −0.46]) | 0.08 (−0.38 [−0.48, −0.29]) |
| The same two blocks fitted once for all diseases (a prior over genes) | 0.42 (−0.36 [−0.61, −0.08]) | 0.34 (−0.63 [−0.79, −0.48]) | 0.54 (−0.77 [−1.11, −0.47]) | 0.10 (−0.36 [−0.46, −0.25]) |
| Feature model: predicted complexes (network embedding) | 0.01 (−0.77 [−0.96, −0.57]) | 0.07 (−0.89 [−1.04, −0.76]) | 0.21 (−1.11 [−1.49, −0.77]) | 0.12 (−0.34 [−0.45, −0.23]) |
| Feature model: measured features | 0.39 (−0.39 [−0.61, −0.14]) | 0.86 (−0.10 [−0.26, +0.05]) | 1.88 (+0.56 [−0.02, +1.21]) | 1.14 (+0.68 [+0.37, +1.04]) |
| Feature model: measured + AlphaMissense + structure confidence | 0.57 (−0.20 [−0.49, +0.10]) | 0.93 (−0.03 [−0.19, +0.12]) | 1.80 (+0.49 [−0.10, +1.12]) | 0.99 (+0.53 [+0.24, +0.88]) |
| Feature model: measured + predicted complexes | 0.39 (−0.39 [−0.62, −0.14]) | 0.91 (−0.06 [−0.21, +0.09]) | 1.73 (+0.42 [−0.22, +1.10]) | 1.01 (+0.55 [+0.28, +0.86]) |
| Feature model: measured + all three AlphaFold blocks | 0.56 (−0.21 [−0.51, +0.12]) | 0.71 (−0.26 [−0.41, −0.09]) | 1.50 (+0.19 [−0.36, +0.80]) | 0.93 (+0.47 [+0.18, +0.82]) |
| Feature model: measured + CellGemma | 0.35 (−0.43 [−0.65, −0.20]) | 0.81 (−0.15 [−0.30, +0.01]) | 1.67 (+0.36 [−0.18, +0.97]) | 1.04 (+0.58 [+0.32, +0.90]) |
| EASE + measured features, z-score sum | 0.76 (−0.02 [−0.08, +0.04]) | 1.03 (+0.07 [+0.02, +0.12]) | 1.48 (+0.17 [+0.07, +0.27]) | 0.55 (+0.09 [+0.03, +0.16]) |
| EASE + measured + AlphaFold blocks, z-score sum | 0.80 (+0.02 [−0.05, +0.09]) | 1.08 (+0.12 [+0.05, +0.19]) | 1.58 (+0.27 [+0.11, +0.44]) | 0.62 (+0.16 [+0.07, +0.27]) |
| EASE + measured + CellGemma, z-score sum | 0.76 (−0.02 [−0.09, +0.05]) | 1.08 (+0.12 [+0.04, +0.20]) | 1.64 (+0.33 [+0.16, +0.52]) | 0.64 (+0.18 [+0.07, +0.31]) |
| Weighted EASE + measured features, z-score sum | 0.66 (−0.11 [−0.21, +0.00]) | 1.10 (+0.14 [+0.04, +0.24]) | 1.50 (+0.19 [+0.05, +0.35]) | 0.46 (+0.00 [−0.08, +0.08]) |
| Weighted EASE + measured + AlphaFold blocks, z-score sum | 0.67 (−0.10 [−0.20, +0.00]) | 1.15 (+0.19 [+0.09, +0.30]) | 1.53 (+0.22 [+0.05, +0.41]) | 0.53 (+0.07 [−0.03, +0.17]) |
| Weighted EASE + measured + CellGemma, z-score sum | 0.66 (−0.11 [−0.21, +0.00]) | 1.13 (+0.17 [+0.07, +0.27]) | 1.54 (+0.23 [+0.06, +0.42]) | 0.49 (+0.04 [−0.05, +0.13]) |

| Difference in hits@50 | Burden, benchmark diseases | Burden, all traits | Curated Mendelian | Approved drug targets |
|---|---|---|---|---|
| STRING + predicted complexes − STRING, enrichment | +0.05 [+0.00, +0.10] | +0.02 [−0.00, +0.04] | +0.02 [−0.03, +0.06] | −0.01 [−0.06, +0.05] |
| STRING + predicted complexes − STRING, random walk | +0.00 [−0.03, +0.03] | −0.01 [−0.02, +0.01] | −0.05 [−0.09, +0.01] | −0.01 [−0.03, +0.02] |
| Predicted complexes − STRING, enrichment | −0.15 [−0.32, +0.00] | −1.13 [−1.30, −0.95] | −1.50 [−1.94, −1.09] | −0.46 [−0.65, −0.29] |
| STRING + kinase-substrate pairs − STRING, enrichment | +0.00 [−0.07, +0.07] | −0.04 [−0.08, +0.00] | −0.06 [−0.16, +0.04] | −0.05 [−0.10, −0.01] |
| Constraint + AlphaMissense − constraint | +0.08 [+0.00, +0.17] | +0.05 [+0.00, +0.10] | +0.02 [−0.08, +0.15] | −0.08 [−0.15, −0.02] |
| Measured + AlphaMissense + structure − measured | +0.18 [+0.09, +0.30] | +0.07 [+0.00, +0.14] | −0.08 [−0.24, +0.09] | −0.15 [−0.27, −0.04] |
| Measured + predicted complexes − measured | +0.00 [−0.03, +0.03] | +0.04 [+0.00, +0.09] | −0.15 [−0.37, +0.01] | −0.13 [−0.25, −0.04] |
| AlphaMissense + structure: per-disease fit − prior over genes | +0.05 [−0.14, +0.22] | +0.01 [−0.07, +0.09] | +0.00 [−0.13, +0.12] | −0.03 [−0.08, +0.02] |
| AlphaMissense + structure − popularity | +0.35 [+0.14, +0.60] | −0.12 [−0.27, +0.02] | +0.01 [−0.24, +0.26] | −0.08 [−0.15, +0.00] |
| CellGemma, both tables − expression (GTEx) | −0.07 [−0.22, +0.10] | −0.13 [−0.23, −0.02] | −0.46 [−0.88, −0.08] | −0.27 [−0.44, −0.10] |
| Expression + CellGemma − expression | +0.03 [−0.10, +0.18] | +0.14 [+0.06, +0.23] | −0.03 [−0.22, +0.17] | +0.03 [−0.09, +0.15] |
| Measured + CellGemma − measured | −0.04 [−0.12, +0.04] | −0.05 [−0.11, +0.01] | −0.21 [−0.42, −0.01] | −0.10 [−0.23, +0.02] |
| EASE + measured + AlphaFold blocks − EASE + measured | +0.04 [+0.00, +0.09] | +0.05 [+0.00, +0.10] | +0.10 [−0.02, +0.21] | +0.07 [+0.01, +0.15] |
| EASE + measured + CellGemma − EASE + measured | +0.00 [−0.05, +0.05] | +0.05 [−0.01, +0.11] | +0.16 [+0.04, +0.30] | +0.09 [+0.01, +0.18] |
| Weighted EASE + measured + AlphaFold blocks − weighted EASE + measured | +0.01 [−0.02, +0.04] | +0.05 [+0.02, +0.09] | +0.03 [−0.06, +0.14] | +0.07 [+0.03, +0.11] |
| Weighted EASE + measured + CellGemma − weighted EASE + measured | +0.00 [+0.00, +0.00] | +0.03 [−0.00, +0.06] | +0.04 [−0.02, +0.11] | +0.04 [+0.00, +0.07] |

- **Nothing here improves the ranking on the GWAS protocols.** In the blend
  with EASE, adding the AlphaFold blocks or the CellGemma vectors to the
  measured features moves the top 50 by −0.21 to +0.09 hits on 18 of the 20
  comparisons, with intervals that include zero except for one loss. The
  other two are on the 2023 new-loci subset next to weighted EASE: +0.27
  [0.13, 0.43] for the AlphaFold blocks and +0.39 [0.22, 0.57] for
  CellGemma. They are not gains over the trait model. The blend they are
  compared with (weighted EASE + measured features) loses 0.35 hits there
  because the inner split gave the features their heaviest weight (1.0); the
  two wider feature sets were given 0.5 and 0.2 and lose less. Against
  weighted EASE itself they stand at −0.08 [−0.22, 0.05] and +0.04
  [−0.03, 0.12].
- **On the truth sets the same blends gain a little**: +0.04 to +0.10 for the
  AlphaFold blocks and 0.00 to +0.16 for CellGemma, clear of zero for drug
  targets (both) and curated Mendelian genes (CellGemma). Part of that is the
  blend weight, which the inner split set to 1.0 for these feature sets and
  0.5 for the measured features alone: part 2 showed that features in general
  help on these truth sets.
- **Predicted complexes are too few to rank genes.** On their own they find
  0.17 to 0.99 future genes by enrichment, below STRING on every protocol.
  Added to STRING they change nothing: −0.01 to +0.01 on the GWAS protocols,
  at most +0.05 on the truth sets. The network has 5,000 to 35,000 pairs
  against STRING's 160,000, and its candidates came from STRING in the first
  place.
- **Kinase-substrate pairs do not help either**: 0.06 to 0.30 hits alone, and
  STRING is slightly worse with them than without.
- **AlphaMissense adds nothing to gnomAD constraint**, which measures a
  similar thing from observed variation (the two correlate at −0.43 with
  missense observed/expected). Alone it finds 0.03 to 0.12 future genes. On
  approved drug targets it finds 0.70 alone, but next to constraint it loses
  there too (−0.08 [−0.15, −0.02]).
- **Structure confidence is a prior over genes, and a weak one.** Fitting the
  block once for all diseases does as well as fitting it per disease (−0.17 to
  0.00 on the protocols, −0.03 to +0.05 on the truth sets), so what it knows is
  which genes get associations in general. Mostly that is protein length,
  which correlates at 0.27 with the log trait count (mean pLDDT: −0.03). The
  trait count itself is a far better prior of that kind on the GWAS protocols
  (0.80 to 2.32 hits against 0.14 to 0.44).
- **The one positive AlphaFold result is on rare-variant burden genes**, where
  a constraint-like score had the best chance: adding AlphaMissense and
  structure confidence to the measured features gives +0.18 [0.09, 0.30] for
  the benchmark diseases and +0.07 [0.00, 0.14] for all traits. On curated
  Mendelian genes and drug targets the same addition is neutral or negative.
- **CellGemma's gene vectors beat tissue expression as a feature block on the
  GWAS protocols**: 0.36 to 0.93 hits against 0.23 to 0.58 for GTEx, +0.13 to
  +0.40 with intervals clear of zero. Added to the measured features it
  gives −0.06 to +0.41, with three of five intervals clear of zero; the
  2025 new-loci subset, +0.31 [0.14, 0.50] under the old definition, is now
  −0.06 [−0.23, 0.14]. The gain is there on the study-aware split as well
  as the time splits, so it is not the pattern that knowledge of later
  papers alone would give.
- **It does not carry over.** On the truth sets CellGemma alone is behind GTEx
  (−0.07 to −0.46) and adds nothing to the measured features (−0.04 to
  −0.21). Next to EASE it gains nothing on the GWAS protocols.
- **Our reading of the CellGemma result**: the vectors encode how much is
  known about a gene. They predict a gene's number of GWAS traits better than
  any other block (leave-one-out correlation 0.54, against 0.35 for GTEx and
  0.51 for all measured features together). That helps a feature model find
  GWAS genes, EASE already has it from the trait counts, and it is not what
  separates Mendelian genes or drug targets. Whether it comes from single-cell
  expression or from the language model CellGemma was fine-tuned from cannot
  be told apart here.
- **Weak representation.** 256 principal components hold 26 % of the variance
  of the token table and 23 % of the per-layer table. 1,032 of our genes have
  no token, 334 of them genes with a GWAS trait (INS is one).

### How the settings were chosen

Everything is chosen by recall@50 on the inner splits of time 2023, time 2025
and study-aware seed 0 (seeds 1 and 2 reuse seed 0's), per view.

- **Feature model**: the ridge penalty over six values (0.03 to 10 times the
  mean squared singular value), the target (membership, or membership weighted
  by study count with floor 0.3), and whether a gene is scored by the fit that
  leaves it out. Chosen for the measured features: weighted target, penalty 3
  to 10, leave-one-out on all but one view. For all features: weighted target,
  penalty 0.1 to 1, no leave-one-out.
- **z-score sum**: the feature model's weight over 0.05 to 1. Chosen 0.5 next
  to EASE on the 0/1 matrix and 0.05 to 1 next to weighted EASE. On the inner
  splits the sum gained 0.0 to 0.8 points of recall@50, which did not carry
  over.
- **Joint ridge**: the 64 leading components of the measured features as extra
  EASE columns, scale 0.3, 1 or 3.
- **Blends**: logistic regression and boosted trees as in `benchmark.py`, over
  the EASE score, the feature score, degree, trait count and seed count.
- **Truth sets**: no tuning. They use the settings chosen on the inner split
  of the 2025 time split.
- Each block is standardised per column and scaled to the same total variance
  before blocks are stacked; block weights were not tuned.
- **Pretrained blocks (part 3)**: the same grid for the feature model, plus
  the number of principal components for CellGemma (32, 64, 128, 256; 64 or 256
  in combinations). Chosen: 32 to 256 for a single table and 64 or 256 in
  combinations, changing from view to view.
- **Network cuts (part 3)**: five ipSAE cuts for the predicted complexes and
  four probabilities for the kinase-substrate pairs, chosen per network,
  statistic and view. The choice moved between ipSAE ≥ 0.3 and ≥ 0.75 with no
  pattern, which is what a network that adds nothing looks like.

### Not tested

- **Running the models.** AlphaFold 3 (gated weights, GPU) and CellGemma
  itself for in-silico perturbation (15.5 GB of weights, no GPU). Only their
  published outputs were used.
- **Other pretrained embeddings** (ESM protein embeddings, embeddings of gene
  summaries). They would need `huggingface.co`, which this environment does not
  allow. The CellGemma vectors were extracted from the released weights
  beforehand.
- **Structural domain assignments (TED) and structural similarity between
  proteins.** Not in the AlphaFold Database download area on
  `ftp.ebi.ac.uk`: its `annotations/` directory holds only AlphaFold Kinome.
- **The predicted homodimers** (a 5.6 GB table, a per-protein property) and
  the predicted structures of the complexes themselves.
- **AlphaMissense per variant.** Only the per-gene mean was used.
- **ClinVar** (the `evidence_eva` partition, 208 MB) as a truth set.
- **Leave-one-locus-out fitting** of the feature model, and gene-level
  association statistics as its target, which is what PoPS regresses on. The
  catalog has no gene-level statistics.
- **Ranking within a locus**, which is the task the published methods are
  built for. All protocols here rank genes genome-wide.

## External review: what held and what it changed

An external review of this branch raised nine points. Each was checked
against the code and the data first. A point counts as closed only when the
numbers it could touch were measured again, or a count shows that they cannot
have moved. Every table on this page comes from the corrected code.

**What changed in the conclusions**, through points 2 and 5:

- **The shipped weighting is not ahead on every protocol.** Point 5 put the
  production ranking into the main table for the first time. It is ahead of
  the unweighted baseline on the five protocols it had been scored on, and
  behind on the two it had not: −0.17 [−0.36, −0.01] hits on the plain locus
  split and −0.38 [−0.57, −0.20] on the random split. The constants were
  left as they are. Both of those protocols show the model what the hidden
  gene's own papers reported under other labels, and the protocols that do
  not (time splits, study-aware split) favour the weighting.
- **Blends no longer gain on the new-loci subsets.** The boosted blend of
  the classical scores was +0.87 [0.50, 1.24] and +0.78 [0.09, 1.49] hits
  ahead of unweighted EASE there; it is now +0.27 [−0.17, 0.66] and +0.48
  [−0.20, 1.07]. Against study-weighted EASE it was +0.21 and +0.52
  [0.21, 0.93] ahead; it is now 0.55 [0.15, 0.95] behind on the 2023 subset
  and level on the 2025 one (+0.09). Blends still gain on the study-aware
  split.
- **"Adding the best neighbour's score loses 0.4 to 0.6 hits on new loci"
  was produced by the old definition.** It was −0.59 [−0.81, −0.39] and
  −0.43 [−0.66, −0.24]; it is −0.01 [−0.10, 0.08] and −0.04 [−0.22, 0.13].
- **The "narrow sign" for measured gene features on new loci is gone.**
  Inside the boosted blend they added +0.32 [0.09, 0.59] and +0.27
  [0.01, 0.59]; now +0.20 [−0.01, 0.41] and +0.21 [0.00, 0.43]. The one
  recorded loss from features (all features, 2023 new loci, −0.32
  [−0.54, −0.11]) is now +0.12 [0.02, 0.23].
- **On the 2025 new-loci subset the shipped weighting's interval now just
  clears zero**: +0.68 [0.02, 1.23] ([0.11, 1.22] with the main table's
  bootstrap), from +0.58 [−0.04, 1.12].

What did not change: study-count weighting is the one consistent gain on the
time and study-aware protocols, the shipped setting (floor 0.3, λ 30) is still what the corrected selection rule
picks, and the trait model still beats STRING, popularity, every feature
model and both deep models on every protocol. Almost every new-loci figure is
higher than before, the trait models by 0.3 to 1.5 hits: genes next to a
known locus used to fill places in the top 50 and are no longer candidates.

| # | Point | Held? | What was done | Effect on the numbers |
|---|---|---|---|---|
| 1 | The shipped weighting was "what both time splits chose". The 2025 inner split uses reports from 2023–2024, which the 2023 time split hides | Yes | `eval_fixed_weighting.py` selects on the 2023 inner split alone (nothing from 2023 on) and reports where the shipped setting ranks on the others | None. The rule picks floor 0.3, λ 30 again (rank 1 of 12), so the constants and every full-view figure are unchanged |
| 2 | The new-loci subset removed from the candidates only the near-seed genes that were reported later, so the candidate list depended on the answer | Yes | Every gene within 1 Mb of an earlier gene of the disease leaves the candidates (`protocols.py`), with a test | Candidates per disease: 20,173 → 18,734 (2023) and 20,104 → 17,999 (2025). The old rule removed 24.2 and 20.8 genes per disease, all of them later positives. Positives and diseases unchanged (9,811 and 4,919; 157 and 90). Unweighted EASE 4.39 → 5.30 and 3.96 → 4.70; shipped 5.22 → 6.12 and 4.53 → 5.38. All new-loci columns re-measured; the conclusions above changed |
| 3 | Two ontology terms with the same label would be merged into one trait when the graph is built | Latent | `bulk_datasets.py` appends the term id to a label used by more than one term and marks a term-less trait that shares a term's name, with a test | None. 0 of 16,755 term labels are shared and 0 of the term-less rows collide in the catalog used here; the rebuilt graph has identical GWAS annotations on every gene |
| 4 | The trait model's solver stopped on the worst column of the batch, so a disease's weights depended on what else was solved with it | Yes | A column stops on its own residual and is written out once (`ease_weights`), with a test: 30 traits solved together and alone give identical weights | Weights differed by up to 4.8e-8 between batch and alone before, 0 now. Scores on the real tasks move by at most 3e-6; the top-50 set is the same for every disease on the 2023 time split (163) and the study-aware split (432), and hits@50 is identical. In the app, 432 of 432 diseases keep the same ordered top 50. The 432-disease run takes 73 s against 66 s on 4 cores |
| 5 | The row called "shipped" ran the unweighted model in score order, not what the app ships | Yes | `benchmark.py` has a row that runs the production weighting, λ and solver and orders ties as the app does; the unweighted row is called the baseline everywhere | The shipped row is new: 6.93 / 6.12 / 5.77 / 5.38 hits on the time protocols and 3.59 on the study-aware split, against 6.08 / 5.30 / 5.38 / 4.70 / 3.12 for the baseline, which is what the old "shipped" row was. It also showed something not measured before: the shipped weighting is behind the baseline on the plain locus split (5.26 against 5.44) and the random split (5.85 against 6.23) |
| 6 | A report without a date would count as published after any cutoff | Latent | Undated reports are neither inputs, positives nor candidates unless a dated earlier report exists (`protocols.py`, `assoc.py`), with a test | None. 0 undated rows among the 530,795 significant and 101,418 sub-threshold rows |
| 7 | The gene-trait graph model drew negatives that could be known pairs | In part | Negatives that are visible training or validation links are redrawn (`train_hetero_gnn.py`). Hidden test pairs are deliberately not filtered: that would tell the model which pairs are hidden | 2.3 % of the sampled negatives were known pairs (0.02 % hidden test pairs). Retrained once per split on the same graph: recall@50 with the cosine readout 7.15 % → 7.45 % (random split) and 6.34 % → 6.64 % (locus split); with the dot-product readout 5.89 % → 6.72 % and 5.58 % → 5.87 %. One run each, so this is not separated from run-to-run variation. It stays far below the trait-profile baseline (29 % and 20 %) |
| 8 | The set transformer could draw a training sample with no trait to predict | Latent | When a truncated sample has no predictable trait, one is put back (`newmodels.py`) | None. It needs a gene with more than 96 traits of which almost none is a predicted column; 1 or 2 genes per split qualify and the chance per draw is below 5e-14. The fix draws no extra random numbers otherwise, so trained models are unchanged |
| 9 | A predicted complex listed twice kept the quality flag of whichever row came first | Latent | Score and flag are aggregated separately (`features.py`) | None. 1,337 of 583,718 gene pairs come from more than one row and 0 change score or flag; the five cut networks are identical |

"Latent" means the code was wrong as described but nothing in the data used
here reaches it.

What was re-run and what was not:

- Re-run from scratch: the classical tuning grids, `experiments.py final`,
  `eval_fixed_weighting.py`, both feature and pretrained tuning and final
  runs, both truth-set runs, `benchmark.py`, and the gene-trait graph model.
- The two deep models were not retrained. Their inputs do not depend on the
  new-loci definition, so their new-loci columns were re-scored from the
  saved score matrices. They were trained before point 8 was fixed, which
  changes nothing (see the table), and they do not use the trait model's
  solver.
- The truth-set tables did not move: they use the settings of the 2025 time
  split's full view, which were chosen again unchanged, and the re-run
  differs from the earlier one by at most 5e-7 in any figure.
- The default GNN rows of the earlier review below (`train_gnn.py`,
  `eval_*.py`) were not re-run. None of the nine points touches them.

## Files

| File | Purpose |
|---|---|
| `benchmark.py` | Runs every method under every protocol |
| `experiments.py` | Tunes and scores the candidate improvements against unweighted EASE |
| `newmodels.py` | The candidates: weighted and multi-block EASE, three-step walk, denoising autoencoder, set transformer |
| `eval_fixed_weighting.py` | The one study-weighting setting the app ships, on every protocol |
| `feature_experiments.py` | Gene-feature models and blends on the five protocols; all methods on the non-GWAS truth sets |
| `features.py` | Gene feature blocks (GTEx, HPA, constraint, STRING, GO and Reactome, literature embedding, AlphaFold family, CellGemma) and the ridge fit |
| `truthsets.py` | Rare-variant burden, curated Mendelian and drug-target truth sets from Open Targets |
| `pretrained_experiments.py` | AlphaFold-family data and CellGemma gene vectors as feature blocks and networks, on the five protocols and the truth sets |
| `fetch_alphafold.py` | Reads AlphaMissense, the AlphaFold Database human proteome, the predicted complexes and AlphaFold Kinome, keeping summaries only |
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
| Hetero gene-trait GNN (1200 epochs), cosine readout | 7.45 % | 6.64 % |
| GWAS trait-profile cosine, no model | 29.19 % | 20.04 % |

- The hetero gene-trait row was retrained after the external review, with
  negatives that are known training links redrawn (point 7 of the review
  section): 7.15 % → 7.45 % and 6.34 % → 6.64 %, one run each, so the
  0.3-point change is not separated from run-to-run variation. The other
  rows are as first measured.
- The Training page defaults stop the GNN at epoch 14 and restore epoch 3
  (test AUC 0.844). Without early stopping at lr 0.01 it reaches 0.959.
- All of the default GNN's disease signal comes from its GWAS token inputs;
  a network with random weights scores the same.
- `eval_random_split.py` cross-checks against the ranking of commit `80268b9`
  and no longer matches the current `predict_gene_disease_links`.
