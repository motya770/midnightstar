"""Do locus-to-gene (L2G) labels beat GWAS Catalog mapped genes, as a description of what is known and as model input?

    python l2g_experiments.py quality        # label sets against burden, curated and drug evidence; no model
    python l2g_experiments.py tune [i/n]     # grids on the inner split of the 2023 time split (shard i of n)
    python l2g_experiments.py truth          # trait model trained on each label matrix, scored on the truth sets
    python l2g_experiments.py time           # 2023 and 2025 time splits: training labels x test labels
    python l2g_experiments.py report         # markdown tables from the results

Three questions. Are the L2G genes of a disease more often supported by evidence that is not GWAS than its mapped
genes? Does the trait model find such genes better when its matrix holds L2G labels? Is "first confidently
assigned by L2G after the cutoff" an easier or harder target than "first mapped after the cutoff"?

Rules that make the comparisons fair:
- One candidate set for every training labelling: a gene known for the disease under any of them (mapped, or an
  L2G score of at least 0.05 in any study) is never a candidate and never a positive.
- One date per publication: the catalogue's date where the catalogue has the publication, Open Targets' otherwise.
- Training rows come from the publications that the catalogue file also has ("like for like"); the wider set
  (later catalogue studies and FinnGen) is scored once as a sensitivity check.
- A confident assignment is a score of at least 0.5 (l2g.CONFIDENT), fixed in advance for every test label.
- Every threshold, floor and ridge strength is chosen by recall@50 on the inner split of the 2023 time split
  (inputs before 2021, positives 2021 to 2023, nothing published from 2023 on), once per test label.

Results go to $MS_EVAL_DIR/data/experiments/l2g/. See l2g.py for the data and README.md for the results.
"""
import json, os, pickle, sys, time

import numpy as np
from scipy.sparse import csr_matrix

from evalcore import *
from assoc import load_associations
from protocols import Loci
from experiments import bootstrap, means
import newmodels as N
import l2g as LG
import truthsets as TS

OUT = LG.CACHE
log = lambda s: print(s, flush=True)

TOL = 1e-5
LAMS = (10.0, 30.0, 100.0, 300.0)
THETAS = (0.2, 0.5, 0.8)
FLOORS = (0.1, 0.3, 0.6)
MIN_GENES, MIN_NEW, TRUTH_MIN = 10, 3, 5
BASELINE = ("mapped genes", {"lam": 100.0})                               # the 0/1 baseline of the benchmark
SHIPPED = ("mapped genes, study weights", {"floor": 0.3, "lam": 30.0})   # what the app computes

GRID = {
    "mapped genes": [{"lam": l} for l in LAMS],
    "mapped genes, study weights": [{"floor": f, "lam": l} for f in FLOORS for l in LAMS],
    "L2G above threshold": [{"theta": t, "lam": l} for t in THETAS for l in LAMS],
    "L2G above threshold, study weights": [{"theta": t, "floor": 0.3, "lam": l} for t in THETAS for l in LAMS],
    "L2G score as weight": [{"lam": l} for l in LAMS],
    "mapped genes weighted by L2G score": [{"floor": f, "lam": l} for f in FLOORS for l in LAMS],
    "mapped or L2G above threshold": [{"theta": t, "lam": l} for t in THETAS for l in LAMS],
    "mapped or L2G above threshold, study weights": [{"theta": t, "floor": 0.3, "lam": l} for t in THETAS for l in LAMS],
}
TEST_LABELS = {"mapped": "first mapped after the cutoff", "l2g": "first L2G >= 0.5 after the cutoff",
               "both": "mapped and L2G >= 0.5 after the cutoff", "mapped_only": "mapped after the cutoff, never L2G >= 0.5",
               "l2g_only": "L2G >= 0.5 after the cutoff, never mapped"}
TUNED_FOR = {"mapped": "mapped", "l2g": "l2g", "both": "mapped", "mapped_only": "mapped", "l2g_only": "l2g"}   # which choice scores which test label


# ---- data ---------------------------------------------------------------------------------------------------------

def context():
    """Associations, L2G rows (dated like the catalogue), gene positions. Cached after the first call."""
    path = f"{OUT}/context.pkl"
    if not os.path.exists(path):
        os.makedirs(OUT, exist_ok=True)
        G, node_list, n2i, _ = load()
        assoc = load_associations(n2i)
        rows, dates = LG.catalog_rows(n2i)
        L = LG.load_l2g(n2i, assoc.traits, catalog_pmids=frozenset(p for _, _, p in rows))
        ot_date = L.date.copy()
        cat_date = np.array([dates.get(p, np.nan) for p in L.papers])[L.paper]
        L.date = np.where(L.shared & np.isfinite(cat_date), cat_date, ot_date)
        L.stats["rows_redated_from_catalogue"] = int((L.shared & np.isfinite(cat_date)).sum())
        L.stats["rows_whose_two_dates_differ_by_3_months"] = int((np.abs(cat_date - ot_date) > 0.25).sum())
        trait_of = {t: i for i, t in enumerate(assoc.traits)}
        paper_of = {p: i for i, p in enumerate(L.papers)}
        cat = np.array([(g, trait_of[t], paper_of.get(p, -1)) for g, t, p in rows if t in trait_of], dtype=np.int64)
        pickle.dump({"node_list": node_list, "assoc": assoc, "L": L, "catalog": cat,
                     "loci": Loci(node_list, gene_positions(node_list))}, open(path, "wb"))
    return pickle.load(open(path, "rb"))


def study_weight(count, floor):
    return floor + (1 - floor) * np.clip(np.log2(count) / 2, 0, 1)


def train_matrix(name, p, A, Lr):
    """Gene x trait matrix for one labelling, from the visible catalogue rows `A` and the visible L2G rows `Lr`."""
    if name == "mapped genes":
        return A.matrix()
    if name == "mapped genes, study weights":
        return N.strength_matrix(A, "studies", p["floor"])
    if name == "L2G score as weight":
        return Lr.matrix(value="score")
    if name == "mapped genes weighted by L2G score":
        M = A.matrix()
        return (p["floor"] * M + (1 - p["floor"]) * M.multiply(Lr.matrix(value="score"))).tocsr()
    confident = Lr.score >= p["theta"]
    if name == "L2G above threshold":
        return Lr.matrix(confident)
    if name == "L2G above threshold, study weights":
        C = Lr.matrix(confident, "papers")
        C.data = study_weight(C.data, p["floor"])
        return C
    if name == "mapped or L2G above threshold":
        U = (A.matrix() + Lr.matrix(confident)).tocsr()
        U.data[:] = 1.0
        return U
    if name == "mapped or L2G above threshold, study weights":      # a pair's count: the larger of its two study counts
        Ca = csr_matrix((np.ones(len(A.gene)), (A.gene, A.trait)), shape=(A.n_genes, len(A.traits)))
        Ca.sum_duplicates()
        C = Ca.maximum(Lr.matrix(confident, "papers")).tocsr()
        C.data = study_weight(C.data, p["floor"])
        return C
    raise KeyError(name)


def scores_for(X, dcols, lam):
    from src.utils.discovery import ease_weights
    return np.asarray(X @ ease_weights(X, dcols, lam=lam, tol=TOL), dtype=np.float32)


def tag(name, p):
    return name + " | " + ", ".join(f"{k}={v:g}" if not isinstance(v, str) else f"{k}={v}" for k, v in sorted(p.items()))


# ---- 1. label quality ---------------------------------------------------------------------------------------------

def ratio_ci(num, den, n=2000, seed=0):
    """Pooled num/den with a bootstrap interval over diseases."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    return [float(num.sum() / max(den.sum(), 1e-9)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def ratio_diff_ci(num, den, num0, den0, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9) - num0[idx].sum(1) / np.maximum(den0[idx].sum(1), 1e-9)
    point = num.sum() / max(den.sum(), 1e-9) - num0.sum() / max(den0.sum(), 1e-9)
    return [float(point), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def label_sets(ctx, cols):
    """{name: genes x len(cols) bool} for every way of saying which genes a GWAS implicates."""
    assoc, L, cat = ctx["assoc"], ctx["L"], ctx["catalog"]
    dense = lambda m: np.asarray(m.tocsc()[:, cols].todense()) > 0
    Ls = L.subset(L.shared)
    mapped = dense(assoc.matrix())
    with_l2g = np.isin(cat[:, 2], np.unique(Ls.paper))
    mapped_same = dense(csr_matrix((np.ones(with_l2g.sum()), (cat[with_l2g, 0], cat[with_l2g, 1])), shape=mapped.shape[:1] + (len(assoc.traits),)))
    score = np.asarray(Ls.matrix(value="score").tocsc()[:, cols].todense())
    sets = {"Mapped genes (catalogue, every publication)": mapped,
            "Mapped genes, publications that have L2G scores": mapped_same,
            "L2G >= 0.05 (every published score)": score >= 0.05,
            "L2G >= 0.2": score >= 0.2, "L2G >= 0.5": score >= 0.5, "L2G >= 0.8": score >= 0.8,
            "Top-scoring gene of each credible set": dense(Ls.matrix(Ls.top)),
            "Top-scoring gene, score >= 0.5": dense(Ls.matrix(Ls.top & (Ls.score >= 0.5)))}
    sized = np.zeros_like(mapped)                 # as many L2G genes as the disease has mapped genes, best score first
    for j in range(len(cols)):
        k = min(int(mapped[:, j].sum()), int((score[:, j] > 0).sum()))
        sized[np.argsort(-score[:, j], kind="stable")[:k], j] = True
    sets["L2G, as many genes as mapped (best scores)"] = sized
    near = LG.nearest_gene(ctx["node_list"], Ls.chrom, Ls.pos)
    first = np.unique(Ls.locus * L.n_traits + Ls.trait, return_index=True)[1]      # a study can carry several terms
    ok = first[near[first] >= 0]
    sets["Gene nearest to each credible set's lead variant"] = dense(
        csr_matrix((np.ones(len(ok)), (near[ok], Ls.trait[ok])), shape=(L.n_genes, L.n_traits)))
    top_conf = Ls.top & (Ls.score >= LG.CONFIDENT)
    conf_loci = np.isin(Ls.locus[ok], Ls.locus[top_conf])
    sets["Nearest gene, credible sets whose top score is >= 0.5"] = dense(
        csr_matrix((np.ones(conf_loci.sum()), (near[ok][conf_loci], Ls.trait[ok][conf_loci])), shape=(L.n_genes, L.n_traits)))
    sets["Top-scoring gene >= 0.5 that is the nearest gene"] = dense(Ls.matrix(top_conf & (Ls.gene == near)))
    sets["Top-scoring gene >= 0.5 that is not the nearest gene"] = dense(Ls.matrix(top_conf & (Ls.gene != near) & (near >= 0)))
    moved = np.isin(Ls.locus[ok], Ls.locus[top_conf & (Ls.gene != near)])
    sets["Nearest gene at those credible sets"] = dense(
        csr_matrix((np.ones(moved.sum()), (near[ok][moved], Ls.trait[ok][moved])), shape=(L.n_genes, L.n_traits)))
    sets["L2G >= 0.5, every study (with FinnGen and later catalogue studies)"] = np.asarray(L.matrix(value="score").tocsc()[:, cols].todense()) >= 0.5
    sets["Mapped and L2G >= 0.5"] = mapped & (score >= 0.5)
    sets["Mapped, L2G below 0.5 or absent"] = mapped & ~(score >= 0.5)
    sets["Mapped, no L2G score at all"] = mapped & ~(score >= 0.05)
    sets["L2G >= 0.5, not a mapped gene"] = (score >= 0.5) & ~mapped
    return sets


def locus_agreement(ctx, rows_ok):
    """How the top L2G gene of a credible set relates to the catalogue's mapped genes and to the nearest gene."""
    assoc, L, cat = ctx["assoc"], ctx["L"], ctx["catalog"]
    Ls = L.subset(L.shared & rows_ok)
    n_t, n_p = L.n_traits, len(L.papers)
    same_paper = set(((cat[:, 0] * n_t + cat[:, 1]) * n_p + cat[:, 2])[cat[:, 2] >= 0].tolist())
    any_paper = set((assoc.gene * n_t + assoc.trait).tolist())
    near = LG.nearest_gene(ctx["node_list"], Ls.chrom, Ls.pos)
    n_loci = len(np.unique(Ls.locus))
    top = np.flatnonzero(Ls.top)
    _, first = np.unique(Ls.locus[top], return_index=True)       # one top gene per credible set
    top = top[first]
    pair = Ls.gene[top] * n_t + Ls.trait[top]
    in_same = np.array([k in same_paper for k in (pair * n_p + Ls.paper[top]).tolist()])
    in_any = np.array([k in any_paper for k in pair.tolist()])
    loc_first = np.unique(Ls.locus, return_index=True)[1]
    near_pair = (near[loc_first] * n_t + Ls.trait[loc_first]) * n_p + Ls.paper[loc_first]
    near_mapped = np.array([k in same_paper for k in near_pair.tolist()])
    conf = Ls.score[top] >= LG.CONFIDENT
    loci = ctx["loci"]                           # does the catalogue list the locus at all for that publication?
    listed = {}
    for g, t, p in cat[cat[:, 2] >= 0].tolist():
        if loci.bp[g] >= 0:
            listed.setdefault((t, p), []).append((loci.chrom[g], loci.bp[g]))
    has_locus = np.array([any(c == ch and abs(b - x) <= 1_000_000 for c, b in listed.get((t, p), ()))
                          for t, p, ch, x in zip(Ls.trait[loc_first].tolist(), Ls.paper[loc_first].tolist(),
                                                 Ls.chrom[loc_first].tolist(), Ls.pos[loc_first].tolist())])
    has_locus_top = has_locus[np.searchsorted(Ls.locus[loc_first], Ls.locus[top])]
    l2g_same = {}
    for k, s in zip(((Ls.gene * n_t + Ls.trait) * n_p + Ls.paper).tolist(), Ls.score.tolist()):
        if s > l2g_same.get(k, 0):
            l2g_same[k] = s
    papers = set(np.unique(Ls.paper).tolist())
    cat_in = cat[np.isin(cat[:, 2], list(papers)) & np.isin(cat[:, 1], np.unique(L.trait[rows_ok]))]
    best = np.array([l2g_same.get(k, 0.0) for k in ((cat_in[:, 0] * n_t + cat_in[:, 1]) * n_p + cat_in[:, 2]).tolist()])
    return {"credible_sets": n_loci, "credible_sets_whose_top_gene_is_in_the_network": len(top),
            "top_gene_is_a_mapped_gene_same_publication": float(in_same.mean()),
            "top_gene_is_a_mapped_gene_any_publication": float(in_any.mean()),
            "credible_sets_with_a_mapped_gene_of_the_same_publication_within_1_Mb": float(has_locus.mean()),
            "top_gene_is_a_mapped_gene_same_publication_given_such_a_mapped_gene": float(in_same[has_locus_top].mean()),
            "top_gene_score_at_least_0.5": float(conf.mean()),
            "top_gene_is_a_mapped_gene_same_publication_given_score_at_least_0.5": float(in_same[conf].mean()),
            "top_gene_is_the_nearest_gene": float((Ls.gene[top] == near[top]).mean()),
            "top_gene_is_the_nearest_gene_given_score_at_least_0.5": float((Ls.gene[top] == near[top])[conf].mean()),
            "nearest_gene_is_a_mapped_gene_same_publication": float(near_mapped.mean()),
            "mapped_rows_in_publications_with_l2g": len(cat_in),
            "mapped_rows_with_any_l2g_score_same_publication": float((best >= 0.05).mean()),
            "mapped_rows_with_l2g_at_least_0.5_same_publication": float((best >= 0.5).mean())}


def quality():
    ctx = context()
    assoc, L = ctx["assoc"], ctx["L"]
    n2i = {g: i for i, g in enumerate(ctx["node_list"])}
    X = assoc.matrix()
    size = np.asarray(X.sum(0)).ravel()
    is_disease = np.array(assoc.categories) == "disease"
    scopes = {"benchmark diseases": np.flatnonzero(is_disease & (size >= MIN_GENES)),
              "all traits with 10+ mapped genes": np.flatnonzero(size >= MIN_GENES)}
    out = {"coverage": L.stats, "tables": {}, "loci": {}}
    for scope, cols in scopes.items():
        in_scope = np.isin(L.trait, cols)
        out["loci"][scope] = locus_agreement(ctx, in_scope)
        log(f"{scope}: {json.dumps(out['loci'][scope], indent=1)}")
        sets = label_sets(ctx, cols)
        has_l2g = sets["L2G >= 0.05 (every published score)"].any(0)
        out["loci"][scope]["traits"] = len(cols)
        out["loci"][scope]["traits_with_l2g_scores"] = int(has_l2g.sum())
        m, c = sets["Mapped genes (catalogue, every publication)"], sets["L2G >= 0.5"]
        out["loci"][scope].update(mapped_pairs=int(m.sum()), l2g_confident_pairs=int(c.sum()), pairs_in_both=int((m & c).sum()),
                                  mapped_pairs_with_any_l2g=float((m & sets["L2G >= 0.05 (every published score)"]).sum() / m.sum()))
        for source, label in TS.SOURCES.items():
            if scope != "benchmark diseases" and source != "burden":
                continue
            T = TS.truth_matrix(source, assoc.traits, n2i)[:, cols]
            keep = T.sum(0) >= TRUTH_MIN
            Tk = T[:, keep]
            base = Tk.mean()
            ref = sets["Mapped genes (catalogue, every publication)"][:, keep]
            table = {"traits": int(keep.sum()), "truth_pairs": int(Tk.sum()), "base_rate": float(base), "rows": {}}
            for name, S in sets.items():
                S = S[:, keep]
                hit, n, t = (S & Tk).sum(0).astype(float), S.sum(0).astype(float), Tk.sum(0).astype(float)
                hit0, n0 = (ref & Tk).sum(0).astype(float), ref.sum(0).astype(float)
                prec = ratio_ci(hit, n)
                table["rows"][name] = {"genes_per_trait": float(n.mean()), "precision": prec, "recall": ratio_ci(hit, t),
                                       "fold_over_base_rate": float(prec[0] / base),
                                       "precision_minus_mapped": ratio_diff_ci(hit, n, hit0, n0),
                                       "recall_minus_mapped": ratio_diff_ci(hit, t, hit0, t)}
            out["tables"][f"{label} | {scope}"] = table
            log(f"{label} | {scope}: {table['traits']} traits, {table['truth_pairs']} pairs")
            for name, r in table["rows"].items():
                log(f"   {name:68s} n={r['genes_per_trait']:7.1f}  prec={100 * r['precision'][0]:5.2f}%  rec={100 * r['recall'][0]:5.1f}%  x{r['fold_over_base_rate']:.1f}")
    json.dump(out, open(f"{OUT}/quality.json", "w"), indent=1)


# ---- time splits ----------------------------------------------------------------------------------------------------

def time_setup(ctx, cutoff, horizon=np.inf):
    """Inputs before `cutoff`, positives from `cutoff` to `horizon`; one set of seeds and candidates for every labelling."""
    assoc, L, loci = ctx["assoc"], ctx["L"], ctx["loci"]
    A_in = assoc.subset(np.isfinite(assoc.date) & (assoc.date < cutoff))
    L_dated = np.isfinite(L.date)
    L_in = L.subset(L.shared & L_dated & (L.date < cutoff))
    dcols = np.flatnonzero((np.array(assoc.categories) == "disease") & (np.asarray(A_in.matrix().sum(0)).ravel() >= MIN_GENES))
    dense = lambda m: np.asarray(m.tocsc()[:, dcols].todense()) > 0
    known = dense(A_in.matrix()) | dense(L.matrix(L_dated & (L.date < cutoff)))          # either labelling, any study
    undated = (dense(L.matrix(~L_dated)) | dense(assoc.matrix(~np.isfinite(assoc.date)))) & ~known
    later_a = np.isfinite(assoc.date) & (assoc.date >= cutoff) & (assoc.date < horizon)
    later_l = L.shared & L_dated & (L.date >= cutoff) & (L.date < horizon) & (L.score >= LG.CONFIDENT)
    free = ~known & ~undated
    mapped, conf = dense(assoc.matrix(later_a)) & free, dense(L.matrix(later_l)) & free
    ever_conf = dense(L.matrix(L_dated & (L.date < horizon) & (L.score >= LG.CONFIDENT)))
    ever_mapped = dense(assoc.matrix(np.isfinite(assoc.date) & (assoc.date < horizon)))
    H = {"mapped": mapped, "l2g": conf, "both": mapped & conf, "mapped_only": mapped & ~ever_conf, "l2g_only": conf & ~ever_mapped}
    near = loci.near(known.astype(float))             # decided by the inputs alone
    views = {}
    for kind, h in H.items():
        for sub, excl in (("", undated), (", new loci only", undated | near)):
            hh = h & ~excl
            keep = np.flatnonzero(hh.sum(0) >= MIN_NEW)
            views[kind + sub] = (keep, hh[:, keep].astype(float), excl[:, keep])
    seen_a = np.asarray(A_in.matrix().sum(1)).ravel() > 0
    seen_l = np.asarray(L_in.matrix(L_in.score >= LG.CONFIDENT).sum(1)).ravel() > 0
    stats = {"diseases": len(dcols), "known_pairs": int(known.sum()), "pairs_left_out_as_undated": int(undated.sum()),
             "visible_mapped_pairs": int(A_in.matrix().nnz), "visible_l2g_rows": len(L_in.gene),
             "views": {v: {"diseases": len(k), "positives": int(h.sum())} for v, (k, h, _) in views.items()},
             "share_of_positive_genes_with_a_visible_trait": {       # the trait model can only rank a gene that has one
                 kind: {"mapped": float(h.any(1)[seen_a].sum() / max(h.any(1).sum(), 1)),
                        "l2g_at_least_0.5": float(h.any(1)[seen_l].sum() / max(h.any(1).sum(), 1))} for kind, h in H.items()},
             "future_mapped_positives_confirmed_by_l2g": float(H["both"].sum() / max(H["mapped"].sum(), 1)),
             "future_l2g_positives_that_are_also_mapped": float(H["both"].sum() / max(H["l2g"].sum(), 1))}
    return {"A": A_in, "L": L_in, "dcols": dcols, "S": known.astype(float), "views": views, "stats": stats}


def score_views(setup, scores):
    out = {}
    for v, (keep, H, excl) in setup["views"].items():
        out[v] = evaluate(scores[:, keep], setup["S"][:, keep], H, exclude=excl)
    return out


def tune(shard="0/1"):
    i, n = (int(x) for x in shard.split("/"))
    ctx = context()
    setup = time_setup(ctx, 2021.0, horizon=2023.0)
    log(f"inner split of time 2023: {json.dumps(setup['stats'])}")
    todo = [(name, p) for name, grid in GRID.items() for p in grid][i::n]
    path = f"{OUT}/tune_{i}of{n}.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    for name, p in todo:
        if tag(name, p) in done:
            continue
        t0 = time.time()
        res = score_views(setup, scores_for(train_matrix(name, p, setup["A"], setup["L"]), setup["dcols"], p["lam"]))
        done[tag(name, p)] = {"name": name, "params": p, "views": {v: means(r) for v, r in res.items()}}
        log(f"{tag(name, p):75s} mapped {done[tag(name, p)]['views']['mapped']['recall']:.4f}  l2g {done[tag(name, p)]['views']['l2g']['recall']:.4f}  {time.time() - t0:.0f}s")
        json.dump(done, open(path, "w"), indent=1)


def chosen():
    """{labelling: {test label: params}}: the best recall@50 on the inner split, per test label."""
    runs = {}
    for f in sorted(os.listdir(OUT)):
        if f.startswith("tune_") and f.endswith(".json"):
            runs.update(json.load(open(f"{OUT}/{f}")))
    missing = [tag(n, p) for n, g in GRID.items() for p in g if tag(n, p) not in runs]
    assert not missing, f"tune first: {len(missing)} settings missing"
    out = {}
    for name, grid in GRID.items():
        out[name] = {target: max(grid, key=lambda p: runs[tag(name, p)]["views"][target]["recall"]) for target in ("mapped", "l2g")}
    json.dump({"chosen": out, "grid": runs}, open(f"{OUT}/tune.json", "w"), indent=1)
    return out


def settings(ch):
    """Every (row label, labelling, params, test label it was tuned for) that is scored on the real splits."""
    rows = [("Mapped genes, 0/1, ridge 100 (benchmark baseline)", *BASELINE, None),
            ("Mapped genes, study weights 0.3, ridge 30 (shipped)", *SHIPPED, None)]
    for name in GRID:
        for target in ("mapped", "l2g"):
            rows.append((name, name, ch[name][target], target))
    return rows


def time_final():
    ctx = context()
    ch = chosen()
    out, per = {"chosen": ch, "splits": {}}, {}
    for cutoff in (2023.0, 2025.0):
        setup = time_setup(ctx, cutoff)
        log(f"time {cutoff:g}: {json.dumps(setup['stats'])}")
        cache, res = {}, {}
        for label, name, p, target in settings(ch):
            if tag(name, p) not in cache:
                t0 = time.time()
                cache[tag(name, p)] = score_views(setup, scores_for(train_matrix(name, p, setup["A"], setup["L"]), setup["dcols"], p["lam"]))
                log(f"   {tag(name, p)}  {time.time() - t0:.0f}s")
            res[(label, target)] = cache[tag(name, p)]
        ref = {v: res[(settings(ch)[1][0], None)][v] for v in setup["views"]}
        base = {v: res[(settings(ch)[0][0], None)][v] for v in setup["views"]}
        table = {}
        for (label, target), r in res.items():
            for v in setup["views"]:
                if target is not None and TUNED_FOR[v.split(",")[0]] != target:
                    continue
                table.setdefault(label, {})[v] = {
                    **means(r[v]), "params": dict(next(p for l, n, p, t in settings(ch) if l == label and t == target)),
                    "hits_minus_shipped": bootstrap(r[v]["hits"] - ref[v]["hits"]),
                    "recall_minus_shipped": bootstrap(r[v]["recall"] - ref[v]["recall"]),
                    "hits_minus_baseline": bootstrap(r[v]["hits"] - base[v]["hits"])}
                per[f"{cutoff:g}|{label}|{v}|hits"] = r[v]["hits"]
                per[f"{cutoff:g}|{label}|{v}|recall"] = r[v]["recall"]
        out["splits"][f"{cutoff:g}"] = {"stats": setup["stats"], "table": table}
        for label, row in table.items():
            log(f"{label:58s} " + "  ".join(f"{v}: {row[v]['hits']:.2f} ({100 * row[v]['recall']:.1f}%)" for v in ("mapped", "l2g") if v in row))
        json.dump(out, open(f"{OUT}/time.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/time_per_disease.npz", **per)


# ---- truth sets -------------------------------------------------------------------------------------------------------

def truth():
    ctx = context()
    assoc, L = ctx["assoc"], ctx["L"]
    ch = chosen()
    n2i = {g: i for i, g in enumerate(ctx["node_list"])}
    size = np.asarray(assoc.matrix().sum(0)).ravel()
    is_disease = np.array(assoc.categories) == "disease"
    known_all = (assoc.matrix() + L.matrix()).tocsc()
    views, stats = {}, {}
    for source, label in TS.SOURCES.items():
        T = TS.truth_matrix(source, assoc.traits, n2i)
        for scope, cols in (("benchmark diseases", np.flatnonzero(is_disease & (size >= MIN_GENES))),
                            ("all traits with 10+ mapped genes", np.flatnonzero(size >= MIN_GENES))):
            if scope != "benchmark diseases" and source != "burden":
                continue
            known = np.asarray(known_all[:, cols].todense()) > 0
            mapped = np.asarray(assoc.matrix().tocsc()[:, cols].todense()) > 0
            H = T[:, cols] & ~known
            keep = H.sum(0) >= TRUTH_MIN
            views[f"{label} | {scope}"] = (cols[keep], H[:, keep].astype(float))
            stats[f"{label} | {scope}"] = {"traits_scored": int(keep.sum()), "truth_genes_scored": int(H[:, keep].sum()),
                                           "truth_pairs": int(T[:, cols].sum()),
                                           "share_already_mapped": float((T[:, cols] & mapped).sum() / max(T[:, cols].sum(), 1)),
                                           "share_known_under_either_labelling": float((T[:, cols] & known).sum() / max(T[:, cols].sum(), 1))}
            log(f"{label} | {scope}: {stats[f'{label} | {scope}']}")
    dcols = np.unique(np.concatenate([c for c, _ in views.values()]))
    S = (np.asarray(known_all[:, dcols].todense()) > 0).astype(float)
    log(f"scoring {len(dcols)} traits")
    rows = settings(ch)
    rows += [(f"{name}, every study", name, ch[name][t], t) for name in ("L2G above threshold", "mapped or L2G above threshold, study weights")
             for t in ("mapped", "l2g")]
    rows += [(f"L2G above threshold {th:g}, ridge as chosen", "L2G above threshold", {**ch["L2G above threshold"]["mapped"], "theta": th}, "sweep")
             for th in THETAS]
    cache, res, per = {}, {}, {}
    Ls = L.subset(L.shared)
    for label, name, p, target in rows:
        Lr = L if label.endswith("every study") else Ls
        key = tag(name, p) + (" all" if Lr is L else "")
        if key not in cache:
            t0 = time.time()
            sc = scores_for(train_matrix(name, p, assoc, Lr), dcols, p["lam"])
            cache[key] = {v: evaluate(sc[:, np.searchsorted(dcols, c)], S[:, np.searchsorted(dcols, c)], H) for v, (c, H) in views.items()}
            log(f"   {key}  {time.time() - t0:.0f}s")
        res[(label, target)] = cache[key]
    ref, base = res[(rows[1][0], None)], res[(rows[0][0], None)]
    table = {}
    for (label, target), r in res.items():
        row = table.setdefault(label + ("" if target in (None, "sweep") else f" [tuned for future {'mapped genes' if target == 'mapped' else 'L2G genes'}]"), {})
        row["params"] = dict(next(p for l, n, p, t in rows if l == label and t == target))
        for v in views:
            row[v] = {**means(r[v]), "hits_minus_shipped": bootstrap(r[v]["hits"] - ref[v]["hits"]),
                      "recall_minus_shipped": bootstrap(r[v]["recall"] - ref[v]["recall"]),
                      "hits_minus_baseline": bootstrap(r[v]["hits"] - base[v]["hits"])}
            per[f"{label}|{target}|{v}|hits"] = r[v]["hits"]
    for label, row in table.items():
        log(f"{label:95s} " + "  ".join(f"{row[v]['hits']:.2f} ({100 * row[v]['recall']:.1f}%)" for v in views))
    json.dump({"stats": stats, "table": table, "chosen": ch}, open(f"{OUT}/truth.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/truth_per_trait.npz", **per)


# ---- report -------------------------------------------------------------------------------------------------------------

def report():
    pct = lambda x: f"{100 * x:.1f} %"
    ci = lambda b, scale=1.0, d=2: f"{scale * b[0]:+.{d}f} [{scale * b[1]:.{d}f}, {scale * b[2]:.{d}f}]"
    lines = []
    q = json.load(open(f"{OUT}/quality.json"))
    lines += ["### Coverage", "", "```", json.dumps(q["coverage"], indent=1), "```", ""]
    for scope, s in q["loci"].items():
        lines += [f"Credible sets, {scope}:", "", "| | |", "|---|---|"]
        lines += [f"| {k.replace('_', ' ')} | {pct(v) if isinstance(v, float) else f'{v:,}'} |" for k, v in s.items()] + [""]
    for name, t in q["tables"].items():
        lines += [f"**{name}**: {t['traits']} traits with {TRUTH_MIN}+ truth genes, {t['truth_pairs']:,} pairs, base rate {100 * t['base_rate']:.3f} %", "",
                  "| Label set | Genes per trait | Precision | Fold over base rate | Recall | Precision minus mapped (points) | Recall minus mapped (points) |",
                  "|---|---|---|---|---|---|---|"]
        for n, r in t["rows"].items():
            lines.append(f"| {n} | {r['genes_per_trait']:.1f} | {100 * r['precision'][0]:.2f} % [{100 * r['precision'][1]:.2f}, {100 * r['precision'][2]:.2f}] | "
                         f"{r['fold_over_base_rate']:.1f} | {pct(r['recall'][0])} | {ci(r['precision_minus_mapped'], 100)} | {ci(r['recall_minus_mapped'], 100, 1)} |")
        lines.append("")
    if os.path.exists(f"{OUT}/tune.json"):
        t = json.load(open(f"{OUT}/tune.json"))
        lines += ["### Chosen on the inner split of time 2023", "", "| Labelling | For future mapped genes | recall@50 | For future L2G genes | recall@50 |", "|---|---|---|---|---|"]
        for name, c in t["chosen"].items():
            cell = lambda target: (", ".join(f"{k} {v:g}" for k, v in c[target].items()), pct(t["grid"][tag(name, c[target])]["views"][target]["recall"]))
            lines.append(f"| {name} | {cell('mapped')[0]} | {cell('mapped')[1]} | {cell('l2g')[0]} | {cell('l2g')[1]} |")
        lines.append("")
    if os.path.exists(f"{OUT}/truth.json"):
        t = json.load(open(f"{OUT}/truth.json"))
        views = list(t["stats"])
        lines += ["### Truth sets", "", "```", json.dumps(t["stats"], indent=1), "```", "",
                  "| Training labels | " + " | ".join(views) + " |", "|---|" + "---|" * len(views)]
        for label, row in t["table"].items():
            lines.append(f"| {label} ({', '.join(f'{k} {v:g}' for k, v in row['params'].items())}) | " +
                         " | ".join(f"{row[v]['hits']:.2f} ({pct(row[v]['recall'])}) {ci(row[v]['hits_minus_shipped'])}" for v in views) + " |")
        lines.append("")
    if os.path.exists(f"{OUT}/time.json"):
        t = json.load(open(f"{OUT}/time.json"))
        for cutoff, s in t["splits"].items():
            views = list(s["stats"]["views"])
            head = [TEST_LABELS[v.split(",")[0]] + v.partition(",")[1] + v.partition(",")[2] for v in views]
            lines += [f"### Time split {cutoff}", "", "Hits@50 (recall@50), then hits minus the shipped labelling with a 95 % interval.", "",
                      "```", json.dumps(s["stats"], indent=1), "```", "",
                      "| Training labels | " + " | ".join(head) + " |", "|---|" + "---|" * len(views)]
            for label, row in s["table"].items():
                lines.append(f"| {label} | " + " | ".join(
                    f"{row[v]['hits']:.2f} ({pct(row[v]['recall'])}) {ci(row[v]['hits_minus_shipped'])}" if v in row else "" for v in views) + " |")
            lines.append("")
    open(f"{OUT}/report.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "quality":
        quality()
    elif stage == "tune":
        tune(*sys.argv[2:3])
    elif stage == "truth":
        truth()
    elif stage == "time":
        time_final()
    elif stage == "report":
        report()
