"""Benchmark every ranking method under every held-out protocol.

    python benchmark.py            # all protocols, 5 split seeds (about an hour on 4 cores)
    python benchmark.py --quick    # one seed per protocol

Writes $MS_EVAL_DIR/data/benchmark.json (summary) and benchmark_per_disease.npz (recall@50 per disease, for
paired comparisons), and prints one table per protocol. See README.md for the protocol definitions.
"""
import json, sys, time
import numpy as np

from evalcore import *
from assoc import load_associations
from protocols import Loci, split_task, study_task, time_task
import methods as M

ENRICHMENT, EASE = "STRING enrichment (previous ranking)", "EASE over traits, unweighted (baseline)"
BASE = {
    "number of GWAS traits (popularity)": M.trait_count,
    ENRICHMENT: M.string_enrichment,
    "random walk with restart": M.random_walk,
    "STRING neighbours' trait profile": M.neighbour_profile,
    "trait-profile cosine": M.trait_profile,
    "item-kNN over traits": M.item_knn,
    EASE: M.ease,   # 0/1 matrix; ridge strength chosen on the inner split of locus seed 0, never on test genes
}
STRING_FEATURES = (ENRICHMENT, "random walk with restart", "STRING neighbours' trait profile")
WEIGHTED = "EASE over traits, weighted by study count"
SHIPPED = "study-weighted EASE, then STRING enrichment (shipped)"
UNWEIGHTED_ORDERED = "unweighted EASE, then STRING enrichment"


def run_task(task, A, log):
    t0 = time.time()
    scores = {k: fn(task, A) for k, fn in BASE.items()}
    out = dict(scores)
    if task.inner is not None:   # the blends are fitted on the scores of BASE, so they do not see the study weighting
        inner = task.inner()
        inner_scores = {k: fn(inner, A) for k, fn in BASE.items()}
        for label, keys, kind in (("logistic blend, all scores", list(BASE), "logistic"),
                                  ("boosted blend, all scores", list(BASE), "gbm"),
                                  ("boosted blend, trait scores only", [k for k in BASE if k not in STRING_FEATURES], "gbm")):
            Fi, names = M.features(inner, A, {k: inner_scores[k] for k in keys})
            model = M.fit_combiner(kind, *M.training_rows(inner, Fi))
            Fo, _ = M.features(task, A, {k: scores[k] for k in keys})
            out[label] = M.apply_combiner(model, Fo)
            if kind == "logistic":
                log(f"    logistic weights: " + ", ".join(f"{n}={w:+.2f}" for n, w in zip(names, model.coef_[0])))
    # what the app computes (src/utils/discovery.py): study-count weights from the visible rows, its ridge strength
    out[WEIGHTED] = M.ease_shipped(task)
    res = {k: evaluate(v, task.S, task.H, exclude=task.exclude) for k, v in out.items()}
    # ... and the order predict_gene_disease_links returns: rounded trait score first, enrichment decides ties
    res[SHIPPED] = evaluate(M.app_order(out[WEIGHTED]), task.S, task.H, secondary=scores[ENRICHMENT], exclude=task.exclude)
    res[UNWEIGHTED_ORDERED] = evaluate(M.app_order(scores[EASE]), task.S, task.H, secondary=scores[ENRICHMENT], exclude=task.exclude)
    log(f"  {task.name}: {len(task.dcols)} diseases, {int(task.S.sum())} seeds, {int(task.H.sum())} hidden ({time.time()-t0:.0f}s)")
    return res


def paired(runs, a, b, metric, n=2000):
    """Mean of a - b over diseases with a 95 % bootstrap interval; a disease is resampled with all of its split seeds."""
    diff = np.mean([r[a][metric] - r[b][metric] for r in runs], axis=0)
    rng = np.random.default_rng(0)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return [float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    quick = "--quick" in sys.argv
    seeds = [0] if quick else [0, 1, 2, 3, 4]
    log = lambda s: print(s, flush=True)
    G, node_list, n2i, _ = load()
    A = adjacency(G, node_list, n2i)
    assoc = load_associations(n2i)
    loci = Loci(node_list, gene_positions(node_list))
    X = assoc.matrix()
    log(f"{len(node_list)} genes, {A.nnz // 2} STRING edges, {X.nnz} gene-trait pairs, {len(assoc.traits)} traits")

    protocols = {
        "time split 2023, new loci only": [lambda: time_task(assoc, loci, 2023.0, new_loci_only=True)],
        "time split 2025, new loci only": [lambda: time_task(assoc, loci, 2025.0, new_loci_only=True)],
        "time split 2023": [lambda: time_task(assoc, loci, 2023.0)],
        "time split 2025": [lambda: time_task(assoc, loci, 2025.0)],
        "locus split, study-aware": [lambda s=s: study_task(assoc, loci, s) for s in seeds],
        "locus split": [lambda s=s: split_task(X, assoc.categories, loci, "locus", s, assoc=assoc) for s in seeds],
        "random split": [lambda s=s: split_task(X, assoc.categories, loci, "random", s, assoc=assoc) for s in seeds[:3]],
    }
    summary, per_disease = {}, {}
    for pname, makers in protocols.items():
        log(f"\n=== {pname}")
        runs = [run_task(make(), A, log) for make in makers]
        summary[pname] = {}
        for method in runs[0]:
            row = {m: [float(r[method][m].mean()) for r in runs] for m in ("recall", "hits", "mrr", "auc")}
            summary[pname][method] = {m: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "runs": v} for m, v in row.items()}
            summary[pname][method]["diseases"] = int(len(runs[0][method]["recall"]))
            per_disease[f"{pname}|{method}"] = np.concatenate([r[method]["recall"] for r in runs])
            per_disease[f"{pname}|{method}|hits"] = np.concatenate([r[method]["hits"] for r in runs])
            s = summary[pname][method]
            for other in (EASE, ENRICHMENT):
                s[f"hits_vs {other}"] = paired(runs, method, other, "hits")
            d = s[f"hits_vs {EASE}"]
            log(f"{method:<54} recall@50 {100*s['recall']['mean']:5.2f}% ±{100*s['recall']['sd']:.2f}  hits@50 {s['hits']['mean']:5.2f}  "
                f"MRR {s['mrr']['mean']:.3f}  AUROC {s['auc']['mean']:.3f}  Δhits vs unweighted EASE {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
        json.dump(summary, open(f"{DATA}/benchmark.json", "w"), indent=1)
        np.savez(f"{DATA}/benchmark_per_disease.npz", **per_disease)


if __name__ == "__main__":
    main()
