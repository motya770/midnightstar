"""Do the outputs of large pretrained biology models improve the ranking?

Two families, turned into gene features and gene-gene networks by features.py:

AlphaFold (fetch_alphafold.py)
    AlphaMissense           mean predicted pathogenicity of missense changes, per gene
    AlphaFold Database v6   confidence summaries of the predicted structure, per protein
    predicted complexes     human heterodimers predicted for the 2026 release of the database, as a network
    AlphaFold Kinome        kinase-substrate pairs predicted by a model built on AlphaFold 3, as a network

CellGemma (gene vectors extracted from the released weights)
    token embedding and per-layer embeddings of each gene, reduced to principal components

The per-gene blocks go into the feature model of feature_experiments.py, alone and next to the other features.
The networks are used the way the app uses STRING (hypergeometric enrichment, random walk), alone and as edges
added to STRING; the predicted complexes also as a network embedding in the feature model. Same five protocols,
same truth sets, every choice made on the inner splits.

    python pretrained_experiments.py tune [input set]     # one process per input set is fine; they write separate files
    python pretrained_experiments.py final
    python pretrained_experiments.py truth
    python pretrained_experiments.py report

Run experiments.py and feature_experiments.py first. Results go to $MS_EVAL_DIR/data/experiments/pretrained*.
"""
import json, os, sys, time

import numpy as np

import feature_experiments as FE
import features as F
import methods as M
import newmodels as N
from evalcore import evaluate
from experiments import CLASSICAL_TUNED_ON, EASE, ORDER, OUT, bootstrap, chosen_classical, input_sets, log, means
from feature_experiments import BUCKETS, C_GRID, MEASURED, TUNE_KEYS, W_GRID, WEIGHTED, best, bucket_hits, iset_eval, saved_scores, zsum
from protocols import Task

GTEX = "expression (GTEx)"
AF_SETS = {
    "AlphaMissense": ["alphamissense"],
    "AlphaFold structure confidence": ["af_structure"],
    "AlphaMissense + structure confidence": ["alphamissense", "af_structure"],
    "predicted complexes (network embedding)": ["af_complexes"],
    "constraint + AlphaMissense": ["constraint", "alphamissense"],
    "measured features + AlphaMissense + structure confidence": FE.FSETS[MEASURED] + ["alphamissense", "af_structure"],
    "measured features + predicted complexes": FE.FSETS[MEASURED] + ["af_complexes"],
    "measured features + all three AlphaFold blocks": FE.FSETS[MEASURED] + ["alphamissense", "af_structure", "af_complexes"],
}
K_GRID, K_COMBINED = [32, 64, 128, 256], [64, 256]      # principal components kept from each CellGemma table
CG_SETS = {   # name -> (blocks as a function of the number of components, the numbers tried)
    "CellGemma token embedding": (lambda k: [f"cg_tok_{k}"], K_GRID),
    "CellGemma per-layer embeddings": (lambda k: [f"cg_layer_{k}"], K_GRID),
    "CellGemma, both tables": (lambda k: [f"cg_tok_{k}", f"cg_layer_{k}"], K_GRID),
    "expression (GTEx) + CellGemma": (lambda k: ["gtex", f"cg_tok_{k}", f"cg_layer_{k}"], K_COMBINED),
    "measured features + CellGemma": (lambda k: FE.FSETS[MEASURED] + [f"cg_tok_{k}", f"cg_layer_{k}"], K_COMBINED),
}
NEW_SETS = list(AF_SETS) + list(CG_SETS)
REFERENCE_SETS = [GTEX, "constraint (gnomAD)", "STRING without text mining", MEASURED]     # tuned by feature_experiments.py
PER_GENE, WITH_AF, WITH_CG = "AlphaMissense + structure confidence", "measured features + all three AlphaFold blocks", "measured features + CellGemma"
BLEND_WITH = [WITH_AF, WITH_CG]                     # feature models combined with EASE, next to the measured features alone
PRIOR_SETS = [PER_GENE, "constraint (gnomAD)"]      # also fitted once for all diseases: what the block says about genes in general
CUTS = {"ipSAE >= 0.3": (0.3, False), "ipSAE >= 0.45": (0.45, False), "ipSAE >= 0.6": (0.6, False),
        "passes the database's quality threshold": (0.6, True), "ipSAE >= 0.75": (0.75, False)}
KINASE_CUTS = {"probability >= 0.3": 0.3, "probability >= 0.4": 0.4, "probability >= 0.5": 0.5, "probability >= 0.6": 0.6}
NETWORKS = {"predicted complexes": CUTS, "STRING + predicted complexes": CUTS,          # network -> the cuts tried
            "predicted kinase-substrate pairs": KINASE_CUTS, "STRING + predicted kinase-substrate pairs": KINASE_CUTS}
STATS = {"enrichment": M.string_enrichment, "random walk": M.random_walk}
fm, zs = "feature model: {}".format, "{} + feature model ({}), z-score sum".format
PAIRS = [   # (method, reference): differences reported with a paired bootstrap
    ("predicted complexes, enrichment", "STRING enrichment"),
    ("predicted complexes, random walk", "STRING random walk"),
    ("STRING + predicted complexes, enrichment", "STRING enrichment"),
    ("STRING + predicted complexes, random walk", "STRING random walk"),
    ("predicted kinase-substrate pairs, enrichment", "STRING enrichment"),
    ("STRING + predicted kinase-substrate pairs, enrichment", "STRING enrichment"),
    ("STRING + predicted kinase-substrate pairs, random walk", "STRING random walk"),
    (fm("constraint + AlphaMissense"), fm("constraint (gnomAD)")),
    (fm("measured features + AlphaMissense + structure confidence"), fm(MEASURED)),
    (fm("measured features + predicted complexes"), fm(MEASURED)),
    (fm(WITH_AF), fm(MEASURED)),
    (fm(PER_GENE), "popularity (trait count)"),
    (fm(PER_GENE), f"generic prior: {PER_GENE}"),
    (fm("constraint (gnomAD)"), "generic prior: constraint (gnomAD)"),
    (fm("CellGemma token embedding"), fm(GTEX)),
    (fm("CellGemma per-layer embeddings"), fm(GTEX)),
    (fm("CellGemma, both tables"), fm(GTEX)),
    (fm("expression (GTEx) + CellGemma"), fm(GTEX)),
    (fm(WITH_CG), fm(MEASURED)),
    (zs("EASE", WITH_AF), zs("EASE", MEASURED)),
    (zs("study-weighted EASE", WITH_AF), zs("study-weighted EASE", MEASURED)),
    (zs("EASE", WITH_CG), zs("EASE", MEASURED)),
    (zs("study-weighted EASE", WITH_CG), zs("study-weighted EASE", MEASURED)),
]
_nets, _blocks = {}, {}


def blocks_of(name, k=None):
    return CG_SETS[name][0](k) if name in CG_SETS else {**FE.FSETS, **AF_SETS}[name]


def basis(ctx, name, k=None, keep=True):
    key = name if k is None else f"{name} @ {k}"
    if key in FE._bases:
        return FE._bases[key]
    if not _blocks:
        nl = ctx["node_list"]
        _blocks.update({**F.blocks(nl, ctx["A"])[0], **F.alphafold_blocks(nl)[0], **F.cellgemma_blocks(nl, K_GRID)})
    B = F.Basis(np.hstack([_blocks[b] for b in blocks_of(name, k)]))
    if keep:
        FE._bases[key] = B
    return B


def model_scores(ctx, name, task, b):
    """Feature-model scores at a setting b: target, penalty c, leave-one-out, and k for a CellGemma set."""
    return basis(ctx, name, b.get("k")).scores(FE.targets(task)[b["target"]], c=b["c"], loo=b["loo"])


def prior_scores(ctx, name, task, c, loo):
    """One ranking for every disease: the block regressed on how many GWAS traits a gene has (log scale)."""
    y = np.log1p(np.asarray(task.X.sum(1)))
    return np.repeat(basis(ctx, name).scores(y, c=c, loo=loo), task.S.shape[1], axis=1)


def network(ctx, name, cut):
    """Binary adjacency of the predicted pairs at a confidence cut, alone or added to the app's STRING network."""
    if (name, cut) not in _nets:
        if "kinase" in name:
            A = F.kinase_adjacency(ctx["node_list"], KINASE_CUTS[cut])
        else:
            A = F.complex_adjacency(ctx["node_list"], *CUTS[cut], weighted=False)
        if name.startswith("STRING + "):
            A = A.maximum((ctx["A"] > 0).astype(float))
        _nets[(name, cut)] = A.tocsr()
    return _nets[(name, cut)]


# ---- tuning on the inner splits ---------------------------------------------------------------------------------

def tune_path(key):
    return f"{OUT}/tune_pretrained/{key.replace(' ', '_')}.json"


def tune(keys=None):
    ctx = FE.context()
    tune_c = json.load(open(f"{OUT}/tune_classical.json"))
    os.makedirs(f"{OUT}/tune_pretrained", exist_ok=True)
    for key in keys or TUNE_KEYS:
        if os.path.exists(tune_path(key)):
            continue
        t0 = time.time()
        inner = input_sets(ctx, [key])[key]().inner()
        full, v0 = inner.full, next(iter(inner.views))
        ys = FE.targets(full)
        rows = {"model": [], "prior": [], "zsum": [], "network": []}
        for name in NEW_SETS:
            for k in (CG_SETS[name][1] if name in CG_SETS else [None]):
                B = basis(ctx, name, k, keep=False)
                for target, Y in ys.items():
                    for c in C_GRID:
                        for loo in (True, False):
                            sc = B.scores(Y, c=c, loo=loo)
                            rows["model"].append({"fset": name, "k": k, "target": target, "c": c, "loo": loo,
                                                  "views": {v: means(inner.evaluate(v, sc)) for v in inner.views}})
            b = best(rows["model"], v0, fset=name)
            log(f"  {inner.key} | {name:<58} recall@50 {100*b['views'][v0]['recall']:5.2f}%  target {b['target']}, c {b['c']}, "
                f"leave-one-out {b['loo']}, components {b['k']}")
        for name in PRIOR_SETS:
            for c in C_GRID:
                for loo in (True, False):
                    sc = prior_scores(ctx, name, full, c, loo)
                    rows["prior"].append({"fset": name, "c": c, "loo": loo, "views": {v: means(inner.evaluate(v, sc)) for v in inner.views}})
            b = best(rows["prior"], v0, fset=name)
            log(f"  {inner.key} | generic prior: {name:<43} recall@50 {100*b['views'][v0]['recall']:5.2f}%  c {b['c']}, leave-one-out {b['loo']}")
        for v in inner.views:
            cols, S, t = inner.columns(v), inner.views[v].S, inner.views[v]
            for name in BLEND_WITH:
                feat = model_scores(ctx, name, full, best(rows["model"], v, fset=name))[:, cols]
                for base_name in (EASE, WEIGHTED):
                    base = saved_scores(inner, base_name, chosen_classical(tune_c, key, v, base_name))[:, cols]
                    for w in W_GRID:
                        res = evaluate(zsum(base, feat, S, w), S, t.H, exclude=t.exclude)
                        rows["zsum"].append({"base": base_name, "fset": name, "w": w, "view": v, "views": {v: means(res)}})
                    bz = best([r for r in rows["zsum"] if r["view"] == v], v, base=base_name, fset=name)
                    log(f"  {inner.key} | {v} | {base_name} + {name}: best weight {bz['w']} recall@50 {100*bz['views'][v]['recall']:.2f}%")
        for net, cuts in NETWORKS.items():
            for cut in cuts:
                A = network(ctx, net, cut)
                for stat, fn in STATS.items():
                    sc = fn(full, A)
                    rows["network"].append({"network": net, "cut": cut, "stat": stat, "edges": int(A.nnz // 2),
                                            "views": {v: means(inner.evaluate(v, sc)) for v in inner.views}})
            for stat in STATS:
                b = best(rows["network"], v0, network=net, stat=stat)
                log(f"  {inner.key} | {net}, {stat}: best cut '{b['cut']}' ({b['edges']} edges) recall@50 {100*b['views'][v0]['recall']:.2f}%")
        for stat, fn in STATS.items():      # the app's STRING network on the same inner split, for reference
            sc = fn(full, ctx["A"])
            rows["network"].append({"network": "STRING", "cut": None, "stat": stat, "edges": int(ctx["A"].nnz // 2),
                                    "views": {v: means(inner.evaluate(v, sc)) for v in inner.views}})
            log(f"  {inner.key} | STRING, {stat}: recall@50 {100*rows['network'][-1]['views'][v0]['recall']:.2f}%")
        json.dump(rows, open(tune_path(key), "w"), indent=1)
        log(f"=== {inner.key} tuned in {time.time()-t0:.0f}s")


# ---- scoring ----------------------------------------------------------------------------------------------------

def chosen(tune_f, tune_p, view):
    """The settings the inner split chose for one view."""
    picks = {"model": {}, "prior": {}, "zsum": {}, "network": {}}
    for name in REFERENCE_SETS:
        picks["model"][name] = best(tune_f["model"], view, fset=name)
    for name in NEW_SETS:
        picks["model"][name] = best(tune_p["model"], view, fset=name)
    for name in PRIOR_SETS:
        picks["prior"][name] = best(tune_p["prior"], view, fset=name)
    for base_name in (EASE, WEIGHTED):
        picks["zsum"][(base_name, MEASURED)] = best([r for r in tune_f["zsum"] if r["view"] == view], view, base=base_name, fset=MEASURED)["w"]
        for name in BLEND_WITH:
            picks["zsum"][(base_name, name)] = best([r for r in tune_p["zsum"] if r["view"] == view], view, base=base_name, fset=name)["w"]
    for net in NETWORKS:
        for stat in STATS:
            picks["network"][(net, stat)] = best(tune_p["network"], view, network=net, stat=stat)["cut"]
    return picks


def describe(picks):
    return {"network": {f"{n}, {s}": c for (n, s), c in picks["network"].items()},
            "zsum": {f"{b} + {n}": w for (b, n), w in picks["zsum"].items()},
            "model": {n: {k: b.get(k) for k in ("target", "c", "loo", "k")} for n, b in picks["model"].items()},
            "prior": {n: {k: b[k] for k in ("c", "loo")} for n, b in picks["prior"].items()}}


def score_all(ctx, task, base, picks):
    """Every method on one task, as (name, genes x diseases scores) pairs. `base` holds the two EASE score matrices."""
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    kept = {EASE: f32(base[EASE]), WEIGHTED: f32(base[WEIGHTED])}
    yield EASE, kept[EASE]
    yield WEIGHTED, kept[WEIGHTED]
    yield "popularity (trait count)", f32(M.trait_count(task))
    for stat, fn in STATS.items():
        yield f"STRING {stat}", f32(fn(task, ctx["A"]))
        for net in NETWORKS:
            yield f"{net}, {stat}", f32(fn(task, network(ctx, net, picks["network"][(net, stat)])))
    for name in REFERENCE_SETS + NEW_SETS:
        sc = f32(model_scores(ctx, name, task, picks["model"][name]))
        if name in [MEASURED] + BLEND_WITH:
            kept[name] = sc
        yield fm(name), sc
    for name in PRIOR_SETS:
        yield f"generic prior: {name}", f32(prior_scores(ctx, name, task, picks["prior"][name]["c"], picks["prior"][name]["loo"]))
    for base_name, short in ((EASE, "EASE"), (WEIGHTED, "study-weighted EASE")):
        for name in [MEASURED] + BLEND_WITH:
            yield zs(short, name), f32(zsum(kept[base_name], kept[name], task.S, picks["zsum"][(base_name, name)]))


def load_tunes():
    return json.load(open(f"{OUT}/tune_features.json")), {k: json.load(open(tune_path(k))) for k in TUNE_KEYS}


def final():
    ctx = FE.context()
    tune_c = json.load(open(f"{OUT}/tune_classical.json"))
    tune_f, tune_p = load_tunes()
    runs, buckets, settings = {}, {}, {}
    for key, make in input_sets(ctx).items():
        t0 = time.time()
        iset = make()
        tk = CLASSICAL_TUNED_ON.get(key, key)
        for v, task in iset.views.items():
            cols = iset.columns(v)
            picks = chosen(tune_f[tk], tune_p[tk], v)
            base = {b: saved_scores(iset, b, chosen_classical(tune_c, key, v, b)) for b in (EASE, WEIGHTED)}
            res = {m: iset_eval(task, sc[:, cols]) for m, sc in score_all(ctx, iset.full, base, picks)}
            runs.setdefault(v, []).append(res)
            settings.setdefault(v, {})[key] = describe(picks)
            for m, r in res.items():
                buckets[(v, m)] = buckets.get((v, m), 0) + bucket_hits(task, r)
        log(f"  {key}: scored ({time.time()-t0:.0f}s)")
    summary, per = {}, {}
    for pname in ORDER:
        summary[pname] = {"methods": {}, "pairs": {}, "settings": settings[pname]}
        log(f"\n=== {pname}")
        diff = lambda a, b, m: np.mean([r[a][m] - r[b][m] for r in runs[pname]], axis=0)
        for method in runs[pname][0]:
            s_ = {m: float(np.mean([r[method][m].mean() for r in runs[pname]])) for m in ("recall", "hits", "mrr", "auc")}
            for ref, tag in ((EASE, "ease"), (WEIGHTED, "weighted")):
                s_[f"hits_vs_{tag}"] = bootstrap(diff(method, ref, "hits"))
            s_["buckets"] = buckets[(pname, method)].tolist()
            summary[pname]["methods"][method] = s_
            for m in ("recall", "hits", "auc"):
                per[f"{pname}|{method}|{m}"] = np.concatenate([r[method][m] for r in runs[pname]])
            h = s_["hits_vs_ease"]
            log(f"{method:<86} hits@50 {s_['hits']:5.2f}  recall@50 {100*s_['recall']:5.2f}%  AUROC {s_['auc']:.3f}  vs EASE {h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]")
        for a, b in PAIRS:
            summary[pname]["pairs"][f"{a} | {b}"] = {m: bootstrap(diff(a, b, m)) for m in ("hits", "auc")}
            h = summary[pname]["pairs"][f"{a} | {b}"]["hits"]
            log(f"  {a}  minus  {b}: {h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]")
    json.dump(summary, open(f"{OUT}/pretrained.json", "w"), indent=1)
    np.savez(f"{OUT}/pretrained_per_disease.npz", **per)


def truth():
    ctx = FE.context()
    strong = ctx["strong"]
    X = strong.matrix().tocsr()
    views, stats, dcols, S, task = FE.truth_setup(ctx)
    tune_f, tune_p = load_tunes()
    picks = chosen(tune_f["time 2025"], tune_p["time 2025"], "time split 2025")     # settings of the 2025 time split's inner split
    base = {EASE: M.ease(task), WEIGHTED: N.ease_blocks(task, base=N.strength_matrix(strong, "studies", FE.WEIGHT_SETTING["floor"]),
                                                        lam=FE.WEIGHT_SETTING["lam"], tol=1e-5)}
    summary, per, res = {v: {"stats": stats[v], "methods": {}, "pairs": {}} for v in views}, {}, {v: {} for v in views}
    for m, sc in score_all(ctx, task, base, picks):
        for vname, (cols, H) in views.items():
            idx = np.searchsorted(dcols, cols)
            r = res[vname][m] = evaluate(sc[:, idx], S[:, idx], H)
            s_ = means(r)
            for metric in ("hits", "auc"):
                s_[f"{metric}_vs_ease"] = bootstrap(r[metric] - res[vname][EASE][metric])
            s_["buckets"] = bucket_hits(Task(vname, X, cols, S[:, idx], H), r).tolist()
            r.pop("rank_hidden", None)
            summary[vname]["methods"][m] = s_
            per[f"{vname}|{m}|hits"], per[f"{vname}|{m}|auc"] = r["hits"], r["auc"]
            h = s_["hits_vs_ease"]
            log(f"{vname[:34]:<34} | {m:<86} hits@50 {s_['hits']:5.2f}  AUROC {s_['auc']:.3f}  Δhits {h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]")
    for vname in views:
        for a, b in PAIRS:
            summary[vname]["pairs"][f"{a} | {b}"] = {m: bootstrap(res[vname][a][m] - res[vname][b][m]) for m in ("hits", "auc")}
    summary["settings"] = describe(picks)
    json.dump(summary, open(f"{OUT}/pretrained_truthsets.json", "w"), indent=1)
    np.savez(f"{OUT}/pretrained_truthsets_per_trait.npz", **per)


# ---- tables -----------------------------------------------------------------------------------------------------

def report():
    fmt = lambda t: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*t)
    fmt3 = lambda t: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*t)
    print("AlphaFold blocks:", json.dumps(F.alphafold_blocks(None)[1]))
    print("CellGemma:", json.dumps(F.cellgemma_pca(None)[1]))
    if os.path.exists(f"{OUT}/pretrained.json"):
        s = json.load(open(f"{OUT}/pretrained.json"))
        short = ["Time 2023", "Time 2023, new loci", "Time 2025", "Time 2025, new loci", "Locus, study-aware"]
        head = "| Method | " + " | ".join(short) + " |\n|---|" + "---|" * len(short)
        for title, cell in (("hits@50 (recall@50)", lambda r: f"{r['hits']:.2f} ({100*r['recall']:.1f} %)"), ("AUROC", lambda r: f"{r['auc']:.3f}"),
                            ("hits@50 minus EASE on the 0/1 matrix [95 % interval]", lambda r: fmt(r["hits_vs_ease"]))):
            print(f"\n{title}\n\n{head}")
            for m in s[ORDER[0]]["methods"]:
                print(f"| {m} | " + " | ".join(cell(s[p]["methods"][m]) for p in ORDER) + " |")
        for metric, f in (("hits", fmt), ("auc", fmt3)):
            print(f"\nPaired differences, {metric} [95 % interval]\n\n{head}")
            for pair in s[ORDER[0]]["pairs"]:
                print(f"| {pair.replace(' | ', ' minus ')} | " + " | ".join(f(s[p]["pairs"][pair][metric]) for p in ORDER) + " |")
        print("\nShare of hidden pairs in the top 50 by the hidden gene's number of visible traits, five protocols pooled\n")
        tot = lambda m: sum(np.array(s[p]["methods"][m]["buckets"]) for p in ORDER)
        b0 = tot(EASE)
        print("| Method | " + " | ".join(f"{lab} ({int(n)} pairs)" for (_, _, lab), n in zip(BUCKETS, b0[:, 0])) + " |\n|---|" + "---|" * len(BUCKETS))
        for m in s[ORDER[0]]["methods"]:
            print(f"| {m} | " + " | ".join(f"{100*h/max(n,1):.1f} %" for n, h in tot(m)) + " |")
        print("\nSettings chosen on the inner splits\n")
        for p in ORDER:
            for key, st in s[p]["settings"].items():
                print(f"- {p} ({key}): networks {st['network']}; z-score weights {st['zsum']}")
                print("  models " + "; ".join(f"{n}: {b['target']}, c {b['c']}, loo {b['loo']}, k {b['k']}" for n, b in st["model"].items()))
                print("  priors " + "; ".join(f"{n}: c {b['c']}, loo {b['loo']}" for n, b in st["prior"].items()))
    if os.path.exists(f"{OUT}/pretrained_truthsets.json"):
        ts = json.load(open(f"{OUT}/pretrained_truthsets.json"))
        names = [n for n in ts if n != "settings"]
        head = "| Method | " + " | ".join(names) + " |\n|---|" + "---|" * len(names)
        print("\nTruth sets; settings used:", json.dumps(ts["settings"]))
        for title, cell in (("hits@50 (difference from EASE [95 % interval])", lambda r: f"{r['hits']:.2f} ({fmt(r['hits_vs_ease'])})"),
                            ("AUROC (difference from EASE)", lambda r: f"{r['auc']:.3f} ({fmt3(r['auc_vs_ease'])})")):
            print(f"\n{title}\n\n{head}")
            for m in ts[names[0]]["methods"]:
                print(f"| {m} | " + " | ".join(cell(ts[n]["methods"][m]) for n in names) + " |")
        for metric, f in (("hits", fmt), ("auc", fmt3)):
            print(f"\nPaired differences, {metric} [95 % interval]\n\n{head}")
            for pair in ts[names[0]]["pairs"]:
                print(f"| {pair.replace(' | ', ' minus ')} | " + " | ".join(f(ts[n]["pairs"][pair][metric]) for n in names) + " |")
        for n in names:
            b0 = np.array(ts[n]["methods"][EASE]["buckets"])
            print(f"\nShare of truth genes in the top 50, by the gene's number of GWAS traits: {n}\n")
            print("| Method | " + " | ".join(f"{lab} ({int(x)} genes)" for (_, _, lab), x in zip(BUCKETS, b0[:, 0])) + " |\n|---|" + "---|" * len(BUCKETS))
            for m in ts[n]["methods"]:
                print(f"| {m} | " + " | ".join(f"{100*h/max(x,1):.1f} %" for x, h in ts[n]["methods"][m]["buckets"]) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune([" ".join(sys.argv[2:])] if len(sys.argv) > 2 else None)
    else:
        {"final": final, "truth": truth, "report": report}[sys.argv[1]]()
