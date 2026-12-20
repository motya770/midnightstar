"""Two follow-up questions to experiments.py.

1. Do gene features add to the trait model? A PoPS-style ridge of each disease's known genes on gene features
   (features.py), alone and combined with EASE, on the same five protocols.
2. Do the conclusions hold on truth sets that are not GWAS mapped genes? The methods are scored, with all GWAS
   data as input, on rare-variant burden genes, curated Mendelian genes and drug targets (truthsets.py).

    python feature_experiments.py tune      # feature-model and blend settings, on the inner splits
    python feature_experiments.py final     # the five protocols
    python feature_experiments.py truth     # the Open Targets truth sets
    python feature_experiments.py report    # markdown tables

Run experiments.py first: the EASE scores it saved are reused. Results go to $MS_EVAL_DIR/data/experiments/.
"""
import json, os, pickle, sys, time

import numpy as np
from scipy.sparse import csr_matrix

from experiments import (CLASSICAL, CLASSICAL_TUNED_ON, EASE, ORDER, OUT, bootstrap, chosen_classical, input_sets, key_of, log,
                         means, setup)
from evalcore import evaluate
from common import load
from protocols import Task
import features as F
import methods as M
import newmodels as N

WEIGHTED = "EASE, weighted by number of studies"
FSETS = {   # name -> blocks
    "expression (GTEx)": ["gtex"],
    "HPA annotations": ["hpa"],
    "constraint (gnomAD)": ["constraint"],
    "STRING without text mining": ["string_notm"],
    "STRING with text mining": ["string"],
    "GO + Reactome": ["go"],
    "measured features": ["gtex", "hpa", "constraint", "string_notm"],
    "all features": ["gtex", "hpa", "constraint", "string", "go"],
    "literature embedding (has seen later papers)": ["literature"],
}
MEASURED, ALL, LIT = "measured features", "all features", "literature embedding (has seen later papers)"
BLEND_WITH = [MEASURED, ALL]                 # feature models that are combined with EASE
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]    # ridge penalty, as a multiple of the mean squared singular value
W_GRID = [0.05, 0.1, 0.2, 0.35, 0.5, 1.0]    # weight of the feature model's z-score next to EASE's
JOINT_R, JOINT_GRID = 64, [0.3, 1.0, 3.0]    # EASE with the leading feature components as extra columns
TUNE_KEYS = ["time 2023", "time 2025", "study 0"]
BUCKETS = [(0, 0, "no visible trait"), (1, 2, "1-2"), (3, 9, "3-9"), (10, 10 ** 9, "10 or more")]
_bases = {}


def basis(ctx, name):
    if name not in _bases:
        B, _ = F.blocks(ctx["node_list"], ctx["A"])
        _bases[name] = F.Basis(np.hstack([B[b] for b in FSETS[name]]))
    return _bases[name]


def context():
    ctx = setup()
    ctx["node_list"] = load()[1]
    return ctx


def targets(task):
    """Regression targets for the feature model: membership, or membership weighted by the number of studies."""
    return {"binary": task.S, "studies": np.asarray(N.strength_matrix(task.assoc, "studies", 0.3)[:, task.dcols].todense())}


def feature_scores(ctx, name, task, target, c, loo):
    return basis(ctx, name).scores(targets(task)[target], c=c, loo=loo)


def saved_scores(iset, name, params, ctx=None):
    """A classical score matrix from experiments.py's cache, computed if it is not there."""
    path = f"{OUT}/scores/{key_of(iset.key, name, params)}.npy"
    if not os.path.exists(path):
        log(f"    computing {name} {params} on {iset.key}")
        np.save(path, CLASSICAL[name][0](iset.full, **params).astype(np.float32))
    return np.load(path)


def best(rows, view, **match):
    rows = [r for r in rows if all(r[k] == v for k, v in match.items())]
    return max(rows, key=lambda r: (r["views"][view]["recall"], r["views"][view]["hits"]))


def zsum(base, feat, S, w):
    return M._z(base, S) + w * M._z(feat, S)


def joint(task, comps, scale, base=None):
    """EASE with gene-feature columns: each disease is regressed on the other traits and the feature components."""
    return N.ease_blocks(task, [csr_matrix(comps * scale)], tol=1e-5, base=base)


# ---- tuning on the inner splits ---------------------------------------------------------------------------------

def tune():
    ctx = context()
    tune_c = json.load(open(f"{OUT}/tune_classical.json"))
    path = f"{OUT}/tune_features.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    for key in TUNE_KEYS:
        if key in done:
            continue
        t0 = time.time()
        inner = input_sets(ctx, [key])[key]().inner()
        full = inner.full
        ys = targets(full)
        rows = {"model": [], "zsum": [], "joint": []}
        for name in FSETS:
            for target, Y in ys.items():
                for c in C_GRID:
                    for loo in (True, False):
                        sc = basis(ctx, name).scores(Y, c=c, loo=loo)
                        rows["model"].append({"fset": name, "target": target, "c": c, "loo": loo,
                                              "views": {v: means(inner.evaluate(v, sc)) for v in inner.views}})
            b = best(rows["model"], next(iter(inner.views)), fset=name)
            log(f"  {inner.key} | {name:<46} recall@50 {100*b['views'][next(iter(inner.views))]['recall']:5.2f}%  "
                f"target {b['target']}, c {b['c']}, leave-one-out {b['loo']}")
        for v in inner.views:
            cols = inner.columns(v)
            S = inner.views[v].S
            for base_name in (EASE, WEIGHTED):
                base = saved_scores(inner, base_name, chosen_classical(tune_c, key, v, base_name))[:, cols]
                rows["zsum"].append({"base": base_name, "fset": None, "w": 0.0, "view": v,
                                     "views": {v: means(evaluate(base, S, inner.views[v].H, exclude=inner.views[v].exclude))}})
                for name in BLEND_WITH + [LIT]:
                    b = best(rows["model"], v, fset=name)
                    feat = feature_scores(ctx, name, full, b["target"], b["c"], b["loo"])[:, cols]
                    for w in W_GRID:
                        res = evaluate(zsum(base, feat, S, w), S, inner.views[v].H, exclude=inner.views[v].exclude)
                        rows["zsum"].append({"base": base_name, "fset": name, "w": w, "view": v, "views": {v: means(res)}})
                    bz = best([r for r in rows["zsum"] if r["view"] == v], v, base=base_name, fset=name)
                    log(f"  {inner.key} | {v} | {base_name} + {name}: best weight {bz['w']} recall@50 {100*bz['views'][v]['recall']:.2f}% "
                        f"(alone {100*means(evaluate(base, S, inner.views[v].H, exclude=inner.views[v].exclude))['recall']:.2f}%)")
        comps = basis(ctx, MEASURED).components(JOINT_R)
        for scale in JOINT_GRID:
            sc = joint(full, comps, scale)
            rows["joint"].append({"scale": scale, "views": {v: means(inner.evaluate(v, sc)) for v in inner.views}})
            log(f"  {inner.key} | EASE + {JOINT_R} feature columns, scale {scale}: " +
                ", ".join(f"{100*r['recall']:.2f}%" for r in rows["joint"][-1]["views"].values()))
        done[key] = rows
        json.dump(done, open(path, "w"), indent=1)
        log(f"=== {inner.key} tuned in {time.time()-t0:.0f}s")


# ---- the five protocols -----------------------------------------------------------------------------------------

def bucket_hits(task, res, k=50):
    """Hidden pairs and top-k hits by how many visible traits the hidden gene has: array [bucket] -> (pairs, hits)."""
    n_traits = np.asarray(task.X.sum(1)).ravel()
    out = np.zeros((len(BUCKETS), 2))
    for j, ranks in enumerate(res["rank_hidden"]):
        nt = n_traits[np.flatnonzero(task.H[:, j])]
        for b, (lo, hi, _) in enumerate(BUCKETS):
            sel = (nt >= lo) & (nt <= hi)
            out[b] += [sel.sum(), (ranks[sel] <= k).sum()]
    return out


def final():
    ctx = context()
    tune_c, tune_f = json.load(open(f"{OUT}/tune_classical.json")), json.load(open(f"{OUT}/tune_features.json"))
    runs, buckets = {}, {}
    for key, make in input_sets(ctx).items():
        t0 = time.time()
        iset = make()
        inner = iset.inner()
        tk = CLASSICAL_TUNED_ON.get(key, key)
        rows = tune_f[tk]
        for v, task in iset.views.items():
            cols, icols, itask = iset.columns(v), inner.columns(v), inner.views[v]
            res, sc, isc = {}, {}, {}
            for base_name in (EASE, WEIGHTED):
                p = chosen_classical(tune_c, key, v, base_name)
                sc[base_name], isc[base_name] = saved_scores(iset, base_name, p)[:, cols], saved_scores(inner, base_name, p)[:, icols]
                res[base_name] = iset_eval(task, sc[base_name])
            for name in FSETS:
                b = best(rows["model"], v, fset=name)
                full = feature_scores(ctx, name, iset.full, b["target"], b["c"], b["loo"])
                res[f"feature model: {name}"] = iset_eval(task, full[:, cols])
                if name in BLEND_WITH + [LIT]:
                    sc[name] = full[:, cols]
                    isc[name] = feature_scores(ctx, name, inner.full, b["target"], b["c"], b["loo"])[:, icols]
                if name == MEASURED:      # the same feature set fitted to plain membership, for comparison
                    bb = best(rows["model"], v, fset=name, target="binary")
                    res[f"feature model: {name}, unweighted target"] = iset_eval(
                        task, feature_scores(ctx, name, iset.full, "binary", bb["c"], bb["loo"])[:, cols])
            for base_name in (EASE, WEIGHTED):
                short = "EASE" if base_name == EASE else "study-weighted EASE"
                for name in BLEND_WITH + [LIT]:
                    w = best([r for r in rows["zsum"] if r["view"] == v], v, base=base_name, fset=name)["w"]
                    res[f"{short} + feature model ({name}), z-score sum"] = iset_eval(task, zsum(sc[base_name], sc[name], task.S, w))
                for name in BLEND_WITH:
                    Fi, _ = M.features(itask, ctx["A"], {"base": isc[base_name], "features": isc[name]})
                    Fo, _ = M.features(task, ctx["A"], {"base": sc[base_name], "features": sc[name]})
                    tr = M.training_rows(itask, Fi)
                    for kind, label in (("logistic", "logistic blend"), ("gbm", "boosted blend")):
                        res[f"{short} + feature model ({name}), {label}"] = iset_eval(task, M.apply_combiner(M.fit_combiner(kind, *tr), Fo))
                # the same blends without the feature model, to separate what the blend's other inputs contribute
                Fi, _ = M.features(itask, ctx["A"], {"base": isc[base_name]})
                Fo, _ = M.features(task, ctx["A"], {"base": sc[base_name]})
                res[f"{short} alone, boosted blend (degree and trait count only)"] = iset_eval(
                    task, M.apply_combiner(M.fit_combiner("gbm", *M.training_rows(itask, Fi)), Fo))
            scale = best(rows["joint"], v)["scale"]
            res[f"EASE + {JOINT_R} feature columns (joint ridge)"] = iset_eval(
                task, joint(iset.full, basis(ctx, MEASURED).components(JOINT_R), scale)[:, cols])
            runs.setdefault(v, []).append(res)
            for method, r in res.items():
                buckets[(v, method)] = buckets.get((v, method), 0) + bucket_hits(task, r)
        log(f"  {key}: scored ({time.time()-t0:.0f}s)")
    summary, per_disease = {}, {}
    for pname in ORDER:
        summary[pname] = {}
        log(f"\n=== {pname}: {[len(r[EASE]['recall']) for r in runs[pname]]} diseases")
        for method in runs[pname][0]:
            row = {m: [float(r[method][m].mean()) for r in runs[pname]] for m in ("recall", "hits", "mrr", "auc")}
            s_ = {m: float(np.mean(v)) for m, v in row.items()}
            for ref, tag in ((EASE, "ease"), (WEIGHTED, "weighted")):
                for m in ("recall", "hits"):
                    s_[f"{m}_vs_{tag}"] = bootstrap(np.mean([r[method][m] - r[ref][m] for r in runs[pname]], axis=0))
            s_["buckets"] = buckets[(pname, method)].tolist()
            summary[pname][method] = s_
            for m in ("recall", "hits"):
                per_disease[f"{pname}|{method}|{m}"] = np.concatenate([r[method][m] for r in runs[pname]])
            h, hw = s_["hits_vs_ease"], s_["hits_vs_weighted"]
            log(f"{method:<78} hits@50 {s_['hits']:5.2f}  recall@50 {100*s_['recall']:5.2f}%  AUROC {s_['auc']:.3f}  "
                f"vs EASE {h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]  vs weighted {hw[0]:+.2f} [{hw[1]:+.2f}, {hw[2]:+.2f}]")
    json.dump(summary, open(f"{OUT}/features.json", "w"), indent=1)
    np.savez(f"{OUT}/features_per_disease.npz", **per_disease)


def iset_eval(task, scores):
    return evaluate(scores, task.S, task.H, exclude=task.exclude)


# ---- truth sets that are not GWAS --------------------------------------------------------------------------------

TRUTH_MIN = 5
WEIGHT_SETTING = {"floor": 0.3, "lam": 30.0}     # what both time splits chose for study-count weighting
NOTM_SCORE = 0.7                                 # gives a network about as dense as the app's


def truth_setup(ctx):
    """The truth sets as (views, stats, dcols, S, task): a view is (trait columns, genes x traits truth matrix)."""
    import truthsets as TS
    node_list, strong = ctx["node_list"], ctx["strong"]
    n2i = {g: i for i, g in enumerate(node_list)}
    X = strong.matrix()
    size = np.asarray(X.sum(0)).ravel()
    is_disease = np.array(strong.categories) == "disease"
    Xd = X.tocsc()
    views, stats = {}, {}
    for source, label in TS.SOURCES.items():
        T = TS.truth_matrix(source, strong.traits, n2i)
        for scope, cols in (("benchmark diseases", np.flatnonzero(is_disease & (size >= 10))),
                            ("all traits with 10+ GWAS genes", np.flatnonzero(size >= 10))):
            if scope != "benchmark diseases" and source != "burden":
                continue
            S = np.asarray(Xd[:, cols].todense())
            H = (T[:, cols] & (S == 0)).astype(float)
            keep = H.sum(0) >= TRUTH_MIN
            n_truth, n_known = T[:, cols].sum(), (T[:, cols] & (S > 0)).sum()
            stats[f"{label} | {scope}"] = {
                "traits_with_any_evidence": int((T[:, cols].sum(0) > 0).sum()), "evidence_pairs": int(n_truth),
                "share_already_gwas": float(n_known / max(n_truth, 1)), "gwas_base_rate": float(S.mean()),
                "traits_scored": int(keep.sum()), "truth_genes_scored": int(H[:, keep].sum()),
                "share_of_truth_genes_without_any_gwas_trait": float((H[:, keep].sum(1) * (np.asarray(X.sum(1)).ravel() == 0)).sum() / max(H[:, keep].sum(), 1))}
            views[f"{label} | {scope}"] = (cols[keep], H[:, keep])
            log(f"{label} | {scope}: {stats[f'{label} | {scope}']}")
    dcols = np.unique(np.concatenate([c for c, _ in views.values()]))
    S = np.asarray(Xd[:, dcols].todense())
    task = Task("all GWAS data", X.tocsr(), dcols, S, np.zeros_like(S), assoc=strong)
    log(f"scoring {len(dcols)} traits")
    return views, stats, dcols, S, task


def truth():
    ctx = context()
    node_list, strong = ctx["node_list"], ctx["strong"]
    X = strong.matrix()
    views, stats, dcols, S, task = truth_setup(ctx)
    tf = json.load(open(f"{OUT}/tune_features.json"))["time 2025"]
    tv = "time split 2025"
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    kept = {}                      # scores that a later blend needs

    def score_matrices():
        yield EASE, f32(M.ease(task))
        yield WEIGHTED, f32(N.ease_blocks(task, base=N.strength_matrix(strong, "studies", WEIGHT_SETTING["floor"]),
                                          lam=WEIGHT_SETTING["lam"], tol=1e-5))
        yield "trait-profile cosine", f32(M.trait_profile(task))
        yield "popularity (trait count)", f32(M.trait_count(task))
        yield "STRING enrichment", f32(M.string_enrichment(task, ctx["A"]))
        A2 = F.notm_adjacency(node_list, NOTM_SCORE)       # the same statistic on a network that has not read the literature
        A2.data[:] = 1.0
        log(f"STRING without text mining, score >= {NOTM_SCORE}: {A2.nnz // 2} edges (the app's network: {ctx['A'].nnz // 2})")
        yield "STRING enrichment, network without text mining", f32(M.string_enrichment(task, A2))
        for name in FSETS:
            b = best(tf["model"], tv, fset=name)
            yield f"feature model: {name}", f32(feature_scores(ctx, name, task, b["target"], b["c"], b["loo"]))
        for base_name, short in ((EASE, "EASE"), (WEIGHTED, "study-weighted EASE")):
            for name in BLEND_WITH + [LIT]:
                w = best([r for r in tf["zsum"] if r["view"] == tv], tv, base=base_name, fset=name)["w"]
                yield f"{short} + feature model ({name}), z-score sum", f32(zsum(kept[base_name], kept[f"feature model: {name}"], S, w))

    summary = {v: {"stats": stats[v], "methods": {}} for v in views}
    per, ease_res = {}, {}
    keep_names = {EASE, WEIGHTED} | {f"feature model: {n}" for n in BLEND_WITH + [LIT]}
    for m, mat in score_matrices():
        if m in keep_names:
            kept[m] = mat
        for vname, (cols, H) in views.items():
            idx = np.searchsorted(dcols, cols)
            r = evaluate(mat[:, idx], S[:, idx], H)
            if m == EASE:
                ease_res[vname] = r
            s_ = means(r)
            for metric in ("recall", "hits", "auc"):
                s_[f"{metric}_vs_ease"] = bootstrap(r[metric] - ease_res[vname][metric])
            s_["buckets"] = bucket_hits(Task(vname, X.tocsr(), cols, S[:, idx], H), r).tolist()
            summary[vname]["methods"][m] = s_
            per[f"{vname}|{m}|hits"], per[f"{vname}|{m}|auc"] = r["hits"], r["auc"]
            h, a = s_["hits_vs_ease"], s_["auc_vs_ease"]
            log(f"{vname[:34]:<34} | {m:<70} hits@50 {s_['hits']:5.2f}  recall@50 {100*s_['recall']:5.2f}%  AUROC {s_['auc']:.3f}  "
                f"Δhits {h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]  ΔAUROC {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]")
    json.dump(summary, open(f"{OUT}/truthsets.json", "w"), indent=1)
    np.savez(f"{OUT}/truthsets_per_trait.npz", **per)


# ---- tables -----------------------------------------------------------------------------------------------------

def report():
    short = ["Time 2023", "Time 2023, new loci", "Time 2025", "Time 2025, new loci", "Locus, study-aware"]
    if os.path.exists(f"{OUT}/features.json"):
        summary = json.load(open(f"{OUT}/features.json"))
        methods = list(summary[ORDER[0]])

        def table(title, cell):
            print(f"\n{title}\n\n| Method | " + " | ".join(short) + " |\n|---|" + "---|" * len(short))
            for m in methods:
                print(f"| {m} | " + " | ".join(cell(summary[p][m]) for p in ORDER) + " |")
        table("hits@50 (recall@50)", lambda r: f"{r['hits']:.2f} ({100*r['recall']:.1f} %)")
        table("AUROC", lambda r: f"{r['auc']:.3f}")
        table("hits@50 minus unweighted EASE [95 % interval]", lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r["hits_vs_ease"]))
        table("hits@50 minus study-weighted EASE [95 % interval]", lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r["hits_vs_weighted"]))
        for p in ORDER:
            print(f"\nShare of hidden pairs in the top 50, by the hidden gene's number of visible traits: {p}\n")
            b0 = np.array(summary[p][EASE]["buckets"])
            print("| Method | " + " | ".join(f"{lab} ({int(n)} pairs)" for (_, _, lab), n in zip(BUCKETS, b0[:, 0])) + " |\n|---|" + "---|" * len(BUCKETS))
            for m in methods:
                b = np.array(summary[p][m]["buckets"])
                print(f"| {m} | " + " | ".join(f"{100*h/max(n,1):.1f} %" for n, h in b) + " |")
    if os.path.exists(f"{OUT}/truthsets.json"):
        ts = json.load(open(f"{OUT}/truthsets.json"))
        names = list(ts)
        print("\nTruth sets\n\n| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
        for k in next(iter(ts.values()))["stats"]:
            print(f"| {k} | " + " | ".join(f"{ts[n]['stats'][k]:.3g}" for n in names) + " |")
        for title, cell in (("hits@50 (recall@50)", lambda r: f"{r['hits']:.2f} ({100*r['recall']:.1f} %)"), ("AUROC", lambda r: f"{r['auc']:.3f}"),
                            ("hits@50 minus EASE [95 % interval]", lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r["hits_vs_ease"])),
                            ("AUROC minus EASE [95 % interval]", lambda r: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*r["auc_vs_ease"]))):
            print(f"\n{title}\n\n| Method | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
            for m in ts[names[0]]["methods"]:
                print(f"| {m} | " + " | ".join(cell(ts[n]["methods"][m]) for n in names) + " |")
        for n in names:
            b0 = np.array(ts[n]["methods"][EASE]["buckets"])
            print(f"\nShare of truth genes in the top 50, by the gene's number of GWAS traits: {n}\n")
            print("| Method | " + " | ".join(f"{lab} ({int(x)} genes)" for (_, _, lab), x in zip(BUCKETS, b0[:, 0])) + " |\n|---|" + "---|" * len(BUCKETS))
            for m in ts[n]["methods"]:
                print(f"| {m} | " + " | ".join(f"{100*h/max(x,1):.1f} %" for x, h in ts[n]["methods"][m]["buckets"]) + " |")


if __name__ == "__main__":
    {"tune": tune, "final": final, "truth": truth, "report": report}[sys.argv[1]]()
