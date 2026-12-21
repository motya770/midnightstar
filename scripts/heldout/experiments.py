"""Candidate improvements over the unweighted EASE ranking, scored on the leakage-controlled protocols.

    python experiments.py tune-classical   # grids for the ridge and walk models, on the inner splits
    python experiments.py tune-deep        # grids for the autoencoder and the set transformer, on two inner splits
    python experiments.py final            # chosen settings on the real splits, blends, tables

    python experiments.py report           # markdown tables from the results

Every setting is chosen on an inner split (task.inner(): the same protocol applied once more to the visible
data), never on the hidden genes; README.md says which inner split each setting came from. Results go to
$MS_EVAL_DIR/data/experiments/. See newmodels.py for the models and README.md for the results.
"""
import itertools, json, os, pickle, sys, time
from dataclasses import dataclass

import numpy as np

from evalcore import *
from assoc import load_associations
from protocols import Loci, study_task, time_task
import methods as M
import newmodels as N

OUT = f"{DATA}/experiments"
log = lambda s: print(s, flush=True)


# ---- data and tasks -----------------------------------------------------------------------------------------------

@dataclass
class InputSet:
    """One set of visible data (`full`) and the protocols scored on it (`views`: same inputs, a subset of diseases)."""
    key: str
    family: str
    full: object
    views: dict

    def inner(self):
        return InputSet(self.key + " / inner", self.family, self.full.inner(), {k: v.inner() for k, v in self.views.items()})

    def columns(self, view):
        return np.searchsorted(self.full.dcols, self.views[view].dcols)

    def evaluate(self, view, scores, secondary=None):
        t, c = self.views[view], self.columns(view)
        return evaluate(scores[:, c], t.S, t.H, secondary=None if secondary is None else secondary[:, c], exclude=t.exclude)


def setup():
    """Graph, associations (genome-wide significant and sub-threshold), gene positions. Cached after the first call."""
    path = f"{OUT}/context.pkl"
    if not os.path.exists(path):
        os.makedirs(OUT, exist_ok=True)
        G, node_list, n2i, _ = load()
        strong, weak = load_associations(n2i, max_pvalue=1e-5).split_by_strength()
        loci = Loci(node_list, gene_positions(node_list))
        pickle.dump({"A": adjacency(G, node_list, n2i), "strong": strong, "weak": weak, "loci": loci,
                     "W": N.position_neighbours(loci)}, open(path, "wb"))
    return pickle.load(open(path, "rb"))


def input_sets(ctx, which=None):
    s, w, loci = ctx["strong"], ctx["weak"], ctx["loci"]
    makers = {}
    for cutoff in (2023.0, 2025.0):
        def make(cutoff=cutoff):
            full = time_task(s, loci, cutoff, weak=w)
            return InputSet(f"time {cutoff:g}", "time", full, {
                full.name: full, f"{full.name}, new loci only": time_task(s, loci, cutoff, new_loci_only=True, weak=w)})
        makers[f"time {cutoff:g}"] = make
    for seed in (0, 1, 2):
        def make(seed=seed):
            full = study_task(s, loci, seed, weak=w)
            return InputSet(f"study {seed}", "study", full, {full.name: full})
        makers[f"study {seed}"] = make
    return {k: m for k, m in makers.items() if which is None or k in which}


def attach(task, ctx):
    """Derived inputs a method may use: which genes lie within 250 kb, and their traits."""
    if not hasattr(task, "Xpos"):
        task.W, task.Xpos = ctx["W"], N.neighbour_traits(ctx["W"], task.X)
    return task


def means(res):
    return {m: float(res[m].mean()) for m in ("recall", "hits", "mrr", "auc")}


def key_of(*parts):
    import hashlib
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


# ---- classical candidates ---------------------------------------------------------------------------------------

def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


EASE, FLAG = "EASE over traits, unweighted (baseline)", "own sub-threshold hit first, then EASE"
def blocks(t, *extra, **kw):
    # looser tolerance than the shipped solver: going from 1e-3 to 1e-5 changed 0.1 of the top 50 genes per disease
    return N.ease_blocks(t, list(extra), tol=1e-5, **kw)


def ease_plus_neighbour(t, gamma):
    base = M.ease(t)
    return base + gamma * N.neighbour_best(t.W, base)


CLASSICAL = {   # name -> (function(task, **params), settings tried on the inner split)
    EASE: (lambda t: M.ease(t), [{}]),
    "EASE, ridge strength re-tuned": (lambda t, lam: M.ease(t, lam=lam), grid(lam=[30.0, 100.0, 300.0, 1000.0])),
    "EASE, weighted by p-value": (lambda t, floor, lam: blocks(t, base=N.strength_matrix(t.assoc, "pvalue", floor), lam=lam),
                                  grid(floor=[0.1, 0.3, 0.6], lam=[10.0, 30.0, 100.0, 300.0])),
    "EASE, weighted by number of studies": (lambda t, floor, lam: blocks(t, base=N.strength_matrix(t.assoc, "studies", floor), lam=lam),
                                            grid(floor=[0.1, 0.3, 0.6], lam=[10.0, 30.0, 100.0, 300.0])),
    "EASE + sub-threshold columns": (lambda t, lam, weak: blocks(t, t.Xweak * weak, lam=lam),
                                     grid(lam=[30.0, 100.0, 300.0, 1000.0], weak=[0.25, 0.5, 1.0, 2.0])),
    "EASE, weighted by p-value + sub-threshold columns": (
        lambda t, floor, lam, weak: blocks(t, t.Xweak * weak, base=N.strength_matrix(t.assoc, "pvalue", floor), lam=lam),
        grid(floor=[0.1, 0.3, 0.6], lam=[10.0, 30.0, 100.0], weak=[0.1, 0.25, 0.5, 1.0])),
    "EASE, weighted by number of studies + sub-threshold columns": (
        lambda t, floor, lam, weak: blocks(t, t.Xweak * weak, base=N.strength_matrix(t.assoc, "studies", floor), lam=lam),
        grid(floor=[0.3, 0.6], lam=[30.0, 100.0, 300.0], weak=[0.25, 0.5, 1.0])),
    "EASE + neighbours' traits": (lambda t, lam, pos: blocks(t, t.Xpos * pos, forbid_own=[0], lam=lam),
                                  grid(lam=[100.0, 300.0, 1000.0], pos=[0.1, 0.25, 0.5, 1.0])),
    "EASE + sub-threshold + neighbours' traits": (
        lambda t, lam, weak, pos: blocks(t, t.Xweak * weak, t.Xpos * pos, forbid_own=[1], lam=lam),
        grid(lam=[100.0, 300.0, 1000.0], weak=[0.5, 1.0], pos=[0.1, 0.25, 0.5])),
    "EASE + best neighbour's EASE score": (ease_plus_neighbour, grid(gamma=[0.1, 0.25, 0.5, 1.0])),
    "three-step walk (P3)": (lambda t: N.three_step_walk(t), [{}]),
    "three-step walk, normalisation tuned": (
        lambda t, gene_exp, trait_exp, seed_exp: N.three_step_walk(t, gene_exp, trait_exp, seed_exp),
        grid(gene_exp=[0.0, 0.25, 0.5, 1.0], trait_exp=[0.5, 0.75, 1.0, 1.5], seed_exp=[0.5, 1.0, 1.5])),
    "trait-profile cosine": (lambda t: M.trait_profile(t), [{}]),
    "item-kNN over traits": (lambda t: M.item_knn(t), [{}]),
}

# the neighbour-column solves are slow on the study-aware split (about 1.5 M extra entries), so it gets a smaller grid
STUDY_GRID = {"EASE + neighbours' traits": grid(lam=[300.0, 1000.0], pos=[0.1, 0.25, 0.5]),
              "EASE + sub-threshold + neighbours' traits": grid(lam=[300.0, 1000.0], weak=[0.5, 1.0], pos=[0.25])}
CLASSICAL_TUNED_ON = {"study 1": "study 0", "study 2": "study 0"}   # these reuse the settings chosen for split seed 0

_CUR = {}   # the input set a worker pool is working on (inherited by fork)


def _classical_worker(job):
    name, params = job
    t0 = time.time()
    scores = CLASSICAL[name][0](_CUR["set"].full, **params)
    if _CUR.get("save"):
        np.save(f"{OUT}/scores/{key_of(_CUR['set'].key, name, params)}.npy", scores.astype(np.float32))
    return name, params, {v: means(_CUR["set"].evaluate(v, scores)) for v in _CUR["set"].views}, time.time() - t0


def run_classical(iset, ctx, jobs, save=False, workers=int(os.environ.get("MS_WORKERS", "4"))):
    import multiprocessing as mp
    attach(iset.full, ctx)
    _CUR.update(set=iset, save=save)
    os.makedirs(f"{OUT}/scores", exist_ok=True)
    with mp.get_context("fork").Pool(workers) as pool:
        return list(pool.imap_unordered(_classical_worker, jobs))


def tune_classical():
    ctx = setup()
    path = f"{OUT}/tune_classical.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    for key, make in input_sets(ctx).items():
        if key in CLASSICAL_TUNED_ON:
            continue
        t0 = time.time()
        inner = make().inner()
        rows = done.setdefault(key, [])
        have = {(r["method"], json.dumps(r["params"], sort_keys=True)) for r in rows}
        settings = lambda name: STUDY_GRID.get(name, CLASSICAL[name][1]) if inner.family == "study" else CLASSICAL[name][1]
        jobs = [(name, p) for name in CLASSICAL for p in settings(name) if (name, json.dumps(p, sort_keys=True)) not in have]
        attach(inner.full, ctx)
        _CUR.update(set=inner, save=False)
        import multiprocessing as mp
        with mp.get_context("fork").Pool(4) as pool:
            for n, p, v, sec in pool.imap_unordered(_classical_worker, jobs):
                rows.append({"method": n, "params": p, "views": v, "seconds": round(sec, 1)})
                json.dump(done, open(path, "w"), indent=1)
        log(f"=== {inner.key}: {len(inner.full.dcols)} diseases, {int(inner.full.H.sum())} hidden, {len(jobs)} new settings, {time.time()-t0:.0f}s")
        for view in inner.views:
            log(f"  {view}")
            for name in CLASSICAL:
                best = max((r for r in rows if r["method"] == name), key=lambda r: (r["views"][view]["recall"], r["views"][view]["hits"]))
                log(f"    {name:<60} recall@50 {100*best['views'][view]['recall']:5.2f}%  hits@50 {best['views'][view]['hits']:5.2f}  {best['params']}")


def chosen_classical(tune, key, view, name):
    rows = [r for r in tune[CLASSICAL_TUNED_ON.get(key, key)] if r["method"] == name]
    return max(rows, key=lambda r: (r["views"][view]["recall"], r["views"][view]["hits"]))["params"]


# ---- deep candidates --------------------------------------------------------------------------------------------
#
# Each training run is its own process (`deep-job`), so several run side by side and a finished one is never redone.

DEEP = {   # name -> (function, epoch checkpoints, settings tried on the inner split)
    "denoising autoencoder (Mult-DAE)": (
        lambda t, **k: N.mult_dae(t, **k), [10, 20, 40, 70, 100],
        [dict(hidden=200, drop=0.5, loss="multinomial"), dict(hidden=600, drop=0.5, loss="multinomial"),
         dict(hidden=600, drop=0.8, loss="multinomial"), dict(hidden=600, drop=0.5, loss="bce"),
         dict(hidden=600, drop=0.5, loss="bce", lr=0.003)]),   # added: the logistic loss was still improving at 100 epochs
    "masked-trait set transformer": (
        lambda t, **k: N.set_transformer(t, **k), [10, 20, 40, 80],
        # first round: softmax loss at three mask rates and a small model, and one logistic-loss run; the logistic
        # loss was clearly better (9.8 % against 5-7 % recall@50 on the inner time split), so the second round varies it
        [dict(dim=128, layers=2, mask=0.3, loss="multinomial"), dict(dim=128, layers=2, mask=0.15, loss="multinomial"),
         dict(dim=128, layers=2, mask=0.5, loss="multinomial"), dict(dim=64, layers=1, mask=0.3, loss="multinomial"),
         dict(dim=128, layers=2, mask=0.3, loss="bce"), dict(dim=128, layers=2, mask=0.15, loss="bce"),
         dict(dim=128, layers=2, mask=0.5, loss="bce"), dict(dim=256, layers=2, mask=0.3, loss="bce"),
         dict(dim=128, layers=2, mask=0.3, loss="bce", dropout=0.3),
         dict(dim=128, layers=2, mask=0.5, loss="bce", lr=0.002)]),   # mask 0.5 was still improving at 80 epochs
}
TUNED_ON = {"time": "time 2023", "study": "study 0"}   # the deep grids are run on one inner split per family
STUDY_TOP = {"masked-trait set transformer": 2}


def deep_path(spec):
    return f"{OUT}/deep/{key_of(spec)}"


def deep_job(spec):
    """spec: {set, inner, model, params, seed, keep}; keep lists the 'epoch|readout' scores to store."""
    import torch
    torch.set_num_threads(int(os.environ.get("MS_THREADS", "1")))
    t0 = time.time()
    ctx = setup()
    iset = input_sets(ctx, [spec["set"]])[spec["set"]]()
    if spec["inner"]:
        iset = iset.inner()
    fn, epochs, _ = DEEP[spec["model"]]
    if spec.get("epochs"):
        epochs = spec["epochs"]
    out = fn(iset.full, epochs=epochs, seed=spec["seed"], **spec["params"])
    metrics = {f"{e}|{r}": {v: means(iset.evaluate(v, sc)) for v in iset.views} for (e, r), sc in out.items()}
    if spec.get("keep"):
        np.savez(deep_path(spec) + ".npz", **{k: out[(int(k.split("|")[0]), k.split("|")[1])].astype(np.float32) for k in spec["keep"]})
    json.dump({"spec": spec, "metrics": metrics, "seconds": round(time.time() - t0)}, open(deep_path(spec) + ".json", "w"))


def run_deep(specs, workers=4, threads=1):
    """Run the specs that have no result yet, `workers` at a time; return {key: result}."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(f"{OUT}/deep", exist_ok=True)

    def one(spec):
        if not os.path.exists(deep_path(spec) + ".json"):
            env = dict(os.environ, MS_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
            r = subprocess.run([sys.executable, "-u", __file__, "deep-job", json.dumps(spec)], env=env, capture_output=True, text=True)
            if r.returncode:
                log(f"FAILED {spec}\n{r.stderr[-2000:]}")
                return None
        res = json.load(open(deep_path(spec) + ".json"))
        log(f"  done {spec['set']}{' / inner' if spec['inner'] else ''} | {spec['model']} | {spec['params']} | seed {spec['seed']} | {res['seconds']}s")
        return res
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, specs))


def tune_spec(model, key, params):
    return {"set": key, "inner": True, "model": model, "params": params, "seed": 0}


def tune_deep(models=None):
    for model, (_, _, settings) in DEEP.items():
        if models and model not in models:
            continue
        log(f"=== {model}")
        if model in STUDY_TOP:   # every setting on the time split, then only the best few on the slower study-aware split
            stages = [[tune_spec(model, TUNED_ON["time"], p) for p in settings],
                      lambda: [tune_spec(model, TUNED_ON["study"], p) for p, _ in ranked_deep(model, "time", False)[:STUDY_TOP[model]]]]
        else:
            stages = [[tune_spec(model, key, p) for key in TUNED_ON.values() for p in settings]]
        for specs in stages:
            for res in run_deep(specs() if callable(specs) else specs, workers=4, threads=1):
                if res is None:
                    continue
                for view in next(iter(res["metrics"].values())):
                    line = "  ".join(f"{k}:{100*v[view]['recall']:.2f}" for k, v in res["metrics"].items())
                    log(f"    {res['spec']['set']} inner | {view} | {res['spec']['params']}\n       recall@50 by checkpoint: {line}")


def ranked_deep(model, family, view_kind):
    """(params, 'epoch|readout') of every setting tried on the family's inner split, best first."""
    found = []
    for p in DEEP[model][2]:
        path = deep_path(tune_spec(model, TUNED_ON[family], p)) + ".json"
        if not os.path.exists(path):
            continue
        metrics = json.load(open(path))["metrics"]
        view = [v for v in next(iter(metrics.values())) if v.endswith("new loci only") == view_kind][0]
        ck = max(metrics, key=lambda k: (metrics[k][view]["recall"], metrics[k][view]["hits"]))
        found.append((metrics[ck][view]["recall"], metrics[ck][view]["hits"], p, ck))
    return [(p, ck) for _, _, p, ck in sorted(found, key=lambda x: x[:2], reverse=True)]


def chosen_deep(model, family, view_kind):
    """Best (params, 'epoch|readout') on the family's tuned inner split, for full or new-loci-only views."""
    return ranked_deep(model, family, view_kind)[0]


# ---- final run --------------------------------------------------------------------------------------------------

DEEP_SEEDS = {"time 2023": [0, 1, 2], "time 2025": [0, 1, 2], "study 0": [0, 1]}   # training seeds per input set
DEEP_SETS = list(DEEP_SEEDS)                        # the deep models are trained on one study-aware split, not three
DEEP_FINAL = ["denoising autoencoder (Mult-DAE)", "masked-trait set transformer"]
DEEP_BLEND_SETS = ["time 2023"]                     # where the deep models are also trained on the inner split, for the blend
BLEND_CLASSICAL = [EASE, "EASE, weighted by p-value", "EASE, weighted by number of studies", "EASE + sub-threshold columns",
                   "three-step walk, normalisation tuned", "trait-profile cosine", "item-kNN over traits"]
BLEND_EXTRA = ["sub-threshold flag", "best neighbour's EASE score"]   # raw signals, computed in final()
BLEND_DEEP = ["denoising autoencoder (Mult-DAE)", "masked-trait set transformer"]
ORDER = ["time split 2023", "time split 2023, new loci only", "time split 2025", "time split 2025, new loci only",
         "locus split, study-aware"]


def final_deep_specs(key, family, views):
    """Training runs needed for one input set: the chosen settings on the real split (all seeds) and on its inner split."""
    specs, pick = [], {}
    for model in DEEP_FINAL if key in DEEP_SETS else []:
        # one setting per model and family (the best on the full view), so that the new-loci variant needs no extra
        # training runs; the checkpoint and the readout are still chosen per view
        params = chosen_deep(model, family, False)[0]
        chosen = {v: next(pc for pc in ranked_deep(model, family, v.endswith("new loci only")) if pc[0] == params) for v in views}
        for v, (params, ck) in chosen.items():
            pick[(model, v)] = (params, ck)
        for params in {json.dumps(p, sort_keys=True) for p, _ in chosen.values()}:
            keep = sorted({ck for p, ck in chosen.values() if json.dumps(p, sort_keys=True) == params})
            epochs = sorted({int(k.split("|")[0]) for k in keep})
            for inner, seeds in ((False, DEEP_SEEDS[key]), (True, [0] if key in DEEP_BLEND_SETS else [])):
                specs += [{"set": key, "inner": inner, "model": model, "params": json.loads(params), "seed": sd,
                           "keep": keep, "epochs": epochs} for sd in seeds]
    return specs, pick


def deep_scores(key, inner, model, pick, view, seed):
    params, ck = pick[(model, view)]
    for spec in final_deep_specs.cache[key]:
        if (spec["inner"], spec["model"], spec["params"], spec["seed"]) == (inner, model, params, seed) and ck in spec["keep"]:
            return np.load(deep_path(spec) + ".npz")[ck]
    raise KeyError((key, inner, model, view, seed))


def zscore(M_):
    return (M_ - M_.mean(0)) / np.maximum(M_.std(0), 1e-12)


def bootstrap(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return [float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def final(stage="all"):
    """stage: 'deep' only trains the deep models, 'classical' scores without them, 'all' does everything."""
    if stage == "classical":
        DEEP_SETS.clear()
    ctx = setup()
    tune = json.load(open(f"{OUT}/tune_classical.json"))
    sets = {k: make() for k, make in input_sets(ctx).items()}
    final_deep_specs.cache, picks = {}, {}
    for key, iset in sets.items():
        final_deep_specs.cache[key], picks[key] = final_deep_specs(key, iset.family, list(iset.views))
        for (model, v), (params, ck) in picks[key].items():
            log(f"chosen | {v} | {model} | {params} | checkpoint {ck}")
    if stage in ("all", "deep"):
        run_deep([sp for specs in final_deep_specs.cache.values() for sp in specs], workers=4, threads=1)
        if stage == "deep":
            return

    runs = {}     # protocol -> list (one per input set) of {method: per-disease results}
    for key, iset in sets.items():
        t0 = time.time()
        inner = iset.inner()
        chosen = {(name, v): chosen_classical(tune, key, v, name) for name in CLASSICAL for v in iset.views}
        for (name, v), p in chosen.items():
            if p:
                log(f"chosen | {key} | {v} | {name} | {p}")
        jobs = [(n, json.loads(p)) for n, p in {(n, json.dumps(p, sort_keys=True)) for (n, _), p in chosen.items()}]
        for which in (iset, inner):   # the inner split only needs the scores the blends are fitted on
            todo = [j for j in jobs if not os.path.exists(f"{OUT}/scores/{key_of(which.key, *j)}.npy")
                    and (which is iset or j[0] in BLEND_CLASSICAL)]
            run_classical(which, ctx, todo, save=True)
        load_ = lambda which, name, v: np.load(f"{OUT}/scores/{key_of(which.key, name, chosen[(name, v)])}.npy")

        for v, task in iset.views.items():
            cols, icols = iset.columns(v), inner.columns(v)
            sc = {name: load_(iset, name, v) for name in CLASSICAL}
            isc = {name: load_(inner, name, v) for name in BLEND_CLASSICAL}
            res = {name: iset.evaluate(v, m) for name, m in sc.items()}
            flag, iflag = (np.asarray(t.Xweak[:, t.dcols].todense()) for t in (iset.full, inner.full))
            res[FLAG] = iset.evaluate(v, flag, secondary=sc[EASE])
            seeds = {}
            for model in DEEP_FINAL if key in DEEP_SETS else []:
                per_seed = [deep_scores(key, False, model, picks[key], v, sd) for sd in DEEP_SEEDS[key]]
                seeds[model] = [iset.evaluate(v, m) for m in per_seed]
                res[model] = {m: np.mean([r[m] for r in seeds[model]], axis=0) for m in ("recall", "hits", "mrr", "auc")}
                res[model]["seed_means"] = [means(r) for r in seeds[model]]
                res[f"{model}, seeds averaged into one ranking"] = iset.evaluate(v, np.mean([zscore(m) for m in per_seed], axis=0))
                if model in BLEND_DEEP and key in DEEP_BLEND_SETS:
                    sc[model], isc[model] = per_seed[0], deep_scores(key, True, model, picks[key], v, 0)
            sc["sub-threshold flag"], isc["sub-threshold flag"] = flag, iflag
            sc[BLEND_EXTRA[1]], isc[BLEND_EXTRA[1]] = N.neighbour_best(ctx["W"], sc[EASE]), N.neighbour_best(ctx["W"], isc[EASE])
            itask = inner.views[v]
            for label, names in (("blend of the classical scores", BLEND_CLASSICAL + BLEND_EXTRA),
                                 ("blend of the classical and deep scores", BLEND_CLASSICAL + BLEND_EXTRA + BLEND_DEEP)):
                if any(k not in sc for k in names):
                    continue
                Fi, fnames = M.features(itask, ctx["A"], {k: isc[k][:, icols] for k in names})
                Fo, _ = M.features(task, ctx["A"], {k: sc[k][:, cols] for k in names})
                rows = M.training_rows(itask, Fi)
                for kind in ("logistic", "gbm"):
                    model = M.fit_combiner(kind, *rows)
                    res[f"{label} ({'logistic' if kind == 'logistic' else 'boosted trees'})"] = evaluate(
                        M.apply_combiner(model, Fo), task.S, task.H, exclude=task.exclude)
                    if kind == "logistic":
                        log(f"    {v} | {label} weights: " + ", ".join(f"{n}={w:+.2f}" for n, w in zip(fnames, model.coef_[0])))
            runs.setdefault(v, []).append(res)
        log(f"  {key}: scored ({time.time()-t0:.0f}s)")

    summary, per_disease = {}, {}
    for pname in ORDER:
        summary[pname] = {}
        log(f"\n=== {pname}: {[len(r[EASE]['recall']) for r in runs[pname]]} diseases")
        for method in max(runs[pname], key=len):
            have = [r for r in runs[pname] if method in r]      # the deep models are not run on every split
            cat = {m: np.concatenate([r[method][m] for r in have]) for m in ("recall", "hits")}
            row = {m: [float(r[method][m].mean()) for r in have] for m in ("recall", "hits", "mrr", "auc")}
            s_ = {m: {"mean": float(np.mean(v)), "sd_over_splits": float(np.std(v)), "runs": v} for m, v in row.items()}
            s_["splits"] = len(have)
            s_["ease_on_same_splits"] = {m: float(np.mean([r[EASE][m].mean() for r in have])) for m in ("recall", "hits")}
            # the split seeds score the same diseases, so a disease is resampled with all of its splits
            for m in ("recall", "hits"):
                s_[f"{m}_vs_ease"] = bootstrap(np.mean([r[method][m] - r[EASE][m] for r in have], axis=0))
            if "seed_means" in have[0][method]:   # spread over training seeds, within a split
                s_["sd_over_model_seeds"] = {m: float(np.mean([np.std([x[m] for x in r[method]["seed_means"]]) for r in have]))
                                             for m in ("recall", "hits")}
                s_["model_seed_runs"] = [r[method]["seed_means"] for r in have]
            summary[pname][method] = s_
            for m in ("recall", "hits"):
                per_disease[f"{pname}|{method}|{m}"] = cat[m]
            d, h = s_["recall_vs_ease"], s_["hits_vs_ease"]
            extra = f"  seed sd {s_['sd_over_model_seeds']['hits']:.2f}" if "sd_over_model_seeds" in s_ else ""
            extra += f"  [{len(have)} of {len(runs[pname])} splits]" if len(have) < len(runs[pname]) else ""
            log(f"{method:<62} hits@50 {s_['hits']['mean']:5.2f}  recall@50 {100*s_['recall']['mean']:5.2f}%  MRR {s_['mrr']['mean']:.3f}  "
                f"AUROC {s_['auc']['mean']:.3f}  Δhits {h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]  Δrecall {100*d[0]:+.2f} [{100*d[1]:+.2f}, {100*d[2]:+.2f}]{extra}")
    name = "experiments_classical" if stage == "classical" else "experiments"
    json.dump(summary, open(f"{OUT}/{name}.json", "w"), indent=1)
    np.savez(f"{OUT}/{name}_per_disease.npz", **per_disease)


def report(name="experiments"):
    """Markdown tables for README.md from experiments.json."""
    summary = json.load(open(f"{OUT}/{name}.json"))
    short = ["Time 2023", "Time 2023, new loci", "Time 2025", "Time 2025, new loci", "Locus, study-aware"]
    methods = list(summary[ORDER[0]]) + [m for p in ORDER[1:] for m in summary[p] if m not in summary[ORDER[0]]]

    def table(title, cell):
        print(f"\n{title}\n\n| Method | " + " | ".join(short) + " |\n|---|" + "---|" * len(short))
        for method in methods:
            cells = []
            for p in ORDER:
                r = summary[p].get(method)
                partial = r is not None and "study" in p and r["splits"] < 3     # scored on one split seed only
                cells.append("–" if r is None else cell(r) + ("*" if partial else ""))
            print(f"| {method} | " + " | ".join(cells) + " |")

    table("hits@50 (recall@50)", lambda r: f"{r['hits']['mean']:.2f} ({100*r['recall']['mean']:.1f} %)")
    table("hits@50 minus unweighted EASE [95 % interval]", lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r["hits_vs_ease"]))
    table("recall@50 minus unweighted EASE, points [95 % interval]",
          lambda r: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in r["recall_vs_ease"])))
    print("\nSpread over training seeds (sd of hits@50), and unweighted EASE on the same split:")
    for method in methods:
        for p in ORDER:
            r = summary[p].get(method)
            if r and "sd_over_model_seeds" in r:
                seeds = ", ".join(f"{x['hits']:.2f}" for x in r["model_seed_runs"][0])
                print(f"  {method} | {p}: seeds {seeds} (sd {r['sd_over_model_seeds']['hits']:.2f}); EASE {r['ease_on_same_splits']['hits']:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "deep-job":
        deep_job(json.loads(sys.argv[2]))
    else:
        {"tune-classical": tune_classical, "tune-deep": lambda: tune_deep(sys.argv[2:]),
         "final": lambda: final(*sys.argv[2:]), "report": lambda: report(*sys.argv[2:])}[sys.argv[1]]()
