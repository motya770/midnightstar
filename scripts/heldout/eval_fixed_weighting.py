"""One fixed study-count weighting for the app: does the gain over binary EASE survive without per-split tuning?

experiments.py tuned (floor, lambda) separately on every split's inner split. The app can have one setting, so
this script (1) checks that the weights are built from visible rows only, (2) picks the setting with the best
mean recall@50 over all inner splits in tune_classical.json, and (3) scores that one setting on every protocol
against the shipped binary EASE, with the solver the app ships.

    MS_EVAL_DIR=... python eval_fixed_weighting.py
"""
import json

import numpy as np

from experiments import OUT, bootstrap, input_sets, log, setup
from src.utils.discovery import EASE_LAMBDA, ease_weights
import newmodels as N

WEIGHTED = "EASE, weighted by number of studies"


def pooled_choice():
    """(floor, lam) with the highest inner-split recall@50, averaged over every tuned view."""
    tune, pooled = json.load(open(f"{OUT}/tune_classical.json")), {}
    for rows in tune.values():
        for r in rows:
            if r["method"] == WEIGHTED:
                pooled.setdefault((r["params"]["floor"], r["params"]["lam"]), []).extend(v["recall"] for v in r["views"].values())
    table = sorted(((float(np.mean(v)), k) for k, v in pooled.items()), reverse=True)
    for mean, k in table:
        log(f"  inner recall@50 {mean:.4f}  floor={k[0]} lam={k[1]}")
    return table[0][1]


def check_visible_only(task, W):
    """The weighted matrix must have exactly the cells of task.X; a weight above the floor needs 2+ visible studies."""
    A, B = task.X.copy(), W.copy()
    A.data[:] = 1; B.data[:] = 1
    assert (A != B).nnz == 0, f"{task.name}: weights were built from rows that are not in the visible matrix"
    a = task.assoc
    pairs = len(set(zip(a.gene.tolist(), a.trait.tolist())))
    assert pairs == task.X.nnz, f"{task.name}: task.assoc is not the row set behind task.X"


def main():
    floor, lam = pooled_choice()
    log(f"chosen: floor={floor} lam={lam}")
    ctx, runs = setup(), {}
    for key, make in input_sets(ctx).items():
        iset = make()
        t = iset.full
        W = N.strength_matrix(t.assoc, "studies", floor)
        check_visible_only(t, W)
        scores = {"binary": np.asarray(t.X @ ease_weights(t.X, t.dcols, lam=EASE_LAMBDA)),
                  "weighted": np.asarray(W @ ease_weights(W, t.dcols, lam=lam))}
        for view in iset.views:
            runs.setdefault(view, []).append({k: iset.evaluate(view, s) for k, s in scores.items()})
        log(f"  {key}: scored, weights use visible rows only")
    out = {"floor": floor, "lam": lam, "protocols": {}}
    for view, rs in runs.items():
        row = {"splits": len(rs), "diseases": int(len(rs[0]["binary"]["hits"]))}
        for m in ("hits", "recall", "mrr", "auc"):
            row[m] = {k: float(np.mean([r[k][m].mean() for r in rs])) for k in ("binary", "weighted")}
        for m in ("hits", "recall"):   # a disease is resampled together with all of its split seeds
            row[f"{m}_diff"] = bootstrap(np.mean([r["weighted"][m] - r["binary"][m] for r in rs], axis=0))
        out["protocols"][view] = row
        d, r = row["hits_diff"], row["recall_diff"]
        log(f"{view:34s} hits@50 {row['hits']['binary']:.2f} -> {row['hits']['weighted']:.2f}  "
            f"diff {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]   recall@50 {100*row['recall']['binary']:.1f}% -> "
            f"{100*row['recall']['weighted']:.1f}%  diff {100*r[0]:+.1f} [{100*r[1]:+.1f}, {100*r[2]:+.1f}]")
    json.dump(out, open(f"{OUT}/fixed_weighting.json", "w"), indent=1)


if __name__ == "__main__":
    main()
