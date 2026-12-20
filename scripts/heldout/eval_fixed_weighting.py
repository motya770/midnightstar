"""One fixed study-count weighting for the app: does the gain over unweighted EASE survive without per-split tuning?

experiments.py tuned (floor, lambda) separately on every split's inner split. The app can have one setting, so
this script

1. picks it on ONE inner split, the earliest in time: inputs before 2021, positives first reported in 2021-2022
   (the inner split of the 2023 time split, all candidates). Nothing reported from 2023 on enters the choice,
   so the positives of both time splits are untouched by it. The other inner splits are printed for comparison
   but do not vote: the inner split of the 2025 time split validates on 2023-2024 pairs, which are the 2023
   split's test positives, and the study-aware inner split is cut from the whole catalogue.
2. checks that the choice is what the app ships (STUDY_WEIGHT_FLOOR, EASE_LAMBDA_WEIGHTED in
   src/utils/discovery.py) and that the weights are built from visible rows only,
3. scores that setting on every protocol against unweighted EASE, with the solver the app ships, in two orders:
   by the raw score with random ties, and in the app's order (score rounded to six decimals, STRING enrichment
   decides ties).

The study-aware protocol hides pairs from all years, so its hidden pairs overlap the 2021-2022 pairs the choice
was validated on. For that protocol the per-split tuned row of experiments.py is the clean comparison.

    MS_EVAL_DIR=... python eval_fixed_weighting.py
"""
import json

import numpy as np

from experiments import OUT, bootstrap, input_sets, log, setup
from src.utils.discovery import EASE_LAMBDA, EASE_LAMBDA_WEIGHTED, STUDY_WEIGHT_FLOOR
import methods as M
import newmodels as N

WEIGHTED = "EASE, weighted by number of studies"
SELECT_ON = ("time 2023", "time split 2023")     # (input set whose inner split is used, view): inputs < 2021, positives 2021-2022


def choice():
    """(floor, lam) with the highest recall@50 on the selection split; the other inner splits are only printed."""
    tune = json.load(open(f"{OUT}/tune_classical.json"))
    best, table = {}, {}
    for key, rows in tune.items():
        for r in rows:
            if r["method"] == WEIGHTED:
                for view, m in r["views"].items():
                    table.setdefault((key, view), []).append(((m["recall"], m["hits"]), (r["params"]["floor"], r["params"]["lam"])))
    for (key, view), cells in table.items():
        cells.sort(reverse=True)
        best[(key, view)] = cells[0][1]
        fixed = next(m for m, p in cells if p == (STUDY_WEIGHT_FLOOR, EASE_LAMBDA_WEIGHTED))
        log(f"  inner split of {key} | {view:32s} best floor={cells[0][1][0]} lam={cells[0][1][1]} recall@50 {cells[0][0][0]:.4f}; "
            f"second {cells[1][1]} {cells[1][0][0]:.4f}; shipped setting {fixed[0]:.4f} (rank {[p for _, p in cells].index((STUDY_WEIGHT_FLOOR, EASE_LAMBDA_WEIGHTED)) + 1} of {len(cells)})"
            + ("   <- decides" if (key, view) == SELECT_ON else ""))
    return best[SELECT_ON], {f"{k} | {v}": list(p) for (k, v), p in best.items()}


def check_visible_only(task, W):
    """The weighted matrix must have exactly the cells of task.X, and task.assoc must be the rows behind task.X."""
    A, B = task.X.copy(), W.copy()
    A.data[:] = 1; B.data[:] = 1
    assert (A != B).nnz == 0, f"{task.name}: weights were built from rows that are not in the visible matrix"
    a = task.assoc
    pairs = len(set(zip(a.gene.tolist(), a.trait.tolist())))
    assert pairs == task.X.nnz, f"{task.name}: task.assoc is not the row set behind task.X"


def main():
    (floor, lam), per_view = choice()
    shipped = (STUDY_WEIGHT_FLOOR, EASE_LAMBDA_WEIGHTED)
    log(f"chosen on the inner split of {SELECT_ON[0]} ({SELECT_ON[1]}): floor={floor} lam={lam}; the app ships floor={shipped[0]} lam={shipped[1]}"
        + ("" if (floor, lam) == shipped else "   *** THE APP'S CONSTANTS DIFFER FROM THE CHOICE ***"))
    ctx, runs = setup(), {}
    for key, make in input_sets(ctx).items():
        iset = make()
        t = iset.full
        W = M.study_matrix(t)                                         # the app's weighting, from its own constants
        check_visible_only(t, W)
        assert abs(W - N.strength_matrix(t.assoc, "studies", STUDY_WEIGHT_FLOOR)).max() < 1e-12   # = the tuned method's matrix
        enrichment = M.string_enrichment(t, ctx["A"])
        scores = {"binary": M.ease(t, lam=EASE_LAMBDA), "weighted": M.ease_shipped(t)}
        if (floor, lam) != shipped:
            Wc = N.strength_matrix(t.assoc, "studies", floor)
            from src.utils.discovery import ease_weights
            scores["chosen"] = np.asarray(Wc @ ease_weights(Wc, t.dcols, lam=lam))
        for view in iset.views:
            res = {k: iset.evaluate(view, s) for k, s in scores.items()}
            res.update({f"{k}, app order": iset.evaluate(view, M.app_order(s), secondary=enrichment) for k, s in scores.items()})
            runs.setdefault(view, []).append(res)
        log(f"  {key}: scored, weights use visible rows only")
    out = {"floor": floor, "lam": lam, "selected_on": list(SELECT_ON), "best_per_inner_view": per_view,
           "shipped": {"floor": shipped[0], "lam": shipped[1]}, "protocols": {}}
    for view, rs in runs.items():
        row = {"splits": len(rs), "diseases": int(len(rs[0]["binary"]["hits"]))}
        for m in ("hits", "recall", "mrr", "auc"):
            row[m] = {k: float(np.mean([r[k][m].mean() for r in rs])) for k in rs[0]}
        for m in ("hits", "recall"):   # a disease is resampled together with all of its split seeds
            row[f"{m}_diff"] = bootstrap(np.mean([r["weighted"][m] - r["binary"][m] for r in rs], axis=0))
            row[f"{m}_diff_app_order"] = bootstrap(np.mean([r["weighted, app order"][m] - r["binary, app order"][m] for r in rs], axis=0))
        out["protocols"][view] = row
        d, a = row["hits_diff"], row["hits_diff_app_order"]
        log(f"{view:34s} hits@50 {row['hits']['binary']:.2f} -> {row['hits']['weighted']:.2f}  diff {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]   "
            f"app order {row['hits']['binary, app order']:.2f} -> {row['hits']['weighted, app order']:.2f}  diff {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]   "
            f"recall@50 {100*row['recall']['binary']:.1f}% -> {100*row['recall']['weighted']:.1f}%")
    json.dump(out, open(f"{OUT}/fixed_weighting.json", "w"), indent=1)


if __name__ == "__main__":
    main()
