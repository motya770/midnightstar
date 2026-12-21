# tests/utils/test_heldout_protocols.py
"""The held-out protocols of scripts/heldout: which genes compete and which count as positives."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "heldout"))
from assoc import Associations  # noqa: E402
from protocols import Loci, time_task  # noqa: E402

GENES = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
POSITIONS = {"G0": ("1", 1_000_000), "G1": ("1", 1_500_000),      # one locus
             "G2": ("1", 5_000_000), "G3": ("1", 5_400_000),      # another
             "G4": ("1", 20_000_000), "G5": ("1", 30_000_000), "G6": ("2", 1_000_000)}
NAN = float("nan")


def associations(rows):
    """rows: (gene, date); every row is one study of the single disease trait."""
    gene, date = zip(*rows)
    return Associations(gene=np.array([GENES.index(g) for g in gene]), trait=np.zeros(len(rows), dtype=np.int64),
                        pmid=np.arange(len(rows)), date=np.array(date, dtype=float), mlog=np.full(len(rows), 9.0),
                        traits=["MONDO_1"], labels=["a disease"], categories=["disease"], n_genes=len(GENES))


def task(rows, **kw):
    return time_task(associations(rows), Loci(GENES, POSITIONS), 2023.0, min_genes=1, min_new=1, **kw)


BEFORE = [("G0", 2020.0), ("G2", 2021.0)]


def test_time_split_scores_pairs_first_reported_after_the_cutoff():
    t = task(BEFORE + [("G1", 2024.0), ("G4", 2024.5), ("G0", 2025.0)])
    assert t.S[:, 0].tolist() == [1, 0, 1, 0, 0, 0, 0]
    assert t.H[:, 0].tolist() == [0, 1, 0, 0, 1, 0, 0]      # G0 again in 2025 is not new
    assert t.exclude is None


def test_new_loci_candidates_are_decided_by_the_inputs_alone():
    t = task(BEFORE + [("G1", 2024.0), ("G4", 2024.5)], new_loci_only=True)
    # G1 and G3 lie within 1 Mb of a seed: neither competes, whether it is reported later (G1) or not (G3)
    assert t.exclude[:, 0].tolist() == [True, True, True, True, False, False, False]
    assert t.H[:, 0].tolist() == [0, 0, 0, 0, 1, 0, 0]
    # the same inputs with different later reports give the same candidates
    other = task(BEFORE + [("G3", 2024.0), ("G4", 2024.5), ("G6", 2025.0)], new_loci_only=True)
    assert np.array_equal(other.exclude, t.exclude)
    assert other.H[:, 0].tolist() == [0, 0, 0, 0, 1, 0, 1]


def test_undated_reports_are_neither_inputs_nor_positives_nor_candidates():
    t = task(BEFORE + [("G4", 2024.5), ("G5", NAN), ("G0", NAN), ("G6", NAN), ("G6", 2024.0)])
    assert t.S[:, 0].tolist() == [1, 0, 1, 0, 0, 0, 0]
    assert t.H[:, 0].tolist() == [0, 0, 0, 0, 1, 0, 0]      # G5 has no date; G6 may have been known before the cutoff
    assert t.exclude[:, 0].tolist() == [False, False, False, False, False, True, True]
    assert t.X.nnz == 2 and len(t.assoc.gene) == 2          # the inputs hold the dated rows before the cutoff only
