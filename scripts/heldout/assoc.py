"""Gene-trait associations read straight from the GWAS Catalog file, with study and date.

The app's graph keeps only (gene, trait, score). The benchmark also needs the publication date (time split) and
the PubMed id (to hide everything one study reported about a gene), so it re-reads the raw file with the same
filters as BulkDatasetManager.build_full_graph: p <= 5e-8, MAPPED_GENE split on ", ", ";" and " - ".

Trait identity is the ontology term, not the MAPPED_TRAIT string: a row annotated with several terms
("Alzheimer disease, family history of Alzheimer's disease") counts for each of them, so a composite label is
no longer a separate trait that duplicates its components.
"""
import csv, io, math, os, zipfile
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from common import RAW

GWAS_ZIP = "gwas-catalog-associations_ontology-annotated-full.zip"


def classify(term_id: str) -> str:
    """Same prefixes as BulkDatasetManager._classify_gwas_trait, applied to one term."""
    if term_id.startswith(("MONDO", "Orphanet")):
        return "disease"
    if term_id.startswith("HP"):
        return "phenotype"
    if term_id.startswith("OBA"):
        return "measurement"
    if term_id.startswith("GO"):
        return "biological_process"
    return "trait"


@dataclass
class Associations:
    gene: np.ndarray        # row -> gene index (into node_list)
    trait: np.ndarray       # row -> trait index
    pmid: np.ndarray        # row -> study index
    date: np.ndarray        # row -> publication date as fractional year
    mlog: np.ndarray        # row -> -log10 of the study's best p-value for this gene and trait
    traits: list            # trait index -> ontology id
    labels: list            # trait index -> readable name
    categories: list        # trait index -> category
    n_genes: int

    def matrix(self, rows=None) -> csr_matrix:
        """Binary gene x trait matrix over the chosen rows (default: all)."""
        g, t = (self.gene, self.trait) if rows is None else (self.gene[rows], self.trait[rows])
        m = csr_matrix((np.ones(len(g)), (g, t)), shape=(self.n_genes, len(self.traits)))
        m.data[:] = 1.0
        return m

    def subset(self, rows) -> "Associations":
        """The same genes and traits, restricted to some rows."""
        import copy
        out = copy.copy(self)
        for name in ("gene", "trait", "pmid", "date", "mlog"):
            setattr(out, name, getattr(self, name)[rows])
        return out

    def split_by_strength(self, threshold: float = 5e-8) -> tuple["Associations", "Associations"]:
        """(genome-wide significant rows, sub-threshold rows), sharing one trait numbering."""
        strong = self.mlog >= -math.log10(threshold) - 1e-9
        return self.subset(strong), self.subset(~strong)


def load_associations(node_to_idx: dict, max_pvalue: float = 5e-8) -> Associations:
    """One row per unique (gene, trait, study), dated by the study's publication date.

    The catalog lists associations up to p = 1e-5. The default keeps the genome-wide significant ones, as the app
    does; pass max_pvalue=1e-5 and use split_by_strength() to also get the sub-threshold rows.
    """
    seen = {}
    labels, trait_ids, pmids = {}, {}, {}
    composite = {}
    with zipfile.ZipFile(os.path.join(RAW, GWAS_ZIP)) as zf:
        name = [n for n in zf.namelist() if n.endswith(".tsv")][0]
        for row in csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8"), delimiter="\t"):
            try:
                p = float(row["P-VALUE"])
            except ValueError:
                continue
            if p > max_pvalue or not row["MAPPED_GENE"]:
                continue
            terms = [u.rsplit("/", 1)[-1] for u in row["MAPPED_TRAIT_URI"].split(", ") if u]
            if not terms:
                continue
            names = row["MAPPED_TRAIT"].split(", ")
            if len(terms) == 1:
                labels[terms[0]] = row["MAPPED_TRAIT"]
            elif len(names) == len(terms):
                for term, nm in zip(terms, names):
                    composite.setdefault(term, nm)
            try:
                y, m, d = (int(x) for x in row["DATE"].split("-"))
                date = y + (m - 1) / 12 + (d - 1) / 365
            except ValueError:
                date = float("nan")
            genes = {g.strip() for g in row["MAPPED_GENE"].replace(" - ", ",").replace(";", ",").split(",") if g.strip()}
            pm = pmids.setdefault(row["PUBMEDID"], len(pmids))
            for g in genes:
                gi = node_to_idx.get(g)
                if gi is None:
                    continue
                for term in terms:
                    ti = trait_ids.setdefault(term, len(trait_ids))
                    key = (gi, ti, pm)
                    prev = seen.get(key)
                    mlog = -math.log10(max(p, 1e-300))
                    seen[key] = (date, mlog) if prev is None else (float(np.fmin(date, prev[0])), max(mlog, prev[1]))   # fmin: a valid date beats a missing one
    keys = np.array(list(seen.keys()), dtype=np.int64)
    traits = sorted(trait_ids, key=trait_ids.get)
    return Associations(
        gene=keys[:, 0], trait=keys[:, 1], pmid=keys[:, 2],
        date=np.array([v[0] for v in seen.values()]), mlog=np.array([v[1] for v in seen.values()]),
        traits=traits, labels=[labels.get(t) or composite.get(t) or t for t in traits],
        categories=[classify(t) for t in traits], n_genes=len(node_to_idx),
    )
