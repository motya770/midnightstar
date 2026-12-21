"""Open Targets locus-to-gene (L2G) assignments as gene-trait labels.

The app's labels are GWAS Catalog mapped genes: the gene a lead variant sits in, or the two genes on either side
of it. Open Targets instead fine-maps each association into a credible set and scores every nearby gene with a
trained locus-to-gene model (distance, coding consequence, molecular-QTL colocalisation, ...). This module reads
those scores into the benchmark's gene and trait numbering.

Download once (about 660 MB) into $MS_EVAL_DIR/raw/opentargets_26.12_l2g/ from
https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/<name>/<part>.parquet, saved as
<name>_<part>.parquet:  evidence_gwas_credible_sets (1 part), credible_set (1 part), study (2 parts).
`target.parquet` from truthsets.py's folder gives the Ensembl id -> symbol map.

One row = one (credible set, gene) pair with an L2G score of at least 0.05 (lower scores are not published as
evidence). A trait matches when the study's disease id is the catalogue's ontology term itself; rows for terms
the catalogue does not use, and for genes outside the network, are dropped and counted.
"""
import csv, io, os, zipfile
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from common import DATA, RAW
from features import OT

OTL = os.path.join(RAW, "opentargets_26.12_l2g")
CACHE = os.path.join(DATA, "experiments", "l2g")
GWAS_ZIP = "gwas-catalog-associations_ontology-annotated-full.zip"
CONFIDENT = 0.5          # Open Targets' own cut for a confident assignment; fixed, never tuned


def _year(s):
    try:
        y, m, d = (int(x) for x in s.split("-"))
        return y + (m - 1) / 12 + (d - 1) / 365
    except (ValueError, AttributeError):
        return float("nan")


@dataclass
class L2G:
    gene: np.ndarray        # row -> gene index (into node_list)
    trait: np.ndarray       # row -> trait index (the benchmark's numbering)
    locus: np.ndarray       # row -> credible-set index
    paper: np.ndarray       # row -> publication index (into `papers`)
    date: np.ndarray        # row -> publication date as fractional year, NaN when Open Targets has none
    score: np.ndarray       # row -> L2G score, 0.05 .. 1
    top: np.ndarray         # row -> True when no gene of the credible set scores higher (genes outside the network count)
    catalog: np.ndarray     # row -> True when the study is a GWAS Catalog study (project GCST), False for biobank releases
    shared: np.ndarray      # row -> True when the catalogue file used by the benchmark has the same publication
    chrom: np.ndarray       # row -> chromosome of the credible set's lead variant
    pos: np.ndarray         # row -> its position (GRCh38)
    papers: list            # publication index -> PubMed id (or study id when there is none)
    n_genes: int
    n_traits: int
    stats: dict             # what was read and what was dropped

    def subset(self, rows) -> "L2G":
        import copy
        out = copy.copy(self)
        for name in ("gene", "trait", "locus", "paper", "date", "score", "top", "catalog", "shared", "chrom", "pos"):
            setattr(out, name, getattr(self, name)[rows])
        return out

    def matrix(self, rows=None, value="binary") -> csr_matrix:
        """Gene x trait matrix over the chosen rows: 1 ("binary"), the best score ("score") or the number of
        publications ("papers") of each pair."""
        r = self if rows is None else self.subset(rows)
        shape = (self.n_genes, self.n_traits)
        if value == "papers":
            key = np.unique((r.gene * self.n_traits + r.trait) * len(self.papers) + r.paper) // len(self.papers)
            m = csr_matrix((np.ones(len(key)), (key // self.n_traits, key % self.n_traits)), shape=shape)
            m.sum_duplicates()
            return m
        if value == "score":
            order = np.argsort(r.score, kind="stable")           # the last write wins: keep the best score per pair
            dense_key = r.gene[order].astype(np.int64) * self.n_traits + r.trait[order]
            _, last = np.unique(dense_key[::-1], return_index=True)
            pick = order[::-1][last]
            return csr_matrix((r.score[pick], (r.gene[pick], r.trait[pick])), shape=shape)
        m = csr_matrix((np.ones(len(r.gene)), (r.gene, r.trait)), shape=shape)
        m.data[:] = 1.0
        return m


def catalog_rows(node_to_idx, max_pvalue=5e-8):
    """The catalogue's own mapped-gene rows, with the PubMed id kept as text: {(gene, term, pmid)} and {pmid: date}.

    Same filters and gene splitting as assoc.load_associations (which numbers the publications instead).
    """
    rows, dates = set(), {}
    with zipfile.ZipFile(os.path.join(RAW, GWAS_ZIP)) as zf:
        name = [n for n in zf.namelist() if n.endswith(".tsv")][0]
        for row in csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8"), delimiter="\t"):
            dates[row["PUBMEDID"]] = np.fmin(dates.get(row["PUBMEDID"], np.nan), _year(row["DATE"]))
            try:
                p = float(row["P-VALUE"])
            except ValueError:
                continue
            if p > max_pvalue or not row["MAPPED_GENE"]:
                continue
            terms = [u.rsplit("/", 1)[-1] for u in row["MAPPED_TRAIT_URI"].split(", ") if u]
            genes = {g.strip() for g in row["MAPPED_GENE"].replace(" - ", ",").replace(";", ",").split(",") if g.strip()}
            for g in genes:
                if g in node_to_idx:
                    for term in terms:
                        rows.add((node_to_idx[g], term, row["PUBMEDID"]))
    return rows, dates


def load_l2g(node_to_idx, traits, catalog_pmids=frozenset(), refresh=False) -> L2G:
    """Every published (credible set, gene) L2G score for GWAS studies of the benchmark's traits."""
    import pandas as pd
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, "rows.npz")
    if os.path.exists(cache) and not refresh:
        z = np.load(cache, allow_pickle=False)
        if int(z["n_genes"]) == len(node_to_idx) and int(z["n_traits"]) == len(traits):
            import json
            return L2G(**{k: z[k] for k in ("gene", "trait", "locus", "paper", "date", "score", "top", "catalog", "shared", "chrom", "pos")},
                       papers=z["papers"].tolist(), n_genes=len(node_to_idx), n_traits=len(traits), stats=json.loads(str(z["stats"])))
    ev = pd.read_parquet(os.path.join(OTL, "evidence_gwas_credible_sets_00000000.parquet"),
                         columns=["targetId", "diseaseId", "resourceScore", "studyLocusId", "literature", "publicationDate"])
    cs = pd.read_parquet(os.path.join(OTL, "credible_set_00000000.parquet"),
                         columns=["id", "studyId", "studyType", "leadVariantId"])
    cs = cs[cs.studyType.astype(str) == "gwas"]
    st = pd.concat(pd.read_parquet(os.path.join(OTL, f"study_0000000{i}.parquet"), columns=["studyId", "projectId", "studyType"])
                   for i in (0, 1))
    st = st[st.studyType == "gwas"]
    stats = {"evidence_rows": len(ev), "credible_sets_with_evidence": int(ev.studyLocusId.nunique()),
             "diseases_with_evidence": int(ev.diseaseId.nunique())}
    ev = ev.merge(cs[["id", "studyId", "leadVariantId"]], left_on="studyLocusId", right_on="id", how="left")
    ev = ev.merge(st[["studyId", "projectId"]], on="studyId", how="left")
    stats["rows_without_credible_set_or_study"] = int(ev.projectId.isna().sum())
    ev = ev[ev.projectId.notna()]
    stats["rows_by_project"] = {k: int(v) for k, v in ev.projectId.value_counts().items()}
    ev["top"] = ev.resourceScore >= ev.groupby("studyLocusId").resourceScore.transform("max") - 1e-12
    target = pd.read_parquet(os.path.join(OT, "target.parquet"), columns=["id", "approvedSymbol"])
    gene_of = {ens: node_to_idx[sym] for ens, sym in target.itertuples(index=False) if sym in node_to_idx}
    trait_of = {t: i for i, t in enumerate(traits)}
    ev["gene"] = ev.targetId.map(gene_of)
    ev["trait"] = ev.diseaseId.map(trait_of)
    stats["rows_gene_outside_network"] = int(ev.gene.isna().sum())
    stats["rows_trait_not_in_catalogue"] = int(ev.trait.isna().sum())
    stats["traits_not_in_catalogue"] = int(ev.diseaseId[ev.trait.isna()].nunique())
    ev = ev[ev.gene.notna() & ev.trait.notna()].copy()
    ev["paper_id"] = [lit[0] if lit is not None and len(lit) else sid for lit, sid in zip(ev.literature, ev.studyId)]
    papers, paper_idx = np.unique(ev.paper_id.to_numpy().astype(str), return_inverse=True)
    lead = ev.leadVariantId.str.split("_", expand=True)
    stats.update(rows_kept=len(ev), credible_sets_kept=int(ev.studyLocusId.nunique()), publications_kept=len(papers),
                 rows_undated=int(ev.publicationDate.isna().sum()))
    out = L2G(gene=ev.gene.to_numpy(np.int64), trait=ev.trait.to_numpy(np.int64),
              locus=np.unique(ev.studyLocusId.to_numpy().astype(str), return_inverse=True)[1].astype(np.int64),
              paper=paper_idx.astype(np.int64), date=np.array([_year(s) for s in ev.publicationDate]),
              score=ev.resourceScore.to_numpy(float), top=ev.top.to_numpy(bool),
              catalog=(ev.projectId == "GCST").to_numpy(bool),
              shared=np.array([p in catalog_pmids for p in ev.paper_id]),
              chrom=lead[0].to_numpy().astype(str), pos=pd.to_numeric(lead[1], errors="coerce").fillna(-1).to_numpy(np.int64),
              papers=papers.tolist(), n_genes=len(node_to_idx), n_traits=len(traits), stats=stats)
    import json
    np.savez(cache, **{k: getattr(out, k) for k in ("gene", "trait", "locus", "paper", "date", "score", "top", "catalog", "shared", "chrom", "pos")},
             papers=np.array(out.papers), n_genes=out.n_genes, n_traits=out.n_traits, stats=json.dumps(stats))
    return out


def gene_spans(node_list):
    """{gene: (chromosome, start, end)} from the Human Protein Atlas table (GRCh38)."""
    spans = {}
    with zipfile.ZipFile(os.path.join(RAW, "proteinatlas.tsv.zip")) as zf:
        name = [x for x in zf.namelist() if x.endswith(".tsv")][0]
        for row in csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8"), delimiter="\t"):
            try:
                a, b = (int(x) for x in row["Position"].split("-"))
                spans[row["Gene"]] = (row["Chromosome"], a, b)
            except (ValueError, KeyError):
                pass
    return {g: spans[g] for g in node_list if g in spans}


def nearest_gene(node_list, chrom, pos):
    """Index of the network gene whose body is closest to each position (0 bp inside a gene), -1 when unplaced."""
    spans = gene_spans(node_list)
    idx = {g: i for i, g in enumerate(node_list)}
    by_chrom = {}
    for g, (c, a, b) in spans.items():
        by_chrom.setdefault(c, []).append((a, b, idx[g]))
    out = np.full(len(pos), -1, dtype=np.int64)
    for c, genes in by_chrom.items():
        rows = np.flatnonzero((chrom == c) & (pos >= 0))
        if not len(rows):
            continue
        a, b, gi = (np.array(x) for x in zip(*genes))
        where, back = np.unique(pos[rows], return_inverse=True)      # many credible sets share a lead variant
        best = np.empty(len(where), dtype=np.int64)
        for lo in range(0, len(where), 2000):
            p = where[lo:lo + 2000, None]
            best[lo:lo + 2000] = gi[np.maximum(np.maximum(a[None, :] - p, p - b[None, :]), 0).argmin(1)]
        out[rows] = best[back]
    return out
