"""Gene-disease truth sets that do not come from GWAS, taken from the Open Targets Platform evidence files.

Every positive in the held-out protocols is a GWAS Catalog mapped gene, i.e. a gene next to an associated
variant. These sets ask the same question of evidence that implicates the gene itself:

    burden    rare-variant burden tests (exome studies: AstraZeneca PheWAS, Regeneron, Genebass, BRaVa, ...)
    curated   expert-curated Mendelian disease genes: ClinGen (definitive, strong, moderate), Gene2Phenotype
              (definitive, strong, moderate), Genomics England PanelApp (green), Orphanet (assessed),
              UniProt literature (high confidence)
    drugs     targets of drugs approved for the disease (clinical precedence: approval, pre-approval, phase 4)

A gene counts for a trait when the evidence names the trait or one of its descendants in the Open Targets
disease ontology (a gene for a subtype of diabetes counts for diabetes).

Download once (about 55 MB) into $MS_EVAL_DIR/raw/opentargets_26.12/ from
https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/<name>/, saved as <name>.parquet:
disease, target, evidence_gene_burden, evidence_clingen, evidence_gene2phenotype, evidence_genomics_england,
evidence_orphanet, evidence_uniprot_literature, evidence_clinical_precedence (and literature_vector for features.py).
"""
import os

import numpy as np

from features import OT

CURATED = {"clingen": ("Definitive", "Strong", "Moderate"), "gene2phenotype": ("definitive", "strong", "moderate"),
           "genomics_england": ("green",), "orphanet": ("Assessed",), "uniprot_literature": ("high",)}
APPROVED = ("PREAPPROVAL", "APPROVAL", "PHASE_4")
SOURCES = {"burden": "rare-variant burden", "curated": "curated Mendelian", "drugs": "targets of approved drugs"}


def _read(name, columns):
    import pandas as pd
    return pd.read_parquet(os.path.join(OT, f"{name}.parquet"), columns=columns)


def evidence(source):
    """(Ensembl gene id, disease id) pairs of one truth set, duplicates removed."""
    import pandas as pd
    if source == "burden":
        e = _read("evidence_gene_burden", ["targetId", "diseaseId"])
    elif source == "curated":
        parts = []
        for name, levels in CURATED.items():
            p = _read(f"evidence_{name}", ["targetId", "diseaseId", "confidence"])
            parts.append(p[p.confidence.isin(levels)][["targetId", "diseaseId"]].assign(origin=name))
        e = pd.concat(parts)
    elif source == "drugs":
        e = _read("evidence_clinical_precedence", ["targetId", "diseaseId", "clinicalStage"])
        e = e[e.clinicalStage.isin(APPROVED)]
    else:
        raise ValueError(source)
    return e.drop_duplicates(["targetId", "diseaseId"])


def truth_matrix(source, traits, node_to_idx):
    """genes x len(traits) 0/1 matrix: independent evidence for the trait or one of its ontology descendants."""
    target = _read("target", ["id", "approvedSymbol"])
    gene_of = {ens: node_to_idx[sym] for ens, sym in target.itertuples(index=False) if sym in node_to_idx}
    dis = _read("disease", ["id", "descendants"])
    desc = {d: set(x) if x is not None else set() for d, x in dis.itertuples(index=False)}
    by_disease = {}
    for ens, d in evidence(source)[["targetId", "diseaseId"]].itertuples(index=False):
        if ens in gene_of:
            by_disease.setdefault(d, set()).add(gene_of[ens])
    T = np.zeros((len(node_to_idx), len(traits)), dtype=bool)
    for j, t in enumerate(traits):
        genes = set()
        for d in {t} | desc.get(t, set()):
            genes |= by_disease.get(d, set())
        T[list(genes), j] = True
    return T
