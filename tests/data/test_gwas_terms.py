# tests/data/test_gwas_terms.py
import sqlite3

from src.data.bulk_datasets import BulkDatasetManager
from src.utils.discovery import index_disease_genes

EFO = "http://www.ebi.ac.uk/efo/"
MONDO = "http://purl.obolibrary.org/obo/"

GWAS_ROWS = [
    # snp, mapped_gene, disease_trait, pvalue, mlog, raf, reported, study, pmid, mapped_trait, mapped_trait_uri
    ("rs1", "APOE", "Alzheimer's disease", 1e-20, 20.0, "", "", "s1", "1", "Alzheimer disease", MONDO + "MONDO_0004975"),
    ("rs2", "BIN1", "AD or family history of AD", 1e-12, 12.0, "", "", "s2", "2",
     "Alzheimer disease, family history of Alzheimer’s disease", MONDO + "MONDO_0004975, " + EFO + "EFO_0009268"),
    ("rs3", "BIN1 - CYP27C1", "LDL cholesterol", 1e-9, 9.0, "", "", "s3", "3",
     "low density lipoprotein cholesterol measurement", EFO + "EFO_0004611"),
    ("rs4", "APOE", "Unmapped thing", 1e-9, 9.0, "", "", "s4", "4", "", ""),
    ("rs5", "APOE", "Too weak", 1e-3, 3.0, "", "", "s5", "5", "Alzheimer disease", MONDO + "MONDO_0004975"),
]

# more reports of APOE and Alzheimer disease: a second SNP from study 1, two further studies (one of them through a
# composite label), and one below the genome-wide threshold
REPEAT_ROWS = [
    ("rs6", "APOE", "Alzheimer's disease", 1e-15, 15.0, "", "", "s1", "1", "Alzheimer disease", MONDO + "MONDO_0004975"),
    ("rs7", "APOE", "Alzheimer's disease", 1e-10, 10.0, "", "", "s6", "6", "Alzheimer disease", MONDO + "MONDO_0004975"),
    ("rs8", "APOE", "AD or family history of AD", 1e-30, 30.0, "", "", "s7", "7",
     "Alzheimer disease, family history of Alzheimer’s disease", MONDO + "MONDO_0004975, " + EFO + "EFO_0009268"),
    ("rs9", "APOE", "Alzheimer's disease", 1e-6, 6.0, "", "", "s8", "8", "Alzheimer disease", MONDO + "MONDO_0004975"),
]


def make_manager(tmp_path, extra_rows=()):
    mgr = BulkDatasetManager(str(tmp_path))
    with sqlite3.connect(mgr.db_path) as conn:
        conn.executemany("INSERT INTO gwas VALUES (?,?,?,?,?,?,?,?,?,?,?)", [*GWAS_ROWS, *extra_rows])
        conn.executemany(
            "INSERT INTO hpa (gene, ensembl, gene_description) VALUES (?,?,?)",
            [("APOE", "ENSG1", "Apolipoprotein E"), ("BIN1", "ENSG2", "Bridging integrator 1"),
             ("CYP27C1", "ENSG3", "Cytochrome P450 27C1")],
        )
    return mgr


def test_single_term_row_keeps_its_name_and_category(tmp_path):
    mgr = make_manager(tmp_path)
    assert mgr._gwas_terms("Alzheimer disease", MONDO + "MONDO_0004975", "Alzheimer's disease") == [
        ("disease", "Alzheimer disease"),
    ]


def test_composite_row_counts_for_each_of_its_terms(tmp_path):
    mgr = make_manager(tmp_path)
    terms = mgr._gwas_terms(
        "Alzheimer disease, family history of Alzheimer’s disease",
        MONDO + "MONDO_0004975, " + EFO + "EFO_0009268", "AD or family history of AD",
    )
    # the second term never appears alone, so its name comes from its position in the label
    assert terms == [("disease", "Alzheimer disease"), ("trait", "family history of Alzheimer’s disease")]


def test_row_without_ontology_term_falls_back_to_the_reported_trait(tmp_path):
    mgr = make_manager(tmp_path)
    assert mgr._gwas_terms("", "", "Unmapped thing") == [("other", "Unmapped thing")]
    assert mgr._gwas_terms("", "", "") == []


def test_unknown_term_is_named_by_its_id(tmp_path):
    mgr = make_manager(tmp_path)
    assert mgr._gwas_terms("anything", EFO + "EFO_9999999", "x") == [("trait", "EFO_9999999")]


# two ontology terms that the catalog gives the same name, and a row without a term that is reported under that name
SAME_NAME_ROWS = [
    ("rs10", "APOE", "Dementia", 1e-9, 9.0, "", "", "s10", "10", "dementia", MONDO + "MONDO_0001627"),
    ("rs11", "BIN1", "Dementia (questionnaire)", 1e-9, 9.0, "", "", "s11", "11", "dementia", EFO + "EFO_0700001"),
    ("rs12", "CYP27C1", "dementia", 1e-9, 9.0, "", "", "s12", "12", "", ""),
]


def test_terms_that_share_a_name_stay_separate_traits(tmp_path):
    mgr = make_manager(tmp_path, SAME_NAME_ROWS)
    assert mgr._gwas_terms("dementia", MONDO + "MONDO_0001627", "Dementia") == [("disease", "dementia (MONDO_0001627)")]
    assert mgr._gwas_terms("dementia", EFO + "EFO_0700001", "Dementia") == [("trait", "dementia (EFO_0700001)")]
    assert mgr._gwas_terms("", "", "dementia") == [("other", "dementia (no ontology term)")]
    # a name used by one term only is left as it is
    assert mgr._gwas_terms("Alzheimer disease", MONDO + "MONDO_0004975", "x") == [("disease", "Alzheimer disease")]

    G = mgr.build_full_graph(min_string_score=700)
    index = index_disease_genes(G, list(G.nodes))
    assert set(index["dementia (MONDO_0001627)"]["genes"]) == {"APOE"}
    assert index["dementia (MONDO_0001627)"]["category"] == "disease"
    assert set(index["dementia (EFO_0700001)"]["genes"]) == {"BIN1"}
    assert index["dementia (EFO_0700001)"]["category"] == "trait"
    assert set(index["dementia (no ontology term)"]["genes"]) == {"CYP27C1"}
    assert "dementia" not in index


def test_full_graph_merges_composite_labels_into_their_terms(tmp_path):
    mgr = make_manager(tmp_path)
    G = mgr.build_full_graph(min_string_score=700)
    apoe, bin1 = G.nodes["APOE"]["gwas"], G.nodes["BIN1"]["gwas"]
    # the row below the p-value threshold does not count; the unmapped one is kept under "other"
    assert apoe == {"disease": [{"trait": "Alzheimer disease", "score": 0.4, "studies": 1}],
                    "other": [{"trait": "Unmapped thing", "score": 0.18, "studies": 1}]}
    # BIN1 gets the plain disease term from the composite row, not a separate composite trait
    assert bin1["disease"] == [{"trait": "Alzheimer disease", "score": 0.24, "studies": 1}]
    assert {e["trait"] for e in bin1["trait"]} == {
        "family history of Alzheimer’s disease", "low density lipoprotein cholesterol measurement",
    }
    # both genes flanking an intergenic SNP are tagged, as before
    assert G.nodes["CYP27C1"]["gwas"] == {
        "trait": [{"trait": "low density lipoprotein cholesterol measurement", "score": 0.18, "studies": 1}],
    }


def test_full_graph_counts_the_studies_behind_each_association(tmp_path):
    mgr = make_manager(tmp_path, REPEAT_ROWS)
    apoe = mgr.build_full_graph(min_string_score=700).nodes["APOE"]["gwas"]
    # studies 1, 6 and 7 count once each: a second SNP from study 1 adds nothing, the composite row of study 7
    # counts for both of its terms, and study 8 is below the p-value threshold
    assert apoe["disease"] == [{"trait": "Alzheimer disease", "score": 0.6, "studies": 3}]
    assert apoe["trait"] == [{"trait": "family history of Alzheimer’s disease", "score": 0.6, "studies": 1}]


def test_gene_centred_graph_counts_studies_too(tmp_path):
    mgr = make_manager(tmp_path, REPEAT_ROWS)
    apoe = mgr.build_graph("APOE", depth=1).nodes["APOE"]["gwas"]
    # this builder has no p-value threshold, so study 5 and study 8 count as well
    assert apoe["disease"] == [{"trait": "Alzheimer disease", "score": 0.6, "studies": 5}]
