"""Fetch the AlphaFold-family data used by features.py, keeping summaries only.

    python fetch_alphafold.py small        # AlphaMissense gene table (254 KB) and the GENCODE v32 transcript-to-gene map
    python fetch_alphafold.py plddt        # AlphaFold DB v6 human proteome (4.8 GB): per-model pLDDT summaries
    python fetch_alphafold.py complexes    # predicted heterodimers (2.3 GB table): the human-human rows
    python fetch_alphafold.py kinome       # AlphaFold Kinome (1.5 GB table): best score per kinase and substrate protein

The two large files are read in byte ranges over eight connections and never written to disk: the archive is
walked member by member and each model reduced to eight numbers, the table is filtered row by row. Everything
goes to $MS_EVAL_DIR/raw/, one directory per source. Needs curl, and network access to ftp.ebi.ac.uk and
storage.googleapis.com.

AlphaMissense is licensed CC BY-NC-SA 4.0 and AlphaFold Kinome CC BY-NC 4.0 (both non-commercial); AlphaFold
Database structures and the predicted complexes are CC BY 4.0.
"""
import collections, csv, gzip, io, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import RAW

AFDB = "https://ftp.ebi.ac.uk/pub/databases/alphafold"
PROTEOME = f"{AFDB}/latest/UP000005640_9606_HUMAN_v6.tar"
HETERODIMERS = f"{AFDB}/collaborations/nvda/heterodimer_metadata.csv"
SMALL = {"alphamissense": "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_gene_hg38.tsv.gz",
         "gencode_v32": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/gencode.v32.metadata.HGNC.gz"}
KINOME = f"{AFDB}/annotations/AlphaFold_Kinome/human/afk_phosphosite_kinase_prediction_score.csv"
WORKERS = 8


def fetch(url, a, b, tries=10):
    """Bytes [a, b) of url, retried: the connection is sometimes reset."""
    for attempt in range(tries):
        p = subprocess.run(["curl", "-sS", "-m", "600", "-r", f"{a}-{b - 1}", url], capture_output=True)
        if p.returncode == 0 and len(p.stdout) == b - a:
            return p.stdout
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"{url} bytes {a}-{b}: {p.stderr[-200:]}")


def size_of(url):
    head = subprocess.run(["curl", "-sS", "-m", "60", "--retry", "5", "--retry-all-errors", "-I", url], capture_output=True).stdout.decode().lower()
    return int([line.split(":")[1] for line in head.splitlines() if line.startswith("content-length")][0])


def small():
    for name, url in SMALL.items():
        os.makedirs(f"{RAW}/{name}", exist_ok=True)
        subprocess.run(["curl", "-sS", "--retry", "5", "--retry-all-errors", "-m", "300", "-o", f"{RAW}/{name}/{url.split('/')[-1]}", url], check=True)


# ---- predicted heterodimers -------------------------------------------------------------------------------------

KEEP = ["uniprot_ac_1", "uniprot_ac_2", "gene_name_1", "gene_name_2", "passes_quality_threshold", "max_ipSAE", "max_pDockQ2_AB",
        "ipTM", "pDockQ", "numberOfInteractions"]


def _rows_by_range(url, chunk, over, handle, start=0, stop=None):
    """Read a remote CSV in ranges; handle(header, rows of one chunk) -> result, yielded in file order."""
    size = size_of(url)
    header = next(csv.reader(io.StringIO(fetch(url, 0, 8192).split(b"\n")[0].decode())))

    def work(a):
        b = min(a + chunk, size)
        lo, hi = max(a - 1, 0), min(b + over, size)
        buf = fetch(url, lo, hi)
        start = 0 if a == 0 else buf.index(b"\n") + 1
        end = len(buf) if hi == size else buf.index(b"\n", b - 1 - lo) + 1
        rows = [r for r in csv.reader(io.StringIO(buf[start:end].decode("utf-8", "replace"))) if len(r) == len(header) and r != header]
        return a, handle(header, rows)

    with ThreadPoolExecutor(WORKERS) as ex:
        yield from ex.map(work, range(start, stop or size, chunk))


def complexes(start=0, stop=None, out=None):
    out = out or f"{RAW}/afdb_complexes"
    os.makedirs(out, exist_ok=True)

    def handle(header, rows):
        ix = {c: header.index(c) for c in KEEP + ["tax_id_1", "tax_id_2"]}
        tax = collections.Counter((r[ix["tax_id_1"]], r[ix["tax_id_2"]], r[ix["passes_quality_threshold"]]) for r in rows)
        return [[r[ix[c]] for c in KEEP] for r in rows if r[ix["tax_id_1"]] == "9606" and r[ix["tax_id_2"]] == "9606"], tax

    tax, n, t0 = collections.Counter(), 0, time.time()
    with open(f"{out}/human_heterodimers.tsv", "w") as f:
        f.write("\t".join(KEEP) + "\n")
        for a, (rows, t) in _rows_by_range(HETERODIMERS, 32 << 20, 1 << 20, handle, start, stop):
            tax.update(t)
            n += len(rows)
            for r in rows:
                f.write("\t".join(x.replace("\t", " ") for x in r) + "\n")
            print(f"{a >> 20} MB done, {n} human rows, {time.time() - t0:.0f}s", flush=True)
    json.dump([[list(k), v] for k, v in tax.most_common()], open(f"{out}/tax_counts.json", "w"))
    print("rows", sum(tax.values()), "human-human", n)


def kinome(min_score=0.2):
    """Kinase-substrate pairs: the highest predicted probability over the substrate's phosphosites, kept from min_score."""
    out = f"{RAW}/afk"
    os.makedirs(out, exist_ok=True)

    def handle(header, rows):
        ia, ik = header.index("substrate_accession"), header.index("kinase_scores")
        best = {}
        for r in rows:
            sub = r[ia].split("-")[0]
            for kin, p in json.loads(r[ik]).items():
                if p >= min_score:
                    q, c = best.get((kin, sub), (0.0, 0))
                    best[(kin, sub)] = (max(p, q), c + 1)
        return len(rows), best

    best, sites, t0 = {}, 0, time.time()
    for a, (n, part) in _rows_by_range(KINOME, 32 << 20, 1 << 20, handle):
        sites += n
        for k, (p, c) in part.items():
            q, d = best.get(k, (0.0, 0))
            best[k] = (max(p, q), c + d)
        print(f"{a >> 20} MB done, {sites} sites, {len(best)} pairs, {time.time() - t0:.0f}s", flush=True)
    with open(f"{out}/human_kinase_substrate.tsv", "w") as f:
        f.write("kinase\tsubstrate\tmax_score\tsites\n")
        for (kin, sub), (p, c) in sorted(best.items()):
            f.write(f"{kin}\t{sub}\t{p}\t{c}\n")
    print("sites", sites, "pairs", len(best))


# ---- pLDDT summaries from the proteome archive ------------------------------------------------------------------

class Reader:
    """Sequential reads from a remote file, fetched in pieces."""

    def __init__(self, url, pos, size, piece=16 << 20):
        self.url, self.pos, self.base, self.buf, self.size, self.piece = url, pos, pos, b"", size, piece

    def read(self, n):
        while self.pos + n > self.base + len(self.buf) and self.base + len(self.buf) < self.size:
            keep = self.buf[self.pos - self.base:]
            self.base = self.pos
            self.buf = keep + fetch(self.url, self.base + len(keep), min(self.base + len(keep) + self.piece, self.size))
        o = self.pos - self.base
        self.pos += n
        return self.buf[o:o + n]


def tar_header(block):
    """(name, size, type) if the 512-byte block is a tar header with a valid checksum."""
    if len(block) < 512 or block[257:262] != b"ustar":
        return None
    try:
        checksum = int(block[148:156].strip(b" \0") or b"0", 8)
        size = int(block[124:136].strip(b" \0") or b"0", 8)
    except ValueError:
        return None
    if checksum != sum(block[:148]) + 8 * 32 + sum(block[156:512]):
        return None
    return block[:100].split(b"\0")[0].decode("ascii", "replace"), size, block[156:157]


def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def summarise(pdb_gz):
    """pLDDT is the B-factor column; one value per residue from its C-alpha atom."""
    v = np.array([float(line[60:66]) for line in gzip.decompress(pdb_gz).split(b"\n") if line[:4] == b"ATOM" and line[12:16] == b" CA "])
    if not len(v):
        return None
    low, ordered = _runs(v < 50), _runs(v >= 70)
    return [len(v), v.mean(), (v > 90).mean(), ((v > 70) & (v <= 90)).mean(), ((v > 50) & (v <= 70)).mean(), (v <= 50).mean(),
            (low.max() if len(low) else 0) / len(v), int((ordered >= 30).sum())]


def plddt_region(a, b, size, label=""):
    """Summaries of the models whose archive member starts in [a, b); a is where to start looking for a header."""
    r, rows, kinds, t0, last = Reader(PROTEOME, a, size), [], collections.Counter(), time.time(), 0
    while r.pos < b:
        h = tar_header(r.read(512))
        if h is None:                                    # mid-member at the start of a region, zero blocks at the end
            kinds["blocks skipped"] += 1
            continue
        name, n, typ = h
        data = r.read(n + (512 - n % 512) % 512)[:n]
        kinds[name.split("-model")[-1] if "-model" in name else name[-12:]] += 1
        if name.endswith(".pdb.gz") and typ in (b"0", b"\0"):
            try:
                s = summarise(data)
            except Exception:
                s = None
                kinds["unreadable"] += 1
            if s:
                rows.append([name] + s)
        if r.pos - last > 100 << 20:
            last = r.pos
            print(f"{label}{(r.pos - a) >> 20} of {(b - a) >> 20} MB, {len(rows)} models, {time.time() - t0:.0f}s", flush=True)
    return rows, kinds


def plddt():
    out = f"{RAW}/afdb_plddt"
    os.makedirs(out, exist_ok=True)
    size = size_of(PROTEOME)
    edges = [(size * i // WORKERS) // 512 * 512 for i in range(WORKERS)] + [size]
    kinds = collections.Counter()
    with open(f"{out}/plddt_summary.tsv", "w") as f, ThreadPoolExecutor(WORKERS) as ex:
        f.write("file\tn_res\tmean_plddt\tfrac_very_high\tfrac_confident\tfrac_low\tfrac_very_low\tlongest_low_run_frac\tordered_segments\n")
        for rows, k in ex.map(lambda i: plddt_region(edges[i], edges[i + 1], size, f"worker {i}: "), range(WORKERS)):
            kinds.update(k)
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")
    print(dict(kinds))


if __name__ == "__main__":
    {"small": small, "plddt": plddt, "complexes": complexes, "kinome": kinome}[sys.argv[1]]()
