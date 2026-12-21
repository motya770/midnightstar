"""Download the bulk files once into $MS_EVAL_DIR/raw and build the full STRING>=800 + GWAS graph with the app's own code."""
import os, pickle, time
import requests
from common import RAW, DATA
from src.data.bulk_datasets import BulkDatasetManager, URLS

ALIASES = "https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz"
os.makedirs(RAW, exist_ok=True); os.makedirs(DATA, exist_ok=True)
for url in [*URLS.values(), ALIASES]:
    path = os.path.join(RAW, os.path.basename(url))
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        with requests.get(url, timeout=900, stream=True) as r, open(path, "wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
mgr = BulkDatasetManager(DATA)
def local(url, on_progress=None):
    with open(os.path.join(RAW, os.path.basename(url)), "rb") as f:
        return f.read()
mgr._download_file = local
t = time.time()
for name in ("hpa", "gtex", "gwas", "string"):
    n = getattr(mgr, f"download_{name}")()
    print(name, n, round(time.time() - t), flush=True)
print("aliases", mgr.build_string_alias_table(), flush=True)
G = mgr.build_full_graph(min_string_score=800, on_progress=lambda m: print(m, flush=True))
with open(os.path.join(DATA, "full_s800_gwas.pkl"), "wb") as f:
    pickle.dump(G, f)
print("done", round(time.time() - t))
