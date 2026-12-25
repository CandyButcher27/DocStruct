"""Read one real record from each dataset of the document-kinds plan. Prints no content."""
import io, json, sys, urllib.request, zipfile
from huggingface_hub import HfFileSystem

PARQUET = {
    "sroie": "jsdnrs/ICDAR2019-SROIE/data/test-*", "doclaynet": "docling-project/DocLayNet-v1.2/data/test-*",
    "fintabnet": "docling-project/FinTabNet_OTSL/data/test-*",
    "pubtables1m": "docling-project/PubTables-1M_OTSL-v1.1/data/test-*",
    "xfund": "nnul/xfund-multilingual/data/val-*", "cord": "naver-clova-ix/cord-v2/data/test-*",
    "chartqa": "HuggingFaceM4/ChartQA/data/test-*", "plotqa": "achang/plot_qa/data/test-*",
    
    "ohrbench": "opendatalab/OHR-Bench/OHR-Bench_v2.parquet",
}
ZIPS = {"m6doc": "hiuyi/M6Doc/M6Doc_test.zip", "m6doc_boxes": "juliozhao/M6Doc/M6Doc_annotations.zip",
        "ohrbench_pdfs": "opendatalab/OHR-Bench/pdfs.zip"}
FILES = {"d4la": "juliozhao/D4LA/images/*", "prima": "juliozhao/PRIMA-LAD/images/*.tif",
         "omnidocbench": "opendatalab/OmniDocBench/images/*"}
fs = HfFileSystem()


def first(pattern):
    return sorted(fs.glob("datasets/" + pattern))[0]


def one(name):
    if name in PARQUET:
        import pyarrow.parquet as pq
        f = pq.ParquetFile(fs.open(first(PARQUET[name]), block_size=2**20))
        row = next(f.iter_batches(1)).to_pylist()[0]
        return f"{f.metadata.num_rows} rows, columns {list(row)}"
    if name in ZIPS:
        z = zipfile.ZipFile(fs.open("datasets/" + ZIPS[name], block_size=2**20))
        files = [i for i in z.infolist() if i.file_size and not i.is_dir()]
        small = min(files, key=lambda i: i.file_size)
        z.read(small)
        return f"{len(files)} files, read {small.filename}; json: {[i.filename for i in files if i.filename.endswith('.json')][:4]}"
    if name in FILES:
        from PIL import Image
        others = [f.split("/", 3)[-1] for f in fs.ls("datasets/" + "/".join(FILES[name].split("/")[:2]), detail=False)]
        return f"{Image.open(fs.open(first(FILES[name]))).size}, top level {others}"
    if name == "tablebank":  # one zip in five parts: the directory is at the end of the last
        with fs.open("datasets/liminghao1630/TableBank/TableBank.zip.005", block_size=2**20) as f:
            f.seek(-2**20, 2)
            return f"directory found: {b'PK' + bytes([5, 6]) in f.read()}"
    if name == "funsd":
        entry = json.load(open("datasets/registry.json"))["funsd"]
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "python"})
        return f"{len(zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(request, timeout=60).read())).namelist())} files"
    raise KeyError(name)


bad = 0
from concurrent.futures import ThreadPoolExecutor
names = [*PARQUET, *ZIPS, *FILES, "tablebank", "funsd"]
def safe(n):
    try: return n, True, one(n)
    except Exception as e: return n, False, f"{type(e).__name__}: {str(e)[:200]}"
with ThreadPoolExecutor(6) as pool:
    for n, ok, note in pool.map(safe, names):
        bad += not ok
        print("ok  " if ok else "FAIL", n, "|", note[:420], flush=True)
sys.exit(bool(bad))
