import hashlib
import time
from pathlib import Path
from urllib.request import Request, urlopen

PDFS = {
    "1706.03762v7.pdf": "https://arxiv.org/pdf/1706.03762v7",
    **{
        f"{name}.pdf": f"https://pmc-oa-opendata.s3.amazonaws.com/{name}/{name}.pdf"
        for name in ("PMC9823562.1", "PMC9803157.1", "PMC9771370.1")
    },
    "fw9.pdf": "https://www.irs.gov/pub/irs-pdf/fw9.pdf",
    "rfc9110.pdf": "https://www.rfc-editor.org/rfc/rfc9110.pdf",
    "PLAW-117publ169.pdf": "https://www.govinfo.gov/content/pkg/PLAW-117publ169/pdf/PLAW-117publ169.pdf",
    "monetary20240131a1.pdf": "https://www.federalreserve.gov/monetarypolicy/files/monetary20240131a1.pdf",
    "p1ar.pdf": "https://www.irs.gov/pub/irs-pdf/p1ar.pdf",
    "M-618_a.pdf": "https://www.uscis.gov/sites/default/files/document/guides/M-618_a.pdf",
}

if __name__ == "__main__":
    Path("pdfs").mkdir(exist_ok=True)
    for name, url in PDFS.items():
        for attempt in range(1, 4):
            try:
                with urlopen(Request(url, headers={"User-Agent": "docstruct-bench/0.1"}), timeout=90) as response:
                    data = response.read()
                if not data.startswith(b"%PDF"):
                    raise ValueError(f"{name} lacks %PDF header")
                break
            except Exception as error:
                print(name, attempt, error)
                if attempt == 3:
                    raise
                time.sleep(2 * attempt)
        Path("pdfs", name).write_bytes(data)
        print(name, len(data), hashlib.sha256(data).hexdigest())
