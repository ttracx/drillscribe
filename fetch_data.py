"""
DrillScribe — fetch the raw corpora.

The datasets are open but large, so they are not committed. This script pulls
them into ./data so the pipeline can be reproduced from a clean clone.

    python fetch_data.py

Sources
  Volve daily drilling reports  Equinor open data, CC-BY-4.0, via a parsed
                                HuggingFace mirror (~2 MB)
  BSEE eWell Well Activity
  Report remarks                US Bureau of Safety and Environmental
                                Enforcement, public domain (~90 MB zipped)
"""
import os
import sys
import zipfile
from urllib.request import urlopen, Request

DATA = "data"
VOLVE_URL = ("https://huggingface.co/datasets/bengsoon/volve_daily_drilling_report"
             "/resolve/main/data/all-00000-of-00001.parquet")
VOLVE_OUT = os.path.join(DATA, "volve_ddr.parquet")
BSEE_URL = "https://www.data.bsee.gov/Well/Files/eWellWARRawData.zip"
BSEE_ZIP = os.path.join(DATA, "eWellWARRawData.zip")
BSEE_DIR = os.path.join(DATA, "bsee")


def download(url, dest, label):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  {label}: already present, skipping")
        return
    print(f"  {label}: downloading ...")
    req = Request(url, headers={"User-Agent": "drillscribe/1.0"})
    with urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        total, got = int(r.headers.get("Content-Length") or 0), 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                pct = 100 * got / total
                sys.stdout.write(f"\r    {got/1e6:6.1f} MB  ({pct:4.1f}%)")
                sys.stdout.flush()
    print(f"\r    {os.path.getsize(dest)/1e6:6.1f} MB  done            ")


def main():
    os.makedirs(DATA, exist_ok=True)
    print("Fetching DrillScribe corpora into ./data\n")

    download(VOLVE_URL, VOLVE_OUT, "Volve daily drilling reports")

    if os.path.isdir(BSEE_DIR) and os.listdir(BSEE_DIR):
        print("  BSEE WAR remarks: already extracted, skipping")
    else:
        download(BSEE_URL, BSEE_ZIP, "BSEE WAR remarks")
        print("  BSEE WAR remarks: extracting ...")
        os.makedirs(BSEE_DIR, exist_ok=True)
        with zipfile.ZipFile(BSEE_ZIP) as z:
            z.extractall(BSEE_DIR)
        os.remove(BSEE_ZIP)
        print("    extracted")

    print("\nDone. Next:\n"
          "  python build_dataset.py\n"
          "  python train.py\n"
          "  python transfer_bsee.py\n"
          "  python gold_labels.py\n"
          "  python adapt_curve.py\n"
          "  python results.py\n"
          "  python figures.py")


if __name__ == "__main__":
    main()
