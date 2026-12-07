"""Download the Supreme Court Database (SCDB) CSVs into data/raw/scdb/.

- Modern, justice-centered: one row per justice per case, 1946 term onward. Votes, vote direction
  (liberal/conservative, as SCDB codes it), who wrote opinions, issue area, natural court.
- Modern, case-centered: one row per case. Outcomes and vote splits.
- Legacy, case-centered: every case 1791-1945. Only used so the anachronism guardrail can date
  old precedents (Plessy, Lochner, ...).

Run: uv run build/fetch_scdb.py
"""

import io
import zipfile
from pathlib import Path

import httpx

BASE = "http://scdb.wustl.edu/_brickFiles"
RELEASE = "2026_01"
LEGACY = "Legacy_07"
FILES = [
    f"{RELEASE}/SCDB_{RELEASE}_justiceCentered_Citation.csv.zip",
    f"{RELEASE}/SCDB_{RELEASE}_caseCentered_Citation.csv.zip",
    f"{LEGACY}/SCDB_{LEGACY}_caseCentered_Citation.csv.zip",
]
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "scdb"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for path in FILES:
            csv_name = Path(path).name.removesuffix(".zip")
            if (OUT / csv_name).exists():
                print(f"have {csv_name}")
                continue
            print(f"downloading {path}")
            resp = client.get(f"{BASE}/{path}")
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extract(csv_name, OUT)
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
