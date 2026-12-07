"""Download opinions from supremecourt.gov for the terms its slip opinion pages list (2020 term on).

Each term page (supremecourt.gov/opinions/slipopinion/<yy>) has a table row per decided case: date,
docket number, a PDF with every opinion in the case, and the majority author's initials ("PC" for
per curiam). We match rows to SCDB cases by docket number, extract the PDF's text, and split it into
one piece per authored opinion (build/slip.py). Per curiam rows are skipped: they have no author.

The PDFs' fonts turn the fi/fl ligatures into a bare "f" ("affrmed"), so extracted text goes through
slip.LigatureRepair, using word counts from the CAP opinions (run build/fetch_cap.py first).
PDFs are cached in data/raw/scotusgov/pdf/; --force re-extracts every cached PDF without downloading.

No key, no stated rate limit; we keep it to a few requests at a time.

Writes data/raw/scotusgov/<case_id>.json:
  {"case_id", "source": "scotusgov", "url", "opinions": [{"type", "author", "text"}]}

Run (after build/fetch_cap.py): uv run --group build build/fetch_scotus_gov.py [--force]
"""

import argparse
import asyncio
import collections
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import httpx
from pypdf import PdfReader

from slip import LigatureRepair, split_opinions

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "scotus.duckdb"
OUT = ROOT / "data" / "raw" / "scotusgov"
PDFS = OUT / "pdf"
CAP = ROOT / "data" / "raw" / "cap"
SITE = "https://www.supremecourt.gov"
TERMS = range(18, 26)  # pages before the 2020 term list few or no PDFs; CourtListener covers those
CONCURRENCY = 3
ROW = re.compile(
    r"<tr>\s*<td[^>]*>\s*\d+\s*</td>\s*<td[^>]*>\s*(?P<date>[\d/]+)\s*</td>\s*"
    r"<td[^>]*>\s*(?P<docket>[^<]+?)\s*</td>\s*<td>\s*<a href='(?P<href>[^']+\.pdf)'[^>]*>(?P<name>[^<]*)</a>\s*</td>\s*"
    r"<td[^>]*>\s*(?P<author>[^<]*?)\s*</td>",
    re.S,
)


def pdf_text(data: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)


def vocabulary() -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    for path in CAP.glob("*.json"):
        for op in json.loads(path.read_text())["casebody"]["opinions"]:
            counts.update(w.lower() for w in re.findall(r"[A-Za-z]+", op["text"]))
    return counts


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-extract cases already written")
    args = ap.parse_args()
    PDFS.mkdir(parents=True, exist_ok=True)
    vocab = vocabulary()
    if not vocab:
        sys.exit("no CAP opinions in data/raw/cap to build the ligature-repair vocabulary; run build/fetch_cap.py")
    repair = LigatureRepair(vocab)
    con = duckdb.connect(str(DB), read_only=True)
    by_docket: dict[str, list[tuple[str, object]]] = {}
    for case_id, docket, decided in con.execute(
        "SELECT case_id, docket, date_decision FROM cases WHERE source = 'modern' AND date_decision >= '2018-10-01'"
    ).fetchall():
        if docket:
            by_docket.setdefault(docket.strip(), []).append((case_id, decided))
    con.close()

    sem = asyncio.Semaphore(CONCURRENCY)
    counts: dict[str, int] = {}

    def tally(status: str) -> None:
        counts[status] = counts.get(status, 0) + 1

    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        rows = []
        for term in TERMS:
            page = (await client.get(f"{SITE}/opinions/slipopinion/{term}")).text
            found = [m.groupdict() for m in ROW.finditer(page)]
            print(f"OT20{term}: {len(found)} decisions listed")
            rows.extend(found)

        async def handle(row: dict) -> None:
            if row["author"].upper() == "PC":
                return tally("per-curiam")
            decided = datetime.strptime(row["date"], "%m/%d/%y").date()
            docket = row["docket"].replace("–", "-").strip()
            matches = [cid for cid, d in by_docket.get(docket, []) if abs((d - decided).days) <= 7]
            if not matches:
                return tally("no-scdb-match")
            case_id = matches[0]
            dest = OUT / f"{case_id}.json"
            if dest.exists() and not args.force:
                return tally("cached")
            pdf = PDFS / f"{case_id}.pdf"
            if not pdf.exists():
                async with sem:
                    resp = await client.get(SITE + row["href"])
                if resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
                    return tally(f"bad-pdf-{resp.status_code}")
                pdf.write_bytes(resp.content)
            text = await asyncio.to_thread(pdf_text, pdf.read_bytes())
            opinions = split_opinions(text, fix=repair)
            dest.write_text(json.dumps({
                "case_id": case_id, "source": "scotusgov", "url": SITE + row["href"], "opinions": opinions,
            }))
            tally("fetched" if opinions else "no-headings")

        await asyncio.gather(*(handle(r) for r in rows))
    print(f"done {counts} -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
