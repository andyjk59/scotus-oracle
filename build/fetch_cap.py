"""Download opinion text for candidate cases from the Caselaw Access Project (static.case.law).

CAP's U.S. Reports run through volume 572 (the 2013 term), with each opinion's type and author,
so this covers every justice from 1946 to mid-2014. No key needed. Later opinions come from
build/fetch_courtlistener.py.

A case lives at us/<volume>/cases/<page>-<nn>.json; nn is 01 unless several cases start on one
page, so we try 01..04 and keep the file whose citations match the SCDB case.

Run (after build/build_db.py): uv run build/fetch_cap.py
"""

import asyncio
import json
import re
from pathlib import Path

import duckdb
import httpx

from candidates import candidates

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "scotus.duckdb"
OUT = ROOT / "data" / "raw" / "cap"
BASE = "https://static.case.law/us"
LAST_VOLUME = 572
PER_WINDOW = 15  # candidates per justice per 5-term window; build/load_opinions.py keeps the best few
CONCURRENCY = 8
CITE = re.compile(r"^(\d+) U\.\s?S\. (\d+)$")


def norm(cite: str) -> str:
    return re.sub(r"\s+", " ", cite.replace("U. S.", "U.S.")).strip()


def matches(case: dict, case_id: str, us_cite: str) -> bool:
    cites = {norm(c["cite"]) for c in case.get("citations", [])}
    return f"SCDB {case_id}" in cites or norm(us_cite) in cites


async def fetch_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, case_id: str, us_cite: str) -> str:
    dest = OUT / f"{case_id}.json"
    if dest.exists():
        return "cached"
    m = CITE.match(norm(us_cite))
    if not m:
        return "bad-cite"
    volume, page = int(m.group(1)), int(m.group(2))
    if volume > LAST_VOLUME:
        return "out-of-range"
    async with sem:
        for nn in range(1, 5):
            url = f"{BASE}/{volume}/cases/{page:04d}-{nn:02d}.json"
            for attempt in range(3):
                try:
                    resp = await client.get(url)
                    break
                except httpx.TransportError:
                    await asyncio.sleep(2 * (attempt + 1))
            else:
                return "error"
            if resp.status_code == 404:
                return "not-found"
            if resp.status_code != 200:
                return f"http-{resp.status_code}"
            case = resp.json()
            if matches(case, case_id, us_cite):
                dest.write_text(json.dumps(case))
                return "fetched"
    return "no-match"


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    rows = candidates(con, "1946-01-01", "2014-07-31", PER_WINDOW)
    con.close()
    cases = {r["case_id"]: r["us_cite"] for r in rows if r["us_cite"]}
    print(f"{len(rows)} justice-case candidates -> {len(cases)} distinct cases")

    sem = asyncio.Semaphore(CONCURRENCY)
    counts: dict[str, int] = {}
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        tasks = [fetch_one(client, sem, cid, cite) for cid, cite in cases.items()]
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            status = await fut
            counts[status] = counts.get(status, 0) + 1
            if i % 200 == 0:
                print(f"  {i}/{len(tasks)} {counts}")
    print(f"done {counts} -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
