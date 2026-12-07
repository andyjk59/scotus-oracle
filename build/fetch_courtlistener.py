"""Download Supreme Court opinions from mid-2014 to mid-2020 from CourtListener: the gap between CAP
(ends with the 2013 term) and supremecourt.gov's slip opinion pages (start with the 2020 term).

Built for the free API tier (5 requests/minute, 125/day; pages are fixed at 20 results):
  1. search API, most-cited first: one page lists 20 cases with their SCDB ids, so no fuzzy matching.
     (The clusters list endpoint is no use here: it's mostly one-line cert denials, and filtering it
     by citation count times out.)
  2. one request per case for all its opinions' text: /opinions/?cluster=<id>
About 4 + MAX_CASES requests. "Most-cited" counts citations from all courts, so it leans toward
cases lower courts apply often; the top 80 still include the era's landmarks, and
build/load_opinions.py re-ranks per justice.

Opinion text is split by author with build/slip.py: CourtListener keeps each case as a "combined"
document (sometimes alongside unattributed per-opinion copies), headed like a slip opinion.

Resumable: search pages go to search.jsonl with the next-page URL in state.json, and a case is done
once data/raw/courtlistener/<case_id>.json exists. On a 429 it stops with the wait time; run again later.
Output: {"case_id", "source": "courtlistener", "cluster_id", "cite_count", "opinions": [{"type", "author", "text"}]}

Needs COURTLISTENER_TOKEN in .env (free account at courtlistener.com; one account per person).

Run (after build/build_db.py):
  uv run build/fetch_courtlistener.py --max-cases 1   # try one case first
  uv run build/fetch_courtlistener.py
"""

import argparse
import html
import json
import os
import re
import sys
import time
from pathlib import Path

import duckdb
import httpx
from dotenv import load_dotenv

from slip import split_opinions

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "scotus.duckdb"
OUT = ROOT / "data" / "raw" / "courtlistener"
STATE = OUT / "state.json"
SEARCH_LOG = OUT / "search.jsonl"
API = "https://www.courtlistener.com/api/rest/v4"
DATE_FROM, DATE_TO = "2014-08-01", "2020-07-31"
MAX_CASES = 80
MIN_GAP = 12.5  # seconds between requests: stays under 5/minute
OPINION_FIELDS = "id,type,author_str,per_curiam,plain_text,html_with_citations,html"


class Throttled(Exception):
    pass


class Client:
    def __init__(self, token: str):
        self.http = httpx.Client(timeout=150, headers={"Authorization": f"Token {token}"}, follow_redirects=True)
        self.last = 0.0
        self.used = 0

    def get(self, url: str, params: dict | None = None) -> dict:
        wait = MIN_GAP - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        for _ in range(5):
            self.last = time.monotonic()
            self.used += 1
            resp = self.http.get(url, params=params)
            if resp.status_code != 429:
                resp.raise_for_status()
                return resp.json()
            detail = resp.json().get("detail", resp.text)
            m = re.search(r"available in (\d+) second", detail)
            wait = int(m.group(1)) if m else 3600
            if wait > 3700:  # the daily allowance is used up: stop, resume tomorrow
                raise Throttled(detail)
            print(f"  rate limited; waiting {wait + 5}s")
            time.sleep(wait + 5)
        raise Throttled(detail)


def text_of(op: dict) -> str:
    if op.get("plain_text"):
        return op["plain_text"]
    for key in ("html_with_citations", "html"):
        if op.get(key):
            # keep paragraph breaks so headings start lines, then drop tags
            t = op[key].replace("</p>", "\n").replace("<br>", "\n").replace("<br/>", "\n")
            return html.unescape(re.sub(r"<[^>]+>", "", t))
    return ""


def cases_from_search(cl: Client, state: dict, known: set[str], want: int) -> list[dict]:
    """Most-cited cases in the window with an SCDB id we know, paging the search API as needed."""
    hits = [json.loads(l) for l in SEARCH_LOG.open()] if SEARCH_LOG.exists() else []

    def usable() -> list[dict]:
        seen, out = set(), []
        for h in hits:
            sid = h.get("scdb_id")
            if sid in known and sid not in seen:
                seen.add(sid)
                out.append(h)
        return out

    nxt = state.get("search_next", "start")
    while len(usable()) < want and nxt:
        if nxt == "start":
            data = cl.get(f"{API}/search/", {"type": "o", "court": "scotus", "filed_after": DATE_FROM,
                                             "filed_before": DATE_TO, "order_by": "citeCount desc"})
        else:
            data = cl.get(nxt)
        with SEARCH_LOG.open("a") as f:
            for r in data.get("results", []):
                rec = {k: r.get(k) for k in ("cluster_id", "scdb_id", "caseName", "dateFiled", "citeCount")}
                hits.append(rec)
                f.write(json.dumps(rec) + "\n")
        nxt = data.get("next")
        state["search_next"] = nxt
        STATE.write_text(json.dumps(state, indent=1))
        print(f"  search page: {len(usable())} usable cases so far")
    return usable()[:want]


def fetch_case(cl: Client, hit: dict) -> int:
    data = cl.get(f"{API}/opinions/", {"cluster": hit["cluster_id"], "fields": OPINION_FIELDS})
    ops = data.get("results", [])
    combined = [o for o in ops if o.get("type") == "010combined"]
    pieces = []
    for op in combined or ops:  # the combined document has every opinion; else use the separate ones
        pieces.extend(split_opinions(text_of(op)))
    best: dict[tuple, dict] = {}
    for p in pieces:
        key = (p["author"], p["type"])
        if key not in best or len(p["text"]) > len(best[key]["text"]):
            best[key] = p
    (OUT / f"{hit['scdb_id']}.json").write_text(json.dumps({
        "case_id": hit["scdb_id"], "source": "courtlistener", "cluster_id": hit["cluster_id"],
        "cite_count": hit.get("citeCount") or 0, "opinions": list(best.values()),
    }))
    return len(best)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cases", type=int, default=MAX_CASES)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    token = os.environ.get("COURTLISTENER_TOKEN")
    if not token:
        sys.exit("COURTLISTENER_TOKEN is not set (see .env.example)")
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    known = {r[0] for r in con.execute(
        "SELECT case_id FROM cases WHERE source = 'modern' AND date_decision BETWEEN ? AND ?",
        [DATE_FROM, DATE_TO]).fetchall()}
    con.close()

    cl = Client(token)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    counts = {"fetched": 0, "cached": 0, "no-authored-opinions": 0}
    try:
        for hit in cases_from_search(cl, state, known, args.max_cases):
            if (OUT / f"{hit['scdb_id']}.json").exists():
                counts["cached"] += 1
                continue
            n = fetch_case(cl, hit)
            counts["fetched" if n else "no-authored-opinions"] += 1
            print(f"  {hit['scdb_id']} {hit['caseName'][:40]}: {n} opinions (requests this run: {cl.used})")
    except Throttled as e:
        sys.exit(f"Rate limited after {cl.used} requests: {e}\nProgress is saved; run again after the wait. {counts}")
    print(f"done in {cl.used} requests: {counts} -> {OUT}")


if __name__ == "__main__":
    main()
