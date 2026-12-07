"""Load fetched opinions into data/scotus.duckdb, pick the ones each persona retrieves from, and chunk them.

Tables
  opinions        every attributed opinion from data/raw/{cap,courtlistener,scotusgov}
  opinion_chunks  ~2,000-character chunks of the selected opinions; build/embed_opinions.py fills
                  in their embeddings (kept across reruns when a chunk's text is unchanged)

Selection: per justice, per 5-term window, the KEEP_PER_WINDOW most influential opinions they
wrote, skipping short ones. Influence is CAP's PageRank percentile, or the percentile of
CourtListener citation counts. supremecourt.gov PDFs carry neither, so those rank by the case's total
opinion length: landmark cases draw long, fractured writing (SFFA v. Harvard: six opinions, ~470k
characters), and unlike vote splits it doesn't tie. Spreading across windows
means a 1975 bench gets 1975-era Rehnquist, not 2003-era.

Run (after the fetchers): uv run build/load_opinions.py
"""

import hashlib
import json
import re
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "scotus.duckdb"
RAW = ROOT / "data" / "raw"
KEEP_PER_WINDOW = 6
MIN_CHARS = 1500
CHUNK_CHARS = 2000
EMBED_DIM = 768

TYPE_NORMAL = {
    "majority": "majority", "plurality": "plurality", "dissent": "dissent",
    "concurrence": "concurrence", "concurring-in-part-and-dissenting-in-part": "concurrence-dissent",
}


def norm_name(s: str) -> str:
    return s.replace("’", "'").lower()


def attribute(author: str | None, candidates: list[tuple[int, str]]) -> int | None:
    """Map an author line ("Mr. Justice Black, with whom ... dissenting") to the justice named first."""
    if not author:
        return None
    a = norm_name(author)
    best = None
    for jid, last in candidates:
        m = re.search(rf"\b{re.escape(norm_name(last))}\b", a)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), jid)
    return best[1] if best else None


def chunk(text: str) -> list[str]:
    """Pack paragraphs into ~CHUNK_CHARS chunks; split paragraphs longer than that on sentence ends."""
    paras: list[str] = []
    for p in (p.strip() for p in text.split("\n")):
        while len(p) > CHUNK_CHARS * 1.5:
            cut = p.rfind(". ", 0, CHUNK_CHARS)
            cut = cut + 1 if cut > CHUNK_CHARS // 2 else CHUNK_CHARS
            paras.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            paras.append(p)
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > CHUNK_CHARS:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def main() -> None:
    con = duckdb.connect(str(DB))
    voters: dict[str, list[tuple[int, str]]] = {}
    for case_id, jid, last in con.execute(
        "SELECT v.case_id, v.justice_id, j.last_name FROM votes v JOIN justices j USING (justice_id)"
    ).fetchall():
        voters.setdefault(case_id, []).append((jid, last))

    rows = []  # (case_id, justice_id, type, text, score, source, author_raw)
    unattributed = 0
    for path in sorted((RAW / "cap").glob("*.json")):
        case = json.loads(path.read_text())
        case_id = path.stem
        score = (case.get("analysis", {}).get("pagerank") or {}).get("percentile")
        for op in case["casebody"]["opinions"]:
            jid = attribute(op.get("author"), voters.get(case_id, []))
            if jid is None:
                unattributed += 1
                continue
            rows.append((case_id, jid, TYPE_NORMAL.get(op["type"], op["type"]), op["text"], score, "cap",
                         op.get("author")))

    cl_rows = []
    for path in sorted((RAW / "courtlistener").glob("*.json")):
        if path.name == "state.json":
            continue
        case = json.loads(path.read_text())
        for op in case["opinions"]:
            jid = attribute(op.get("author"), voters.get(case["case_id"], []))
            if jid is None:
                unattributed += 1
                continue
            cl_rows.append([case["case_id"], jid, op["type"], op["text"], case.get("cite_count") or 0,
                            "courtlistener", op.get("author")])
    # Citation counts -> percentiles, so they rank on the same 0-1 scale as CAP PageRank percentiles
    counts = sorted(r[4] for r in cl_rows)
    for r in cl_rows:
        r[4] = sum(c <= r[4] for c in counts) / len(counts)
    rows.extend(tuple(r) for r in cl_rows)

    for path in sorted((RAW / "scotusgov").glob("*.json")):
        case = json.loads(path.read_text())
        for op in case["opinions"]:
            jid = attribute(op.get("author"), voters.get(case["case_id"], []))
            if jid is None:
                unattributed += 1
                continue
            rows.append((case["case_id"], jid, op["type"], op["text"], None, "scotusgov", op.get("author")))
    print(f"{len(rows)} attributed opinions, {unattributed} unattributed (per curiam or unmatched author)")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE raw_opinions (
            case_id VARCHAR, justice_id INTEGER, opinion_type VARCHAR, text VARCHAR, score DOUBLE,
            source VARCHAR, author_raw VARCHAR
        )
    """)
    con.executemany("INSERT INTO raw_opinions VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(f"""
        CREATE OR REPLACE TABLE opinions AS
        WITH one_per_case AS (   -- a justice can write twice in a case (e.g. two dissents); keep the longest
            SELECT * FROM raw_opinions
            QUALIFY row_number() OVER (PARTITION BY case_id, justice_id ORDER BY length(text) DESC) = 1
        ), case_length AS (
            SELECT case_id, sum(length(text)) AS case_chars FROM raw_opinions GROUP BY case_id
        ), scored AS (   -- sources without an influence score: percentile of the case's total opinion length
            SELECT o.* REPLACE (coalesce(o.score, percent_rank() OVER (
                       PARTITION BY o.source ORDER BY l.case_chars)) AS score)
            FROM one_per_case o JOIN case_length l USING (case_id)
        ), ranked AS (
            SELECT o.*, c.case_name, c.us_cite, c.date_decision, c.term, c.issue_area,
                   length(o.text) AS n_chars,
                   row_number() OVER (
                       PARTITION BY o.justice_id, c.term // 5
                       ORDER BY (length(o.text) >= {MIN_CHARS}) DESC, o.score DESC NULLS LAST
                   ) AS rank_in_window
            FROM scored o JOIN cases c USING (case_id)
        )
        SELECT case_id || '-' || justice_id AS opinion_id, case_id, justice_id, opinion_type,
               case_name, us_cite, date_decision, term, issue_area, score, source, author_raw,
               n_chars, rank_in_window <= {KEEP_PER_WINDOW} AND n_chars >= {MIN_CHARS} AS selected, text
        FROM ranked ORDER BY justice_id, date_decision
    """)

    # --- chunks (keep embeddings whose chunk text is unchanged) -------------------------------
    old = {}
    if con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'opinion_chunks'").fetchone()[0]:
        old = dict(con.execute(
            "SELECT chunk_id, embedding FROM opinion_chunks WHERE embedding IS NOT NULL").fetchall())
    chunk_rows = []
    for oid, jid, cid, d, otype, text in con.execute(
        "SELECT opinion_id, justice_id, case_id, date_decision, opinion_type, text FROM opinions WHERE selected"
    ).fetchall():
        for i, piece in enumerate(chunk(text)):
            chunk_id = hashlib.md5(f"{oid}|{i}|{piece}".encode()).hexdigest()
            chunk_rows.append((chunk_id, oid, jid, cid, d, otype, i, piece, old.get(chunk_id)))
    con.execute(f"""
        CREATE OR REPLACE TABLE opinion_chunks (
            chunk_id VARCHAR PRIMARY KEY, opinion_id VARCHAR, justice_id INTEGER, case_id VARCHAR,
            date_decision DATE, opinion_type VARCHAR, chunk_index INTEGER, text VARCHAR,
            embedding FLOAT[{EMBED_DIM}]
        )
    """)
    con.executemany("INSERT INTO opinion_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", chunk_rows)
    # Full text now lives in the chunks; dropping it keeps the committed DB under GitHub's 100 MB limit
    con.execute("ALTER TABLE opinions DROP COLUMN text")

    print(con.execute("""
        SELECT count(*) AS opinions, count(*) FILTER (selected) AS selected,
               count(DISTINCT justice_id) FILTER (selected) AS justices
        FROM opinions
    """).fetchone(), "(opinions, selected, justices with selected opinions)")
    print(con.execute("""
        SELECT count(*), count(embedding), round(avg(length(text))) FROM opinion_chunks
    """).fetchone(), "(chunks, already embedded, avg chars)")
    no_text = con.execute("""
        SELECT list(j.name ORDER BY j.justice_id) FROM justices j
        WHERE j.justice_id NOT IN (SELECT justice_id FROM opinions WHERE selected)
    """).fetchone()[0]
    if no_text:
        print(f"no opinion text for: {no_text}")
    con.close()


if __name__ == "__main__":
    main()
