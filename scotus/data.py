"""Read-only access to data/scotus.duckdb for the agents.

benches()             every natural court since 1946 (a stretch with an unchanged lineup)
bench(code)           one natural court with its members
justice_profile()     a justice's voting record around a given term, overall and by issue area
retrieve()            a justice's own opinion passages most similar to a query, decided before a date
find_case()           look up a cited case by U.S. cite or name, with its decision date (for the
                      anachronism guardrail: a 1965 bench can't cite a 1973 case)
"""

import os
import re
import threading
from datetime import date
from functools import lru_cache
from pathlib import Path

import duckdb

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "scotus.duckdb"
EMBED_MODEL = "text-embedding-005"
EMBED_DIM = 768
PROFILE_TERMS = 5  # a profile covers the 5 terms up to and including the bench's term

_local = threading.local()
_db_lock = threading.Lock()
_root: duckdb.DuckDBPyConnection | None = None


def _db() -> duckdb.DuckDBPyConnection:
    """One read-only connection, one cursor per thread (DuckDB cursors aren't thread-safe)."""
    global _root
    with _db_lock:
        if _root is None:
            _root = duckdb.connect(str(DB_PATH), read_only=True)
    if not hasattr(_local, "cur"):
        _local.cur = _root.cursor()
    return _local.cur


def _rows(sql: str, params: list | None = None) -> list[dict]:
    cur = _db().execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


# --- benches ---------------------------------------------------------------------------------

def benches() -> list[dict]:
    return _rows("""
        SELECT n.natural_court, n.label, n.chief, n.start_date, n.end_date, n.first_term, n.last_term,
               n.n_cases, list(j.last_name ORDER BY j.justice_id) AS members
        FROM natural_courts n, unnest(n.member_ids) AS m(justice_id) JOIN justices j USING (justice_id)
        GROUP BY ALL ORDER BY n.start_date
    """)


def bench(natural_court: str) -> dict | None:
    rows = _rows("""
        SELECT natural_court, label, chief, start_date, end_date, first_term, last_term, member_ids
        FROM natural_courts WHERE natural_court = ?
    """, [natural_court])
    return rows[0] if rows else None


def justices() -> list[dict]:
    return _rows("""
        SELECT justice_id, name, last_name, appointed_by, appointing_party, served, was_chief,
               first_term, last_term, round(pct_liberal, 3) AS pct_liberal
        FROM justices ORDER BY justice_id
    """)


# --- profiles --------------------------------------------------------------------------------

def justice_profile(justice_id: int, as_of_term: int) -> dict:
    """Voting record in the PROFILE_TERMS terms up to as_of_term. If the justice wasn't on the Court
    yet (a custom bench mixing eras), use their first PROFILE_TERMS terms instead."""
    j = _rows("SELECT * FROM justices WHERE justice_id = ?", [justice_id])[0]
    hi = min(max(as_of_term, j["first_term"] + PROFILE_TERMS - 1), j["last_term"])
    lo = hi - PROFILE_TERMS + 1
    window = _rows("""
        SELECT count(*) AS n_votes,
               avg(CASE direction WHEN 2 THEN 1.0 WHEN 1 THEN 0.0 END) AS pct_liberal,
               avg(CASE WHEN majority = 1 THEN 1.0 ELSE 0.0 END) AS pct_dissent
        FROM votes WHERE justice_id = ? AND term BETWEEN ? AND ?
    """, [justice_id, lo, hi])[0]
    by_issue = _rows("""
        SELECT i.name AS issue_area, count(*) AS n_votes,
               round(avg(CASE v.direction WHEN 2 THEN 1.0 WHEN 1 THEN 0.0 END), 3) AS pct_liberal,
               round(avg(CASE WHEN v.majority = 1 THEN 1.0 ELSE 0.0 END), 3) AS pct_dissent
        FROM votes v JOIN issue_areas i USING (issue_area)
        WHERE v.justice_id = ? AND v.term BETWEEN ? AND ?
        GROUP BY i.name HAVING count(*) >= 5 ORDER BY count(*) DESC
    """, [justice_id, lo, hi])
    return {
        "justice_id": justice_id, "name": j["name"], "last_name": j["last_name"], "first_term": j["first_term"],
        "appointed_by": j["appointed_by"], "appointing_party": j["appointing_party"], "served": j["served"],
        "terms": [lo, hi], "n_votes": window["n_votes"],
        "pct_liberal": round(window["pct_liberal"] or 0, 3), "pct_dissent": round(window["pct_dissent"] or 0, 3),
        "career_pct_liberal": round(j["pct_liberal"], 3), "by_issue": by_issue,
    }


# --- retrieval -------------------------------------------------------------------------------

_genai_client = None
_genai_lock = threading.Lock()


def _genai():
    """One Vertex client for the process. Created under a lock: justices retrieve in parallel threads,
    and a second client created in a race gets garbage-collected and closed while a thread still uses it."""
    global _genai_client
    with _genai_lock:
        if _genai_client is None:
            from dotenv import load_dotenv
            from google import genai
            import google.auth

            load_dotenv(DB_PATH.parent.parent / ".env")
            project = os.environ.get("GOOGLE_CLOUD_PROJECT") or google.auth.default()[1]
            _genai_client = genai.Client(vertexai=True, project=project,
                                         location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
        return _genai_client


@lru_cache(maxsize=256)
def embed_query(text: str) -> tuple[float, ...]:
    from google.genai import types

    resp = _genai().models.embed_content(
        model=EMBED_MODEL, contents=[text],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=EMBED_DIM),
    )
    return tuple(resp.embeddings[0].values)


def retrieve(justice_id: int, query: str, before: date, k: int = 6, exclude_case: str | None = None) -> list[dict]:
    """The k passages from this justice's own opinions most similar to query, decided before `before`
    (and never from exclude_case, the case being decided). At most two passages per opinion, so one
    long opinion can't crowd out the rest."""
    vec = list(embed_query(query))
    return _rows(f"""
        WITH scored AS (
            SELECT ch.chunk_id, ch.opinion_id, ch.opinion_type, ch.text, c.case_name, c.us_cite,
                   ch.date_decision, array_cosine_similarity(ch.embedding, ?::FLOAT[{EMBED_DIM}]) AS score
            FROM opinion_chunks ch JOIN cases c USING (case_id)
            WHERE ch.justice_id = ? AND ch.date_decision < ? AND ch.embedding IS NOT NULL
              AND ch.case_id IS DISTINCT FROM ?
        )
        SELECT * EXCLUDE (chunk_id) FROM scored
        QUALIFY row_number() OVER (PARTITION BY opinion_id ORDER BY score DESC) <= 2
        ORDER BY score DESC LIMIT ?
    """, [vec, justice_id, before, exclude_case, k])


# --- cases ---------------------------------------------------------------------------------

def case(case_id: str) -> dict | None:
    rows = _rows("""
        SELECT c.case_id, c.case_name, c.us_cite, c.docket, c.date_decision, c.term, c.natural_court,
               c.issue_area, i.name AS issue_area_name, c.maj_votes, c.min_votes, c.party_winning,
               c.lc_direction
        FROM cases c LEFT JOIN issue_areas i USING (issue_area)
        WHERE c.case_id = ? AND c.source = 'modern'
    """, [case_id])
    return rows[0] if rows else None


def search_cases(q: str, limit: int = 20) -> list[dict]:
    """Modern cases (1946+) whose name contains every word of q, most recent first."""
    words = [w for w in q.split() if len(w) > 1][:6]
    if not words:
        return []
    where = " AND ".join("case_name ILIKE ?" for _ in words)
    return _rows(f"""
        SELECT case_id, case_name, us_cite, date_decision, term, maj_votes, min_votes FROM cases
        WHERE source = 'modern' AND {where} ORDER BY date_decision DESC LIMIT ?
    """, [f"%{w}%" for w in words] + [limit])


def case_voters(case_id: str) -> list[int]:
    """The justices who took part in a case, by seniority (chief first)."""
    return [r["justice_id"] for r in _rows("""
        SELECT v.justice_id FROM votes v JOIN justices j USING (justice_id)
        WHERE v.case_id = ? AND v.vote IS NOT NULL ORDER BY j.first_term, v.justice_id
    """, [case_id])]


def was_chief(justice_id: int, term: int) -> bool:
    """Was this justice Chief Justice in that term? (Rehnquist was an associate justice until 1986.)"""
    row = _rows("SELECT any_value(chief) AS chief FROM cases WHERE source = 'modern' AND term = ?", [term])
    name = _rows("SELECT last_name FROM justices WHERE justice_id = ?", [justice_id])[0]["last_name"]
    return bool(row and row[0]["chief"] == name)


def actual_votes(case_id: str) -> dict:
    """How the Court really decided: winner, split, and each justice's side."""
    c = case(case_id)
    winner = {1: "petitioner", 0: "respondent"}.get(c["party_winning"]) if c else None
    loser = {"petitioner": "respondent", "respondent": "petitioner"}.get(winner)
    votes = {}
    for r in _rows("""
        SELECT j.last_name, v.majority FROM votes v JOIN justices j USING (justice_id)
        WHERE v.case_id = ? AND v.majority IS NOT NULL
    """, [case_id]):
        votes[r["last_name"]] = winner if r["majority"] == 2 else loser
    return {"case_name": c["case_name"] if c else None, "us_cite": c["us_cite"] if c else None,
            "winner": winner, "split": f"{c['maj_votes']}-{c['min_votes']}" if c else None, "votes": votes}


# --- citations -------------------------------------------------------------------------------

_CITE = re.compile(r"(\d+)\s*U\.\s?S\.\s*(\d+)")


def find_case(citation: str, latest: bool = False) -> dict | None:
    """Find a case by '410 U.S. 113' or by name ('Roe v. Wade'). Returns the earliest-decided match
    (lenient for citations: a name shared by several decisions dates to the first), or with latest=True
    the most recent one (strict: "Brown v. Board" dates to 1955, not the 1952 reargument order)."""
    order = "DESC" if latest else "ASC"
    m = _CITE.search(citation)
    if m:
        rows = _rows("""
            SELECT case_id, case_name, us_cite, date_decision FROM cases
            WHERE us_cite = ? ORDER BY date_decision LIMIT 1
        """, [f"{m.group(1)} U.S. {m.group(2)}"])
        if rows:
            return rows[0]
    parts = re.split(r"\s+v\.?\s+", re.sub(r",.*$", "", citation.strip()), maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return None
    first, second = (re.sub(r"[^A-Za-z' ]", "", p).strip() for p in parts)
    if not first or not second:
        return None
    rows = _rows(f"""
        SELECT case_id, case_name, us_cite, date_decision FROM cases
        WHERE case_name ILIKE ? AND case_name ILIKE ?
        ORDER BY date_decision {order} LIMIT 1
    """, [f"%{first.split()[0]}%v.%", f"%v.%{second.split()[0]}%"])
    return rows[0] if rows else None


def is_anachronism(citation: str, cutoff: date) -> dict:
    """{'ok': bool, 'case': ...}: ok is False when the cited case was decided on or after the cutoff."""
    case = find_case(citation)
    if case is None:
        return {"ok": True, "case": None, "note": "not found in SCDB; can't date it"}
    return {"ok": case["date_decision"] < cutoff, "case": case}
