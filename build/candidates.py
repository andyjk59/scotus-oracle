"""Shared by the opinion fetchers: which cases to fetch opinions from, for each justice.

A justice's persona should reflect how they thought during whatever bench the user picks, so
candidates are spread across their career: for each 5-term window, the cases where they wrote an
opinion, constitutional cases first, then the most closely divided. The fetchers rank the
candidates by citation influence and keep the top few per window.
"""

import duckdb

WINDOW_TERMS = 5


def candidates(
    con: duckdb.DuckDBPyConnection,
    date_from: str,
    date_to: str,
    per_window: int,
) -> list[dict]:
    """Cases (one row per justice-case) where the justice wrote an opinion, between two dates."""
    rows = con.execute(
        f"""
        WITH authored AS (
            SELECT v.justice_id, v.case_id, v.term, v.vote, c.us_cite, c.docket, c.case_name,
                   c.date_decision, c.law_type, c.min_votes,
                   v.term // {WINDOW_TERMS} AS term_window
            FROM votes v JOIN cases c USING (case_id)
            WHERE v.opinion = 2 AND c.date_decision BETWEEN ?::DATE AND ?::DATE
        )
        SELECT * FROM authored
        QUALIFY row_number() OVER (
            PARTITION BY justice_id, term_window
            ORDER BY (law_type IN (1, 2)) DESC, min_votes DESC NULLS LAST, case_id
        ) <= ?
        ORDER BY justice_id, term
        """,
        [date_from, date_to, per_window],
    ).fetchall()
    cols = [d[0] for d in con.description]
    return [dict(zip(cols, r)) for r in rows]
