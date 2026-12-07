"""Build data/scotus.duckdb's SCDB tables from the raw CSVs (run build/fetch_scdb.py first).

Tables
  justices        one row per justice since 1946, with career vote stats
  cases           every decision 1791-present (modern + legacy SCDB), for dating precedents
  votes           one row per justice per case, 1946 term onward
  justice_terms   per justice per term: votes cast, share of votes SCDB codes as liberal
  justice_issues  per justice per issue area: same, over the whole career
  natural_courts  each stretch with an unchanged lineup, with its members and dates
  issue_areas     SCDB issue-area codes -> names

Ideology here is the share of a justice's votes that SCDB codes as liberal (direction = 2), computed
per term and per issue area. It stands in for Martin-Quinn scores, whose site blocks scripted downloads.

Run: uv run build/build_db.py
"""

import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "scdb"
DB = ROOT / "data" / "scotus.duckdb"
JUSTICE_CSV = RAW / "SCDB_2026_01_justiceCentered_Citation.csv"
CASE_CSV = RAW / "SCDB_2026_01_caseCentered_Citation.csv"
LEGACY_CSV = RAW / "SCDB_Legacy_07_caseCentered_Citation.csv"

ISSUE_AREAS = {
    1: "Criminal Procedure", 2: "Civil Rights", 3: "First Amendment", 4: "Due Process",
    5: "Privacy", 6: "Attorneys", 7: "Unions", 8: "Economic Activity", 9: "Judicial Power",
    10: "Federalism", 11: "Interstate Relations", 12: "Federal Taxation", 13: "Miscellaneous",
    14: "Private Action",
}


def read_csv(path: Path) -> str:
    # all_varchar: SCDB mixes codes and blanks; we cast what we need.
    # The modern files are UTF-8; the legacy file is Latin-1 (it has raw section signs).
    encoding = "latin-1" if "Legacy" in path.name else "utf-8"
    return f"read_csv('{path}', header=true, all_varchar=true, encoding='{encoding}')"


def main() -> None:
    for p in (JUSTICE_CSV, CASE_CSV, LEGACY_CSV):
        if not p.exists():
            raise SystemExit(f"missing {p}; run build/fetch_scdb.py")

    con = duckdb.connect(str(DB))
    con.execute("PRAGMA threads=4")

    con.execute("CREATE OR REPLACE TABLE issue_areas (issue_area INTEGER PRIMARY KEY, name VARCHAR)")
    con.executemany("INSERT INTO issue_areas VALUES (?, ?)", list(ISSUE_AREAS.items()))

    # --- cases: modern + legacy, one row per case -------------------------------------------
    case_cols = """
        caseId AS case_id,
        nullif(usCite, '') AS us_cite,
        caseName AS case_name,
        nullif(docket, '') AS docket,
        strptime(dateDecision, '%m/%d/%Y')::DATE AS date_decision,
        TRY_CAST(term AS INTEGER) AS term,
        naturalCourt AS natural_court,
        chief,
        TRY_CAST(issueArea AS INTEGER) AS issue_area,
        TRY_CAST(decisionDirection AS INTEGER) AS decision_direction,
        TRY_CAST(majVotes AS INTEGER) AS maj_votes,
        TRY_CAST(minVotes AS INTEGER) AS min_votes,
        TRY_CAST(majOpinWriter AS INTEGER) AS maj_opin_writer,
        TRY_CAST(precedentAlteration AS INTEGER) AS precedent_alteration,
        TRY_CAST(declarationUncon AS INTEGER) AS declaration_uncon,
        TRY_CAST(lawType AS INTEGER) AS law_type,
        TRY_CAST(partyWinning AS INTEGER) AS party_winning,  -- 1 petitioner won, 0 respondent, 2 unclear
        -- Known before the Court rules (features for prediction, never the outcome):
        TRY_CAST(lcDispositionDirection AS INTEGER) AS lc_direction,  -- decision below: 1 conservative, 2 liberal, 3 unspecifiable
        TRY_CAST(lcDisposition AS INTEGER) AS lc_disposition,
        TRY_CAST(lcDisagreement AS INTEGER) AS lc_disagreement,      -- 1 if the lower court had a dissent
        TRY_CAST(caseSource AS INTEGER) AS case_source,              -- the court whose decision is reviewed
        TRY_CAST(caseOrigin AS INTEGER) AS case_origin,
        TRY_CAST(certReason AS INTEGER) AS cert_reason,
        TRY_CAST(jurisdiction AS INTEGER) AS jurisdiction,
        TRY_CAST(petitioner AS INTEGER) AS petitioner_type,
        TRY_CAST(respondent AS INTEGER) AS respondent_type,
        TRY_CAST(issue AS INTEGER) AS issue
    """
    con.execute(f"""
        CREATE OR REPLACE TABLE cases AS
        SELECT {case_cols}, 'modern' AS source FROM {read_csv(CASE_CSV)}
        UNION ALL
        SELECT {case_cols}, 'legacy' AS source FROM {read_csv(LEGACY_CSV)}
    """)
    # A case can appear once per docket in the citation file; keep one row per case_id
    con.execute("""
        CREATE OR REPLACE TABLE cases AS
        SELECT * FROM cases QUALIFY row_number() OVER (PARTITION BY case_id ORDER BY us_cite NULLS LAST) = 1
    """)

    # --- votes: modern justice-centered -------------------------------------------------------
    con.execute(f"""
        CREATE OR REPLACE TABLE votes AS
        SELECT
            caseId AS case_id,
            TRY_CAST(justice AS INTEGER) AS justice_id,
            strptime(dateDecision, '%m/%d/%Y')::DATE AS date_decision,
            TRY_CAST(term AS INTEGER) AS term,
            naturalCourt AS natural_court,
            TRY_CAST(issueArea AS INTEGER) AS issue_area,
            TRY_CAST(vote AS INTEGER) AS vote,            -- 1 majority, 2 dissent, 3/4 concurrence, ...
            TRY_CAST(opinion AS INTEGER) AS opinion,      -- 1 none, 2 wrote one, 3 co-authored
            TRY_CAST(direction AS INTEGER) AS direction,  -- 1 conservative, 2 liberal (SCDB coding)
            TRY_CAST(majority AS INTEGER) AS majority     -- 1 dissent, 2 majority
        FROM {read_csv(JUSTICE_CSV)}
        WHERE justice IS NOT NULL AND justice <> ''
    """)

    # --- justices ---------------------------------------------------------------------------
    justices = json.loads((ROOT / "build" / "justices.json").read_text())
    con.execute("""
        CREATE OR REPLACE TABLE justices (
            justice_id INTEGER PRIMARY KEY, scdb_name VARCHAR, name VARCHAR, last_name VARCHAR,
            appointed_by VARCHAR, appointing_party VARCHAR, served VARCHAR, was_chief BOOLEAN,
            first_term INTEGER, last_term INTEGER, n_votes INTEGER, pct_liberal DOUBLE
        )
    """)
    con.executemany(
        "INSERT INTO justices VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)",
        [(j["id"], j["scdb"], j["name"], j["last"], j["appointed_by"], j["party"], j["served"],
          bool(j.get("chief"))) for j in justices],
    )
    con.execute("""
        UPDATE justices SET first_term = s.first_term, last_term = s.last_term,
                            n_votes = s.n_votes, pct_liberal = s.pct_liberal
        FROM (
            SELECT justice_id, min(term) AS first_term, max(term) AS last_term, count(*) AS n_votes,
                   avg(CASE direction WHEN 2 THEN 1.0 WHEN 1 THEN 0.0 END) AS pct_liberal
            FROM votes GROUP BY justice_id
        ) s
        WHERE justices.justice_id = s.justice_id
    """)
    missing = con.execute("""
        SELECT DISTINCT v.justice_id FROM votes v LEFT JOIN justices j USING (justice_id)
        WHERE j.justice_id IS NULL
    """).fetchall()
    if missing:
        raise SystemExit(f"justices.json is missing SCDB justice ids {missing}")

    # --- ideology proxies -------------------------------------------------------------------
    con.execute("""
        CREATE OR REPLACE TABLE justice_terms AS
        SELECT justice_id, term, count(*) AS n_votes,
               avg(CASE direction WHEN 2 THEN 1.0 WHEN 1 THEN 0.0 END) AS pct_liberal
        FROM votes GROUP BY justice_id, term ORDER BY justice_id, term
    """)
    con.execute("""
        CREATE OR REPLACE TABLE justice_issues AS
        SELECT justice_id, issue_area, count(*) AS n_votes,
               avg(CASE direction WHEN 2 THEN 1.0 WHEN 1 THEN 0.0 END) AS pct_liberal,
               avg(CASE WHEN majority = 1 THEN 1.0 ELSE 0.0 END) AS pct_dissent
        FROM votes WHERE issue_area IS NOT NULL
        GROUP BY justice_id, issue_area ORDER BY justice_id, issue_area
    """)

    # --- natural courts ---------------------------------------------------------------------
    con.execute("""
        CREATE OR REPLACE TABLE natural_courts AS
        -- A member votes in a real share of the court's cases. SCDB files a few cases under the wrong
        -- natural court (one June 2019 case sits in 1706, so Kavanaugh would join Kennedy's last
        -- court and stretch it to 2019); those stray votes are left out of members and dates.
        WITH counts AS (
            SELECT natural_court, justice_id, count(DISTINCT case_id) AS n,
                   max(count(DISTINCT case_id)) OVER (PARTITION BY natural_court) AS top
            FROM votes GROUP BY natural_court, justice_id
        ),
        stray AS (
            SELECT DISTINCT v.case_id FROM votes v JOIN counts c USING (natural_court, justice_id)
            WHERE c.n < 0.2 * c.top
        ),
        spans AS (
            SELECT v.natural_court, any_value(c.chief) AS chief,
                   min(v.date_decision) AS start_date, max(v.date_decision) AS end_date,
                   min(v.term) AS first_term, max(v.term) AS last_term,
                   list(DISTINCT v.justice_id ORDER BY v.justice_id) AS member_ids,
                   count(DISTINCT v.case_id) AS n_cases
            FROM votes v JOIN cases c USING (case_id)
            WHERE v.case_id NOT IN (SELECT case_id FROM stray)
            GROUP BY v.natural_court
        )
        SELECT natural_court, chief, start_date, end_date, first_term, last_term, member_ids,
               len(member_ids) AS n_members, n_cases,
               chief || ' Court, ' || year(start_date) || '-' || year(end_date) AS label
        FROM spans ORDER BY start_date
    """)

    for t in ("cases", "votes", "justices", "justice_terms", "justice_issues", "natural_courts"):
        print(f"{t:16s} {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>8,} rows")
    con.close()
    print(f"done -> {DB}")


if __name__ == "__main__":
    main()
