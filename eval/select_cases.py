"""Pick the fixed eval set (eval/cases.json): contested, low-profile real cases spread across eras.

A case qualifies when it was decided by a margin of 2-4 votes (not unanimous, so "everyone agrees"
can't score well), struck nothing down and overruled nothing (landmarks a model may have memorized
tend to do one or the other), has none of its opinions in our retrieval corpus (that corpus favors
heavily cited cases), and has facts on Oyez for the framer. One case per five-term window from 1955,
chosen by a stable hash so the set doesn't change between runs. Windows take turns
preferring a petitioner win and a respondent win (falling back to the other side when a window has
none): the Court reverses most cases, and an unbalanced set would let "the petitioner always wins"
score as well as the agent. Ties (an equally divided Court) have no winner to predict and are skipped.

    uv run eval/select_cases.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scotus import data, oyez  # noqa: E402

WINDOW = 5
FIRST, LAST = 1955, 2025
# Cases fetched from CourtListener join the corpus at the next load; leave them out too
FETCHED = sorted(p.stem for p in (ROOT / "data" / "raw" / "courtlistener").glob("*-*.json"))


def main():
    picked = []
    for i, lo in enumerate(range(FIRST, LAST, WINDOW)):
        rows = data._rows("""
            SELECT c.case_id, c.case_name, c.us_cite, c.docket, c.term, c.date_decision, c.party_winning,
                   i.name AS issue_area, c.maj_votes, c.min_votes
            FROM cases c JOIN issue_areas i USING (issue_area)
            WHERE c.source = 'modern' AND c.term BETWEEN ? AND ?
              AND c.min_votes BETWEEN 2 AND 4 AND c.maj_votes > c.min_votes AND c.party_winning IN (0, 1)
              AND c.decision_direction IN (1, 2)
              AND coalesce(c.declaration_uncon, 1) = 1 AND coalesce(c.precedent_alteration, 0) = 0
              AND c.docket IS NOT NULL
              AND c.case_id NOT IN (SELECT DISTINCT case_id FROM opinion_chunks WHERE case_id IS NOT NULL)
              AND NOT list_contains(?, c.case_id)
            ORDER BY c.party_winning <> ?, md5(c.case_id) LIMIT 25
        """, [lo, lo + WINDOW - 1, FETCHED, 1 - i % 2])
        for r in rows:
            if oyez.case_facts(r["term"], r["docket"]):
                picked.append(r | {"date_decision": r["date_decision"].isoformat()})
                print(f"{r['term']}  {r['case_id']}  {r['maj_votes']}-{r['min_votes']}  {'pet' if r['party_winning'] else 'res'}  {r['issue_area']:<22} {r['case_name'][:60]}")
                break
        else:
            print(f"{lo}-{lo + WINDOW - 1}: no qualifying case with Oyez facts")
    (ROOT / "eval" / "cases.json").write_text(json.dumps(picked, indent=1) + "\n")
    print(f"{len(picked)} cases -> eval/cases.json")


if __name__ == "__main__":
    main()
