"""Pick the post-cutoff holdout set (eval/holdout.json): recent cases the model can't recall.

Every case in eval/cases.json turned out to be memorized: asked with no documents, the model named the
winner and the exact split of all of them. Cases decided after the model's training ended can't be
memorized, so a right answer there is a real prediction.

Candidates are contested cases (decided by 2+ votes, not unanimous, no ties) from the 2024 and 2025
terms with facts on Oyez. Each is put to the closed-book probe PROBES times; a case is kept only if
the probe never names the winner. ("Unknown" or a wrong guess both count as not recalled; a model that
guesses the petitioner every time would otherwise keep only respondent wins, so the balance of
winners is printed for a check.) The kept cases are then balanced, every respondent win and as many
petitioner wins chosen by a stable hash, so "the petitioner always wins" scores 50%.

    uv run eval/select_holdout.py                                   # 2024-25, balanced -> eval/holdout.json
    uv run eval/select_holdout.py --terms 2023,2024,2025 --natural --out eval/holdout_all.json
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from run_eval import recall  # noqa: E402  (loads .env and the probe agent)
from scotus import data, oyez  # noqa: E402

PROBES = 2


def balance(cases: list[dict]) -> list[dict]:
    """Equal numbers of petitioner and respondent wins; the extras dropped by a stable hash."""
    by_side = {w: sorted((c for c in cases if c["party_winning"] == w),
                         key=lambda c: hashlib.md5(c["case_id"].encode()).hexdigest()) for w in (0, 1)}
    n = min(len(v) for v in by_side.values())
    return sorted(by_side[0][:n] + by_side[1][:n], key=lambda c: c["date_decision"])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", default="2024,2025")
    ap.add_argument("--natural", action="store_true", help="keep the real mix of winners (don't balance)")
    ap.add_argument("--out", default="eval/holdout.json")
    args = ap.parse_args()
    terms = [int(t) for t in args.terms.split(",")]
    rows = data._rows("""
        SELECT c.case_id, c.case_name, c.us_cite, c.docket, c.term, c.date_decision, c.party_winning,
               i.name AS issue_area, c.maj_votes, c.min_votes
        FROM cases c JOIN issue_areas i USING (issue_area)
        WHERE c.source = 'modern' AND c.term IN (SELECT unnest(?))
          AND c.min_votes >= 2 AND c.maj_votes > c.min_votes AND c.party_winning IN (0, 1)
          AND c.docket IS NOT NULL
        ORDER BY c.date_decision
    """, [terms])
    rows = [r | {"date_decision": r["date_decision"].isoformat()} for r in rows]
    with_facts = [r for r in rows if await asyncio.to_thread(oyez.case_facts, r["term"], r["docket"])]
    print(f"{len(rows)} contested cases in terms {terms}; {len(with_facts)} with Oyez facts; probing x{PROBES}")

    sem = asyncio.Semaphore(6)

    async def probe_case(r):
        actual = data.actual_votes(r["case_id"])
        async with sem:
            answers = [await recall(r, actual) for _ in range(PROBES)]
        return r, answers

    kept = []
    for r, answers in await asyncio.gather(*(probe_case(r) for r in with_facts)):
        recalled = any(a["recalls_winner"] for a in answers)
        errored = any(a["recalls_winner"] is None for a in answers)
        tag = "error" if errored else ("recalled" if recalled else "KEEP")
        print(f"  {r['case_id']}  {r['maj_votes']}-{r['min_votes']} {'pet' if r['party_winning'] else 'res'}  "
              f"{tag:<8} {[(a.get('winner'), a.get('split')) for a in answers]}  {r['case_name'][:55]}")
        if not recalled and not errored:
            kept.append(r)
    pet = sum(r["party_winning"] for r in kept)
    print(f"{len(kept)} not recalled ({pet} petitioner wins, {len(kept) - pet} respondent wins)")
    if not args.natural:
        kept = balance(kept)
    (ROOT / args.out).write_text(json.dumps(kept, indent=1) + "\n")
    print(f"{len(kept)} cases -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
