"""Re-score a saved eval run on a subset of terms (dev = 2024, test = 2025 for the holdout).

    uv run eval/split_scores.py eval/results/eval_holdout_*.json
"""

import json
import sys


def scores(path: str, term: int) -> dict:
    d = json.load(open(path))
    cases = {c["case_id"]: c for c in d["cases"] if c["term"] == term}
    every = [r for r in d["runs"] if r["case_id"] in cases and r["variant"] == "real"]
    runs = [r for r in every if not r["error"] and r["winner"] is not None]  # failed runs aren't scored
    if not runs:
        return {}
    cases = {cid: c for cid, c in cases.items() if any(r["case_id"] == cid for r in runs)}
    by_case = {cid: [r for r in runs if r["case_id"] == cid] for cid in cases}
    right = {cid: [r["winner"] == cases[cid]["actual_winner"] for r in rs] for cid, rs in by_case.items()}
    hit = tot = 0
    for r in runs:
        for j, v in r["votes"].items():
            a = cases[r["case_id"]]["actual_votes"].get(j)
            if a:
                tot += 1
                hit += v == a
    res = [r for r in runs if cases[r["case_id"]]["actual_winner"] == "respondent"]
    pet = [r for r in runs if cases[r["case_id"]]["actual_winner"] == "petitioner"]
    return {
        "cases": len(cases), "runs": len(runs), "unscored": len(every) - len(runs), "outcome": round(sum(map(sum, right.values())) / len(runs), 3),
        "pass_k": round(sum(all(v) for v in right.values()) / len(cases), 3),
        "votes": round(hit / tot, 3),
        "agreement": round(sum(len({r["winner"] for r in rs}) == 1 for rs in by_case.values()) / len(cases), 3),
        "petitioner_wins_right": round(sum(r["winner"] == "petitioner" for r in pet) / max(1, len(pet)), 3),
        "respondent_wins_right": round(sum(r["winner"] == "respondent" for r in res) / max(1, len(res)), 3),
        "picks_petitioner": round(sum(r["winner"] == "petitioner" for r in runs) / len(runs), 3),
    }


if __name__ == "__main__":
    for path in sys.argv[1:]:
        for term in (2024, 2025):
            s = scores(path, term)
            if s:
                print(path.split("/")[-1], term, s)
