"""Score the agent on a case set by pooling runs from several saved eval files.

The natural-mix holdout (eval/holdout_all.json) contains the 32 balanced holdout cases, which were
already run, plus 24 more. Rather than paying to run the 32 again, this pools every saved run of the
same configuration and scores each case set from them. Each case counts equally: its score is the share
of its runs that got it right, so a case run three times doesn't outweigh a case run once. Failed runs
aren't scored.

    uv run eval/natural_scores.py eval/results/eval_holdout_2024_*.json eval/results/eval_holdout_new_*.json
    uv run eval/natural_scores.py --cases eval/holdout_all.json --terms 2024 FILES...
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def score(case_ids: list[str], info: dict, runs: dict) -> dict:
    ids = [c for c in case_ids if runs.get(c)]
    if not ids:
        return {}
    rate = {c: sum(r["winner"] == info[c]["actual_winner"] for r in runs[c]) / len(runs[c]) for c in ids}
    pet = [c for c in ids if info[c]["actual_winner"] == "petitioner"]
    res = [c for c in ids if info[c]["actual_winner"] == "respondent"]
    hit = tot = 0
    for c in ids:
        for r in runs[c]:
            for j, v in r["votes"].items():
                a = info[c]["actual_votes"].get(j)
                if a:
                    tot += 1
                    hit += v == a
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    pet_right, res_right = mean([rate[c] for c in pet]), mean([rate[c] for c in res])
    ideo = [info[c]["ideology_winner"] == info[c]["actual_winner"] for c in ids]
    ideo_votes = sum(info[c]["ideology_hits"][0] for c in ids) / sum(info[c]["ideology_hits"][1] for c in ids)
    return {
        "cases": len(ids), "runs": sum(len(runs[c]) for c in ids),
        "petitioner_wins": len(pet), "respondent_wins": len(res),
        "agent": {
            "outcome": round(mean(list(rate.values())), 3),
            "balanced_outcome": round((pet_right + res_right) / 2, 3) if pet and res else None,
            "petitioner_wins_right": round(pet_right, 3) if pet else None,
            "respondent_wins_right": round(res_right, 3) if res else None,
            "votes": round(hit / tot, 3),
            "picks_petitioner": round(mean([mean([r["winner"] == "petitioner" for r in runs[c]]) for c in ids]), 3),
        },
        "always_petitioner": round(len(pet) / len(ids), 3),
        "ideology": {"outcome": round(mean(ideo), 3), "votes": round(ideo_votes, 3)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cases", default="eval/holdout_all.json")
    args = ap.parse_args()
    case_ids = [c["case_id"] for c in json.loads((ROOT / args.cases).read_text())]
    info, runs = {}, {}
    for f in args.files:
        d = json.loads(Path(f).read_text())
        for c in d["cases"]:
            info[c["case_id"]] = c
        for r in d["runs"]:
            if r["variant"] == "real" and not r["error"] and r["winner"] is not None:
                runs.setdefault(r["case_id"], []).append(r)
    missing = [c for c in case_ids if not runs.get(c)]
    if missing:
        print(f"no scored runs for {len(missing)} cases: {missing}", file=sys.stderr)
    out = {"case_set": args.cases, "files": [Path(f).name for f in args.files]}
    terms = sorted({info[c]["term"] for c in case_ids if c in info})
    out["all"] = score(case_ids, info, runs)
    for t in terms:
        out[str(t)] = score([c for c in case_ids if c in info and info[c]["term"] == t], info, runs)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
