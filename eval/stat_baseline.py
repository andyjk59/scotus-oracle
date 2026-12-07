"""A trained statistical benchmark: logistic regression on 30+ years of Supreme Court votes.

The agent should beat a model that never reads the case. This one predicts each justice's vote (for
the petitioner or not) from facts known before the decision, in the spirit of published SCOTUS
prediction models, and the case outcome as the majority of those votes:
  - the justice's own record over the 5 previous terms: share of votes for the petitioner, share
    coded liberal overall and in this issue area
  - the direction of the decision below (liberal / conservative), and its interaction with the
    justice's lean: a conservative justice reviewing a liberal decision tends to reverse
  - which court the case came from, the petitioner and respondent types, why cert was granted,
    jurisdiction, issue area, and whether the lower court was divided
  - the whole Court's reversal rate over the 5 previous terms

Pure Python (no numpy): features are one-hot or numeric, fit by stochastic gradient descent with L2.
Trained on terms TRAIN_FROM..TRAIN_TO, then scored on the eval case sets.

    uv run eval/stat_baseline.py
"""

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scotus import data  # noqa: E402

TRAIN_FROM, TRAIN_TO = 1990, 2022
EPOCHS, LR, L2 = 8, 0.05, 1e-5
CATEGORICAL = ["case_source", "petitioner_type", "respondent_type", "cert_reason", "jurisdiction",
               "issue_area", "lc_direction", "lc_disagreement", "case_origin"]
MIN_COUNT = 30  # rarer category values share one "other" slot
JUSTICE_X_BELOW = True
VALIDATE = (1990, 2018, 2019, 2022)  # choose features on this split, never on the holdout

ROWS_SQL = """
WITH v AS (
    SELECT v.case_id, v.justice_id, v.term, c.issue_area,
           CASE WHEN (v.majority = 2 AND c.party_winning = 1) OR (v.majority = 1 AND c.party_winning = 0)
                THEN 1 ELSE 0 END AS vote_pet,
           CASE v.direction WHEN 2 THEN 1.0 WHEN 1 THEN 0.0 END AS lib
    FROM votes v JOIN cases c USING (case_id)
    WHERE c.source = 'modern' AND v.majority IS NOT NULL AND c.party_winning IN (0, 1)
),
jt AS (   -- per justice per term
    SELECT justice_id, term, count(*) AS n, sum(vote_pet) AS pet, sum(lib) AS lib, count(lib) AS nlib
    FROM v GROUP BY ALL
),
jprior AS (   -- the 5 terms before
    SELECT justice_id, term,
           sum(pet) OVER w / nullif(sum(n) OVER w, 0) AS j_pet,
           sum(lib) OVER w / nullif(sum(nlib) OVER w, 0) AS j_lib,
           sum(n) OVER w AS j_n
    FROM jt WINDOW w AS (PARTITION BY justice_id ORDER BY term RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING)
),
ji AS (   -- per justice per issue area per term
    SELECT justice_id, issue_area, term, sum(lib) AS lib, count(lib) AS nlib FROM v GROUP BY ALL
),
iprior AS (   -- career to date in this issue area
    SELECT justice_id, issue_area, term,
           sum(lib) OVER w / nullif(sum(nlib) OVER w, 0) AS j_issue_lib, sum(nlib) OVER w AS j_issue_n
    FROM ji WINDOW w AS (PARTITION BY justice_id, issue_area ORDER BY term
                         RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
),
ct AS (SELECT term, avg(party_winning) AS rev FROM cases
       WHERE source = 'modern' AND party_winning IN (0, 1) GROUP BY term),
cprior AS (SELECT term, avg(rev) OVER (ORDER BY term RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING) AS court_rev FROM ct)
SELECT v.case_id, v.justice_id, j.last_name, v.term, v.vote_pet,
       coalesce(p.j_pet, 0.65) AS j_pet, coalesce(p.j_lib, 0.5) AS j_lib, coalesce(p.j_n, 0) AS j_n,
       coalesce(i.j_issue_lib, p.j_lib, 0.5) AS j_issue_lib, coalesce(cp.court_rev, 0.65) AS court_rev,
       c.case_source, c.petitioner_type, c.respondent_type, c.cert_reason, c.jurisdiction, c.issue_area,
       c.lc_direction, c.lc_disagreement, c.case_origin
FROM v JOIN cases c USING (case_id)
JOIN justices j USING (justice_id)
LEFT JOIN jprior p ON p.justice_id = v.justice_id AND p.term = v.term
LEFT JOIN iprior i ON i.justice_id = v.justice_id AND i.issue_area = v.issue_area AND i.term = v.term
LEFT JOIN cprior cp ON cp.term = v.term
WHERE c.source = 'modern'
ORDER BY v.case_id, v.justice_id   -- fixed order, so the SGD shuffle (seeded) is reproducible
"""


def features(r: dict, vocab: dict) -> dict[str, float]:
    lean = r["j_issue_lib"] - 0.5
    below = {2: 1.0, 1: -1.0}.get(r["lc_direction"], 0.0)  # +1 liberal decision below, -1 conservative
    f = {
        "bias": 1.0,
        "j_pet": r["j_pet"] - 0.65,
        "j_lib": r["j_lib"] - 0.5,
        "j_issue_lib": lean,
        "court_rev": r["court_rev"] - 0.65,
        "rookie": 1.0 if r["j_n"] < 50 else 0.0,
        # The key interaction: a justice leaning against the direction of the decision below votes to reverse
        "below_x_lean": -below * lean,
        "below_x_lib": -below * (r["j_lib"] - 0.5),
    }
    if JUSTICE_X_BELOW:  # each justice's own habit with liberal vs conservative decisions below
        f[f"justice={r['justice_id']}|below={r['lc_direction']}"] = 1.0
        f[f"justice={r['justice_id']}"] = 1.0
    for col in CATEGORICAL:
        val = r[col]
        key = f"{col}={val}" if f"{col}={val}" in vocab else f"{col}=other"
        f[key] = 1.0
    return f


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def fit(rows: list[dict], vocab: dict) -> dict[str, float]:
    w: dict[str, float] = {}
    rng = random.Random(0)
    xs = [(features(r, vocab), r["vote_pet"]) for r in rows]
    for epoch in range(EPOCHS):
        rng.shuffle(xs)
        lr = LR / (1 + epoch)
        for f, y in xs:
            p = sigmoid(sum(w.get(k, 0.0) * v for k, v in f.items()))
            g = p - y
            for k, v in f.items():
                w[k] = w.get(k, 0.0) - lr * (g * v + L2 * w.get(k, 0.0))
    return w


def predict(w: dict, r: dict, vocab: dict) -> float:
    return sigmoid(sum(w.get(k, 0.0) * v for k, v in features(r, vocab).items()))


def score(name: str, case_ids: list[str], by_case: dict, w: dict, vocab: dict) -> dict:
    """Case outcome = majority of predicted votes. Also vote accuracy and balanced outcome accuracy."""
    hits = tot = 0
    outcome = {"petitioner": [0, 0], "respondent": [0, 0]}  # [right, total] by real winner
    for cid in case_ids:
        rows = by_case.get(cid, [])
        if not rows:
            continue
        preds = {r["last_name"]: predict(w, r, vocab) >= 0.5 for r in rows}
        for r in rows:
            tot += 1
            hits += preds[r["last_name"]] == bool(r["vote_pet"])
        pet = sum(preds.values())
        guess = "petitioner" if pet > len(preds) - pet else "respondent"
        real = data.actual_votes(cid)["winner"]
        outcome[real][1] += 1
        outcome[real][0] += guess == real
    n = sum(t for _, t in outcome.values())
    right = sum(r for r, _ in outcome.values())
    per_side = [r / t for r, t in outcome.values() if t]
    return {"set": name, "cases": n, "outcome": round(right / n, 3),
            "balanced_outcome": round(sum(per_side) / len(per_side), 3),
            "petitioner_wins_right": round(outcome["petitioner"][0] / max(1, outcome["petitioner"][1]), 3),
            "respondent_wins_right": round(outcome["respondent"][0] / max(1, outcome["respondent"][1]), 3),
            "votes": round(hits / tot, 3), "always_petitioner": round(outcome["petitioner"][1] / n, 3)}


def main():
    global JUSTICE_X_BELOW
    rows = data._rows(ROWS_SQL)
    by_case: dict[str, list[dict]] = {}
    for r in rows:
        by_case.setdefault(r["case_id"], []).append(r)

    # Feature choice on a validation split (train 1990-2018, score 2019-2022 contested cases)
    a, b, c, d = VALIDATE
    val_cases = [r["case_id"] for r in data._rows(f"""
        SELECT case_id FROM cases WHERE source = 'modern' AND term BETWEEN {c} AND {d}
          AND min_votes >= 2 AND maj_votes > min_votes AND party_winning IN (0, 1)""")]
    vtrain = [r for r in rows if a <= r["term"] <= b]
    vvocab = {k for k, n in Counter(f"{col}={r[col]}" for r in vtrain for col in CATEGORICAL).items() if n >= MIN_COUNT}
    best = None
    for flag in (False, True):
        JUSTICE_X_BELOW = flag
        v = score(f"validation {c}-{d} contested, justice x below={flag}", val_cases, by_case, fit(vtrain, vvocab), vvocab)
        print(json.dumps(v))
        if best is None or v["votes"] > best[1]:
            best = (flag, v["votes"])
    JUSTICE_X_BELOW = best[0]
    print(f"chosen on validation: justice x below = {JUSTICE_X_BELOW}")

    train = [r for r in rows if TRAIN_FROM <= r["term"] <= TRAIN_TO]
    counts = Counter(f"{c}={r[c]}" for r in train for c in CATEGORICAL)
    vocab = {k for k, n in counts.items() if n >= MIN_COUNT}
    print(f"training on {len(train):,} votes, terms {TRAIN_FROM}-{TRAIN_TO}, {len(vocab)} category values")
    w = fit(train, vocab)

    holdout = [c["case_id"] for c in json.loads((ROOT / "eval" / "holdout.json").read_text())]
    natural = [c["case_id"] for c in json.loads((ROOT / "eval" / "holdout_all.json").read_text())]
    contested = [r["case_id"] for r in data._rows("""
        SELECT case_id FROM cases WHERE source = 'modern' AND term IN (2023, 2024, 2025)
          AND min_votes >= 2 AND maj_votes > min_votes AND party_winning IN (0, 1)""")]
    every = [r["case_id"] for r in data._rows("""
        SELECT case_id FROM cases WHERE source = 'modern' AND term IN (2023, 2024, 2025)
          AND party_winning IN (0, 1)""")]
    train_contested = [r["case_id"] for r in data._rows(f"""
        SELECT case_id FROM cases WHERE source = 'modern' AND term BETWEEN {TRAIN_FROM} AND {TRAIN_TO}
          AND min_votes >= 2 AND maj_votes > min_votes AND party_winning IN (0, 1)""")]
    results = [
        score("training cases, contested (in-sample)", train_contested, by_case, w, vocab),
        score("eval/holdout.json: 32 balanced 2024-25 cases (same as the agent)", holdout, by_case, w, vocab),
        score("holdout 2024 term (dev)", [c for c in holdout if c.startswith("2024")], by_case, w, vocab),
        score("holdout 2025 term (test)", [c for c in holdout if c.startswith("2025")], by_case, w, vocab),
        score("eval/holdout_all.json: 56 unrecalled 2023-25 cases, natural mix (same as the agent)",
              natural, by_case, w, vocab),
        score("holdout_all 2024 term (dev)", [c for c in natural if c.startswith("2024")], by_case, w, vocab),
        score("holdout_all 2025 term (test)", [c for c in natural if c.startswith("2025")], by_case, w, vocab),
        score("all contested 2023-25 cases, natural mix", contested, by_case, w, vocab),
        score("every 2023-25 case incl. unanimous, natural mix", every, by_case, w, vocab),
    ]
    for r in results:
        print(json.dumps(r))
    top = sorted(w.items(), key=lambda kv: -abs(kv[1]))[:12]
    print("largest weights:", ", ".join(f"{k} {v:+.2f}" for k, v in top))
    out = ROOT / "eval" / "results" / "stat_baseline.json"
    out.write_text(json.dumps({"train_terms": [TRAIN_FROM, TRAIN_TO], "results": results,
                               "weights": dict(sorted(w.items()))}, indent=1) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
