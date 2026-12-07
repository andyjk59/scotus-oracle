# data/scotus.duckdb

Built offline by the scripts in `build/` (see README). The deployed app opens it read-only.

| Table | Grain | Key columns |
|---|---|---|
| `justices` | one per justice since 1946 (40) | `justice_id` (SCDB id), `name`, `last_name`, `appointed_by`, `appointing_party`, `first_term`, `last_term`, `pct_liberal` (career) |
| `cases` | one per decision, 1791-present (~29k) | `case_id` (SCDB, e.g. `1972-048`), `us_cite`, `case_name`, `docket`, `date_decision`, `term`, `issue_area`, `decision_direction`, `maj_votes`, `min_votes`, `maj_opin_writer`, `precedent_alteration`, `declaration_uncon`, `law_type`, `source` (`modern` 1946+ / `legacy`) |
| `votes` | one per justice per case, 1946+ (~84k) | `case_id`, `justice_id`, `date_decision`, `term`, `natural_court`, `issue_area`, `vote`, `opinion`, `direction`, `majority` |
| `justice_terms` | justice x term | `n_votes`, `pct_liberal` |
| `justice_issues` | justice x issue area (career) | `n_votes`, `pct_liberal`, `pct_dissent` |
| `natural_courts` | one per unchanged lineup (36) | `natural_court`, `label` ("Warren Court, 1962-1965"), `chief`, `start_date`, `end_date`, `first_term`, `last_term`, `member_ids` |
| `issue_areas` | SCDB code -> name | `issue_area`, `name` |
| `opinions` | one per justice per case they wrote in (fetched subset) | `opinion_id`, `case_id`, `justice_id`, `opinion_type` (majority / dissent / concurrence / concurrence-dissent / plurality), `score` (influence percentile), `source` (cap / courtlistener / scotusgov), `selected` (text lives in `opinion_chunks`) |
| `opinion_chunks` | ~1,500-char passages of selected opinions | `chunk_id`, `opinion_id`, `justice_id`, `case_id`, `date_decision`, `opinion_type`, `text`, `embedding FLOAT[768]` (Vertex text-embedding-005) |

## SCDB codes used

- `votes.direction`: 1 = conservative, 2 = liberal (SCDB's coding of the outcome the justice voted for)
- `votes.majority`: 1 = dissent, 2 = majority
- `votes.vote`: 1 voted with majority, 2 dissent, 3 regular concurrence, 4 special concurrence, 5 judgment of the Court, 6 dissent from denial of cert, 7 jurisdictional dissent, 8 equally divided
- `votes.opinion`: 1 no opinion, 2 wrote an opinion, 3 co-authored
- `cases.law_type`: 1 Constitution, 2 constitutional amendment, 3 federal statute, 4 court rules, 5 other federal rule, 6 infrequently litigated statutes, 8 state or local law, 9 no legal provision
- `cases.precedent_alteration`: 1 = the decision says it overrules a precedent
- `cases.declaration_uncon`: 1 none, 2 act of Congress, 3 state/territorial law, 4 municipal ordinance

Full codebook: http://scdb.wustl.edu/documentation.php

## Retrieval

```sql
SELECT c.case_name, ch.opinion_type, ch.text,
       array_cosine_similarity(ch.embedding, ?::FLOAT[768]) AS score
FROM opinion_chunks ch JOIN cases c USING (case_id)
WHERE ch.justice_id = ? AND ch.date_decision < ?   -- only precedent that existed for that bench
ORDER BY score DESC LIMIT 6
```

## Sources

- Supreme Court Database (Spaeth et al.), release 2026_01 and Legacy 07, http://scdb.wustl.edu
- Caselaw Access Project, Harvard Law School Library, https://static.case.law (opinions through 2014)
- Supreme Court of the United States, https://www.supremecourt.gov (opinion PDFs, 2020 term on)
- CourtListener, Free Law Project, https://www.courtlistener.com (opinions, 2014-2020)
