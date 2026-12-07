"""Case facts for Case mode, from the Oyez API (api.oyez.org, no key).

Only the facts and the question presented are used. Oyez also has the outcome ("conclusion") and
who won; those are never read, so the justices can't be handed the answer.
"""

import html
import re
from functools import lru_cache

import httpx

API = "https://api.oyez.org/cases"
TAG = re.compile(r"<[^>]+>")


def _text(s: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", s or ""))).strip()


@lru_cache(maxsize=512)
def case_facts(term: int, docket: str) -> dict | None:
    """{name, petitioner, respondent, facts, question} or None if Oyez doesn't have it."""
    docket = docket.split(",")[0].split(";")[0].strip()
    try:
        resp = httpx.get(f"{API}/{term}/{docket}", timeout=20)
        if resp.status_code != 200:
            return None
        d = resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    if isinstance(d, list):  # an unknown docket comes back as a list (usually empty), not a case
        d = d[0] if len(d) == 1 else None
    if not isinstance(d, dict):  # and some odd dockets come back as a bare number
        return None
    facts, question = _text(d.get("facts_of_the_case")), _text(d.get("question"))
    if not facts and not question:
        return None
    return {
        "name": d.get("name") or "",
        "petitioner": d.get("first_party") or "Petitioner",
        "respondent": d.get("second_party") or "Respondent",
        "facts": facts,
        "question": question,
    }
