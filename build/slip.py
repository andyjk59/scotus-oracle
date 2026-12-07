"""Split a Supreme Court opinion document (slip opinion or preliminary print) into one piece per opinion.

Used by fetch_scotus_gov.py (PDFs) and fetch_courtlistener.py (CourtListener's "combined" documents).

Each opinion starts with a heading naming its author:
  CHIEF JUSTICE ROBERTS delivered the opinion of the Court.            (slip opinions: all caps)
  Chief Justice Roberts delivered the opinion of the Court.            (preliminary prints: small caps,
  Justice Thomas, concurring.                                           which extract as mixed case)
  Justice Kagan, with whom Justice Sotomayor and
  Justice Jackson join,* dissenting.
  Justice Barrett, concurring in part and dissenting in part.
Everything before the first heading (cover page, syllabus) is dropped. Per curiam opinions have no
author heading, so they produce nothing.
"""

import re

_J = r"(?:CHIEF[ \t]+JUSTICE|Chief[ \t]+Justice|JUSTICE|Justice)"
_WS = r"[ \t]*\n?[ \t]*"
HEADING = re.compile(
    rf"^[ \t]*{_J}[ \t]+(?P<name>[A-Z][A-Za-z'’\-]+)"
    rf"(?:,{_WS}with[ \t\n]+whom[^.]{{0,300}}?joins?\*?,|,)?\*?{_WS}"
    r"(?P<kind>concurring|dissenting|delivered[ \t\n]+the[ \t\n]+opinion|announced[ \t\n]+the[ \t\n]+judgment)",
    re.MULTILINE,
)
# Lines that repeat on every page and would pollute the chunks
RUNNING_HEAD = re.compile(
    r"^\s*(?:Cite as: .*|Page Proof Pending Publication|Opinion of the Court|OCTOBER TERM, \d{4}.*"
    r"|\d{1,4}|[A-Z][A-Za-z'’\-]+, (?:C\. )?J\., (?:concurring|dissenting).*"
    r"|.{0,80} v\. .{0,80}\s\d{1,4}|\d{1,4}\s.{0,80} v\. .{0,80})\s*$",
    re.MULTILINE,
)


class LigatureRepair:
    """Restore the fi/fl ligatures the Court's PDFs lose on extraction: the ligature glyph comes out as a
    bare "f" ("affirmed" -> "affrmed", "filed" -> "fled", "conflicts" -> "conficts", "officer" -> "offcer").
    The fonts have no Unicode mapping for those glyphs, so no PDF library recovers them.

    For each word, try putting an "i" or "l" back after one or two of its f's; take the result if it's a
    known word and either the original isn't one or the result is far more common ("filed" vs "fled").
    The vocabulary comes from CAP opinion text, which doesn't have this problem.
    """

    RATIO = 20  # a real word is only replaced by one at least this many times more common

    @staticmethod
    def _candidates(w: str, depth: int = 2):
        for i in range(1, len(w) + 1):
            if w[i - 1] == "f":
                for ch in "il":
                    cand = w[:i] + ch + w[i:]
                    yield cand
                    if depth > 1:
                        yield from LigatureRepair._candidates(cand, depth - 1)

    def __init__(self, counts: dict[str, int]):
        self.counts = counts
        self.cache: dict[str, str] = {}

    def word(self, w: str) -> str:
        lw = w.lower()
        if lw in self.cache:
            fixed = self.cache[lw]
        else:
            base = self.counts.get(lw, 0)
            best, best_n = lw, base * self.RATIO if base else 0
            if "f" in lw:
                for cand in self._candidates(lw):
                    n = self.counts.get(cand, 0)
                    if n > best_n and n >= 3:
                        best, best_n = cand, n
            fixed = self.cache[lw] = best
        if fixed == lw:
            return w
        return fixed.capitalize() if w[:1].isupper() else fixed

    def __call__(self, text: str) -> str:
        return re.sub(r"[A-Za-z]+", lambda m: self.word(m.group(0)), text)


def clean(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = RUNNING_HEAD.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def _kind(word: str, heading_and_after: str) -> str:
    if word.startswith("delivered"):
        return "majority"
    if word.startswith("announced"):
        return "plurality"
    if word == "concurring" and re.match(r"concurring in part and dissenting", heading_and_after):
        return "concurrence-dissent"
    return "concurrence" if word == "concurring" else "dissent"


def split_opinions(text: str, fix=None) -> list[dict]:
    """[{type, author, text}] for each authored opinion. Author is a title-cased last name ("Thomas").
    fix: optional text repair (e.g. LigatureRepair) applied to each piece after cleaning."""
    # Preliminary prints end with the Reporter's errata page; it belongs to no opinion
    note = re.search(r"^\s*Reporter[’']s Note\s*$", text, re.MULTILINE)
    if note:
        text = text[:note.start()]
    heads = list(HEADING.finditer(text))
    pieces = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        pieces.append({
            "type": _kind(m.group("kind"), text[m.start("kind"):m.start("kind") + 60]),
            "author": m.group("name").title().replace("’", "'"),
            "text": (fix or str)(clean(text[m.start():end])).strip(),
        })
    # A heading can be matched twice (e.g. quoted elsewhere); keep the longest piece per author and type
    best: dict[tuple, dict] = {}
    for p in pieces:
        key = (p["author"], p["type"])
        if key not in best or len(p["text"]) > len(best[key]["text"]):
            best[key] = p
    return list(best.values())
