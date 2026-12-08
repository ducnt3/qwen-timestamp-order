"""Rule-based multiple-choice answer parser (scorer version mc-rule-v1).

Deliberately no LLM fallback: anything not matched by rules is `invalid` and reported separately.
"""

from __future__ import annotations

import re

SCORER_VERSION = "mc-rule-v1"
_LEAD = re.compile(r"^\s*(?:answer\s*[:：]?\s*|the answer is\s*|option\s*)?\(?([A-Z])(?:[\.\):：,]|\s|$)", re.I)


def parse_choice(response: str, options: list[str]) -> str | None:
    """Return the chosen option letter, or None if the response is unparseable/ambiguous."""
    text = response.strip()
    if not text:
        return None
    n = len(options)
    m = _LEAD.match(text)
    if m:
        letter = m.group(1).upper()
        if ord(letter) - 65 < n:
            return letter
    low = text.lower()
    hits = [chr(65 + i) for i, o in enumerate(options) if o.strip().lower() and o.strip().lower() in low]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        # Prefer the longest option if all other hits are substrings of it (e.g. "eating" vs "eating salad").
        longest = max(hits, key=lambda h: len(options[ord(h) - 65]))
        lo = options[ord(longest) - 65].lower()
        if all(options[ord(h) - 65].lower() in lo for h in hits):
            return longest
    return None
