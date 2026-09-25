import re


def apply_replacements(text: str, replacements: dict[str, str]) -> str:
    """Replace whole-word, case-insensitive matches in one pass; longer phrases win.

    One pass, so a replacement's output is never rewritten by another rule.
    """
    if not replacements:
        return text
    lookup = {phrase.lower(): value for phrase, value in replacements.items()}
    phrases = sorted(lookup, key=len, reverse=True)
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, phrases)) + r")(?!\w)"
    return re.sub(pattern, lambda m: lookup[m.group(0).lower()], text, flags=re.IGNORECASE)
