import re


def apply_replacements(text: str, replacements: dict[str, str]) -> str:
    """Replace whole-word, case-insensitive matches in one pass; longer phrases win.

    One pass, so a replacement's output is never rewritten by another rule. Each phrase
    has its own group, so the value is found without re-lowercasing the matched text
    (case folding can change length, e.g. "İ").
    """
    if not replacements:
        return text
    phrases = sorted(replacements, key=len, reverse=True)
    values = [replacements[p] for p in phrases]

    def piece(phrase: str) -> str:
        return r"\s+".join(map(re.escape, phrase.split()))

    pattern = r"(?<!\w)(?:" + "|".join(f"({piece(p)})" for p in phrases) + r")(?!\w)"
    return re.sub(pattern, lambda m: values[m.lastindex - 1], text, flags=re.IGNORECASE)
