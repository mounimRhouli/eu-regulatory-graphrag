"""Limited, transparent splitting of explicitly multi-part questions."""
from __future__ import annotations

import re

_ACTION = r"(?:request|correct|rectify|access|obtain|identify|explain|describe|notify|appeal|erase|delete|report|provide|compare|review|assess|challenge)"
_SPLIT = re.compile(r"\s+and\s+(?=(?:(?:can|may|must|should|do|does)\s+)?" + _ACTION + r"\b)", re.IGNORECASE)
_INTERROGATIVE_SPLIT = re.compile(r"\s+(?:and|or)\s+(?=(?:what|which|who|when|where|why|how)\b)", re.IGNORECASE)
_ACTS = ((r"\b(?:gdpr|general data protection regulation)\b", "GDPR"),
         (r"\b(?:dsa|digital services act)\b", "Digital Services Act"),
         (r"\b(?:ai act|artificial intelligence act)\b", "AI Act"))


def split_question(question: str, *, max_parts: int = 3) -> list[str]:
    """Split explicit action clauses; never silently discard clauses.

    This is not a semantic parser and does not split every compound question.
    A single unambiguous act is carried forward to each part.
    """
    normalized = question.strip()
    sentences = [part.strip() for part in re.split(r"(?<=\?)\s+", normalized) if part.strip()]
    clauses = [clause for sentence in sentences for clause in _INTERROGATIVE_SPLIT.split(sentence)]
    parts = [piece.strip(" ,;?") for clause in clauses for piece in _SPLIT.split(clause) if piece.strip(" ,;?")]
    if len(parts) > max_parts:
        raise ValueError("Please ask at most three question parts at a time.")
    acts = [label for pattern, label in _ACTS if re.search(pattern, normalized, re.IGNORECASE)]
    if len(acts) > 1:
        # Do not guess which legal act governs an unattributed clause.
        if len(parts) <= 1 or any(not any(re.search(pattern, part, re.IGNORECASE) for pattern, _ in _ACTS) for part in parts):
            raise ValueError("Please ask separate questions and name the regulation in each one.")
    if len(parts) <= 1:
        return [normalized]
    if len(acts) == 1:
        pattern = next(pattern for pattern, label in _ACTS if label == acts[0])
        parts = [part if re.search(pattern, part, re.IGNORECASE) else f"{acts[0]}: {part}" for part in parts]
    return [part + "?" for part in parts]
