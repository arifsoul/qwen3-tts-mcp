"""Multilingual & Indonesian-aware sentence chunker for long-form TTS."""

from __future__ import annotations

import re
from typing import List

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+")


def normalize_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned


def split_text_chunks(text: str, max_chars: int = 320) -> List[str]:
    """
    Split long text into natural prosodic chunks <= max_chars.
    Preserves sentence boundaries first, falling back to clauses and words.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(cleaned) if p.strip()]

    for para in paragraphs:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(para) if s.strip()]
        current = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long_sentence(sent, max_chars))
                continue

            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent

        if current:
            chunks.append(current)

    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(sentence) if p.strip()]
    out: List[str] = []
    current = ""

    for part in parts:
        if len(part) > max_chars:
            if current:
                out.append(current)
                current = ""
            out.extend(_hard_split_words(part, max_chars))
            continue

        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                out.append(current)
            current = part

    if current:
        out.append(current)
    return out


def _hard_split_words(text: str, max_chars: int) -> List[str]:
    words = text.split()
    out: List[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                out.append(current)
                current = ""
            for idx in range(0, len(word), max_chars):
                out.append(word[idx : idx + max_chars])
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                out.append(current)
            current = word
    if current:
        out.append(current)
    return out
