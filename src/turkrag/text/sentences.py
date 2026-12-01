"""Rule-based Turkish sentence splitting.

The splitter is conservative: it prefers keeping two sentences together over
cutting one in the middle, because a wrongly cut sentence loses meaning in a
RAG chunk while a merged pair does not.

A candidate boundary is a run of ``. ! ? …`` followed by optional closing quotes
or brackets and whitespace. The candidate is accepted when the next word starts
with an uppercase letter, a digit or an opening quote/bracket, and none of these
exceptions apply to a period:

* the word before it is a known abbreviation (``Dr.``, ``Prof.``, ``T.C.``);
  "final" abbreviations such as ``vb.`` are allowed to end a sentence;
* it is a single-letter initial (``M. Kemal``) or a letter-dot acronym
  (``T.B.M.M.``);
* it follows a one/two digit number or a Roman numeral, i.e. an ordinal
  (``1. Dünya Savaşı``, ``III. Selim``, ``15. yüzyıl``).

An empty line always ends a sentence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from turkrag.text.abbreviations import Abbreviations, load_abbreviations
from turkrag.text.casing import lower_tr

__all__ = ["SentenceSplitter", "split_sentences"]

_CLOSERS = "\"')]}»”’"
_OPENERS = "\"'([{«“‘"

_PARAGRAPH_RE = re.compile(r"\n[^\S\n]*\n\s*")
_CANDIDATE_RE = re.compile(rf"([.!?…]+)([{re.escape(_CLOSERS)}]*)(\s+)")
_GLUED_RE = re.compile(rf"([.!?…]+)([{re.escape(_CLOSERS)}]*)")
_LAST_TOKEN_RE = re.compile(r"(\S+)$")
_ACRONYM_RE = re.compile(r"^(?:[^\W\d_]\.)+[^\W\d_]$")
_ROMAN_RE = re.compile(r"^[IVXLCDM]+$")
_SMALL_NUMBER_RE = re.compile(r"^\d{1,2}$")


class SentenceSplitter:
    """Split Turkish text into sentences.

    Args:
        abbreviations: Abbreviation set to use. Defaults to the bundled
            dictionary (see :func:`turkrag.text.load_abbreviations`).
        extra_abbreviations: Additional never-final abbreviations, e.g. domain
            specific ones such as ``"md"`` or ``"yön"``.
        split_on_newline: Treat every single line break as a sentence boundary.
            Useful for lists and headings without punctuation.
        split_glued: Also split punctuation directly followed by a capitalized
            word or digit (``geldi.Sonra``). URLs, decimals and dates are kept.

    Examples:
        >>> SentenceSplitter().split("T.C. Sağlık Bakanlığı'ndan Dr. Ayşe geldi. Sonra gitti.")
        ["T.C. Sağlık Bakanlığı'ndan Dr. Ayşe geldi.", 'Sonra gitti.']
    """

    def __init__(
        self,
        abbreviations: Abbreviations | None = None,
        extra_abbreviations: Iterable[str] = (),
        *,
        split_on_newline: bool = False,
        split_glued: bool = False,
    ) -> None:
        abbrs = abbreviations if abbreviations is not None else load_abbreviations()
        self.abbreviations = abbrs.extend(nonfinal=extra_abbreviations)
        self.split_on_newline = split_on_newline
        self.split_glued = split_glued

    def split(self, text: str) -> list[str]:
        """Split ``text`` into sentences.

        Args:
            text: Input text.

        Returns:
            Sentences with surrounding whitespace stripped, in order. Empty input
            gives an empty list.
        """
        return [text[start:end] for start, end in self.spans(text)]

    def spans(self, text: str) -> Iterator[tuple[int, int]]:
        """Yield ``(start, end)`` character offsets of each sentence.

        ``text[start:end]`` is the sentence without leading/trailing whitespace.

        Args:
            text: Input text.

        Yields:
            Offsets into the original ``text``.
        """
        for block_start, block_end in self._blocks(text):
            yield from self._block_spans(text, block_start, block_end)

    # ------------------------------------------------------------------ internals

    def _blocks(self, text: str) -> Iterator[tuple[int, int]]:
        pattern = re.compile(r"\n") if self.split_on_newline else _PARAGRAPH_RE
        pos = 0
        for match in pattern.finditer(text):
            yield pos, match.start()
            pos = match.end()
        yield pos, len(text)

    def _block_spans(self, text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
        sent_start = start
        candidates = [(m.start(), m) for m in _CANDIDATE_RE.finditer(text, start, end)]
        if self.split_glued:
            candidates += [(m.start(), m) for m in _GLUED_RE.finditer(text, start, end)]
        for _, match in sorted(candidates, key=lambda pair: pair[0]):
            next_pos = match.end()
            if next_pos >= end:
                break  # the block ends here anyway
            if self._is_boundary(text, sent_start, match, end):
                yield from _trimmed(text, sent_start, match.end(2))
                sent_start = next_pos
        yield from _trimmed(text, sent_start, end)

    def _is_boundary(self, text: str, sent_start: int, match: re.Match[str], end: int) -> bool:
        if _is_between_digits(text, match.start(), match.end(2)):
            return False
        if not _starts_sentence(text, match.end(), end):
            return False
        terminator = match.group(1)
        if terminator != ".":
            return True  # "!", "?", "...", "?!" followed by a capitalized word
        token_match = _LAST_TOKEN_RE.search(text, sent_start, match.start())
        if token_match is None:
            return True
        token = token_match.group(1).lstrip(_OPENERS)
        return not self._is_nonfinal_token(token)

    def _is_nonfinal_token(self, token: str) -> bool:
        """Return True if a period after ``token`` should not end the sentence."""
        if not token:
            return False
        if len(token) == 1 and token.isalpha() and token.isupper():
            return True  # initial: "M. Kemal"
        if _ACRONYM_RE.match(token):
            return True  # "T.C", "T.B.M.M", "M.Ö"
        if _SMALL_NUMBER_RE.match(token) or _ROMAN_RE.match(token):
            return True  # ordinal: "1. Dünya Savaşı", "III. Selim"
        key = lower_tr(token)
        # "Dr.Ahmet" style tokens are handled by the regex; here we only care
        # about the last dotted part as well as the whole token ("yrd.doç").
        return key in self.abbreviations.nonfinal or key.rsplit(".", 1)[-1] in (
            self.abbreviations.nonfinal
        )


def _is_between_digits(text: str, start: int, end: int) -> bool:
    """Return True if punctuation is glued between two digits (``100.000``)."""
    return start > 0 and end < len(text) and text[start - 1].isdigit() and text[end].isdigit()


def _starts_sentence(text: str, pos: int, end: int) -> bool:
    """Return True if the text at ``pos`` looks like the start of a sentence."""
    while pos < end and text[pos] in _OPENERS:
        pos += 1
    if pos >= end:
        return False
    char = text[pos]
    return char.isupper() or char.isdigit()


def _trimmed(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        yield start, end


_DEFAULT_SPLITTER: SentenceSplitter | None = None


def split_sentences(text: str) -> list[str]:
    """Split Turkish text into sentences with the default :class:`SentenceSplitter`.

    Args:
        text: Input text.

    Returns:
        List of sentences.

    Examples:
        >>> split_sentences("Prof. Dr. Ali Bey 1. Dünya Savaşı'nı anlattı. Çok ilginçti!")
        ["Prof. Dr. Ali Bey 1. Dünya Savaşı'nı anlattı.", 'Çok ilginçti!']
    """
    global _DEFAULT_SPLITTER  # noqa: PLW0603 - lazily built module-level default
    if _DEFAULT_SPLITTER is None:
        _DEFAULT_SPLITTER = SentenceSplitter()
    return _DEFAULT_SPLITTER.split(text)
