"""Text normalization for `text_clean` (Stage 0.6).

Keeps emojis, punctuation, case and negation. `text` stays as the raw version.
"""
import html
import re

_ZERO_WIDTH = re.compile(r"[​‌‍⁠﻿]")
# Quoted lines start with ">" but Reddit spoilers start with ">!", which is not a quote.
_QUOTE_LINE = re.compile(r"^[ \t]*>(?!!).*$", re.M)
_SPOILER = re.compile(r">!(.*?)!<", re.S)
# Embedded images/gifs, e.g. ![gif](giphy|YmQLj2Kx). Replaced so the model knows one was there.
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)\s]*(?:\s+\"[^\"]*\")?\)")
_URL = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]]*[^\s<>()\[\].,;:!?'\"]", re.I)
_USER = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{2,}")
_SUB = re.compile(r"(?<![\w/])/?r/[A-Za-z0-9_]{2,}")
_EMPHASIS = re.compile(r"(\*\*\*|\*\*|\*|___|__|~~)(?=\S)(.+?)(?<=\S)\1", re.S)
_UNDERSCORE_ITALIC = re.compile(r"(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)")
_SUPERSCRIPT = re.compile(r"\^\((.*?)\)|\^(?=\S)")
_HEADER = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.M)
_CODE_TICKS = re.compile(r"`+")
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!>~|^])")
# Escaped emphasis characters (\*, \_) are parked in private-use code points so the
# emphasis rules don't treat them as markup, then restored at the end.
_PARKED = {"*": "", "_": "", "~": "", "^": "", "`": ""}
_PARK = re.compile(r"\\([*_~^`])")
_UNPARK = str.maketrans({v: k for k, v in _PARKED.items()})
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text):
    """Raw Reddit markdown -> cleaned text. See ACSA_PIPELINE.md 0.6."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)                       # &gt; -> > first, so escaped quotes are caught too
    t = _ZERO_WIDTH.sub("", t)
    t = _PARK.sub(lambda m: _PARKED[m.group(1)], t)
    t = _QUOTE_LINE.sub("", t)                    # 1. strip quoted lines
    t = _SPOILER.sub(r"\1", t)
    t = _IMAGE.sub(" <IMG> ", t)
    t = _MD_LINK.sub(r"\1", t)                    # 4. links -> link text (before URL replacement)
    t = _URL.sub("<URL>", t)                      # 2. URLs, users, subs
    t = _USER.sub("<USER>", t)
    t = _SUB.sub("<SUB>", t)
    t = _EMPHASIS.sub(r"\2", t)                   # 4. emphasis
    t = _UNDERSCORE_ITALIC.sub(r"\1", t)
    t = _SUPERSCRIPT.sub(lambda m: m.group(1) or "", t)
    t = _HEADER.sub("", t)
    t = _CODE_TICKS.sub("", t)
    t = _MD_ESCAPE.sub(r"\1", t).translate(_UNPARK)
    return _WHITESPACE.sub(" ", t).strip()        # 5. collapse whitespace


def n_tokens(series):
    """Whitespace token count, matching the filter's min-token rule."""
    return series.fillna("").str.split().str.len().fillna(0).astype(int)
