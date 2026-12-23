#!/usr/bin/env python3
"""Discover missing birth/death years for Israeli person-named streets via NLI MAZAL (מז״ל).

Uses three open National Library of Israel (NLI) authority channels:
  - M1: Local `.cache/mazal_cache.json` MARC21 authority records (100/400)
  - M2: Live NLI IIIF MARC21 Authority XML (`iiif.nli.org.il/IIIFv21/marc/authority/{j9u}`)
        for `matched_no_birth` / `matched_approx` streets with Wikidata P8189
  - M3: Live NLI Ex Libris Alma SRU (`nli.alma.exlibrisgroup.com/view/sru/972NNL_INST`),
        Phase 3a exact phrase queries + Phase 3b token-`all` fallback for zero-hit high-priority streets

All remote responses are atomically cached in `.cache/mazal_birth_cache.json`.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
DEFAULT_MAZAL_CACHE_PATH = CACHE_DIR / "mazal_cache.json"
DEFAULT_BIRTH_CACHE_PATH = CACHE_DIR / "mazal_birth_cache.json"

IIIF_MARC_URL = "https://iiif.nli.org.il/IIIFv21/marc/authority/{j9u}"
ALMA_SRU_URL = "https://nli.alma.exlibrisgroup.com/view/sru/972NNL_INST"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

USER_AGENT = (
    "israel-street-rarity/1.0 "
    "(https://github.com/baobabprince/israel-street-rarity; research)"
)

WORKERS = 6
TARGET_STATUSES: frozenset[str] = frozenset({
    "pending",
    "matched_no_birth",
    "matched_approx",
    "rejected_living_homonym",
    "rejected_non_human",
})

# Known blocked false-match authority records (e.g. modern Hamas spokesman colliding with 7th-century Sahabi)
BLOCKED_MAZAL_J9US: frozenset[str] = frozenset({
    "987014613366305171",  # Abu Ubayda (Hamas spokesman, 1984-2025)
})
BLOCKED_MAZAL_QIDS: frozenset[str] = frozenset({
    "Q12178106",
})

TITLE_PREFIX_RE = re.compile(
    r"^(?:"
    r"הרבנית|הרב|רבינו|רבנו|רבן|רבי|רב|הגאון|האדמו\"ר|אדמו\"ר|הרבי|"
    r"ד\"ר|דוקטור|פרופ'|פרופ|פרופסור|"
    r"הנשיא|הברון|סר|דון|"
    r"השופטת|השופט|השר|האלוף|אלוף|רא\"ל|תא\"ל|אל\"ם|אל\"מ|סא\"ל|רס\"ן|סרן|"
    r"המשוררת|המשורר|הסופרת|הסופר|הצייר|הפסל|האדריכל|הרופא|"
    r"השייח'|השייח|שייח'|שייח|הקדוש|האימאם|מר"
    r")\s+"
)
PRIORITY_TITLE_RE = re.compile(
    r"^(?:הרב|רבי|רב|הרבנית|האדמו״ר|האדמו\"ר|ד״ר|ד\"ר|פרופ׳|פרופ'|פרופ|פרופסור|האלוף|אלוף|השופט|השופטת)\s+"
)

PAREN_RE = re.compile(r"\([^)]*\)")
PATRONYMIC_TAIL_RE = re.compile(r"\s+(?:בן|בת|בר)\s+.*$")
SOFIT_TO_MED = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}
PARTICLES = frozenset({"ה", "ב", "ל", "ו"})
COMPOUND_SURNAME_PREFIXES = frozenset({"בן", "בר"})

# EDTF 046 $f/$g parser: exact signed/unsigned year (3-4 digits or -3..4 digits, not century-only 2 digits or '18..')
_EDTF_EXACT_RE = re.compile(r"^(-?\d{3,4})(?:-\d{2}(?:-\d{2})?)?[?~%]?$")

# 100/600/700 $d parsers
_CENTURY_OR_ACTIVE_RE = re.compile(r"(?:מאה|century|cent\.|פעל|active|fl\.|век)", re.IGNORECASE)
_DEATH_ONLY_RE = re.compile(r"^\s*(?:-\s*\d{3,4}|(?:נפטר|נפטרה|מת|d\.|ум\.)\s*[^0-9]{0,12}\d{1,4})", re.IGNORECASE)
NLI_OPENLIB_URL = "https://api.nli.org.il/openlibrary/search"
OPENLIB_WORKERS = 2
OPENLIB_TARGET_STATUSES: frozenset[str] = frozenset({
    "pending",
    "rejected_living_homonym",
    "rejected_non_human",
    "matched_no_birth",
})

COMMON_RABBINIC_SURNAMES: frozenset[str] = frozenset({
    "לוין", "כהן", "לוי", "שפירא", "פרידמן", "מזרחי", "ביטון", "דהן", "אדרי",
    "פרץ", "אזולאי", "יוסף", "טולידנו", "אבוחצירא", "קוק", "הרצוג", "אלישיב",
    "שך", "מאיר", "עקיבא", "טרפון", "חיים", "משה", "אברהם", "יצחק", "יעקב",
    "דוד", "שלמה",
})
_FEMALE_GIVEN_NAMES_HE: frozenset[str] = frozenset({
    "רות", "שרה", "מרים", "רבקה", "רחל", "לאה", "חנה", "אסתר", "דבורה", "יהודית",
    "תמר", "יעל", "מיכל", "נעה", "נועה", "שושנה", "ברכה", "עליזה", "ענת", "אילנה",
    "צילה", "נעמי", "אביגיל", "שולמית", "גאולה", "פנינה", "נחמה", "טובה", "חוה", "חווה",
})
RABBINIC_EPITHETS: frozenset[str] = frozenset({
    "הנזיר", "הכהן", "הלוי", "הזקן", "הקדוש", "הגאון", "הצדיק",
})
RABBINIC_1W_RE = re.compile(r"^(?:הרב|רבי|האדמו״ר|האדמו\"ר)\s+(\S+)$")

_ROLE_WORDS_RE = re.compile(
    r"\s+(?:מחבר|עורך|מלחין|מבצע|מעתיק|מתרגם|מאייר|צלם|עורכת|מחברת|photographer|author|editor|compiler|translator|illustrator)\s*$",
    re.IGNORECASE,
)
_OPENLIB_DATE_TAIL_RE = re.compile(
    r",?\s*\(?\s*((?:בערך\s*|c\.?\s*|ca\.?\s*|approximately\s*)?\d{3,4}\??\s*(?:בערך\s*)?"
    r"(?:~|\s+(?:or|أو)\s+\d{3,4}\s*)?[-–—]\s*"
    r"(?:(?:בערך\s*|c\.?\s*|ca\.?\s*|approximately\s*)?\d{3,4}\??)?)\s*\)?\s*$",
    re.IGNORECASE,
)
_AR_HE_CHAR_MAP = {
    "ا": "א", "أ": "א", "إ": "א", "آ": "א", "ء": "א", "ئ": "א", "ؤ": "א", "ع": "א",
    "ب": "ב", "ت": "ת", "ث": "ת", "ج": "ג", "ح": "כ", "خ": "כ", "د": "ד", "ذ": "ד",
    "ر": "ר", "ز": "ז", "س": "ס", "ش": "ש", "ص": "ס", "ض": "ד", "ط": "ת", "ظ": "ז",
    "غ": "ג", "ف": "פ", "ق": "כ", "ك": "כ", "ل": "ל", "م": "מ", "ن": "נ", "ه": "ה",
    "ة": "ה", "و": "ו", "ي": "י", "ى": "י",
}
_HE_SEMITIC_FOLD = {
    "ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ",
    "צ": "ס", "ט": "ת", "ק": "כ", "ע": "א", "ח": "כ",
}
_HE_TO_LAT_CODE = {
    "ב": "B", "פ": "B", "ף": "B",
    "ג": "G",
    "ד": "D",
    "ז": "Z",
    "ט": "T", "ת": "T",
    "כ": "K", "ך": "K", "ק": "K", "ח": "K",
    "ל": "L",
    "מ": "M", "ם": "M",
    "נ": "N", "ן": "N",
    "ס": "S", "ש": "S", "צ": "S", "ץ": "S",
    "ר": "R",
}
_LAT_CHAR_CODE = {
    "b": "B", "v": "B", "p": "B", "f": "B",
    "g": "G",
    "d": "D",
    "z": "Z",
    "t": "T",
    "k": "K", "c": "K", "q": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "s": "S",
    "r": "R",
    "w": "W",
    "j": "J",
}
_AR_PATRO_TAIL_RE = re.compile(r"\s+(?:بن|ابن)\s+.*$")
_LAT_PATRO_TAIL_RE = re.compile(r"\s+(?:ben|ibn)\s+.*$", re.IGNORECASE)
_HAS_HE_RE = re.compile(r"[\u0590-\u05FF]")
_HAS_AR_RE = re.compile(r"[\u0600-\u06FF]")
_HAS_LAT_RE = re.compile(r"[A-Za-z]")

_YEAR_RANGE_RE = re.compile(
    r"(?:בערך\s*|c\.?\s*|ca\.?\s*|approximately\s*)?(\d{3,4})\??\s*(?:בערך\s*)?(?:~|\s+(?:or|أو)\s+\d{3,4}\s*)?"
    r"[-–—]\s*(?:בערך\s*|c\.?\s*|ca\.?\s*|approximately\s*)?(\d{3,4})?",
    re.IGNORECASE,
)
_DEATH_NUM_RE = re.compile(r"(?:-\s*(\d{3,4})|(?:נפטר|נפטרה|מת|d\.|ум\.)\s*[^0-9]{0,12}(\d{1,4}))", re.IGNORECASE)


def _norm_quotes(s: str) -> str:
    return s.replace("׳", "'").replace("״", '"').replace("־", "-").strip()


def clean_street_name_for_mazal(raw: str) -> str:
    """Strip parentheses, quotes variants, and leading honorifics."""
    t = PAREN_RE.sub(" ", _norm_quotes(raw))
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(3):
        t2 = TITLE_PREFIX_RE.sub("", t).strip()
        if t2 == t:
            break
        t = t2
    return re.sub(r"\s+", " ", t).strip()


def _norm_token(tok: str) -> str:
    t = re.sub(r"[\"'׳״.,;:!?()\[\]]", "", tok).lower()
    return "".join(SOFIT_TO_MED.get(ch, ch) for ch in t)


def _skel(tok: str) -> str:
    t = _norm_token(tok)
    if len(t) <= 2:
        return t
    inner = t[1:-1].replace("ו", "").replace("י", "")
    out = [t[0]]
    for ch in inner + t[-1]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def _tok_eq(a: str, b: str) -> bool:
    """Match normalized Hebrew/Latin tokens, allowing only ktiv-male double י/ו collapse."""
    na = _norm_token(a)
    nb = _norm_token(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ka = na.replace("יי", "י").replace("וו", "ו")
    kb = nb.replace("יי", "י").replace("וו", "ו")
    if ka == kb:
        return True
    return False


def _tokenize_keep_initials(text: str) -> list[str]:
    """Tokenize Hebrew/Latin names, dropping 1-char prefixes (ה/ב/ל/ו) while keeping 1-letter initials."""
    parts = re.split(r"[\s\-]+", text)
    toks: list[str] = []
    for p in parts:
        clean = re.sub(r"[\"'׳״.,;:!?()\[\]]", "", p).strip()
        if not clean:
            continue
        if len(clean) == 1 and clean in PARTICLES:
            continue
        toks.append(clean)
    return toks


def _parse_edtf_year(val: str) -> int | None:
    s = (val or "").strip()
    if not s or ".." in s or "X" in s or "x" in s:
        return None
    m = _EDTF_EXACT_RE.match(s)
    if not m:
        return None
    y = int(m.group(1))
    if -2500 <= y <= 2026:
        return y
    return None


def parse_marc_date_extended(
    d_str: str,
    f046_f: str = "",
    f046_g: str = "",
) -> tuple[int | None, int | None, str]:
    """Parse MARC 046 $f/$g and 100/600/700 $d into (birth_year, death_year, date_source).

    Returns (None, death_year_or_None, reason) for death-only or century-only strings.
    Enforces -2500 <= birth_year <= 2020 and 0 <= death_year - birth_year <= 125.
    """
    b: int | None = None
    d: int | None = None
    src = "none"

    b046 = _parse_edtf_year(f046_f)
    g046 = _parse_edtf_year(f046_g)
    if b046 is not None:
        b = b046
        src = "046"
    if g046 is not None:
        d = g046

    s = (d_str or "").strip().rstrip(".,; ")
    if b is None and s:
        if _CENTURY_OR_ACTIVE_RE.search(s):
            return None, d, "century_or_active"
        if _DEATH_ONLY_RE.match(s):
            md = _DEATH_NUM_RE.search(s)
            if md and d is None:
                dy = int(md.group(1) or md.group(2))
                if 1 <= dy <= 2026:
                    d = dy
            return None, d, "death_only"
        # Skip pure BCE death-only like '-161 B.C.'
        if re.match(r"^-\s*\d+\s*B\.?C\.?$", s, re.IGNORECASE):
            md = re.search(r"(\d+)", s)
            if md and d is None:
                d = -int(md.group(1))
            return None, d, "death_only"
        m = _YEAR_RANGE_RE.search(s)
        if m:
            by = int(m.group(1))
            dy = int(m.group(2)) if m.group(2) else None
            # Reject single standalone year with no hyphen unless matched by _YEAR_RANGE_RE (which requires '-')
            b = by
            if d is None and dy is not None:
                d = dy
            src = "100d"
        else:
            return None, d, "unparsed"

    if b is not None and not (-2500 <= b <= 2020):
        return None, d, "out_of_bounds"
    if b is not None and d is not None:
        span = d - b
        if span < 0 or span > 125:
            return None, None, "implausible_lifespan"
    return b, d, src


def strict_marc_person_match(street_name: str, heading_a: str) -> bool:
    """Strictly verify a street name matches a MARC 100/400/600/700 $a personal heading."""
    street_clean = clean_street_name_for_mazal(street_name)
    stoks = _tokenize_keep_initials(street_clean)
    if len(stoks) < 2:
        return False

    a = PAREN_RE.sub(" ", _norm_quotes(heading_a)).strip().rstrip(",;:. ")
    if not a:
        return False

    has_kin_word = any(t in ("בן", "בת", "בר") for t in stoks)

    if "," in a:
        sur_part, giv_part = [p.strip() for p in a.split(",", 1)]
        if not has_kin_word:
            giv_part = PATRONYMIC_TAIL_RE.sub("", giv_part).strip()
        sur_toks = [t for t in _tokenize_keep_initials(sur_part) if len(_norm_token(t)) >= 2]
        giv_toks = _tokenize_keep_initials(giv_part)
        if not sur_toks or not giv_toks:
            return False

        # Compound-surname guard: bare 2-word 'בן X' / 'בר X' cannot match surname-only heading
        if len(stoks) == 2 and stoks[0] in COMPOUND_SURNAME_PREFIXES:
            return False

        # Every surname token must match a distinct token in street_name
        used_s: set[int] = set()
        for st in sur_toks:
            hit = next(
                (i for i, tok in enumerate(stoks) if i not in used_s and _tok_eq(st, tok)),
                None,
            )
            if hit is None:
                return False
            used_s.add(hit)

        rem_s = [tok for i, tok in enumerate(stoks) if i not in used_s]
        if not rem_s:
            return False

        # When street contains a kin word (בן/בת/בר), require the heading's FIRST given-name token
        # to match a token in rem_s so 'יהושע בן חנניה' cannot match 'יהושע, יעקב בן חנניה'
        if has_kin_word and giv_toks:
            if not any(_tok_eq(giv_toks[0], rx) for rx in rem_s):
                return False

        # Check remaining street tokens against given-name tokens (allowing ordered 1-letter initials)
        has_valid_surname = any(len(_norm_token(st)) >= 3 for st in sur_toks)
        used_g: set[int] = set()
        last_initial_idx = -1
        for rx in rem_s:
            nrx = _norm_token(rx)
            if len(nrx) == 1:
                if not has_valid_surname:
                    return False
                # Match first character of a distinct given-name token in order
                hit = next(
                    (
                        j
                        for j, g in enumerate(giv_toks)
                        if j not in used_g and j > last_initial_idx and _norm_token(g).startswith(nrx)
                    ),
                    None,
                )
                if hit is None:
                    return False
                used_g.add(hit)
                last_initial_idx = hit
            else:
                hit = next(
                    (j for j, g in enumerate(giv_toks) if j not in used_g and _tok_eq(rx, g)),
                    None,
                )
                if hit is None:
                    return False
                used_g.add(hit)
        return True

    # No comma: classical / rabbinic / single-phrase heading (require bijective token match)
    atoks = _tokenize_keep_initials(a)
    if len(atoks) < 2:
        return False
    # Reject bare 2-word 'בן X' / 'בר X' surname-only street names
    if len(stoks) == 2 and stoks[0] in COMPOUND_SURNAME_PREFIXES:
        return False
    if len(stoks) != len(atoks):
        return False
    used: set[int] = set()
    for st in stoks:
        hit = next((j for j, at in enumerate(atoks) if j not in used and _tok_eq(st, at)), None)
        if hit is None:
            return False
        used.add(hit)
    return True


def select_best_mazal_candidate(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    """Select an unambiguous deceased/historical person from parsed MAZAL candidates."""
    if not candidates:
        return None, "empty"

    dated = [c for c in candidates if c.get("birth_year") is not None]
    if not dated:
        return None, "empty"

    # Drop living / potentially living authors (birth >= 1940 with no death date)
    surviving = [
        c for c in dated
        if not (c.get("death_year") is None and c["birth_year"] >= 1940)
    ]
    if not surviving:
        return None, "living_or_undated"

    # If a competing living homonym was present, require an explicit death year on survivors
    if len(surviving) < len(dated):
        surviving = [c for c in surviving if c.get("death_year") is not None]
        if not surviving:
            return None, "living_or_undated"

    # Cluster candidates whose birth_year agrees within <=3y and death_year within <=3y (or None)
    clusters: list[dict[str, Any]] = []
    for c in sorted(surviving, key=lambda x: (-x.get("count", 1), x["death_year"] is None, x["birth_year"])):
        by = c["birth_year"]
        dy = c.get("death_year")
        placed = False
        for cl in clusters:
            cby = cl["rep"]["birth_year"]
            cdy = cl["rep"].get("death_year")
            if abs(by - cby) <= 3 and (dy is None or cdy is None or abs(dy - cdy) <= 3):
                cl["count"] += c.get("count", 1)
                if cl["rep"].get("death_year") is None and dy is not None:
                    cl["rep"] = c
                elif c.get("count", 1) > cl["rep"].get("count", 1) and (dy is not None or cl["rep"].get("death_year") is None):
                    cl["rep"] = c
                placed = True
                break
        if not placed:
            clusters.append({"rep": c, "count": c.get("count", 1)})

    if len(clusters) == 1:
        return clusters[0]["rep"], "unique"

    # Tiebreak: prefer deceased clusters over undated pre-1940 clusters
    deceased = [cl for cl in clusters if cl["rep"].get("death_year") is not None]
    if len(deceased) == 1:
        return deceased[0]["rep"], "deceased_tiebreak"
    pool = deceased if deceased else clusters
    pool.sort(key=lambda cl: -cl["count"])
    top_cnt = pool[0]["count"]
    second_cnt = pool[1]["count"]
    if top_cnt >= 3 and top_cnt >= 3 * second_cnt:
        return pool[0]["rep"], "dominant_count"
    return None, "mazal_ambiguous"


# ---------------------------------------------------------------------------
# Cache & HTTP Helpers
# ---------------------------------------------------------------------------
def _collapse_dups(s: str) -> str:
    if not s:
        return s
    out = [s[0]]
    for ch in s[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def semitic_skel(tok: str) -> str:
    """Shared Hebrew/Arabic consonantal skeleton for cross-script matching."""
    t = re.sub(r"[\u064b-\u065f\u0670\u0591-\u05c7\"'׳״.,;:!?()\[\]\-،]", "", tok)
    chars: list[str] = []
    for ch in t:
        ch = _AR_HE_CHAR_MAP.get(ch, ch)
        ch = _HE_SEMITIC_FOLD.get(ch, ch)
        if "א" <= ch <= "ת":
            chars.append(ch)
    s = "".join(chars)
    if s.startswith("אל") and len(s) >= 4:
        s = s[2:]
    elif s.startswith("א") and len(s) >= 4 and tok.startswith(("ال", "א-")):
        s = s[1:]
    if len(s) >= 3:
        s = s[0] + s[1:-1].replace("ו", "").replace("י", "").replace("א", "") + s[-1]
    return _collapse_dups(s)


def heb_to_latin_skel(tok: str) -> str:
    """Map a Hebrew name token into a coarse Latin-compatible consonant skeleton."""
    t = re.sub(r"[\u0591-\u05c7\"'׳״.,;:!?()\[\]\-]", "", tok)
    if not t:
        return ""
    out: list[str] = []
    for i, ch in enumerate(t):
        if i == 0 and ch == "י":
            out.append("J")
        elif i == 0 and ch == "ו":
            out.append("W")
        elif ch in _HE_TO_LAT_CODE:
            out.append(_HE_TO_LAT_CODE[ch])
    return _collapse_dups("".join(out))


def latin_to_skel(tok: str) -> str:
    """Map a Latin name token (with diacritics folded) into the shared consonant skeleton."""
    import unicodedata

    norm = unicodedata.normalize("NFKD", tok)
    t = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    t = re.sub(r"[^a-z]", "", t)
    if not t:
        return ""
    t = t.replace("ph", "f").replace("kh", "k").replace("ch", "k")
    t = t.replace("sh", "s").replace("ts", "s").replace("tz", "s").replace("cz", "s").replace("th", "t")
    out: list[str] = []
    for i, ch in enumerate(t):
        if i == 0 and ch == "y":
            out.append("J")
        elif ch in _LAT_CHAR_CODE:
            out.append(_LAT_CHAR_CODE[ch])
    return _collapse_dups("".join(out))


def parse_openlib_dc_string(val: str) -> list[tuple[str, str]]:
    """Extract deduplicated (heading_a, d_str) pairs from an NLI Open Library DC field value."""
    if not val:
        return []
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for chunk in re.split(r";|\$\$Q", val):
        s = chunk.strip()
        if not s:
            continue
        # Drop subject subdivisions like '-- Photographs' or '-- History -- 1925-1953'
        s = re.split(r"\s+--\s+", s, maxsplit=1)[0].strip()
        # Strip trailing role words (repeat twice for e.g. 'מלחין מבצע')
        for _ in range(2):
            s2 = _ROLE_WORDS_RE.sub("", s).strip()
            if s2 == s:
                break
            s = s2
        # Match date range at tail
        m = _OPENLIB_DATE_TAIL_RE.search(s)
        if not m:
            continue
        d_str = m.group(1).strip()
        head = s[:m.start()].strip().rstrip(",;:.، ")
        head = PAREN_RE.sub(" ", head).strip().rstrip(",;:.، ")
        head = re.sub(r"\s+", " ", head)
        if not head or len(head) < 2:
            continue
        pair = (head, d_str)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def _is_middle_name_only_heb(street_name: str, heading_a: str) -> bool:
    """Return True if a Hebrew MARC heading matched only on a middle given name."""
    if "," not in heading_a or not (_HAS_HE_RE.search(heading_a) and not _HAS_AR_RE.search(heading_a)):
        return False
    clean = clean_street_name_for_mazal(street_name)
    stoks = _tokenize_keep_initials(clean)
    if len(stoks) < 2:
        return False
    sur_part, giv_part = [p.strip() for p in heading_a.split(",", 1)]
    sur_toks = _tokenize_keep_initials(sur_part)
    giv_toks = _tokenize_keep_initials(PATRONYMIC_TAIL_RE.sub("", giv_part))
    if len(giv_toks) < 2:
        return False
    rem = [st for st in stoks if not any(_tok_eq(st, xt) for xt in sur_toks)]
    return (
        len(rem) == 1
        and not _tok_eq(rem[0], giv_toks[0])
        and any(_tok_eq(rem[0], g) for g in giv_toks[1:])
    )


def verify_nli_openlib_heading(street_name: str, heading_a: str) -> tuple[bool, str]:
    """Strictly verify a street name against a Hebrew, Arabic, or Latin NLI Open Library heading.

    Returns (matched, match_kind) where match_kind is one of:
      'heb', 'heb_rabbinic', 'heb_compound', 'ara', 'ara_epithet', 'lat', 'lat_rabbinic', ''
    """
    if not street_name or not heading_a or PAREN_RE.search(street_name):
        return False, ""

    head = PAREN_RE.sub(" ", heading_a).strip().rstrip(",;:.، ")
    if not head:
        return False, ""

    norm_s = _norm_quotes(street_name)
    rab_m = RABBINIC_1W_RE.match(norm_s)
    rab_word = rab_m.group(1) if rab_m else ""
    is_valid_rab_1w = bool(
        rab_word and len(_norm_token(rab_word)) >= 4 and rab_word not in COMMON_RABBINIC_SURNAMES
    )
    clean_s = clean_street_name_for_mazal(street_name)
    stoks = _tokenize_keep_initials(clean_s)

    # ---- Hebrew heading ----
    if _HAS_HE_RE.search(head) and not _HAS_AR_RE.search(head):
        if is_valid_rab_1w:
            if "," in head:
                sur_part, giv_part = [p.strip() for p in head.split(",", 1)]
                sur_toks = _tokenize_keep_initials(sur_part)
                giv_toks = _tokenize_keep_initials(PATRONYMIC_TAIL_RE.sub("", giv_part))
                if giv_toks and _norm_token(giv_toks[0]) in _FEMALE_GIVEN_NAMES_HE:
                    return False, ""
                if len(sur_toks) == 1 and _tok_eq(rab_word, sur_toks[0]):
                    return True, "heb_rabbinic"
                # Handle 'ישראל, מסלנט' place-epithet format (only 1 token before comma & 1 place token after)
                if len(giv_toks) == 1 and _tok_eq(rab_word, giv_toks[0]):
                    return True, "heb_rabbinic"
            return False, ""

        if len(stoks) < 2:
            return False, ""
        if strict_marc_person_match(street_name, head):
            return True, "heb"

        # Compound hyphenated/multi-word surname match (e.g. 'לוין אפשטין' -> 'לוין-אפשטין, אליהו זאב')
        if "," in head and stoks[0] not in ("בן", "בר", "אבו"):
            sur_part = head.split(",", 1)[0].strip()
            sur_toks = [t for t in _tokenize_keep_initials(sur_part) if len(_norm_token(t)) >= 2]
            if len(sur_toks) >= 2 and len(stoks) == len(sur_toks):
                used: set[int] = set()
                ok = True
                for st in stoks:
                    hit = next((j for j, xt in enumerate(sur_toks) if j not in used and _tok_eq(st, xt)), None)
                    if hit is None:
                        ok = False
                        break
                    used.add(hit)
                if ok:
                    return True, "heb_compound"

        # Trailing rabbinic epithet (e.g. 'כהן דוד הנזיר' -> 'כהן, דוד בן יוסף יוזפא')
        if len(stoks) >= 3 and stoks[-1] in RABBINIC_EPITHETS:
            prefix_name = " ".join(stoks[:-1])
            if strict_marc_person_match(prefix_name, head):
                return True, "heb"
        return False, ""

    # ---- Arabic heading ----
    if _HAS_AR_RE.search(head):
        if len(stoks) < 2:
            return False, ""
        # Block kunya mismatch symmetrically: 'אבו X' requires 'ابو'/'أبو', and heading starting with 'ابو'/'أبو' requires 'אבו'
        if stoks[0] == "אבו" and ("ابو" not in head and "أبو" not in head):
            return False, ""
        if (head.startswith("ابو ") or head.startswith("أبو ")) and stoks[0] != "אבו":
            return False, ""

        has_comma = "،" in head or "," in head
        if has_comma:
            parts = re.split(r"[،,]", head, maxsplit=1)
            sur_ar, giv_ar = parts[0].strip(), parts[1].strip()
            if not any(t in ("בן", "אבן", "בת") for t in stoks):
                giv_ar = _AR_PATRO_TAIL_RE.sub("", giv_ar).strip()
            sur_skels = [semitic_skel(t) for t in re.split(r"[\s\-]+", sur_ar) if len(semitic_skel(t)) >= 2]
            giv_skels = [semitic_skel(t) for t in re.split(r"[\s\-]+", giv_ar) if len(semitic_skel(t)) >= 2]
            all_skels = sur_skels + giv_skels
        else:
            sur_skels = [semitic_skel(t) for t in re.split(r"[\s\-]+", head) if len(semitic_skel(t)) >= 2]
            all_skels = sur_skels

        if not sur_skels:
            return False, ""

        # Classical 1-epithet Arabic street: 'א שאפיעי', 'אל פראבי'
        if len(stoks) == 2 and stoks[0] in ("א", "אל"):
            ep_sk = semitic_skel(stoks[1])
            if len(ep_sk) >= 3 and ep_sk == sur_skels[0]:
                return True, "ara_epithet"
            return False, ""

        # Multi-word Arabic street: require all street tokens to match distinct heading tokens
        # and at least one token matches surname before comma
        s_skels = [semitic_skel(t) for t in stoks]
        if any(len(sk) < 2 for sk in s_skels):
            return False, ""
        # Require at least one match in surname side
        if not any(sk in sur_skels for sk in s_skels):
            return False, ""
        used_a: set[int] = set()
        for sk in s_skels:
            hit = next((j for j, ak in enumerate(all_skels) if j not in used_a and ak == sk), None)
            if hit is None:
                return False, ""
            used_a.add(hit)
        return True, "ara"

    # ---- Latin heading ----
    if _HAS_LAT_RE.search(head):
        if is_valid_rab_1w:
            if "," not in head:
                return False, ""
            sur_lat = head.split(",", 1)[0].strip()
            r_sk = heb_to_latin_skel(rab_word)
            sur_lsk = [latin_to_skel(t) for t in re.split(r"[\s\-]+", sur_lat) if latin_to_skel(t)]
            if len(r_sk) >= 4 and len(sur_lsk) == 1 and r_sk == sur_lsk[0]:
                return True, "lat_rabbinic"
            return False, ""

        if len(stoks) < 2 or "," not in head:
            return False, ""
        # Skip bare compound/kunya 2-word names
        if len(stoks) == 2 and stoks[0] in ("בן", "בר"):
            return False, ""
        if stoks[0] == "אבו" and "abu" not in head.lower():
            return False, ""

        sur_lat, giv_lat = [p.strip() for p in head.split(",", 1)]
        if not any(t in ("בן", "אבן", "בת") for t in stoks):
            giv_lat = _LAT_PATRO_TAIL_RE.sub("", giv_lat).strip()
        sur_lsk = [latin_to_skel(t) for t in re.split(r"[\s\-]+", sur_lat) if len(latin_to_skel(t)) >= 2]
        giv_lsk = [latin_to_skel(t) for t in re.split(r"[\s\-]+", giv_lat) if len(latin_to_skel(t)) >= 2]
        if not sur_lsk or not giv_lsk:
            return False, ""

        # Strip leading definite 'ה' from Hebrew content tokens like 'הנשיא' -> 'נשיא'
        s_lsk = []
        for t in stoks:
            ht = t[1:] if (t.startswith("ה") and len(t) >= 4) else t
            sk = heb_to_latin_skel(ht)
            if len(sk) < 2:
                sk_raw = heb_to_latin_skel(t)
                if len(sk_raw) < 2:
                    return False, ""
                sk = sk_raw
            s_lsk.append(sk)

        # Require ALL surname tokens before comma to match distinct tokens in s_lsk
        used_s: set[int] = set()
        for lsk in sur_lsk:
            hit = next((i for i, x in enumerate(s_lsk) if i not in used_s and x == lsk), None)
            if hit is None:
                return False, ""
            used_s.add(hit)
        rem_s = [x for i, x in enumerate(s_lsk) if i not in used_s]
        if not rem_s:
            return False, ""
        # Require ALL remaining street tokens to match distinct tokens in giv_lsk
        used_g: set[int] = set()
        for rx in rem_s:
            hit = next((j for j, g in enumerate(giv_lsk) if j not in used_g and g == rx), None)
            if hit is None:
                return False, ""
            used_g.add(hit)
        return True, "lat"

    return False, ""


class MazalBirthCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict[str, Any]] = {
            "iiif_marc": {},
            "qid_p8189": {},
            "alma_sru_phrase": {},
            "alma_sru_all": {},
            "nli_openlib": {},
        }
        if path.exists():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            for k in self.data:
                if isinstance(loaded.get(k), dict):
                    self.data[k] = loaded[k]

    def save(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self.data, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def _request_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: int = 20,
    max_retries: int = 4,
) -> requests.Response | None:
    backoff = 1.5
    for _ in range(max_retries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 404:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "").isdigit() else backoff
                time.sleep(min(wait, 25.0))
                backoff = min(backoff * 2.0, 25.0)
                continue
            r.raise_for_status()
            return r
        except Exception:  # noqa: BLE001
            time.sleep(min(backoff, 20.0))
            backoff = min(backoff * 2.0, 20.0)
    return None


def _compute_era(birth_year: int) -> str:
    if birth_year < 0:
        return "biblical_ancient"
    if birth_year < 1000:
        return "0_999"
    if birth_year < 1500:
        return "1000_1499"
    if birth_year < 1800:
        return "1500_1799"
    if birth_year < 1850:
        return "1800_1849"
    if birth_year < 1900:
        return "1850_1899"
    if birth_year < 1950:
        return "1900_1949"
    return "1950_plus"


def _build_phrase_query(clean_name: str) -> str:
    parts = clean_name.split()
    esc = lambda s: s.replace('"', '\\"')
    if len(parts) == 2:
        a, b = esc(parts[0]), esc(parts[1])
        return (
            f'alma.creator="{a}, {b}" or alma.subjects="{a}, {b}" '
            f'or alma.creator="{b}, {a}" or alma.subjects="{b}, {a}" '
            f'or alma.creator="{a} {b}" or alma.subjects="{a} {b}"'
        )
    full = esc(clean_name)
    rev1 = esc(f"{parts[-1]}, {' '.join(parts[:-1])}")
    rev2 = esc(f"{parts[0]}, {' '.join(parts[1:])}")
    return (
        f'alma.creator="{full}" or alma.subjects="{full}" '
        f'or alma.creator="{rev1}" or alma.subjects="{rev1}" '
        f'or alma.creator="{rev2}" or alma.subjects="{rev2}"'
    )


def _parse_sru_xml(xml_text: str) -> dict[str, Any]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {"n": 0, "fields": []}
    n_el = next((e.text for e in root.iter() if e.tag.endswith("numberOfRecords")), "0")
    n_rec = int(n_el) if (n_el and n_el.isdigit()) else 0
    fields: list[list[str]] = []
    for el in root.iter():
        if el.tag.endswith("datafield") and el.attrib.get("tag") in ("100", "600", "700"):
            sfs = {sf.attrib.get("code"): (sf.text or "") for sf in el if sf.tag.endswith("subfield")}
            if sfs.get("9") == "heb" and sfs.get("d") and sfs.get("a"):
                fields.append([el.attrib["tag"], sfs["a"], sfs["d"]])
    return {"n": n_rec, "fields": fields}


def _parse_iiif_marc_xml(xml_text: str) -> dict[str, Any]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {"missing": True}
    f046_f = ""
    f046_g = ""
    d_list: list[str] = []
    heading_heb = ""
    heading_any = ""
    gender = "unknown"
    for el in root.iter():
        if not el.tag.endswith("datafield"):
            continue
        tag = el.attrib.get("tag")
        sfs = {sf.attrib.get("code"): (sf.text or "") for sf in el if sf.tag.endswith("subfield")}
        if tag == "046":
            if sfs.get("f") and not f046_f:
                f046_f = sfs["f"].strip()
            if sfs.get("g") and not f046_g:
                f046_g = sfs["g"].strip()
        elif tag == "100":
            if sfs.get("9") == "heb" and sfs.get("a") and not heading_heb:
                heading_heb = sfs["a"].strip()
            if sfs.get("a") and not heading_any:
                heading_any = sfs["a"].strip()
            if sfs.get("d"):
                d_list.append(sfs["d"].strip())
        elif tag == "375" and sfs.get("a"):
            ga = sfs["a"].strip().lower()
            if ga in ("female", "woman", "נשים", "נקבה"):
                gender = "female"
            elif ga in ("male", "man", "גברים", "זכר"):
                gender = "male"
    return {
        "missing": False,
        "f046_f": f046_f,
        "f046_g": f046_g,
        "d_list": d_list[:4],
        "heading": heading_heb or heading_any,
        "gender": gender,
    }


def _apply_mazal_hit(
    row: dict[str, Any],
    *,
    birth_year: int,
    death_year: int | None,
    birth_source: str,
    mazal_heading: str,
    mazal_j9u: str = "",
    gender: str = "unknown",
) -> None:
    row["status"] = "matched"
    row["birth_year"] = birth_year
    row["birth_year_approx"] = ""
    row["birth_precision"] = "exact"
    row["birth_source"] = birth_source
    if death_year is not None:
        row["death_year"] = death_year
        row["has_death_evidence"] = 1
    row["is_living"] = 0
    row["is_biblical"] = int(birth_year < 0)
    row["era_bucket"] = _compute_era(birth_year)
    row["mazal_heading"] = mazal_heading
    if mazal_j9u:
        row["mazal_j9u"] = mazal_j9u
    if row.get("gender", "unknown") == "unknown" and gender in ("male", "female"):
        row["gender"] = gender


# ---------------------------------------------------------------------------
# Main 3-Channel Enrichment Entrypoint
# ---------------------------------------------------------------------------
def enrich_rows_with_mazal(
    rows: list[dict[str, Any]],
    *,
    mazal_cache_path: Path = DEFAULT_MAZAL_CACHE_PATH,
    cache_path: Path = DEFAULT_BIRTH_CACHE_PATH,
    nli_api_key_file: Path | None = None,
) -> dict[str, Any]:
    """Enrich missing rows in-place via NLI MAZAL M1 (local), M2 (IIIF), M3 (Alma SRU), and M4 (Open Library API)."""
    for r in rows:
        r.setdefault("mazal_heading", "")
        r.setdefault("mazal_j9u", "")

    cache = MazalBirthCache(cache_path)
    by_channel: Counter[str] = Counter()
    by_prev_status: Counter[str] = Counter()
    newly_matched: list[dict[str, Any]] = []
    ambiguous_count = 0
    living_skipped_count = 0

    # ------------------------------------------------------------------
    # Channel M1: Local .cache/mazal_cache.json MARC21 authority records
    # ------------------------------------------------------------------
    m1_hits = 0
    local_marc: dict[str, Any] = {}
    if mazal_cache_path.exists():
        mc = json.loads(mazal_cache_path.read_text(encoding="utf-8"))
        local_marc = mc.get("marc", {})

    # Pre-index local MARC Hebrew 100/400 entries by normalized tokens for fast matching
    token_to_entries: dict[str, list[tuple[str, str, str, str, bool]]] = defaultdict(list)
    for j9u, rec in local_marc.items():
        if not rec or rec.get("not_found"):
            continue
        rec_qid = (rec.get("wikidata") or "").strip()
        if j9u in BLOCKED_MAZAL_J9US or rec_qid in BLOCKED_MAZAL_QIDS:
            continue
        for is_h100, hlist in ((True, rec.get("h100", [])), (False, rec.get("h400", []))):
            for h in hlist:
                ha = (h.get("a") or "").strip()
                hd = (h.get("d") or "").strip()
                if not ha or not hd:
                    continue
                sur_side = ha.split(",", 1)[0] if "," in ha else ha
                for tok in _tokenize_keep_initials(PAREN_RE.sub(" ", sur_side)):
                    sk = _skel(tok)
                    if len(sk) >= 2:
                        token_to_entries[sk].append((j9u, rec_qid, ha, hd, is_h100))

    print(f"MAZAL M1: scanning {len(local_marc)} local MARC21 authority records...", flush=True)
    for row in rows:
        if row["status"] not in TARGET_STATUSES:
            continue
        name = row["norm_name"]
        clean = clean_street_name_for_mazal(name)
        stoks = _tokenize_keep_initials(clean)
        if len(stoks) < 2:
            continue
        row_qid = (row.get("qid") or "").strip()
        row_is_living_hom = row["status"] == "rejected_living_homonym"
        row_is_non_human = row["status"] == "rejected_non_human"
        # Do not override a parenthetically disambiguated street (e.g. 'חיים שפירא (מתמטיקאי)') by bare name
        if (row_is_living_hom or row_is_non_human) and PAREN_RE.search(name):
            continue
        seen_entry: set[tuple[str, str, str, str, bool]] = set()
        cands: list[dict[str, Any]] = []
        for tok in stoks:
            for item in token_to_entries.get(_skel(tok), []):
                if item in seen_entry:
                    continue
                seen_entry.add(item)
                j9u, rec_qid, ha, hd, is_h100 = item
                # Guard: if street already resolved to a Wikidata QID (and wasn't rejected as a living homonym
                # or non-human page like 'רצח חנית קיקוס'), only accept local MARC records for that exact QID!
                if row_qid and not (row_is_living_hom or row_is_non_human) and rec_qid != row_qid:
                    continue
                # Guard: if overriding rejected_living_homonym or rejected_non_human, only accept preferred h100 headings
                if (row_is_living_hom or row_is_non_human) and not is_h100:
                    continue
                # Guard: for tradition streets without matching QID, only accept h100 headings (avoid h400 pen names colliding with Tannaim)
                if row["category"] == "tradition" and not row_qid and not is_h100:
                    continue
                if not strict_marc_person_match(name, ha):
                    continue
                b, d, _ = parse_marc_date_extended(hd)
                if b is not None:
                    cands.append({
                        "heading_a": ha,
                        "raw_d": hd,
                        "birth_year": b,
                        "death_year": d,
                        "count": 1,
                        "j9u": j9u,
                    })
        if not cands:
            continue
        pick, reason = select_best_mazal_candidate(cands)
        if pick is not None:
            prev_st = row["status"]
            _apply_mazal_hit(
                row,
                birth_year=pick["birth_year"],
                death_year=pick["death_year"],
                birth_source="nli_mazal_authority",
                mazal_heading=pick["heading_a"],
                mazal_j9u=pick.get("j9u", ""),
            )
            by_channel["nli_mazal_authority_m1"] += 1
            by_prev_status[prev_st] += 1
            newly_matched.append({
                "norm_name": name,
                "category": row["category"],
                "n_places": row["n_places"],
                "prev_status": prev_st,
                "birth_year": pick["birth_year"],
                "death_year": pick["death_year"],
                "birth_source": "nli_mazal_authority",
                "mazal_heading": pick["heading_a"],
                "mazal_j9u": pick.get("j9u", ""),
            })
            m1_hits += 1
        elif reason == "mazal_ambiguous":
            ambiguous_count += 1
        elif reason == "living_or_undated":
            living_skipped_count += 1
    print(f"  MAZAL M1 matched: {m1_hits}", flush=True)

    # ------------------------------------------------------------------
    # Channel M2: Live NLI IIIF MARC21 XML for matched_no_birth / matched_approx with QID
    # ------------------------------------------------------------------
    m2_rows = [
        r for r in rows
        if r["status"] in ("matched_no_birth", "matched_approx") and r.get("qid")
    ]
    m2_qids = sorted({r["qid"] for r in m2_rows})
    missing_p8189 = [q for q in m2_qids if q not in cache.data["qid_p8189"]]
    if missing_p8189:
        print(f"MAZAL M2: fetching Wikidata P8189 for {len(missing_p8189)} QIDs...", flush=True)
        sess = _make_session()
        for i in range(0, len(missing_p8189), 50):
            ch = missing_p8189[i:i + 50]
            resp = _request_with_retry(
                sess,
                WIKIDATA_API,
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(ch),
                    "props": "claims",
                    "format": "json",
                },
                timeout=25,
            )
            ents = resp.json().get("entities", {}) if resp is not None else {}
            with cache.lock:
                for q in ch:
                    p8189 = ents.get(q, {}).get("claims", {}).get("P8189", [])
                    vals = [
                        c["mainsnak"]["datavalue"]["value"]
                        for c in p8189
                        if c.get("rank") != "deprecated"
                        and c.get("mainsnak", {}).get("snaktype") == "value"
                    ]
                    cache.data["qid_p8189"][q] = vals[0] if vals else ""
            time.sleep(0.08)
        cache.save()

    j9us_to_fetch = sorted({
        cache.data["qid_p8189"][r["qid"]]
        for r in m2_rows
        if cache.data["qid_p8189"].get(r["qid"])
        and cache.data["qid_p8189"][r["qid"]] not in cache.data["iiif_marc"]
    })
    if j9us_to_fetch:
        print(f"MAZAL M2: fetching {len(j9us_to_fetch)} live IIIF MARC21 authority XML records...", flush=True)
        local = threading.local()

        def iiif_worker(j9u: str) -> tuple[str, dict[str, Any]]:
            if not hasattr(local, "session"):
                local.session = _make_session()
            r = _request_with_retry(local.session, IIIF_MARC_URL.format(j9u=j9u), timeout=18)
            if r is None or r.status_code == 404:
                return j9u, {"missing": True}
            time.sleep(0.04)
            return j9u, _parse_iiif_marc_xml(r.text)

        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(iiif_worker, j) for j in j9us_to_fetch]
            for fut in as_completed(futs):
                j9u, rec = fut.result()
                with cache.lock:
                    cache.data["iiif_marc"][j9u] = rec
                done += 1
                if done % 50 == 0 or done == len(j9us_to_fetch):
                    cache.save()
        cache.save()

    m2_hits = 0
    for row in m2_rows:
        j9u = cache.data["qid_p8189"].get(row["qid"], "")
        if not j9u:
            continue
        rec = cache.data["iiif_marc"].get(j9u)
        if not rec or rec.get("missing"):
            continue
        f046_f = rec.get("f046_f", "")
        f046_g = rec.get("f046_g", "")
        b, d, _ = parse_marc_date_extended("", f046_f, f046_g)
        if b is None:
            for dstr in rec.get("d_list", []):
                b, d2, _ = parse_marc_date_extended(dstr, f046_f, f046_g)
                if b is not None:
                    d = d if d is not None else d2
                    break
        if b is None:
            continue
        if d is None and b >= 1940:
            living_skipped_count += 1
            continue
        prev_st = row["status"]
        _apply_mazal_hit(
            row,
            birth_year=b,
            death_year=d,
            birth_source="nli_mazal_authority",
            mazal_heading=rec.get("heading", ""),
            mazal_j9u=j9u,
            gender=rec.get("gender", "unknown"),
        )
        by_channel["nli_mazal_authority_m2"] += 1
        by_prev_status[prev_st] += 1
        newly_matched.append({
            "norm_name": row["norm_name"],
            "category": row["category"],
            "n_places": row["n_places"],
            "prev_status": prev_st,
            "birth_year": b,
            "death_year": d,
            "birth_source": "nli_mazal_authority",
            "mazal_heading": rec.get("heading", ""),
            "mazal_j9u": j9u,
        })
        m2_hits += 1
    print(f"  MAZAL M2 matched: {m2_hits}", flush=True)

    # ------------------------------------------------------------------
    # Channel M3: Live NLI Alma SRU (Phase 3a phrase + Phase 3b all fallback)
    # ------------------------------------------------------------------
    def _eligible_for_sru(row: dict[str, Any]) -> tuple[bool, str]:
        if row["status"] not in TARGET_STATUSES:
            return False, ""
        # Skip parenthetically disambiguated street names (e.g. 'חיים שפירא (מתמטיקאי)') to prevent namesake collisions
        if PAREN_RE.search(row["norm_name"]):
            return False, ""
        clean = clean_street_name_for_mazal(row["norm_name"])
        parts = clean.split()
        if len(parts) < 2:
            return False, ""
        # Skip bare 2-word compound surname prefixes like 'בן אליעזר'
        if len(parts) == 2 and parts[0] in COMPOUND_SURNAME_PREFIXES:
            return False, ""
        return True, clean

    sru_targets: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        ok, clean = _eligible_for_sru(row)
        if ok:
            sru_targets.append((row, clean))

    missing_phrase = sorted({
        clean for _, clean in sru_targets if clean not in cache.data["alma_sru_phrase"]
    })
    if missing_phrase:
        print(f"MAZAL M3a: querying Alma SRU phrase for {len(missing_phrase)} uncached names...", flush=True)
        local = threading.local()

        def sru_phrase_worker(clean: str) -> tuple[str, dict[str, Any]]:
            if not hasattr(local, "session"):
                local.session = _make_session()
            r = _request_with_retry(
                local.session,
                ALMA_SRU_URL,
                params={
                    "version": "1.2",
                    "operation": "searchRetrieve",
                    "recordSchema": "marcxml",
                    "maximumRecords": 10,
                    "query": _build_phrase_query(clean),
                },
                timeout=22,
            )
            parsed = _parse_sru_xml(r.text) if r is not None else {"n": -1, "fields": []}
            time.sleep(0.03)
            return clean, parsed

        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(sru_phrase_worker, c) for c in missing_phrase]
            for fut in as_completed(futs):
                clean, parsed = fut.result()
                with cache.lock:
                    if parsed["n"] >= 0:
                        cache.data["alma_sru_phrase"][clean] = parsed
                done += 1
                if done % 100 == 0 or done == len(missing_phrase):
                    cache.save()
                    print(f"    alma sru phrase: {done}/{len(missing_phrase)}", flush=True)
        cache.save()

    def _eval_sru_fields(row: dict[str, Any], fields: list[list[str]]) -> tuple[dict[str, Any] | None, str]:
        counts: Counter[tuple[str, str]] = Counter()
        for _tag, ha, hd in fields:
            if strict_marc_person_match(row["norm_name"], ha):
                counts[(ha, hd)] += 1
        cands: list[dict[str, Any]] = []
        for (ha, hd), cnt in counts.items():
            b, d, _ = parse_marc_date_extended(hd)
            if b is not None:
                cands.append({
                    "heading_a": ha,
                    "raw_d": hd,
                    "birth_year": b,
                    "death_year": d,
                    "count": cnt,
                })
        return select_best_mazal_candidate(cands)

    m3a_hits = 0
    m3b_targets: list[tuple[dict[str, Any], str]] = []
    for row, clean in sru_targets:
        rec = cache.data["alma_sru_phrase"].get(clean, {"n": 0, "fields": []})
        pick, reason = _eval_sru_fields(row, rec.get("fields", []))
        if pick is not None:
            prev_st = row["status"]
            _apply_mazal_hit(
                row,
                birth_year=pick["birth_year"],
                death_year=pick["death_year"],
                birth_source="nli_mazal_sru",
                mazal_heading=pick["heading_a"],
            )
            by_channel["nli_mazal_sru_3a"] += 1
            by_prev_status[prev_st] += 1
            newly_matched.append({
                "norm_name": row["norm_name"],
                "category": row["category"],
                "n_places": row["n_places"],
                "prev_status": prev_st,
                "birth_year": pick["birth_year"],
                "death_year": pick["death_year"],
                "birth_source": "nli_mazal_sru",
                "mazal_heading": pick["heading_a"],
                "mazal_j9u": "",
            })
            m3a_hits += 1
        else:
            if reason == "mazal_ambiguous":
                ambiguous_count += 1
            elif reason == "living_or_undated":
                living_skipped_count += 1
            # Phase 3b only for zero-hit high-priority rows
            if rec.get("n", 0) == 0 and (
                row["n_places"] >= 2 or bool(PRIORITY_TITLE_RE.match(row["norm_name"]))
            ):
                m3b_targets.append((row, clean))
    print(f"  MAZAL M3a matched: {m3a_hits} (Phase 3b fallback queue: {len(m3b_targets)})", flush=True)

    missing_all = sorted({
        clean for _, clean in m3b_targets if clean not in cache.data["alma_sru_all"]
    })
    if missing_all:
        print(f"MAZAL M3b: querying Alma SRU `all` for {len(missing_all)} uncached names...", flush=True)
        local = threading.local()

        def sru_all_worker(clean: str) -> tuple[str, dict[str, Any]]:
            if not hasattr(local, "session"):
                local.session = _make_session()
            esc = clean.replace('"', '\\"')
            r = _request_with_retry(
                local.session,
                ALMA_SRU_URL,
                params={
                    "version": "1.2",
                    "operation": "searchRetrieve",
                    "recordSchema": "marcxml",
                    "maximumRecords": 12,
                    "query": f'alma.creator all "{esc}" or alma.subjects all "{esc}"',
                },
                timeout=22,
            )
            parsed = _parse_sru_xml(r.text) if r is not None else {"n": -1, "fields": []}
            time.sleep(0.03)
            return clean, parsed

        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(sru_all_worker, c) for c in missing_all]
            for fut in as_completed(futs):
                clean, parsed = fut.result()
                with cache.lock:
                    if parsed["n"] >= 0:
                        cache.data["alma_sru_all"][clean] = parsed
                done += 1
                if done % 100 == 0 or done == len(missing_all):
                    cache.save()
                    print(f"    alma sru all: {done}/{len(missing_all)}", flush=True)
        cache.save()

    m3b_hits = 0
    for row, clean in m3b_targets:
        rec = cache.data["alma_sru_all"].get(clean, {"n": 0, "fields": []})
        pick, reason = _eval_sru_fields(row, rec.get("fields", []))
        if pick is not None:
            prev_st = row["status"]
            _apply_mazal_hit(
                row,
                birth_year=pick["birth_year"],
                death_year=pick["death_year"],
                birth_source="nli_mazal_sru",
                mazal_heading=pick["heading_a"],
            )
            by_channel["nli_mazal_sru_3b"] += 1
            by_prev_status[prev_st] += 1
            newly_matched.append({
                "norm_name": row["norm_name"],
                "category": row["category"],
                "n_places": row["n_places"],
                "prev_status": prev_st,
                "birth_year": pick["birth_year"],
                "death_year": pick["death_year"],
                "birth_source": "nli_mazal_sru",
                "mazal_heading": pick["heading_a"],
                "mazal_j9u": "",
            })
            m3b_hits += 1
        elif reason == "mazal_ambiguous":
            ambiguous_count += 1
        elif reason == "living_or_undated":
            living_skipped_count += 1
    print(f"  MAZAL M3b matched: {m3b_hits}", flush=True)

    # ------------------------------------------------------------------
    # Channel M4: NLI Open Library Search API (cross-script MAZAL expansion)
    # ------------------------------------------------------------------
    api_key = ""
    if nli_api_key_file and Path(nli_api_key_file).exists():
        api_key = Path(nli_api_key_file).read_text(encoding="utf-8").strip()
    elif os.environ.get("NLI_API_KEY"):
        api_key = os.environ["NLI_API_KEY"].strip()

    m4_by_kind: Counter[str] = Counter()
    m4_skipped = False
    m4_hits = 0

    def _eligible_for_openlib(row: dict[str, Any]) -> tuple[bool, str]:
        if row["status"] not in OPENLIB_TARGET_STATUSES:
            return False, ""
        name = row["norm_name"]
        if PAREN_RE.search(name):
            return False, ""
        norm_s = _norm_quotes(name)
        rab_m = RABBINIC_1W_RE.match(norm_s)
        if rab_m:
            rw = rab_m.group(1)
            if (
                int(row["n_places"]) >= 2
                and len(_norm_token(rw)) >= 4
                and rw not in COMMON_RABBINIC_SURNAMES
            ):
                return True, norm_s
            return False, ""
        clean = clean_street_name_for_mazal(name)
        parts = clean.split()
        if len(parts) < 2:
            return False, ""
        if len(parts) == 2 and parts[0] in COMPOUND_SURNAME_PREFIXES:
            return False, ""
        return True, clean

    m4_targets: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        ok, q_str = _eligible_for_openlib(row)
        if ok:
            m4_targets.append((row, q_str))
    m4_targets.sort(key=lambda pair: (-int(pair[0]["n_places"]), pair[0]["norm_name"]))

    missing_m4 = list(dict.fromkeys(q_str for _, q_str in m4_targets if q_str not in cache.data["nli_openlib"]))
    rate_limited = threading.Event()
    if not api_key and missing_m4:
        m4_skipped = True
        print("MAZAL M4: no NLI API key provided; evaluating cached entries only.", flush=True)
    elif api_key and missing_m4:
        print(f"MAZAL M4: querying api.nli.org.il/openlibrary/search for {len(missing_m4)} uncached names (priority by n_places)...", flush=True)
        local = threading.local()

        def _fetch_openlib_one(q_str: str) -> tuple[str, list[list[str]] | None]:
            if rate_limited.is_set():
                return q_str, None
            if not hasattr(local, "session"):
                local.session = _make_session()
            backoff = 1.5
            resp = None
            for _ in range(3):
                if rate_limited.is_set():
                    return q_str, None
                try:
                    r = local.session.get(
                        NLI_OPENLIB_URL,
                        params={
                            "api_key": api_key,
                            "query": f"subject,contains,{q_str},OR;creator,contains,{q_str}",
                            "items_per_page": 8,
                        },
                        timeout=18,
                    )
                    if r.status_code == 429:
                        if r.headers.get("X-RateLimit-Remaining") == "0":
                            rate_limited.set()
                            return q_str, None
                        time.sleep(backoff * 3.0)
                        backoff = min(backoff * 2.0, 25.0)
                        continue
                    if r.status_code in (500, 502, 503, 504):
                        ra = r.headers.get("Retry-After")
                        wait = float(ra) if ra and ra.replace(".", "").isdigit() else backoff
                        time.sleep(min(wait, 25.0))
                        backoff = min(backoff * 2.0, 25.0)
                        continue
                    if r.status_code == 200:
                        resp = r
                        if r.headers.get("X-RateLimit-Remaining") == "0":
                            rate_limited.set()
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(min(backoff, 20.0))
                    backoff = min(backoff * 2.0, 20.0)
            if resp is None:
                return q_str, None
            collected: list[list[str]] = []
            try:
                items = resp.json()
            except Exception:  # noqa: BLE001
                items = []
            if isinstance(items, list):
                for it in items:
                    rec_pairs: set[tuple[str, str]] = set()
                    for dk in (
                        "http://purl.org/dc/elements/1.1/creator",
                        "http://purl.org/dc/elements/1.1/subject",
                    ):
                        for vo in it.get(dk, []):
                            for pair in parse_openlib_dc_string(vo.get("@value", "")):
                                rec_pairs.add(pair)
                    for head, d_str in sorted(rec_pairs):
                        collected.append([head, d_str])
            time.sleep(0.25)
            return q_str, collected

        done = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=OPENLIB_WORKERS) as ex:
            futs = [ex.submit(_fetch_openlib_one, q) for q in missing_m4]
            for fut in as_completed(futs):
                q_str, pairs = fut.result()
                if pairs is None:
                    failed += 1
                else:
                    with cache.lock:
                        cache.data["nli_openlib"][q_str] = pairs
                done += 1
                if done % 100 == 0 or done == len(missing_m4):
                    cache.save()
                    print(f"    nli openlib: {done}/{len(missing_m4)} (failed={failed}, rate_limited={rate_limited.is_set()})", flush=True)
        cache.save()
        if rate_limited.is_set():
            print("    [warn] NLI API rate limit reached (HTTP 429 / remaining=0); progress saved cleanly.", flush=True)

    # Always evaluate cached M4 results (even when API key omitted or rate-limited mid-run)
    for row, q_str in m4_targets:
        pairs = cache.data["nli_openlib"].get(q_str, [])
        if not pairs:
            continue
        counts: Counter[tuple[str, str, str]] = Counter()
        for ha, hd in pairs:
            ok, kind = verify_nli_openlib_heading(row["norm_name"], ha)
            if ok:
                counts[(ha, hd, kind)] += 1
        if not counts:
            continue
        cands: list[dict[str, Any]] = []
        for (ha, hd, kind), cnt in counts.items():
            b, d, _ = parse_marc_date_extended(hd)
            if b is None:
                continue
            cands.append({
                "heading_a": ha,
                "raw_d": hd,
                "birth_year": b,
                "death_year": d,
                "count": cnt,
                "match_kind": kind,
            })
        if not cands:
            living_skipped_count += 1
            continue
        pick, reason = select_best_mazal_candidate(cands)
        if pick is not None:
            kind = pick.get("match_kind", "heb")
            # Post-selection support thresholds (after ambiguity detection sees all candidates)
            if kind in ("heb_rabbinic", "heb_compound", "lat_rabbinic", "ara_epithet") and (
                pick["death_year"] is None or pick["count"] < 2
            ):
                living_skipped_count += 1
                continue
            if (
                kind == "heb"
                and _is_middle_name_only_heb(row["norm_name"], pick["heading_a"])
                and (pick["count"] < 2 or pick["death_year"] is None)
            ):
                living_skipped_count += 1
                continue
            prev_st = row["status"]
            _apply_mazal_hit(
                row,
                birth_year=pick["birth_year"],
                death_year=pick["death_year"],
                birth_source="nli_openlibrary_api",
                mazal_heading=pick["heading_a"],
            )
            by_channel["nli_openlibrary_api"] += 1
            by_prev_status[prev_st] += 1
            m4_by_kind[pick.get("match_kind", "heb")] += 1
            newly_matched.append({
                "norm_name": row["norm_name"],
                "category": row["category"],
                "n_places": row["n_places"],
                "prev_status": prev_st,
                "birth_year": pick["birth_year"],
                "death_year": pick["death_year"],
                "birth_source": "nli_openlibrary_api",
                "match_kind": pick.get("match_kind", "heb"),
                "mazal_heading": pick["heading_a"],
                "mazal_j9u": "",
            })
            m4_hits += 1
        elif reason == "mazal_ambiguous":
            ambiguous_count += 1
        elif reason == "living_or_undated":
            living_skipped_count += 1
    print(f"  MAZAL M4 matched: {m4_hits} (by_kind={dict(m4_by_kind)})", flush=True)

    remaining_uncached = sum(1 for _, q in m4_targets if q not in cache.data["nli_openlib"])
    newly_matched.sort(key=lambda x: (-x["n_places"], x["norm_name"]))
    return {
        "newly_matched_unique": len(newly_matched),
        "newly_matched_persons": sum(1 for x in newly_matched if x["category"] == "persons"),
        "newly_matched_tradition": sum(1 for x in newly_matched if x["category"] == "tradition"),
        "newly_matched_occurrences": sum(int(x["n_places"]) for x in newly_matched),
        "by_channel": {
            "nli_mazal_authority": by_channel["nli_mazal_authority_m1"] + by_channel["nli_mazal_authority_m2"],
            "nli_mazal_authority_local": by_channel["nli_mazal_authority_m1"],
            "nli_mazal_authority_iiif": by_channel["nli_mazal_authority_m2"],
            "nli_mazal_sru": by_channel["nli_mazal_sru_3a"] + by_channel["nli_mazal_sru_3b"],
            "nli_mazal_sru_phrase": by_channel["nli_mazal_sru_3a"],
            "nli_mazal_sru_all": by_channel["nli_mazal_sru_3b"],
            "nli_openlibrary_api": by_channel["nli_openlibrary_api"],
        },
        "nli_openlib_by_kind": dict(m4_by_kind),
        "nli_openlib_skipped": m4_skipped,
        "nli_openlib_cached_total": len(cache.data["nli_openlib"]),
        "nli_openlib_remaining_uncached": remaining_uncached,
        "nli_openlib_rate_limited": rate_limited.is_set(),
        "by_previous_status": dict(by_prev_status),
        "mazal_ambiguous_count": ambiguous_count,
        "mazal_living_skipped_count": living_skipped_count,
        "top_newly_matched": newly_matched[:30],
    }
