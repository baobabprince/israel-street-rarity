#!/usr/bin/env python3
"""Enrich Israeli person-named streets with birth/death years from Wikidata and Hebrew Wikipedia.

Reads:
  - streets.json (normalized streets, locality occurrences, Gemini Decision 2 categories)
  - data/mazal_aliases.json (reverse alias lookup)
  - .cache/mazal_cache.json (existing Wikidata QIDs & NLI MAZAL MARC21 dates)
  - data.json (ranked localities metadata)
  - data/diversity_analysis/street_road_widths.csv (optional OSM road length/area join)

Caches all external API responses atomically under:
  - .cache/person_birth_years_cache.json

Writes:
  - data/person_birth_years.csv
  - data/diversity_analysis/city_person_birth_years.csv
  - data/diversity_analysis/person_birth_years_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from categories import NON_PERSON_RELIGIOUS  # noqa: E402
from mazal_birth_lookup import enrich_rows_with_mazal  # noqa: E402

ROOT = SCRIPT_DIR.parent
DATA_DIR = ROOT / "data"
ANA_DIR = DATA_DIR / "diversity_analysis"
CACHE_DIR = ROOT / ".cache"

STREETS_JSON = ROOT / "streets.json"
DATA_JSON = ROOT / "data.json"
ALIASES_JSON = DATA_DIR / "mazal_aliases.json"
MAZAL_CACHE_JSON = CACHE_DIR / "mazal_cache.json"
STREET_WIDTHS_CSV = ANA_DIR / "street_road_widths.csv"

CACHE_PATH = CACHE_DIR / "person_birth_years_cache.json"
OUT_PERSONS_CSV = DATA_DIR / "person_birth_years.csv"
OUT_CITY_CSV = ANA_DIR / "city_person_birth_years.csv"
OUT_SUMMARY_JSON = ANA_DIR / "person_birth_years_summary.json"

HEWIKI_API = "https://he.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"

USER_AGENT = (
    "israel-street-rarity/1.0 "
    "(https://github.com/baobabprince/israel-street-rarity; research)"
)

HEWIKI_WORKERS = 4
WIKIDATA_WORKERS = 2

# ---------------------------------------------------------------------------
# Stage 0 / Stage 1 Curated Lists & Regexes
# ---------------------------------------------------------------------------
NON_PERSON_ACRONYMS: frozenset[str] = frozenset({"פיק״א", "אגש"})

NON_PERSON_PREFIXES: tuple[str, ...] = (
    "שכונת ",
    "קריית ",
    "קרית ",
    "רמות ",
    "גבעת ",
    "נווה ",
    "נוה ",
    "מסוף ",
    "צומת ",
    "חכמי ",
    "רבני ",
    "תלמידי ",
    "ישיבת ",
    "בית הכנסת ",
    "חסידות ",
    "קדושי ",
    "משפחת ",
    "האחים ",
    "האחיות ",
    "מבצע ",
    "מלחמת ",
    "חטיבת ",
    "גדוד ",
)

CURATED_STREET_PERSONS: dict[str, str] = {
    "שבזי": "שלום שבזי",
    "בורוכוב": "בר בורוכוב",
    "ארלוזורוב": "חיים ארלוזורוב",
    "אשכול": "לוי אשכול",
    "ברנר": "יוסף חיים ברנר",
    "רמז": "דוד רמז",
    "גולומב": "אליהו גולומב",
    "סוקולוב": "נחום סוקולוב",
    "שפרינצק": "יוסף שפרינצק",
    "קפלן": "אליעזר קפלן",
    "מונטיפיורי": "משה מונטיפיורי",
    "יוספטל": "גיורא יוספטל",
    "וינגייט": "אורד וינגייט",
    "זמנהוף": "אליעזר לודוויג זמנהוף",
    "חנקין": "יהושע חנקין",
    "רופין": "ארתור רופין",
    "שרת": "משה שרת",
    "ויתקין": "יוסף ויתקין",
    "סירקין": "נחמן סירקין",
    "פנקס": "דוד צבי פנקס",
    "בילינסון": "משה בילינסון",
    "פינס": "יחיאל מיכל פינס",
    "קפלנסקי": "שלמה קפלנסקי",
    "ברנדייס": "לואי ברנדייס",
    "רזיאל": "דוד רזיאל",
    "אימבר": "נפתלי הרץ אימבר",
    "גרץ": "צבי גרץ",
    "הס": "משה הס",
    "סולד": "הנרייטה סאלד",
    "סמילנסקי": "משה סמילנסקי",
    "שלומציון": "שלומציון המלכה",
    "סנש": "חנה סנש",
    "בוסל": "יוסף בוסל",
    "גרינבוים": "יצחק גרינבוים",
    "ורבורג": "אוטו ורבורג",
    "יבניאלי": "שמואל יבניאלי",
    "מסריק": "טומאש מסריק",
    "מרגולין": "אליעזר מרגולין",
    "הנדיב": "אדמונד ג'יימס דה רוטשילד",
    "אלמותנבי": "אל-מתנבי",
    "סלאח אלדין": "צלאח א-דין",
    "סלאח אל דין": "צלאח א-דין",
    "כורש": "כורש",
    "החפץ חיים": "ישראל מאיר הכהן",
    "חזון איש": "אברהם ישעיהו קרליץ",
    "חתם סופר": "משה סופר",
    "החתם סופר": "משה סופר",
    "אור החיים": "חיים בן עטר",
    "בעל התניא": "שניאור זלמן מלאדי",
    "באבא סאלי": "ישראל אבוחצירא",
    "יבניאלי": "שמואל יבנאלי",
    "אבו עוביידה": "אבו עוביידה בן אל-ג'ראח",
    "בר גיורא": "שמעון בר גיורא",
    "בר יהודה": "ישראל בר-יהודה",
    "הארון אלרשיד": "הארון א-רשיד",
    "סולד הנריאטה": "הנרייטה סאלד",
    "סירני": "אנצו סרני",
    "שמעוני": "דוד שמעוני",
    "בן ציון": "ש. בן-ציון",
    "אהרונוביץ": "יוסף אהרונוביץ'",
    "אלח׳נסאא": "אל-ח'נסאא",
    "אלמערי": "אבו אל-עלאא אל-מערי",
    "קורצ׳ק": "יאנוש קורצ'אק",
    "אבן אלהיתם": "אבן אל-היית'ם",
    "טבנקין": "יצחק טבנקין",
    "טהון": "יהושע טהון",
    "נחום ניר רפאלקס": "נחום ניר-רפאלקס",
    "יעקב פרי": "יעקב פרי (פרולוב)",
    "מרכוס": "דוד מרכוס",
    "קיש": "פרדריק קיש",
    "אהרונסון": "אהרן אהרנסון",
    "אל מועתסם": "אל-מעתצם",
    "אל זהראא": "פאטמה בת מוחמד",
    "בר יוחאי": "רבי שמעון בר יוחאי",
    "הלל": "הלל הזקן",
    "הושע": "הושע בן בארי",
    "יפתח": "יפתח הגלעדי",
    "יאיר שטרן": "אברהם שטרן (יאיר)",
}

CURATED_STREET_QIDS: dict[str, str] = {
    "אלפרזדק": "Q591558",
    "אל פרזדק": "Q591558",
    "אלעקאד": "Q305962",
    "ג׳ריר": "Q912031",
    "חאתם אלטאאי": "Q2746159",
}

CONFIRMED_LIVING_HONOREES: frozenset[str] = frozenset({
    "אהרן צ׳חנובר",
    "דן שכטמן",
    "מיכאל לויט",
    "אריה ורשל",
    "נורית הירש",
    "אביגדור קהלני",
})

TERROR_FALSE_MATCH_RE = re.compile(r"חמאס|ג'יהאד אסלאמי|ארגון טרור")

AMBIGUOUS_SINGLE_WORDS: frozenset[str] = frozenset({
    "גורדון", "הרצוג", "שפירא", "פרץ", "בארי", "יאיר", "וולפסון", "ברזילי",
    "יעבץ", "ח״ן", "יהואש", "יחיעם", "כהן", "לוי", "דן", "יהודה", "דוד", "משה",
    "יוסף", "יעקב", "אברהם", "יצחק", "שלמה", "אליהו", "ראובן", "שמעון",
    "בנימין", "אהרון", "אהרן", "רחל", "שרה", "רבקה", "לאה", "מרים", "אסתר",
    "חנה", "רות", "דבורה", "יעל", "נועה", "מיכאל", "גבריאל", "רפאל", "אוריאל",
    "דניאל", "יונתן", "מאיר", "חיים", "שלום", "צבי", "אריה", "זאב", "שאול",
    "מנחם", "עמוס", "יואל", "מיכה", "נחום", "זכריה", "עזרא", "נחמיה", "אשר",
    "גד", "אפרים", "מנשה", "נפתלי", "זבולון", "יששכר", "מנדלה", "יעלון",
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

STREET_TYPE_PREFIX_RE = re.compile(
    r"^(?:"
    r"רחוב|רח[׳.'\"]?|שדרות|שדרת|שד[׳.'\"]?|דרך|סמטת|סמטה|סמ[׳.'\"]?|"
    r"ככר|כיכר|משעול|מבוא|מעלה|מעלות|נתיב|מעגל|שביל|רחבת|טיילת|"
    r"שכונת|שכונה|שכ[׳.'\"]?|ש"
    r")\s+"
)

PAREN_RE = re.compile(r"\([^)]*\)")
SOFIT_TO_MED = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}

# Wikidata P31 IDs
HUMAN_P31 = frozenset({"Q5", "Q20643955"})
REJECT_P31 = frozenset({"Q4167410", "Q101352", "Q16334295", "Q15632617"})

# Hebrew Wikipedia Category / Extract regexes
BIRTH_CAT_RE = re.compile(
    r"(?:שנולדו ב-|ילידי |נולדו ב-)(\d{1,4})(\s+לפנה\"ס)?$"
)
BIRTH_CENTURY_CAT_RE = re.compile(
    r"(?:ילידי |נולדו ב)ה?מאה ה-(\d{1,2})(\s+לפנה\"ס)?$"
)
DEATH_CAT_RE = re.compile(
    r"(?:שנפטרו ב-|נפטרים ב-|שנהרגו ב-|שנרצחו ב-|שנפלו ב-)(\d{1,4})(\s+לפנה\"ס)?$"
)
DEATH_EVIDENCE_CAT_RE = re.compile(
    r"נפטרו|נפטרים|חללי|נהרגו|נרצחו|נספים|הרוגי|הקבורים|נספו"
)
NON_PERSONAL_DEATH_CAT_RE = re.compile(
    r"שכול|שכולים|שכולות|הורי |אבות |אמהות |אלמנות|אלמנים|יתומי|בני |בנות |משפחות |הנצח"
)
DEATH_EVIDENCE_EXTRACT_RE = re.compile(
    r"נפטר|נפטרה|נהרג|נהרגה|נרצח|נרצחה|נספה|נספתה|הוצא להורג|הוצאה להורג"
)
PERSON_CAT_RE = re.compile(
    r"שנולדו ב-|ילידי |שנפטרו ב-|נפטרים ב-|חללי צה\"ל|אישים|רבנים|סופרים|"
    r"משוררים|פוליטיקאים|מדענים|רופאים|אמנים|חלוצים|שחקנים|מוזיקאים|קציני צה\"ל"
)
FEMALE_CAT_RE = re.compile(
    r"קטגוריה:(?:ישראליות|נשים|סופרות|משוררות|שחקניות|זמרות|ציירות|אמניות|מדעניות|רופאות|פוליטיקאיות|מלחינות|רקדניות|מורות|מחנכות|עיתונאיות|חוקרות|שופטות|חיילות|טייסות|קצינות|ציוניות)"
)
MALE_CAT_RE = re.compile(
    r"קטגוריה:(?:ישראלים|גברים|סופרים|משוררים|שחקנים|זמרים|ציירים|אמנים|מדענים|רופאים|פוליטיקאים|מלחינים|רבנים|קצינים|לוחמים)"
)
ENTERTAINER_DESC_RE = re.compile(r"זמר|זמרת|שחקן|שחקנית|כדורגלן|כדורסלן|דוגמנית")
RABBINIC_OR_MED_TITLE_RE = re.compile(r"^(?:הרב|רבי|ד״ר|ד\"ר)\s+")

HE_YEAR_DATE_RE = re.compile(r"(\d{1,4})(?!\d)(\s*לפנה\"ס)?")
LEAD_PAREN_RE = re.compile(r"\(([^()]{3,160}(?:\([^()]{1,30}\)[^()]{0,80})?)\)")
EXPLICIT_BORN_RE = re.compile(
    r"נולד(?:ה)?\s+(?:ב-|בשנת\s+|בערך\s+ב-)(?:\d{1,2}\s+ב?[א-ת]+\s+)?(\d{3,4})(\s*לפנה\"ס)?"
)
MARC_YEAR_RANGE_RE = re.compile(r"(\d{3,4})\s*-\s*(\d{3,4})?")
MARC_DIED_RE = re.compile(r"(?:נפטר|מת)[^0-9]{0,12}(\d{3,4})")

HE_MONTH_WORD_RE = re.compile(
    r"\b(?:ינואר|פברואר|מרץ|אפריל|מאי|יוני|יולי|אוגוסט|ספטמבר|אוקטובר|נובמבר|דצמבר|"
    r"בינואר|בפברואר|במרץ|באפריל|במאי|ביוני|ביולי|באוגוסט|בספטמבר|באוקטובר|בנובמבר|בדצמבר|"
    r"תשרי|חשוון|כסלו|טבת|שבט|אדר|ניסן|אייר|סיוון|תמוז|אב|אלול|"
    r"בתשרי|בחשוון|בכסלו|בטבת|בשבט|באדר|בניסן|באייר|בסיוון|בתמוז|באב|באלול)\b"
)

HE_ORDINAL_CENTURIES: dict[str, int] = {
    "ראשונה": 1, "שנייה": 2, "שניה": 2, "שלישית": 3, "רביעית": 4, "חמישית": 5,
    "שישית": 6, "שביעית": 7, "שמינית": 8, "תשיעית": 9, "עשירית": 10,
}

ERA_ORDER: tuple[str, ...] = (
    "biblical_ancient",
    "0_999",
    "1000_1499",
    "1500_1799",
    "1800_1849",
    "1850_1899",
    "1900_1949",
    "1950_plus",
)

# ---------------------------------------------------------------------------
# Helpers & Pure Parsers (unit-testable)
# ---------------------------------------------------------------------------
def norm_wiki_quotes(s: str) -> str:
    """Convert Hebrew geresh/gershayim to ASCII quotes used by Hebrew Wikipedia."""
    return s.replace("׳", "'").replace("״", '"').replace("־", "-").strip()


def strip_titles(s: str) -> str:
    """Strip leading honorific/title prefixes repeatedly."""
    t = norm_wiki_quotes(s)
    for _ in range(3):
        t2 = TITLE_PREFIX_RE.sub("", t).strip()
        if t2 == t:
            break
        t = t2
    return t


def consonantal_skeleton(token: str) -> str:
    """Compute a normalized Hebrew consonantal skeleton for fuzzy token comparison."""
    t = norm_wiki_quotes(token).lower()
    t = re.sub(r"[\"'.,;:!?()\[\]\-]", "", t)
    t = "".join(SOFIT_TO_MED.get(ch, ch) for ch in t)
    if len(t) <= 2:
        return t
    # Keep first/last char if ו/י; strip internal matres lectionis ו/י
    inner = t[1:-1].replace("ו", "").replace("י", "")
    # Collapse double letters
    out_chars = [t[0]]
    for ch in inner + t[-1]:
        if ch != out_chars[-1]:
            out_chars.append(ch)
    return "".join(out_chars)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _tokenize_name(s: str) -> list[str]:
    t = PAREN_RE.sub(" ", norm_wiki_quotes(s))
    t = strip_titles(t)
    parts = re.split(r"[\s\-]+", t)
    tokens: list[str] = []
    for p in parts:
        p_clean = re.sub(r"[\"'.,;:!?()\[\]]", "", p).strip()
        if not p_clean:
            continue
        if len(p_clean) == 1 and p_clean in {"א", "ה", "ו", "ב", "ל"}:
            continue
        tokens.append(p_clean)
    return tokens


def _token_matches(a: str, b: str) -> bool:
    na = "".join(SOFIT_TO_MED.get(ch, ch) for ch in re.sub(r"[\"'.,\-]", "", a).lower())
    nb = "".join(SOFIT_TO_MED.get(ch, ch) for ch in re.sub(r"[\"'.,\-]", "", b).lower())
    if not na or not nb:
        return False
    if na == nb:
        return True
    sa = consonantal_skeleton(na)
    sb = consonantal_skeleton(nb)
    if sa and sa == sb:
        return True
    if min(len(na), len(nb)) >= 5 and _levenshtein(na, nb) <= 1:
        return True
    if min(len(sa), len(sb)) >= 5 and _levenshtein(sa, sb) <= 1:
        return True
    return False


def tokens_match_title(street_name: str, candidate_title: str) -> bool:
    """Strictly verify all non-honorific street tokens match distinct tokens in title."""
    s_tokens = _tokenize_name(street_name)
    t_tokens = _tokenize_name(candidate_title)
    if len(s_tokens) < 2 or not t_tokens:
        return False
    used: set[int] = set()
    # Guard kunya 'אבו X' so it cannot match reversed names like 'סברי אבו עלם'
    if s_tokens[0] == "אבו":
        matched_kunya = False
        for k in range(len(t_tokens) - 1):
            if t_tokens[k] == "אבו" and _token_matches(s_tokens[1], t_tokens[k + 1]):
                used.add(k)
                used.add(k + 1)
                matched_kunya = True
                break
        if not matched_kunya:
            return False
        s_remaining = s_tokens[2:]
    else:
        s_remaining = s_tokens
    for st in s_remaining:
        matched_idx = None
        for idx, tt in enumerate(t_tokens):
            if idx in used:
                continue
            if _token_matches(st, tt):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        used.add(matched_idx)
    return True


def is_obvious_non_person(norm_name: str) -> bool:
    if norm_name in NON_PERSON_RELIGIOUS or norm_name in NON_PERSON_ACRONYMS:
        return True
    return any(norm_name.startswith(p) for p in NON_PERSON_PREFIXES)


def generate_title_candidates(norm_name: str, category: str, variants: list[str]) -> list[str]:
    """Generate prioritized Hebrew Wikipedia title candidates for a street name."""
    cands: list[str] = []

    def add(x: str) -> None:
        x = re.sub(r"\s+", " ", norm_wiki_quotes(x)).strip()
        if x and x not in cands:
            cands.append(x)

    if norm_name in CURATED_STREET_PERSONS:
        add(CURATED_STREET_PERSONS[norm_name])
        return cands

    base = norm_wiki_quotes(norm_name)
    add(base)

    # 2. Remove parenthetical nickname
    no_paren = re.sub(r"\s+", " ", PAREN_RE.sub(" ", base)).strip()
    if no_paren and no_paren != base:
        add(no_paren)

    # 3. Strip honorific prefix (do not collapse 2+w to 1w unless prefix is explicitly rabbinic)
    rabbinic_prefix_re = re.compile(r"^(?:הרב|רבי|האדמו\"ר|הגאון|רבן|רבנו|רבינו|הרבי)\s+")
    src_no_paren = no_paren or base
    stripped = strip_titles(src_no_paren)
    if stripped and stripped != base:
        if len(src_no_paren.split()) < 2 or len(stripped.split()) >= 2 or rabbinic_prefix_re.match(src_no_paren):
            add(stripped)

    # 4. Reversed word order for 2-word and 3-word stripped forms
    parts = stripped.split()
    if len(parts) == 2:
        add(f"{parts[1]} {parts[0]}")
    elif len(parts) == 3:
        add(f"{parts[2]} {parts[0]} {parts[1]}")
        add(f"{parts[1]} {parts[2]} {parts[0]}")

    # 5. Hyphenated particles and אהרון <-> אהרן
    for src in list(cands):
        for pat, rep in (("אל ", "אל-"), ("א ", "א-"), ("בן ", "בן-"), ("אבן ", "אבן-")):
            if pat in src:
                add(src.replace(pat, rep))
        if "אהרון" in src:
            add(src.replace("אהרון", "אהרן"))
        elif "אהרן" in src:
            add(src.replace("אהרן", "אהרון"))

    # 6. Rabbinic prefixes for tradition 2+w names
    if category == "tradition" and len(parts) >= 2 and not re.match(r"^(?:הרב|רבי|רב|רבן|רבנו|רבינו)\s+", base):
        add(f"הרב {stripped}")
        add(f"רבי {stripped}")

    # 7. Cleaned 2+w raw variants from streets.json
    for v in variants[:6]:
        vc = norm_wiki_quotes(v)
        for _ in range(2):
            vc2 = STREET_TYPE_PREFIX_RE.sub("", vc).strip()
            if vc2 == vc:
                break
            vc = vc2
        if len(vc.split()) >= 2:
            add(vc)
            vcs = strip_titles(vc)
            if len(vcs.split()) >= 2:
                add(vcs)

    return cands[:14]


def _parse_wikidata_time_str(time_str: str) -> int | None:
    m = re.match(r"^([+-])(\d{1,6})-", time_str)
    if not m:
        return None
    sign = -1 if m.group(1) == "-" else 1
    year = int(m.group(2))
    return sign * year


def parse_wikidata_time_claims(claims: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Parse Wikidata time claims (P569/P570/P1317), skipping deprecated & ranking preferred."""
    empty = {"year": None, "precision": None, "precision_num": None, "rank": None}
    if not claims:
        return empty
    rank_score = {"preferred": 2, "normal": 1}
    candidates: list[tuple[int, int, int, str]] = []
    for c in claims:
        rank = c.get("rank", "normal")
        if rank == "deprecated":
            continue
        ms = c.get("mainsnak", {})
        if ms.get("snaktype") != "value":
            continue
        dv = ms.get("datavalue", {})
        if dv.get("type") != "time":
            continue
        val = dv.get("value", {})
        year = _parse_wikidata_time_str(str(val.get("time", "")))
        if year is None:
            continue
        prec = int(val.get("precision", 0))
        candidates.append((rank_score.get(rank, 0), prec, year, rank))
    if not candidates:
        return empty
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, best_prec, best_year, best_rank = candidates[0]
    if best_prec >= 9:
        prec_lbl = "exact"
    elif best_prec == 8:
        prec_lbl = "decade"
    elif best_prec == 7:
        prec_lbl = "century"
    else:
        prec_lbl = "coarse"
    return {
        "year": best_year,
        "precision": prec_lbl,
        "precision_num": best_prec,
        "rank": best_rank,
    }


def parse_hewiki_birth_cat(categories: list[str]) -> tuple[int | None, str | None, int | None]:
    """Return (exact_birth_year, precision, approx_year) from Hebrew Wikipedia categories."""
    exact_years: list[int] = []
    century_approx: int | None = None
    for cat in categories:
        title = cat.replace("קטגוריה:", "").strip()
        m = BIRTH_CAT_RE.search(title)
        if m:
            y = int(m.group(1))
            if m.group(2):
                y = -y
            if -2500 <= y <= 2026:
                exact_years.append(y)
            continue
        mc = BIRTH_CENTURY_CAT_RE.search(title)
        if mc:
            cent = int(mc.group(1))
            if 1 <= cent <= 25:
                if mc.group(2):
                    century_approx = -(cent * 100 - 50)
                else:
                    century_approx = cent * 100 - 50
    if exact_years:
        # Prefer earliest reasonable year if multiple (e.g. Rambam 1135 vs 1138)
        return sorted(exact_years)[0], "exact", None
    if century_approx is not None:
        return None, "century", century_approx
    return None, None, None


def parse_hewiki_death_cat(categories: list[str]) -> int | None:
    """Return exact death year from Hebrew Wikipedia categories."""
    years: list[int] = []
    for cat in categories:
        title = cat.replace("קטגוריה:", "").strip()
        m = DEATH_CAT_RE.search(title)
        if m:
            y = int(m.group(1))
            if m.group(2):
                y = -y
            if -2500 <= y <= 2026:
                years.append(y)
    return sorted(years)[0] if years else None


def _extract_year_from_date_side(side: str) -> int | None:
    """Parse a single Hebrew date expression (e.g. '16 באוקטובר 1886' or '599 (600)') to year."""
    s = norm_wiki_quotes(side).strip()
    if not s:
        return None
    is_bce = 'לפנה"ס' in s
    # Drop parenthetical alternatives like '(600)' when a main year is present
    s_clean = re.sub(r"\([^)]*\)", " ", s)
    # Remove Hebrew month-day numbers preceded by quotes e.g. ד'ת"ת or כ"ו
    s_clean = re.sub(r"[א-ת]+[\"'][א-ת]+", " ", s_clean)
    # Ignore day-of-month numbers (1..31 immediately before a month name)
    matches = []
    for m in re.finditer(r"(?<!\d)(\d{1,4})(?!\d)", s_clean):
        val = int(m.group(1))
        tail = s_clean[m.end():m.end() + 18]
        # Skip day-of-month like '16 באוקטובר'
        if val <= 31 and re.match(r"^\s+(?:ב?[א-ת]{3,})", tail) and HE_MONTH_WORD_RE.search(tail):
            continue
        if is_bce:
            if 1 <= val <= 2500:
                matches.append(-val)
        elif 100 <= val <= 2026:
            matches.append(val)
        elif val < 100 and re.search(r"לספירה|בערך|לערך", s_clean):
            matches.append(val)
    if matches:
        return matches[0]
    return None


def parse_hewiki_extract_dates(extract: str) -> tuple[int | None, int | None]:
    """Parse (birth_year, death_year) strictly from lead parenthetical or explicit born clause."""
    if not extract:
        return None, None
    lead = norm_wiki_quotes(extract[:320])
    birth_y: int | None = None
    death_y: int | None = None

    # First check lead parentheticals within first 250 chars
    for pm in LEAD_PAREN_RE.finditer(lead[:250]):
        inner = pm.group(1)
        # Skip etymology / Arabic-only / pronunciation-only parens without digits
        if not re.search(r"\d", inner):
            continue
        # Split on en-dash / em-dash / ' - '
        parts = re.split(r"\s*[–—]\s*|\s+-\s+", inner, maxsplit=1)
        if len(parts) == 2:
            b = _extract_year_from_date_side(parts[0])
            d = _extract_year_from_date_side(parts[1])
            # Handle BCE inherited from death side e.g. '100 – 44 לפנה"ס'
            if b is not None and d is not None and d < 0 and b > 0 and 'לפנה"ס' not in parts[0]:
                b = -b
            if b is not None and -2500 <= b <= 2026:
                if d is None or (d >= b and d <= 2026):
                    birth_y, death_y = b, d
                    return birth_y, death_y
        # Single-date parenthetical e.g. '(נולדה ב-1950)' or '(נולד ב-1932)'
        mb = EXPLICIT_BORN_RE.search(inner)
        if mb:
            y = int(mb.group(1))
            if mb.group(2):
                y = -y
            if -2500 <= y <= 2026:
                birth_y = y
                break

    # Fallback: explicit 'נולד(ה) ב-YYYY' in first sentence
    if birth_y is None:
        first_sent = lead.split(". ")[0]
        mb = EXPLICIT_BORN_RE.search(first_sent)
        if mb:
            y = int(mb.group(1))
            if mb.group(2):
                y = -y
            if -2500 <= y <= 2026:
                birth_y = y

    return birth_y, death_y


def parse_marc_date(d_str: str) -> tuple[int | None, int | None]:
    """Parse NLI MAZAL MARC21 $d string like '1876-1919' or '1918-'."""
    if not d_str:
        return None, None
    s = d_str.strip()
    m = MARC_YEAR_RANGE_RE.search(s)
    if m:
        b = int(m.group(1))
        d = int(m.group(2)) if m.group(2) else None
        if 100 <= b <= 2026 and (d is None or b <= d <= 2026):
            return b, d
    md = MARC_DIED_RE.search(s)
    if md:
        d = int(md.group(1))
        if 100 <= d <= 2026:
            return None, d
    return None, None


def compute_era_bucket(birth_year: int | None, is_biblical: bool, approx_year: int | None = None) -> str:
    if is_biblical:
        return "biblical_ancient"
    y = birth_year if birth_year is not None else approx_year
    if y is None:
        return "unknown"
    if y < 0:
        return "biblical_ancient"
    if y < 1000:
        return "0_999"
    if y < 1500:
        return "1000_1499"
    if y < 1800:
        return "1500_1799"
    if y < 1850:
        return "1800_1849"
    if y < 1900:
        return "1850_1899"
    if y < 1950:
        return "1900_1949"
    return "1950_plus"


def evaluate_living_homonym(
    *,
    birth_year: int | None,
    has_death_evidence: bool,
    raw_variants: list[str],
    desc_he: str,
) -> bool:
    """Return True if candidate looks like a living homonym colliding with a street name."""
    if not has_death_evidence and birth_year is not None and birth_year >= 1940:
        return True
    if not has_death_evidence and desc_he and ENTERTAINER_DESC_RE.search(desc_he):
        if any(RABBINIC_OR_MED_TITLE_RE.match(v.strip()) for v in raw_variants):
            return True
    return False


# ---------------------------------------------------------------------------
# Thread-safe Persistent JSON Cache & HTTP Helper
# ---------------------------------------------------------------------------
class PersistentCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict[str, Any]] = {
            "hewiki_titles": {},
            "hewiki_search": {},
            "wikidata_entities": {},
            "hewiki_pages": {},
            "sparql_labels": {},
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


def request_json_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    max_retries: int = 5,
) -> dict[str, Any]:
    backoff = 1.5
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.request(
                method,
                url,
                params=params,
                data=data,
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                ra = resp.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "").isdigit() else backoff
                time.sleep(min(wait, 30.0))
                backoff = min(backoff * 2.0, 30.0)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(backoff, 20.0))
            backoff = min(backoff * 2.0, 20.0)
    raise RuntimeError(f"Failed {method} {url} after {max_retries} retries: {last_err}")


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


# ---------------------------------------------------------------------------
# API Stage Runners
# ---------------------------------------------------------------------------
def fetch_hewiki_title_batch(
    titles: list[str],
    cache: PersistentCache,
) -> dict[str, dict[str, Any]]:
    """Batch-resolve Hebrew Wikipedia titles (50/req) with redirects + pageprops."""
    missing = [t for t in dict.fromkeys(titles) if t not in cache.data["hewiki_titles"]]
    if missing:
        print(f"  [hewiki titles] querying {len(missing)} uncached titles...", flush=True)
        chunks = [missing[i:i + 50] for i in range(0, len(missing), 50)]
        local = threading.local()

        def worker(chunk: list[str]) -> dict[str, dict[str, Any]]:
            if not hasattr(local, "session"):
                local.session = make_session()
            data = request_json_with_retry(
                local.session,
                "GET",
                HEWIKI_API,
                params={
                    "action": "query",
                    "titles": "|".join(chunk),
                    "redirects": 1,
                    "prop": "pageprops",
                    "ppprop": "wikibase_item|disambiguation",
                    "format": "json",
                },
            )
            q = data.get("query", {})
            norms = {x["from"]: x["to"] for x in q.get("normalized", [])}
            redirs = {x["from"]: x["to"] for x in q.get("redirects", [])}
            pages = {p["title"]: p for p in q.get("pages", {}).values()}
            out: dict[str, dict[str, Any]] = {}
            for t in chunk:
                cur = norms.get(t, t)
                seen: set[str] = set()
                while cur in redirs and cur not in seen:
                    seen.add(cur)
                    cur = redirs[cur]
                p = pages.get(cur)
                if not p or "missing" in p:
                    out[t] = {"missing": True}
                else:
                    pp = p.get("pageprops", {})
                    out[t] = {
                        "missing": False,
                        "title": p["title"],
                        "qid": pp.get("wikibase_item"),
                        "disambig": "disambiguation" in pp,
                    }
            time.sleep(0.05)
            return out

        done = 0
        with ThreadPoolExecutor(max_workers=HEWIKI_WORKERS) as ex:
            futs = [ex.submit(worker, ch) for ch in chunks]
            for fut in as_completed(futs):
                res = fut.result()
                with cache.lock:
                    cache.data["hewiki_titles"].update(res)
                done += 1
                if done % 40 == 0 or done == len(chunks):
                    cache.save()
                    print(f"    hewiki titles: {done}/{len(chunks)} batches", flush=True)
    return cache.data["hewiki_titles"]


def fetch_sparql_labels_batch(
    labels: list[str],
    cache: PersistentCache,
) -> dict[str, list[dict[str, Any]]]:
    """Query Wikidata SPARQL for human QIDs matching Hebrew labels or altLabels."""
    missing = [lbl for lbl in dict.fromkeys(labels) if lbl not in cache.data["sparql_labels"]]
    if not missing:
        return cache.data["sparql_labels"]
    print(f"  [wikidata sparql] querying {len(missing)} uncached labels...", flush=True)
    session = make_session()
    chunks = [missing[i:i + 150] for i in range(0, len(missing), 150)]
    for idx, chunk in enumerate(chunks, 1):
        escaped = []
        for lbl in chunk:
            esc_lbl = lbl.replace("\\", "\\\\").replace('"', '\\"')
            escaped.append(f'"{esc_lbl}"@he')
        values = " ".join(escaped)
        query = f"""
SELECT DISTINCT ?lbl ?item ?sitelinks ?dob ?dod WHERE {{
  VALUES ?lbl {{ {values} }}
  {{ ?item rdfs:label ?lbl }} UNION {{ ?item skos:altLabel ?lbl }}
  ?item wdt:P31 wd:Q5 .
  OPTIONAL {{ ?item wikibase:sitelinks ?sitelinks }}
  OPTIONAL {{ ?item wdt:P569 ?dob }}
  OPTIONAL {{ ?item wdt:P570 ?dod }}
}}
"""
        batch_res: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in chunk}
        seen_pair: set[tuple[str, str]] = set()
        try:
            j = request_json_with_retry(
                session,
                "POST",
                WIKIDATA_SPARQL,
                data={"query": query},
                headers={"Accept": "application/sparql-results+json"},
                timeout=60,
                max_retries=4,
            )
            for b in j.get("results", {}).get("bindings", []):
                lbl_val = b["lbl"]["value"]
                qid = b["item"]["value"].rsplit("/", 1)[-1]
                if (lbl_val, qid) in seen_pair:
                    continue
                seen_pair.add((lbl_val, qid))
                dob_str = b.get("dob", {}).get("value", "")
                dod_str = b.get("dod", {}).get("value", "")
                sl = int(b["sitelinks"]["value"]) if "sitelinks" in b else 0
                batch_res.setdefault(lbl_val, []).append({
                    "qid": qid,
                    "sitelinks": sl,
                    "dob_year": _parse_wikidata_time_str(dob_str) if dob_str else None,
                    "has_dod": bool(dod_str),
                })
        except Exception as exc:  # noqa: BLE001
            print(f"    [warn] SPARQL batch {idx}/{len(chunks)} error: {exc}", flush=True)
            continue
        with cache.lock:
            cache.data["sparql_labels"].update(batch_res)
        if idx % 10 == 0 or idx == len(chunks):
            cache.save()
            print(f"    sparql labels: {idx}/{len(chunks)} batches", flush=True)
        time.sleep(0.4)
    return cache.data["sparql_labels"]


def fetch_hewiki_search(
    queries: list[str],
    cache: PersistentCache,
) -> dict[str, list[str]]:
    """Run Hebrew Wikipedia search (srlimit=5) for unmatched 2+w names."""
    missing = [q for q in dict.fromkeys(queries) if q not in cache.data["hewiki_search"]]
    if not missing:
        return cache.data["hewiki_search"]
    print(f"  [hewiki search] querying {len(missing)} uncached queries...", flush=True)
    local = threading.local()

    def worker(q_str: str) -> tuple[str, list[str]]:
        if not hasattr(local, "session"):
            local.session = make_session()
        data = request_json_with_retry(
            local.session,
            "GET",
            HEWIKI_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": q_str,
                "srlimit": 5,
                "srnamespace": 0,
                "format": "json",
            },
            timeout=20,
        )
        hits = [h["title"] for h in data.get("query", {}).get("search", [])]
        time.sleep(0.04)
        return q_str, hits

    done = 0
    with ThreadPoolExecutor(max_workers=HEWIKI_WORKERS) as ex:
        futs = [ex.submit(worker, q) for q in missing]
        for fut in as_completed(futs):
            q_str, hits = fut.result()
            with cache.lock:
                cache.data["hewiki_search"][q_str] = hits
            done += 1
            if done % 200 == 0 or done == len(missing):
                cache.save()
                print(f"    hewiki search: {done}/{len(missing)}", flush=True)
    return cache.data["hewiki_search"]


def fetch_wikidata_entities(
    qids: list[str],
    cache: PersistentCache,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch Wikidata entity claims/labels/descriptions/sitelinks (50 QIDs/req)."""
    missing = [q for q in dict.fromkeys(qids) if q and q not in cache.data["wikidata_entities"]]
    if not missing:
        return cache.data["wikidata_entities"]
    print(f"  [wikidata entities] fetching {len(missing)} uncached QIDs...", flush=True)
    chunks = [missing[i:i + 50] for i in range(0, len(missing), 50)]
    local = threading.local()

    def worker(chunk: list[str]) -> dict[str, dict[str, Any]]:
        if not hasattr(local, "session"):
            local.session = make_session()
        j = request_json_with_retry(
            local.session,
            "GET",
            WIKIDATA_API,
            params={
                "action": "wbgetentities",
                "ids": "|".join(chunk),
                "props": "claims|labels|descriptions|sitelinks",
                "languages": "he|en",
                "sitefilter": "hewiki|enwiki|arwiki",
                "format": "json",
            },
            timeout=30,
        )
        ents = j.get("entities", {})
        out: dict[str, dict[str, Any]] = {}
        for qid in chunk:
            e = ents.get(qid)
            if not e or "missing" in e:
                out[qid] = {"missing": True}
                continue
            claims = e.get("claims", {})
            p31_ids = [
                c["mainsnak"]["datavalue"]["value"]["id"]
                for c in claims.get("P31", [])
                if c.get("rank") != "deprecated"
                and c.get("mainsnak", {}).get("snaktype") == "value"
                and isinstance(c["mainsnak"]["datavalue"].get("value"), dict)
            ]
            p21_ids = [
                c["mainsnak"]["datavalue"]["value"]["id"]
                for c in claims.get("P21", [])
                if c.get("rank") != "deprecated"
                and c.get("mainsnak", {}).get("snaktype") == "value"
                and isinstance(c["mainsnak"]["datavalue"].get("value"), dict)
            ]
            gender = "unknown"
            if "Q6581072" in p21_ids:
                gender = "female"
            elif "Q6581097" in p21_ids:
                gender = "male"
            sl = e.get("sitelinks", {})
            out[qid] = {
                "missing": False,
                "qid": qid,
                "p31": p31_ids,
                "birth": parse_wikidata_time_claims(claims.get("P569")),
                "death": parse_wikidata_time_claims(claims.get("P570")),
                "floruit": parse_wikidata_time_claims(claims.get("P1317")),
                "gender": gender,
                "label_he": e.get("labels", {}).get("he", {}).get("value", ""),
                "label_en": e.get("labels", {}).get("en", {}).get("value", ""),
                "desc_he": e.get("descriptions", {}).get("he", {}).get("value", ""),
                "hewiki_title": sl.get("hewiki", {}).get("title", ""),
                "enwiki_title": sl.get("enwiki", {}).get("title", ""),
                "arwiki_title": sl.get("arwiki", {}).get("title", ""),
            }
        time.sleep(0.08)
        return out

    done = 0
    with ThreadPoolExecutor(max_workers=WIKIDATA_WORKERS) as ex:
        futs = [ex.submit(worker, ch) for ch in chunks]
        for fut in as_completed(futs):
            res = fut.result()
            with cache.lock:
                cache.data["wikidata_entities"].update(res)
            done += 1
            if done % 20 == 0 or done == len(chunks):
                cache.save()
                print(f"    wikidata entities: {done}/{len(chunks)} batches", flush=True)
    return cache.data["wikidata_entities"]


def fetch_hewiki_pages_with_continuation(
    titles: list[str],
    cache: PersistentCache,
) -> dict[str, dict[str, Any]]:
    """Fetch categories + lead extracts in chunks of 20 (exlimit max) with FULL continuation."""
    missing = [t for t in dict.fromkeys(titles) if t and t not in cache.data["hewiki_pages"]]
    if not missing:
        return cache.data["hewiki_pages"]
    print(f"  [hewiki pages] fetching categories+extracts for {len(missing)} uncached pages...", flush=True)
    chunks = [missing[i:i + 20] for i in range(0, len(missing), 20)]
    local = threading.local()

    def worker(chunk: list[str]) -> dict[str, dict[str, Any]]:
        if not hasattr(local, "session"):
            local.session = make_session()
        params: dict[str, Any] = {
            "action": "query",
            "titles": "|".join(chunk),
            "redirects": 1,
            "prop": "categories|extracts",
            "cllimit": "max",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 2,
            "exlimit": "max",
            "format": "json",
        }
        pages_acc: dict[str, dict[str, Any]] = {}
        norms: dict[str, str] = {}
        redirs: dict[str, str] = {}
        for _ in range(15):
            data = request_json_with_retry(local.session, "GET", HEWIKI_API, params=params, timeout=30)
            q = data.get("query", {})
            for x in q.get("normalized", []):
                norms[x["from"]] = x["to"]
            for x in q.get("redirects", []):
                redirs[x["from"]] = x["to"]
            for pid, p in q.get("pages", {}).items():
                title = p.get("title", "")
                if pid not in pages_acc:
                    pages_acc[pid] = {
                        "missing": "missing" in p,
                        "title": title,
                        "categories": [],
                        "extract": "",
                    }
                if "categories" in p:
                    pages_acc[pid]["categories"].extend(c["title"] for c in p["categories"])
                if p.get("extract") and not pages_acc[pid]["extract"]:
                    pages_acc[pid]["extract"] = p["extract"]
            cont = data.get("continue")
            if cont:
                params.update(cont)
            else:
                break

        by_title = {v["title"]: v for v in pages_acc.values()}
        out: dict[str, dict[str, Any]] = {}
        for t in chunk:
            cur = norms.get(t, t)
            seen: set[str] = set()
            while cur in redirs and cur not in seen:
                seen.add(cur)
                cur = redirs[cur]
            p = by_title.get(cur)
            if not p or p["missing"]:
                out[t] = {"missing": True}
                continue
            cats = sorted(set(p["categories"]))
            extract = p["extract"]
            b_cat, b_cat_prec, b_cat_approx = parse_hewiki_birth_cat(cats)
            d_cat = parse_hewiki_death_cat(cats)
            b_ext, d_ext = parse_hewiki_extract_dates(extract)
            has_death_ev = (
                d_cat is not None
                or d_ext is not None
                or any(
                    DEATH_EVIDENCE_CAT_RE.search(c) and not NON_PERSONAL_DEATH_CAT_RE.search(c)
                    for c in cats
                )
                or bool(DEATH_EVIDENCE_EXTRACT_RE.search(extract[:320]))
            )
            is_person_cat = any(PERSON_CAT_RE.search(c) for c in cats)
            has_fem = any(FEMALE_CAT_RE.search(c) for c in cats)
            has_male = any(MALE_CAT_RE.search(c) for c in cats)
            if has_fem and not has_male:
                wiki_gender = "female"
            elif has_male and not has_fem:
                wiki_gender = "male"
            elif has_fem:
                wiki_gender = "female"
            else:
                wiki_gender = "unknown"
            out[t] = {
                "missing": False,
                "title": p["title"],
                "birth_cat": b_cat,
                "birth_cat_prec": b_cat_prec,
                "birth_cat_approx": b_cat_approx,
                "death_cat": d_cat,
                "birth_ext": b_ext,
                "death_ext": d_ext,
                "has_death_evidence": has_death_ev,
                "is_person_cat": is_person_cat,
                "wiki_gender": wiki_gender,
                "extract_snippet": extract[:220],
            }
        time.sleep(0.06)
        return out

    done = 0
    with ThreadPoolExecutor(max_workers=HEWIKI_WORKERS) as ex:
        futs = [ex.submit(worker, ch) for ch in chunks]
        for fut in as_completed(futs):
            res = fut.result()
            with cache.lock:
                cache.data["hewiki_pages"].update(res)
            done += 1
            if done % 25 == 0 or done == len(chunks):
                cache.save()
                print(f"    hewiki pages: {done}/{len(chunks)} batches", flush=True)
    return cache.data["hewiki_pages"]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def build_mazal_indices() -> tuple[dict[str, list[str]], dict[str, list[dict[str, Any]]], dict[str, str]]:
    rev_aliases: dict[str, list[str]] = defaultdict(list)
    if ALIASES_JSON.exists():
        aliases = json.loads(ALIASES_JSON.read_text(encoding="utf-8"))
        for k, v in aliases.items():
            if not k.startswith("_"):
                rev_aliases[str(v)].append(str(k))
    wd_map: dict[str, list[dict[str, Any]]] = {}
    qid_to_marc_d: dict[str, str] = {}
    if MAZAL_CACHE_JSON.exists():
        mc = json.loads(MAZAL_CACHE_JSON.read_text(encoding="utf-8"))
        wd_map = mc.get("wikidata", {})
        for rec in mc.get("marc", {}).values():
            if not rec or not rec.get("wikidata"):
                continue
            q = rec["wikidata"]
            for h in rec.get("h100", []) + rec.get("h400", []):
                d = (h.get("d") or "").strip()
                if d and q not in qid_to_marc_d:
                    qid_to_marc_d[q] = d
    return rev_aliases, wd_map, qid_to_marc_d


def pick_unambiguous_qid(cands: list[dict[str, Any]], *, require_deceased_tiebreak: bool = False) -> str | None:
    if not cands:
        return None
    by_qid: dict[str, dict[str, Any]] = {}
    for c in cands:
        q = c.get("qid")
        if not q:
            continue
        prev = by_qid.get(q)
        if prev is None or c.get("sitelinks", 0) > prev.get("sitelinks", 0):
            by_qid[q] = c
    items = list(by_qid.values())
    if len(items) == 1:
        return items[0]["qid"]
    if require_deceased_tiebreak:
        dec = [
            x for x in items
            if x.get("has_dod") or (x.get("dob_year") is not None and x["dob_year"] < 1940)
        ]
        if len(dec) == 1:
            return dec[0]["qid"]
        if dec:
            items = dec
    items.sort(key=lambda x: x.get("sitelinks", 0), reverse=True)
    top = items[0].get("sitelinks", 0)
    second = items[1].get("sitelinks", 0)
    if require_deceased_tiebreak:
        if top >= 3 and top >= 2 * max(second, 1):
            return items[0]["qid"]
        return None
    if top >= 2 * max(second, 1):
        return items[0]["qid"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich person-named streets with birth/death years.")
    parser.add_argument("--skip-mazal", action="store_true", help="Skip NLI MAZAL enrichment stage.")
    parser.add_argument(
        "--nli-api-key-file",
        type=Path,
        default=None,
        help="Path to file containing NLI Open Library API key (never logged or saved).",
    )
    args = parser.parse_args()

    print("Loading repository datasets...", flush=True)
    streets_raw = json.loads(STREETS_JSON.read_text(encoding="utf-8"))
    data_raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    cat_order = streets_raw["cat_order"]
    loc_rows = streets_raw["loc"]
    rev_aliases, mazal_wd, qid_to_marc_d = build_mazal_indices()

    # Optional OSM length & area aggregation per norm_name
    osm_by_name: dict[str, tuple[float, float]] = {}
    if STREET_WIDTHS_CSV.exists():
        sw = pd.read_csv(STREET_WIDTHS_CSV, usecols=["norm_name", "length_m", "area_m2"])
        grp = sw.groupby("norm_name", as_index=False)[["length_m", "area_m2"]].sum()
        osm_by_name = {
            r["norm_name"]: (float(r["length_m"]) / 1000.0, float(r["area_m2"]) / 1000.0)
            for _, r in grp.iterrows()
        }

    # Build candidate list: all persons + tradition streets
    records: list[dict[str, Any]] = []
    for idx, (norm, variants, occ) in enumerate(streets_raw["st"]):
        cat = cat_order[streets_raw["st_cat"][idx]]
        if cat not in ("persons", "tradition"):
            continue
        loc_indices = sorted({x[0] if isinstance(x, list) else x for x in occ})
        records.append({
            "norm_name": norm,
            "category": cat,
            "cat_conf": int(streets_raw["st_conf"][idx]),
            "n_places": len(loc_indices),
            "loc_indices": loc_indices,
            "variants": list(variants),
            "total_osm_km": round(osm_by_name.get(norm, (0.0, 0.0))[0], 3),
            "total_osm_dunam": round(osm_by_name.get(norm, (0.0, 0.0))[1], 2),
            "status": "pending",
            "match_stage": None,
            "qid": None,
            "hewiki_title": None,
            "enwiki_title": "",
            "arwiki_title": "",
        })

    print(
        f"Total candidate streets: {len(records)} "
        f"(persons={sum(r['category']=='persons' for r in records)}, "
        f"tradition={sum(r['category']=='tradition' for r in records)})",
        flush=True,
    )

    cache = PersistentCache(CACHE_PATH)

    # ------------------------------------------------------------------
    # Stage 0: Pre-filter obvious non-individuals & ambiguous 1-word names
    # ------------------------------------------------------------------
    for rec in records:
        name = rec["norm_name"]
        if is_obvious_non_person(name):
            rec["status"] = "non_person"
            rec["match_stage"] = "stage0_prefilter"
        elif (
            name not in CURATED_STREET_PERSONS
            and name not in CURATED_STREET_QIDS
            and len(name.split()) == 1
            and name in AMBIGUOUS_SINGLE_WORDS
        ):
            rec["status"] = "ambiguous_single_word"
            rec["match_stage"] = "stage0_ambiguous"
        elif name in CURATED_STREET_QIDS:
            rec["qid"] = CURATED_STREET_QIDS[name]
            rec["match_stage"] = "curated_wikidata_qid"
            rec["status"] = "candidate"

    print(
        f"Stage 0 done: non_person={sum(r['status']=='non_person' for r in records)}, "
        f"ambiguous_single_word={sum(r['status']=='ambiguous_single_word' for r in records)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: Curated surname map + Batched Hebrew Wikipedia title lookup
    # ------------------------------------------------------------------
    print("Stage 1: Hebrew Wikipedia direct title lookup...", flush=True)
    rec_cands: dict[int, list[str]] = {}
    all_titles: list[str] = []
    for i, rec in enumerate(records):
        if rec["status"] != "pending":
            continue
        cands = generate_title_candidates(rec["norm_name"], rec["category"], rec["variants"])
        rec_cands[i] = cands
        all_titles.extend(cands)

    title_results = fetch_hewiki_title_batch(all_titles, cache)
    s1_hits = 0
    for i, rec in enumerate(records):
        if rec["status"] != "pending":
            continue
        name = rec["norm_name"]
        is_1w = len(name.split()) == 1
        is_curated = name in CURATED_STREET_PERSONS
        for cand in rec_cands[i]:
            res = title_results.get(cand)
            if not res or res.get("missing") or res.get("disambig"):
                continue
            rtitle = res["title"]
            # 1-word non-curated guard: street token must appear in resolved title
            if is_1w and not is_curated:
                t_tokens = _tokenize_name(rtitle)
                if not any(_token_matches(name, tt) for tt in t_tokens):
                    continue
            rec["hewiki_title"] = rtitle
            rec["qid"] = res.get("qid")
            rec["match_stage"] = "curated_hewiki" if is_curated else "stage1_hewiki_title"
            rec["status"] = "candidate"
            s1_hits += 1
            break
    print(f"  Stage 1 matched: {s1_hits}", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Reuse .cache/mazal_cache.json
    # ------------------------------------------------------------------
    print("Stage 2: Reusing mazal_cache.json...", flush=True)
    s2_hits = 0
    for rec in records:
        if rec["status"] != "pending":
            continue
        name = rec["norm_name"]
        keys = [name, norm_wiki_quotes(name), strip_titles(name)]
        parts = strip_titles(name).split()
        if len(parts) == 2:
            keys.append(f"{parts[1]} {parts[0]}")
        keys.extend(rev_aliases.get(name, []))
        for v in rec["variants"][:4]:
            keys.append(v)
        pool: list[dict[str, Any]] = []
        for k in dict.fromkeys(keys):
            if k in mazal_wd and mazal_wd[k]:
                pool.extend(mazal_wd[k])
        qid = pick_unambiguous_qid(pool, require_deceased_tiebreak=False)
        if qid:
            rec["qid"] = qid
            rec["match_stage"] = "stage2_mazal_cache"
            rec["status"] = "candidate"
            s2_hits += 1
    print(f"  Stage 2 matched: {s2_hits}", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: Wikidata SPARQL batch label/altLabel lookup (2+w pending)
    # ------------------------------------------------------------------
    print("Stage 3: Wikidata SPARQL label/altLabel lookup...", flush=True)
    rec_labels: dict[int, list[str]] = {}
    all_labels: list[str] = []
    for i, rec in enumerate(records):
        if rec["status"] != "pending":
            continue
        name = rec["norm_name"]
        if len(name.split()) < 2:
            continue
        lbls: list[str] = []
        for cand in (
            name,
            norm_wiki_quotes(name),
            strip_titles(name),
            re.sub(r"\s+", " ", PAREN_RE.sub(" ", name)).strip(),
        ):
            if cand and len(cand.split()) >= 2 and cand not in lbls:
                lbls.append(cand)
        parts = strip_titles(name).split()
        if len(parts) == 2:
            rev = f"{parts[1]} {parts[0]}"
            if rev not in lbls:
                lbls.append(rev)
        rec_labels[i] = lbls
        all_labels.extend(lbls)

    sparql_results = fetch_sparql_labels_batch(all_labels, cache)
    s3_hits = 0
    for i, rec in enumerate(records):
        if rec["status"] != "pending" or i not in rec_labels:
            continue
        pool: list[dict[str, Any]] = []
        for lbl in rec_labels[i]:
            pool.extend(sparql_results.get(lbl, []))
        qid = pick_unambiguous_qid(pool, require_deceased_tiebreak=True)
        if qid:
            rec["qid"] = qid
            rec["match_stage"] = "stage3_wikidata_sparql"
            rec["status"] = "candidate"
            s3_hits += 1
    print(f"  Stage 3 matched: {s3_hits}", flush=True)

    # ------------------------------------------------------------------
    # Stage 4: Guarded Hebrew Wikipedia search (all n_places>=2 + all pending 2+w persons)
    # ------------------------------------------------------------------
    print("Stage 4: Guarded Hebrew Wikipedia search...", flush=True)
    search_targets: list[tuple[int, str]] = []
    for i, rec in enumerate(records):
        if rec["status"] != "pending":
            continue
        name = rec["norm_name"]
        if len(name.split()) < 2:
            continue
        if rec["n_places"] >= 2 or rec["category"] == "persons":
            q = strip_titles(PAREN_RE.sub(" ", norm_wiki_quotes(name)))
            if len(q.split()) >= 2:
                search_targets.append((i, q))

    search_results = fetch_hewiki_search([q for _, q in search_targets], cache)
    matched_search_titles: list[str] = []
    search_pick: dict[int, str] = {}
    for i, q in search_targets:
        rec = records[i]
        for title in search_results.get(q, []):
            if tokens_match_title(rec["norm_name"], title):
                search_pick[i] = title
                matched_search_titles.append(title)
                break

    if matched_search_titles:
        resolved_search = fetch_hewiki_title_batch(matched_search_titles, cache)
    else:
        resolved_search = {}

    s4_hits = 0
    for i, title in search_pick.items():
        res = resolved_search.get(title)
        if not res or res.get("missing") or res.get("disambig"):
            continue
        rec = records[i]
        rec["hewiki_title"] = res["title"]
        rec["qid"] = res.get("qid")
        rec["match_stage"] = "stage4_hewiki_search"
        rec["status"] = "candidate"
        s4_hits += 1
    print(f"  Stage 4 matched: {s4_hits} (from {len(search_targets)} searched)", flush=True)

    # ------------------------------------------------------------------
    # Stage 5: Batch Wikidata entity fetch
    # ------------------------------------------------------------------
    print("Stage 5: Batch Wikidata entity fetch...", flush=True)
    all_qids = sorted({rec["qid"] for rec in records if rec["status"] == "candidate" and rec.get("qid")})
    wd_entities = fetch_wikidata_entities(all_qids, cache)

    # Backfill hewiki_title from Wikidata sitelinks where missing
    for rec in records:
        if rec["status"] != "candidate":
            continue
        q = rec.get("qid")
        ent = wd_entities.get(q, {}) if q else {}
        if ent and not ent.get("missing"):
            if not rec.get("hewiki_title") and ent.get("hewiki_title"):
                rec["hewiki_title"] = ent["hewiki_title"]
            rec["enwiki_title"] = ent.get("enwiki_title", "")
            rec["arwiki_title"] = ent.get("arwiki_title", "")

    # ------------------------------------------------------------------
    # Stage 6: Hebrew Wikipedia categories & lead extracts (continuation-safe)
    # ------------------------------------------------------------------
    print("Stage 6: Hebrew Wikipedia categories & extracts...", flush=True)
    all_wiki_titles = sorted({
        rec["hewiki_title"] for rec in records
        if rec["status"] == "candidate" and rec.get("hewiki_title")
    })
    wiki_pages = fetch_hewiki_pages_with_continuation(all_wiki_titles, cache)
    cache.save()

    # ------------------------------------------------------------------
    # Stage 7: Merge, Guards, Audit Lists, and Outputs
    # ------------------------------------------------------------------
    print("Stage 7: Merging dates, applying guards, computing summaries...", flush=True)
    rejected_living_homonyms: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []

    for rec in records:
        q = rec.get("qid")
        ent = wd_entities.get(q, {}) if (q and not wd_entities.get(q, {}).get("missing")) else {}
        wt = rec.get("hewiki_title")
        wp = wiki_pages.get(wt, {}) if (wt and not wiki_pages.get(wt, {}).get("missing")) else {}

        p31 = ent.get("p31", []) if ent else []
        desc_he = ent.get("desc_he", "") if ent else ""
        label_he = ent.get("label_he", "") if ent else ""

        wd_b = ent.get("birth", {}) if ent else {}
        wd_d = ent.get("death", {}) if ent else {}
        wd_fl = ent.get("floruit", {}) if ent else {}

        wd_birth_year = wd_b.get("year") if wd_b.get("precision") == "exact" else None
        wd_birth_approx = wd_b.get("year") if wd_b.get("precision") in ("decade", "century") else None
        wd_birth_prec = wd_b.get("precision")
        wd_death_year = wd_d.get("year") if wd_d.get("precision") == "exact" else None

        wiki_b_cat = wp.get("birth_cat") if wp else None
        wiki_b_ext = wp.get("birth_ext") if wp else None
        wiki_birth_year = wiki_b_cat if wiki_b_cat is not None else wiki_b_ext
        wiki_death_year = (wp.get("death_cat") if wp and wp.get("death_cat") is not None else (wp.get("death_ext") if wp else None))

        marc_b, marc_d = parse_marc_date(qid_to_marc_d.get(q, "")) if q else (None, None)

        has_death_ev = bool(
            wd_death_year is not None
            or (wp and wp.get("has_death_evidence"))
            or marc_d is not None
        )

        birth_year: int | None = None
        birth_year_approx: int | None = None
        birth_precision = "missing"
        birth_source = "missing"
        death_year: int | None = None

        status = rec["status"]
        if status == "candidate":
            is_human = False
            if p31:
                has_h = any(x in HUMAN_P31 for x in p31)
                has_rej = any(x in REJECT_P31 for x in p31)
                if has_h and not has_rej:
                    is_human = True
                elif has_h and not ("Q4167410" in p31 or "Q15632617" in p31):
                    # Allow Q5 with minor dual classification except disambig/fictional
                    is_human = True
                elif not has_h and wp and wp.get("is_person_cat") and not has_rej:
                    is_human = True
            elif wp and wp.get("is_person_cat"):
                is_human = True

            if not is_human:
                status = "rejected_non_human"
            else:
                # Resolve birth year by priority
                if wd_birth_year is not None:
                    birth_year = wd_birth_year
                    birth_precision = "exact"
                    if wiki_birth_year is not None:
                        if abs(wd_birth_year - wiki_birth_year) <= 3:
                            birth_source = "wikidata+hewiki"
                        else:
                            birth_source = "wikidata (hewiki_diff)"
                    else:
                        birth_source = "wikidata"
                elif wiki_b_cat is not None:
                    birth_year = wiki_b_cat
                    birth_precision = "exact"
                    birth_source = "hewiki_category"
                elif wiki_b_ext is not None:
                    birth_year = wiki_b_ext
                    birth_precision = "exact"
                    birth_source = "hewiki_extract"
                elif marc_b is not None:
                    birth_year = marc_b
                    birth_precision = "exact"
                    birth_source = "nli_mazal_marc"
                elif wd_birth_approx is not None:
                    birth_year_approx = wd_birth_approx
                    birth_precision = wd_birth_prec or "coarse"
                    birth_source = "wikidata_coarse"
                elif wp and wp.get("birth_cat_approx") is not None:
                    birth_year_approx = wp["birth_cat_approx"]
                    birth_precision = "century"
                    birth_source = "hewiki_century"

                # Resolve death year
                if wd_death_year is not None:
                    death_year = wd_death_year
                elif wiki_death_year is not None:
                    death_year = wiki_death_year
                elif marc_d is not None:
                    death_year = marc_d

                # Sanity bounds on exact birth year
                if birth_year is not None and not (-2500 <= birth_year <= 2020):
                    anomalies.append({
                        "norm_name": rec["norm_name"],
                        "reason": "birth_out_of_bounds",
                        "birth_year": birth_year,
                        "source": birth_source,
                    })
                    birth_year = None
                    birth_precision = "missing"
                    birth_source = "missing"

                is_biblical = (
                    ("Q20643955" in p31)
                    or (birth_year is not None and birth_year < 0)
                    or (birth_year_approx is not None and birth_year_approx < 0)
                )

                # Lifespan sanity check (non-biblical)
                if birth_year is not None and death_year is not None and not is_biblical:
                    span = death_year - birth_year
                    if span < 0 or span > 125:
                        anomalies.append({
                            "norm_name": rec["norm_name"],
                            "reason": "implausible_lifespan",
                            "birth_year": birth_year,
                            "death_year": death_year,
                            "birth_source": birth_source,
                            "qid": q,
                            "hewiki_title": wt,
                        })
                        if birth_source in ("hewiki_extract", "nli_mazal_marc"):
                            birth_year = None
                            birth_precision = "missing"
                            birth_source = "missing"
                        elif birth_source in ("wikidata", "wikidata+hewiki", "wikidata (hewiki_diff)", "hewiki_category"):
                            death_year = None

                # Reject non-curated Hamas/terror false matches from Stage 2/3/4
                if (
                    rec["match_stage"] in ("stage2_mazal_cache", "stage3_wikidata_sparql", "stage4_hewiki_search")
                    and desc_he
                    and TERROR_FALSE_MATCH_RE.search(desc_he)
                ):
                    status = "rejected_false_match"
                    birth_year = None
                    death_year = None
                    birth_year_approx = None
                    birth_precision = "missing"
                    birth_source = "missing"
                # Living-homonym guard (skip for verified living honorees)
                elif rec["norm_name"] not in CONFIRMED_LIVING_HONOREES and evaluate_living_homonym(
                    birth_year=birth_year,
                    has_death_evidence=has_death_ev,
                    raw_variants=rec["variants"],
                    desc_he=desc_he,
                ):
                    rejected_living_homonyms.append({
                        "norm_name": rec["norm_name"],
                        "category": rec["category"],
                        "n_places": rec["n_places"],
                        "birth_year": birth_year,
                        "qid": q,
                        "hewiki_title": wt,
                        "desc_he": desc_he,
                        "raw_variants": rec["variants"][:3],
                    })
                    status = "rejected_living_homonym"
                    birth_year = None
                    death_year = None
                    birth_year_approx = None
                    birth_precision = "missing"
                    birth_source = "missing"
                elif birth_year is not None:
                    status = "matched"
                elif birth_year_approx is not None:
                    status = "matched_approx"
                else:
                    status = "matched_no_birth"

        gender = "unknown"
        if status.startswith("matched"):
            if ent and ent.get("gender") in ("male", "female"):
                gender = ent["gender"]
            elif wp and wp.get("wiki_gender") in ("male", "female"):
                gender = wp["wiki_gender"]

        is_biblical_final = status.startswith("matched") and (
            ("Q20643955" in p31)
            or (birth_year is not None and birth_year < 0)
            or (birth_year_approx is not None and birth_year_approx < 0)
        )
        era = (
            compute_era_bucket(birth_year, is_biblical_final, birth_year_approx)
            if status in ("matched", "matched_approx")
            else "unknown"
        )
        floruit_year = wd_fl.get("year") if wd_fl else None

        is_living_final = int(
            status == "matched"
            and not has_death_ev
            and birth_year is not None
            and birth_year >= 1940
        )

        final_rows.append({
            "norm_name": rec["norm_name"],
            "category": rec["category"],
            "cat_conf": rec["cat_conf"],
            "n_places": rec["n_places"],
            "total_osm_km": rec["total_osm_km"],
            "total_osm_dunam": rec["total_osm_dunam"],
            "status": status,
            "match_stage": rec["match_stage"] or "unmatched",
            "qid": q or "",
            "hewiki_title": wt or "",
            "label_he": label_he,
            "desc_he": desc_he,
            "birth_year": birth_year if birth_year is not None else "",
            "birth_year_approx": birth_year_approx if birth_year_approx is not None else "",
            "birth_precision": birth_precision,
            "birth_source": birth_source,
            "wd_birth_year": wd_birth_year if wd_birth_year is not None else "",
            "wiki_birth_year": wiki_birth_year if wiki_birth_year is not None else "",
            "death_year": death_year if death_year is not None else "",
            "floruit_year": floruit_year if floruit_year is not None else "",
            "has_death_evidence": int(has_death_ev),
            "is_living": is_living_final,
            "gender": gender,
            "is_biblical": int(is_biblical_final),
            "era_bucket": era,
            "enwiki_title": rec["enwiki_title"],
            "arwiki_title": rec["arwiki_title"],
            "mazal_heading": "",
            "mazal_j9u": "",
        })

    if args.skip_mazal:
        mazal_summary: dict[str, Any] = {"skipped": True}
    else:
        print("Stage 8: Enriching missing rows via NLI MAZAL (מז״ל)...", flush=True)
        mazal_summary = enrich_rows_with_mazal(
            final_rows,
            mazal_cache_path=MAZAL_CACHE_JSON,
            cache_path=CACHE_DIR / "mazal_birth_cache.json",
            nli_api_key_file=args.nli_api_key_file,
        )
        print(
            f"  MAZAL total newly matched: {mazal_summary['newly_matched_unique']} "
            f"({mazal_summary['newly_matched_occurrences']} occ) | "
            f"by_channel={mazal_summary['by_channel']}",
            flush=True,
        )

    df = pd.DataFrame(final_rows)
    df = df.sort_values(["n_places", "norm_name"], ascending=[False, True]).reset_index(drop=True)
    OUT_PERSONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PERSONS_CSV, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT_PERSONS_CSV} ({len(df)} rows)", flush=True)

    # ------------------------------------------------------------------
    # City-level aggregation across ranked localities in data.json
    # ------------------------------------------------------------------
    lookup = {
        r["norm_name"]: r
        for r in df.to_dict("records")
    }
    loc_code_to_idx = {int(lr[0]): i for i, lr in enumerate(loc_rows)}
    loc_idx_to_streets: dict[int, list[str]] = defaultdict(list)
    for rec in records:
        for li in rec["loc_indices"]:
            loc_idx_to_streets[li].append(rec["norm_name"])

    city_rows: list[dict[str, Any]] = []
    for c in data_raw:
        code = int(c["code"])
        li = loc_code_to_idx.get(code)
        names = loc_idx_to_streets.get(li, []) if li is not None else []
        matched_recs = [
            lookup[n] for n in names
            if lookup[n]["status"] == "matched" and lookup[n]["birth_year"] != ""
        ]
        birth_vals = [int(r["birth_year"]) for r in matched_recs]
        p_vals = [int(r["birth_year"]) for r in matched_recs if r["category"] == "persons"]
        t_vals = [int(r["birth_year"]) for r in matched_recs if r["category"] == "tradition"]
        n_ps = len(names)
        n_mb = len(birth_vals)
        gendered = [r for r in matched_recs if r["gender"] in ("male", "female")]
        n_fem = sum(1 for r in gendered if r["gender"] == "female")

        city_rows.append({
            "code": code,
            "name": c["name"],
            "sector": c["sector"],
            "district": c["district"],
            "founded": c.get("founded"),
            "population": c.get("population"),
            "n_person_streets": n_ps,
            "n_matched_birth": n_mb,
            "match_rate_pct": round(100.0 * n_mb / n_ps, 1) if n_ps else np.nan,
            "median_birth_year": round(float(np.median(birth_vals)), 1) if n_mb else np.nan,
            "mean_birth_year": round(float(np.mean(birth_vals)), 1) if n_mb else np.nan,
            "q25_birth_year": round(float(np.percentile(birth_vals, 25)), 1) if n_mb else np.nan,
            "q75_birth_year": round(float(np.percentile(birth_vals, 75)), 1) if n_mb else np.nan,
            "median_persons_only": round(float(np.median(p_vals)), 1) if p_vals else np.nan,
            "median_tradition_only": round(float(np.median(t_vals)), 1) if t_vals else np.nan,
            "pct_pre_1800": round(100.0 * sum(y < 1800 for y in birth_vals) / n_mb, 1) if n_mb else np.nan,
            "pct_1800_1899": round(100.0 * sum(1800 <= y < 1900 for y in birth_vals) / n_mb, 1) if n_mb else np.nan,
            "pct_1900_plus": round(100.0 * sum(y >= 1900 for y in birth_vals) / n_mb, 1) if n_mb else np.nan,
            "pct_female": round(100.0 * n_fem / len(gendered), 1) if gendered else np.nan,
        })

    city_df = pd.DataFrame(city_rows)
    ANA_DIR.mkdir(parents=True, exist_ok=True)
    city_df.to_csv(OUT_CITY_CSV, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT_CITY_CSV} ({len(city_df)} rows)", flush=True)

    # ------------------------------------------------------------------
    # Summary JSON
    # ------------------------------------------------------------------
    def coverage_stats(sub: pd.DataFrame) -> dict[str, Any]:
        tot_u = len(sub)
        tot_o = int(sub["n_places"].sum())
        tot_km = float(sub["total_osm_km"].sum())
        m = sub[sub["status"] == "matched"]
        m_u = len(m)
        m_o = int(m["n_places"].sum())
        m_km = float(m["total_osm_km"].sum())
        ma = sub[sub["status"].isin(("matched", "matched_approx"))]
        years = pd.to_numeric(m["birth_year"], errors="coerce").dropna()
        return {
            "total_unique": tot_u,
            "matched_exact_unique": m_u,
            "matched_exact_pct": round(100.0 * m_u / tot_u, 1) if tot_u else 0.0,
            "matched_incl_approx_unique": len(ma),
            "total_occurrences": tot_o,
            "matched_exact_occurrences": m_o,
            "matched_exact_occ_pct": round(100.0 * m_o / tot_o, 1) if tot_o else 0.0,
            "total_osm_km": round(tot_km, 1),
            "matched_osm_km": round(m_km, 1),
            "matched_osm_km_pct": round(100.0 * m_km / tot_km, 1) if tot_km else 0.0,
            "median_birth_year": round(float(years.median()), 1) if len(years) else None,
            "mean_birth_year": round(float(years.mean()), 1) if len(years) else None,
            "q25_birth_year": round(float(years.quantile(0.25)), 1) if len(years) else None,
            "q75_birth_year": round(float(years.quantile(0.75)), 1) if len(years) else None,
        }

    m_df = df[df["status"] == "matched"].copy()
    m_df["by"] = pd.to_numeric(m_df["birth_year"], errors="coerce").astype(int)

    # Decade histogram 1800-1999
    decade_hist = []
    for dec in range(1800, 2000, 10):
        sub = m_df[(m_df["by"] >= dec) & (m_df["by"] < dec + 10)]
        sub_p = sub[sub["category"] == "persons"]
        sub_t = sub[sub["category"] == "tradition"]
        examples = (
            sub.sort_values("n_places", ascending=False)
            .head(3)[["norm_name", "by", "n_places", "category"]]
            .to_dict("records")
        )
        decade_hist.append({
            "decade": dec,
            "label": f"{dec}–{dec+9}",
            "unique_total": int(len(sub)),
            "unique_persons": int(len(sub_p)),
            "unique_tradition": int(len(sub_t)),
            "occ_total": int(sub["n_places"].sum()),
            "occ_persons": int(sub_p["n_places"].sum()),
            "occ_tradition": int(sub_t["n_places"].sum()),
            "examples": [
                {"name": e["norm_name"], "year": int(e["by"]), "n_places": int(e["n_places"]), "category": e["category"]}
                for e in examples
            ],
        })

    # Era breakdown (exact + approx)
    ma_df = df[df["status"].isin(("matched", "matched_approx"))].copy()
    era_breakdown = []
    for era in ERA_ORDER:
        sub = ma_df[ma_df["era_bucket"] == era]
        sub_p = sub[sub["category"] == "persons"]
        sub_t = sub[sub["category"] == "tradition"]
        era_breakdown.append({
            "era": era,
            "unique_total": int(len(sub)),
            "unique_persons": int(len(sub_p)),
            "unique_tradition": int(len(sub_t)),
            "occ_total": int(sub["n_places"].sum()),
            "occ_persons": int(sub_p["n_places"].sum()),
            "occ_tradition": int(sub_t["n_places"].sum()),
        })

    # Gender comparison
    gender_stats = {}
    for g in ("female", "male", "unknown"):
        sub = m_df[m_df["gender"] == g]
        ys = sub["by"]
        gender_stats[g] = {
            "unique": int(len(sub)),
            "occ": int(sub["n_places"].sum()),
            "median_birth_year": round(float(ys.median()), 1) if len(ys) else None,
            "q25": round(float(ys.quantile(0.25)), 1) if len(ys) else None,
            "q75": round(float(ys.quantile(0.75)), 1) if len(ys) else None,
            "pct_1900_plus": round(100.0 * (ys >= 1900).mean(), 1) if len(ys) else None,
            "pct_pre_1800": round(100.0 * (ys < 1800).mean(), 1) if len(ys) else None,
        }

    # Sector comparison (from city_df weighted by occurrences in ranked localities)
    ranked_city_by_idx = {
        loc_code_to_idx[int(c["code"])]: c["sector"]
        for c in data_raw
        if int(c["code"]) in loc_code_to_idx
    }
    sector_years: dict[str, list[int]] = defaultdict(list)
    sector_cats: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        row = lookup[rec["norm_name"]]
        if row["status"] != "matched" or row["birth_year"] == "":
            continue
        by = int(row["birth_year"])
        for li in rec["loc_indices"]:
            sec = ranked_city_by_idx.get(li)
            if sec:
                sector_years[sec].append(by)
                sector_cats[sec][row["category"]] += 1

    sector_stats = {}
    for sec in ("יהודי", "מעורב", "ערבי"):
        ys = sector_years.get(sec, [])
        if not ys:
            continue
        arr = np.array(ys)
        sector_stats[sec] = {
            "occ_matched": int(len(arr)),
            "occ_persons": int(sector_cats[sec]["persons"]),
            "occ_tradition": int(sector_cats[sec]["tradition"]),
            "median_birth_year": round(float(np.median(arr)), 1),
            "mean_birth_year": round(float(np.mean(arr)), 1),
            "q25": round(float(np.percentile(arr, 25)), 1),
            "q75": round(float(np.percentile(arr, 75)), 1),
            "pct_pre_1500": round(100.0 * float((arr < 1500).mean()), 1),
            "pct_1500_1799": round(100.0 * float(((arr >= 1500) & (arr < 1800)).mean()), 1),
            "pct_1800_1899": round(100.0 * float(((arr >= 1800) & (arr < 1900)).mean()), 1),
            "pct_1900_plus": round(100.0 * float((arr >= 1900).mean()), 1),
        }

    # Cities oldest & youngest (>= 20 matched person-streets)
    elig_cities = city_df[city_df["n_matched_birth"] >= 20].dropna(subset=["median_birth_year"])
    oldest_cities = elig_cities.sort_values("median_birth_year", ascending=True).head(15).to_dict("records")
    youngest_cities = elig_cities.sort_values("median_birth_year", ascending=False).head(15).to_dict("records")

    # Source breakdown & Wikidata vs Wikipedia agreement
    src_counts = {str(k): int(v) for k, v in m_df["birth_source"].value_counts().items()}
    both = m_df[
        (m_df["wd_birth_year"] != "") & (m_df["wiki_birth_year"] != "")
    ].copy()
    if len(both):
        diff = (
            pd.to_numeric(both["wd_birth_year"]) - pd.to_numeric(both["wiki_birth_year"])
        ).abs()
        agree_exact = int((diff == 0).sum())
        agree_3 = int((diff <= 3).sum())
        agreement = {
            "both_present": int(len(both)),
            "agree_exact": agree_exact,
            "agree_exact_pct": round(100.0 * agree_exact / len(both), 1),
            "agree_within_3y": agree_3,
            "agree_within_3y_pct": round(100.0 * agree_3 / len(both), 1),
            "differ_gt_3y": int((diff > 3).sum()),
        }
    else:
        agreement = {"both_present": 0}

    non_bib = m_df[(m_df["is_biblical"] == 0) & (m_df["by"] > 0)]
    oldest_non_bib = (
        non_bib.sort_values(["by", "n_places"], ascending=[True, False])
        .head(15)[["norm_name", "category", "by", "death_year", "n_places", "hewiki_title", "birth_source"]]
        .to_dict("records")
    )
    youngest_matched = (
        m_df.sort_values(["by", "n_places"], ascending=[False, False])
        .head(20)[["norm_name", "category", "by", "death_year", "n_places", "hewiki_title", "desc_he", "birth_source"]]
        .to_dict("records")
    )

    unmatched_top = (
        df[~df["status"].isin(("matched", "matched_approx", "non_person"))]
        .sort_values(["n_places", "norm_name"], ascending=[False, True])
        .head(30)[["norm_name", "category", "n_places", "status", "qid", "hewiki_title"]]
        .to_dict("records")
    )

    # Clean NaN for valid JSON
    def clean_json(obj: Any) -> Any:
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_json(x) for x in obj]
        return obj

    summary = clean_json({
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "n_total_candidates": int(len(df)),
        "status_counts": {str(k): int(v) for k, v in df["status"].value_counts().items()},
        "match_stage_counts": {str(k): int(v) for k, v in df["match_stage"].value_counts().items()},
        "coverage": {
            "combined": coverage_stats(df),
            "persons": coverage_stats(df[df["category"] == "persons"]),
            "tradition": coverage_stats(df[df["category"] == "tradition"]),
        },
        "source_counts": src_counts,
        "wikidata_hewiki_agreement": agreement,
        "mazal_enrichment": mazal_summary,
        "decade_histogram_1800_1999": decade_hist,
        "era_breakdown": era_breakdown,
        "gender_comparison": gender_stats,
        "sector_comparison": sector_stats,
        "oldest_cities_min20": oldest_cities,
        "youngest_cities_min20": youngest_cities,
        "oldest_non_biblical": oldest_non_bib,
        "youngest_matched": youngest_matched,
        "rejected_living_homonyms": sorted(
            rejected_living_homonyms, key=lambda x: (-x["n_places"], x["norm_name"])
        ),
        "anomalies": anomalies,
        "top_unmatched": unmatched_top,
    })

    OUT_SUMMARY_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_SUMMARY_JSON}", flush=True)

    # Print quick headline digest
    cov = summary["coverage"]
    print("\n=== COVERAGE DIGEST ===")
    for k in ("combined", "persons", "tradition"):
        c = cov[k]
        print(
            f"  {k:10s}: {c['matched_exact_unique']}/{c['total_unique']} unique "
            f"({c['matched_exact_pct']}%), {c['matched_exact_occurrences']}/{c['total_occurrences']} occ "
            f"({c['matched_exact_occ_pct']}%), median={c['median_birth_year']}"
        )
    print("  status_counts:", summary["status_counts"])
    print("  rejected_living_homonyms:", len(summary["rejected_living_homonyms"]))
    print("  anomalies:", len(summary["anomalies"]))


if __name__ == "__main__":
    main()
