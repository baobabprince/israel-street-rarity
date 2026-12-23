#!/usr/bin/env python3
"""Arabic-transliteration lookup for person-named streets (issue #17).

Street names of Arabic origin are stored in Hebrew transliteration
(e.g. עומר בן אלח׳טאב), so Hebrew-Wikipedia/Wikidata label search misses
them. This stage converts the Hebrew form back to candidate Arabic forms
(عمر بن الخطاب) with systematic spelling variants, then searches Arabic
Wikidata labels/aliases and arwiki titles.

Conservative by design: a wrong match is worse than no match. A candidate
is accepted only if it is a human (P31=Q5), the Arabic label/title matches
a generated variant exactly (or contains it token-wise), and it beats the
runner-up by a margin.

Reads data/person_birth_years.csv, writes data/arabic_translit_matches.csv
(proposals only; does not modify person_birth_years.csv). With
--benchmark it also writes data/arabic_benchmark.csv and reports
precision/recall on ~200 labelled names.

MAZAL (מז"ל, NLI authority file) is a third source, per Rotem's request:
  - local alias map data/mazal_aliases.json (variant -> preferred Hebrew
    form); if the preferred form is already matched, propose that match;
  - Alma SRU phrase search (nli.alma.exlibrisgroup.com) with strict
    Hebrew/Arabic heading verification from mazal_birth_lookup;
  - IIIF MARC authority validation for proposed QID matches that carry
    Wikidata P8189 (NLI authority ID): heading + dates cross-check.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE_PATH = ROOT / ".cache" / "arabic_translit_cache.json"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
ARWIKI_API = "https://ar.wikipedia.org/w/api.php"
UA = {"User-Agent": "israel-street-rarity/1.0 (https://github.com/baobabprince/israel-street-rarity; research)"}

# NB: בן must be here, not just אבן — בלאל בן רבאח, אוסאמה בן זייד and
# 104 other pending names were silently excluded from the pipeline.
ARABIC_PATTERN = re.compile(r"(^|\s)(אל|אבו|אבן|אום|עבד)|(^|\s)בן(\s|$)|׳")

# ---------------------------------------------------------------------------
# Hebrew -> Arabic transliteration
# ---------------------------------------------------------------------------
# Primary mapping; ambiguous letters get variant substitutions below.
PRIMARY = {
    "א": "ا", "ב": "ب", "ג": "ج", "ד": "د", "ה": "ه", "ו": "و", "ז": "ز",
    "ח": "ح", "ט": "ط", "י": "ي", "כ": "ك", "ך": "ك", "ל": "ل", "מ": "م",
    "ם": "م", "נ": "ن", "ן": "ن", "ס": "س", "ע": "ع", "פ": "ف", "ף": "ف",
    "צ": "ص", "ץ": "ص", "ק": "ق", "ר": "ر", "ש": "ش", "ת": "ت",
}
GERESH = {"ג׳": "ج", "ח׳": "خ", "ת׳": "ث", "ד׳": "ذ", "צ׳": "ض", "ט׳": "ظ", "כ׳": "خ"}
# Single-letter substitutions tried as variants (Hebrew spelling merges
# several Arabic letters): ס=س/ص, ג=ج/غ, ש=ش/س, ת=ت/ث, ד=د/ذ, ח=ح/خ, ט=ط/ظ, צ=ص/ض
AMBIGUOUS = {"ק": "ك", "ס": "ص", "ג": "غ", "ש": "س", "ת": "ث", "ד": "ذ", "ח": "خ", "ט": "ظ", "צ": "ض", "כ": "خ"}
SPECIAL_TOKENS = {
    "אבו": "أبو", "אבן": "ابن", "בן": "بن", "אום": "أم", "אל": "ال",
    "עבד": "عبد", "דין": "الدين", "אלדין": "الدين", "אלא": "الله",
    "אללה": "الله", "מוחמד": "محمد", "אחמד": "أحمد", "מחמוד": "محمود",
    "יוסף": "يوسف", "איברהים": "إبراهيم", "אברהים": "إبراهيم",
    "חסן": "حسن", "חוסיין": "حسين", "חסין": "حسين", "עלי": "علي",
    "עומר": "عمر", "עותמאן": "عثمان", "עוסמאן": "عثمان", "ח׳אלד": "خالد",
    "סלאח": "صلاح", "טארק": "طارق", "פאטמה": "فاطمة", "מרים": "مريم",
    "ח׳דיג׳ה": "خديجة", "עאישה": "عائشة", "אסמא": "أسماء",
}


def _translit_token(token: str, subs: dict[str, str] | None = None,
                    drop_matres: bool = False) -> str:
    if token in SPECIAL_TOKENS and not subs:
        return SPECIAL_TOKENS[token]
    subs = subs or {}
    # attached definite article אל־ -> ال־ (keep the lam; Arabic orthography does)
    prefix = ""
    body = token
    if len(token) > 3 and token.startswith("אל") and token not in SPECIAL_TOKENS:
        prefix, body = "ال", token[2:]
    out: list[str] = []
    i = 0
    while i < len(body):
        two = body[i:i + 2]
        if two in GERESH:
            out.append(GERESH[two]); i += 2; continue
        ch = body[i]
        if ch == "׳":
            i += 1; continue
        if drop_matres and ch in "וי" and 0 < i < len(body) - 1:
            i += 1; continue
        if ch == "י" and body[i + 1:i + 2] == "י":  # יי -> ي
            out.append("ي"); i += 2; continue
        out.append(subs.get(ch, PRIMARY.get(ch, "")))
        i += 1
    s = prefix + "".join(out)
    # final-letter conventions
    if s.endswith("اا"):
        s = s[:-2] + "اء"
    return s


def _token_variants(token: str) -> list[str]:
    out: list[str] = []

    def add(v: str) -> None:
        if v and v not in out:
            out.append(v)

    add(_translit_token(token))
    add(_translit_token(token, drop_matres=True))
    for heb, ar in AMBIGUOUS.items():
        if heb in token:
            add(_translit_token(token, subs={heb: ar}))
    if token == "ג׳זאלי" or "ג׳" in token:  # الغزالي spelled with ג׳ in Hebrew
        add(_translit_token(token).replace("ج", "غ"))
    for v in list(out):
        if v.endswith("ه"):
            add(v[:-1] + "ة")
        if v.endswith("ا") and not v.endswith("اء"):
            add(v[:-1] + "ى")
    return out[:6]


def arabic_variants(norm_name: str, cap: int = 24) -> list[str]:
    """Candidate Arabic spellings for a Hebrew-transliterated name.

    Per-token variants combined with at most two tokens deviating from the
    primary transliteration (אבו בקר אלסדיק -> أبو بكر الصديق needs ק->ك in
    one token and ס->ص in another; name-wide substitution over-converts).
    """
    tokens = norm_name.replace("-", " ").replace("־", " ").split()
    per_token = [_token_variants(t) for t in tokens]
    variants: list[str] = []

    def add(parts: list[str]) -> None:
        v = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if v and v not in variants:
            variants.append(v)

    primary = [tv[0] for tv in per_token]
    add(primary)
    # one token deviates
    for i, tv in enumerate(per_token):
        for v in tv[1:]:
            add(primary[:i] + [v] + primary[i + 1:])
    # two tokens deviate (first alternate of each, then the rest)
    for i in range(len(tokens)):
        for j in range(i + 1, len(tokens)):
            for vi in per_token[i][1:5]:
                for vj in per_token[j][1:5]:
                    parts = list(primary); parts[i], parts[j] = vi, vj
                    add(parts)
    # standalone אל joined to next token (אל אח׳טל -> الأخطل)
    for v in list(variants):
        if v.startswith("ال "):
            add(["ال" + v[3:]])
            if v[3:4] == "ا":
                add(["الأ" + v[4:]])
    # בן/אבן are the same word: بن <-> ابن (בלאל אבן רבאח = بلال بن رباح)
    for v in list(variants):
        if " بن " in f" {v} ":
            add([v.replace(" بن ", " ابن ")])
        if " ابن " in f" {v} ":
            add([v.replace(" ابن ", " بن ")])
    # collapsed doubled letters (Hebrew spelling doubles matres that Arabic
    # writes once, and vice versa: בילאל -> بلال via drop_matres above)
    for v in list(variants):
        collapsed = re.sub(r"(.)\1+", r"\1", v)
        if collapsed != v:
            add([collapsed])
    return variants[:cap]


def norm_arabic(s: str) -> str:
    s = re.sub(r"[\u064b-\u0652\u0640]", "", s)  # diacritics, tatweel
    s = s.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[أإآ]", "ا", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> list[str]:
    out = []
    for t in norm_arabic(s).split():
        if t.startswith("ال") and len(t) > 3:
            t = t[2:]
        if t == "ابن":  # בן/אבן equivalence
            t = "بن"
        out.append(t)
    return out


def _is_nisba(token: str) -> bool:
    """Adjectival suffix token like الحبشي / البغدادي (after ال-stripping)."""
    return len(token) >= 4 and token.endswith("ي")


def match_score(variant: str, label: str) -> int:
    """100 exact, 90 subset + nisba suffix only, 85 subset, 0 otherwise."""
    if norm_arabic(variant) == norm_arabic(label):
        return 100
    vt, lt = _tokens(variant), _tokens(label)
    if vt and all(t in lt for t in vt) and len(lt) - len(vt) <= 3:
        extra = [t for t in lt if t not in vt]
        # بلال بن رباح vs بلال بن رباح الحبشي: the only extra token is a
        # nisba, which identifies rather than distinguishes a namesake.
        if extra and all(_is_nisba(t) for t in extra):
            return 90
        return 85
    return 0


# ---------------------------------------------------------------------------
# API access with cache
# ---------------------------------------------------------------------------
class Cache:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {"arwiki_titles": {}, "wbsearch": {}, "entities": {}}
        if CACHE_PATH.exists():
            self.data.update(json.loads(CACHE_PATH.read_text(encoding="utf-8")))

    def save(self) -> None:
        CACHE_PATH.parent.mkdir(exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE_PATH)


def _get(session: requests.Session, url: str, params: dict) -> dict:
    for attempt in range(3):
        try:
            r = session.get(url, params=params, headers=UA, timeout=10)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1)); continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                return {}  # network failure = no hit this run; not cached by callers that check
            time.sleep(2 * (attempt + 1))
    return {}


def arwiki_title_qids(session: requests.Session, cache: Cache,
                      titles: list[str]) -> dict[str, str | None]:
    """Exact arwiki title -> QID, batched 50/request."""
    missing = [t for t in dict.fromkeys(titles) if t not in cache.data["arwiki_titles"]]
    batches = [missing[i:i + 20] for i in range(0, len(missing), 20)]

    def fetch(batch):
        s = requests.Session()
        data = _get(s, ARWIKI_API, {
            "action": "query", "format": "json", "prop": "pageprops",
            "ppprop": "wikibase_item", "titles": "|".join(batch), "redirects": "1"})
        pages = data.get("query", {}).get("pages", {})
        norm = {n["from"]: n["to"] for n in data.get("query", {}).get("normalized", [])}
        redir = {r["from"]: r["to"] for r in data.get("query", {}).get("redirects", [])}
        by_title = {p["title"]: p.get("pageprops", {}).get("wikibase_item")
                    for p in pages.values() if "missing" not in p}
        return {t: by_title.get(redir.get(norm.get(t, t), norm.get(t, t))) for t in batch}

    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(fetch, batches):
            cache.data["arwiki_titles"].update(res)
            done += len(res)
            if done % 500 < 20:
                cache.save(); print(f"  arwiki titles {done}/{len(missing)}", flush=True)
    return cache.data["arwiki_titles"]


def wbsearch_ar(session: requests.Session, cache: Cache, query: str) -> list[str]:
    if query in cache.data["wbsearch"]:
        return cache.data["wbsearch"][query]
    data = _get(session, WIKIDATA_API, {
        "action": "wbsearchentities", "search": query, "language": "ar",
        "uselang": "ar", "format": "json", "limit": "5", "type": "item"})
    if "search" not in data:
        return []
    qids = [h["id"] for h in data.get("search", [])]
    cache.data["wbsearch"][query] = qids
    time.sleep(0.1)
    return qids


def fetch_entities(session: requests.Session, cache: Cache, qids: list[str]) -> dict:
    missing = [q for q in dict.fromkeys(qids) if q and q not in cache.data["entities"]]
    for i in range(0, len(missing), 50):
        batch = missing[i:i + 50]
        data = _get(session, WIKIDATA_API, {
            "action": "wbgetentities", "ids": "|".join(batch), "format": "json",
            "props": "labels|aliases|claims|sitelinks|descriptions",
            "languages": "ar|he|en", "sitefilter": "arwiki|hewiki|enwiki"})
        for qid, ent in data.get("entities", {}).items():
            claims = ent.get("claims", {})

            def year(prop: str) -> int | None:
                for c in claims.get(prop, []):
                    v = c.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                    t = v.get("time", "") if isinstance(v, dict) else ""
                    m = re.match(r"([+-]\d+)-", t)
                    if m:
                        return int(m.group(1))
                return None

            cache.data["entities"][qid] = {
                "label_ar": ent.get("labels", {}).get("ar", {}).get("value", ""),
                "label_he": ent.get("labels", {}).get("he", {}).get("value", ""),
                "aliases_ar": [a["value"] for a in ent.get("aliases", {}).get("ar", [])],
                "desc_ar": ent.get("descriptions", {}).get("ar", {}).get("value", ""),
                "is_human": any(
                    c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id") == "Q5"
                    for c in claims.get("P31", [])),
                "birth_year": year("P569"), "death_year": year("P570"),
                "mazal_j9u": next((c["mainsnak"]["datavalue"]["value"]
                                   for c in claims.get("P8189", [])
                                   if c.get("mainsnak", {}).get("snaktype") == "value"), ""),
                "arwiki": ent.get("sitelinks", {}).get("arwiki", {}).get("title", ""),
                "hewiki": ent.get("sitelinks", {}).get("hewiki", {}).get("title", ""),
            }
        time.sleep(0.1)
    return cache.data["entities"]


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def evaluate(norm_name: str, variants: list[str], cand_qids: list[str],
             entities: dict) -> dict | None:
    """Pick a conservative match among candidate QIDs, or None."""
    scored = []
    for qid in dict.fromkeys(cand_qids):
        ent = entities.get(qid)
        if not ent or not ent["is_human"]:
            continue
        labels = [ent["label_ar"], ent["arwiki"], *ent["aliases_ar"]]
        best, best_label = 0, ""
        for v in variants:
            for lab in labels:
                if lab and match_score(v, lab) > best:
                    best, best_label = match_score(v, lab), lab
        if best:
            scored.append((best, qid, ent, best_label))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    best, qid, ent, label = scored[0]
    single_token = len(norm_name.split()) == 1
    # Guards: subset matches and single-token names need exactness + dates.
    if best < 100 and single_token:
        return None
    if len(scored) > 1 and scored[1][0] >= best - 5 and scored[1][1] != qid:
        return None  # ambiguous
    if ent["birth_year"] is None and ent["death_year"] is None and best < 100:
        return None
    return {"qid": qid, "score": best, "source": "arwiki_wikidata",
            "mazal_j9u": ent.get("mazal_j9u", ""), "mazal_heading": "",
            "matched_label_ar": label,
            "label_he": ent["label_he"], "birth_year": ent["birth_year"],
            "death_year": ent["death_year"], "arwiki_title": ent["arwiki"],
            "hewiki_title": ent["hewiki"], "desc_ar": ent["desc_ar"]}


def run_lookup(names: list[str], session: requests.Session, cache: Cache) -> dict[str, dict | None]:
    variants = {n: arabic_variants(n) for n in names}
    all_titles = [v for vs in variants.values() for v in vs]
    title_qids = arwiki_title_qids(session, cache, all_titles)
    cache.save()

    def candidates(name: str) -> list[str]:
        qids = [title_qids[v] for v in variants[name] if title_qids.get(v)]
        return qids

    # Stage B: label search only where exact-title lookup found nothing.
    unresolved = [n for n in names if not candidates(n)]
    print(f"  arwiki exact-title hits: {len(names) - len(unresolved)}/{len(names)}; "
          f"label-searching {len(unresolved)}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        def search(name: str) -> tuple[str, list[str]]:
            s = requests.Session()
            out: list[str] = []
            for v in variants[name][:4]:
                out += wbsearch_ar(s, cache, v)
                if out:
                    break
            return name, out
        search_hits = {}
        futs = [pool.submit(search, n) for n in unresolved]
        for i, fut in enumerate(as_completed(futs)):
            n, hits = fut.result()
            search_hits[n] = hits
            if i % 25 == 24:
                cache.save(); print(f"  wbsearch {i + 1}/{len(unresolved)}", flush=True)
    cache.save()

    all_qids: list[str] = []
    per_name: dict[str, list[str]] = {}
    for n in names:
        per_name[n] = candidates(n) + search_hits.get(n, [])
        all_qids += per_name[n]
    entities = fetch_entities(session, cache, all_qids)
    cache.save()
    return {n: evaluate(n, variants[n], per_name[n], entities) for n in names}



# ---------------------------------------------------------------------------
# MAZAL (מז"ל) third source
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ROOT / "scripts"))
from mazal_birth_lookup import (  # noqa: E402
    ALMA_SRU_URL, IIIF_MARC_URL, _build_phrase_query, _parse_iiif_marc_xml,
    parse_marc_date_extended, select_best_mazal_candidate,
    strict_marc_person_match, verify_nli_openlib_heading,
)


def mazal_alias_proposals(names: list[str], rows: list[dict]) -> dict[str, dict]:
    """Local MAZAL alias map: variant -> preferred form already matched."""
    alias_path = DATA / "mazal_aliases.json"
    if not alias_path.exists():
        return {}
    aliases = {k: v for k, v in json.loads(alias_path.read_text(encoding="utf-8")).items()
               if not k.startswith("_")}
    by_name = {r["norm_name"]: r for r in rows}
    out: dict[str, dict] = {}
    for n in names:
        pref = aliases.get(n, "")
        if pref and pref != n and by_name.get(pref, {}).get("status") == "matched":
            r = by_name[pref]
            out[n] = {"qid": r["qid"], "score": 90, "source": "mazal_alias",
                      "matched_label_ar": "", "label_he": pref,
                      "birth_year": int(r["birth_year"]) if r["birth_year"] else None,
                      "death_year": int(r["death_year"]) if r["death_year"] else None,
                      "arwiki_title": r["arwiki_title"], "hewiki_title": r["hewiki_title"],
                      "desc_ar": "", "mazal_j9u": r.get("mazal_j9u", ""),
                      "mazal_heading": r.get("mazal_heading", "")}
    return out


def _parse_sru_fields(xml_text: str) -> list[list[str]] | None:
    """100/600/700 $a/$d all scripts; None if not SRU XML (maintenance)."""
    if "numberOfRecords" not in xml_text:
        return None
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    fields = []
    for el in root.iter():
        if el.tag.endswith("datafield") and el.attrib.get("tag") in ("100", "600", "700"):
            sfs = {sf.attrib.get("code"): (sf.text or "") for sf in el
                   if sf.tag.endswith("subfield")}
            if sfs.get("a") and sfs.get("d"):
                fields.append([el.attrib["tag"], sfs["a"], sfs["d"]])
    return fields


def mazal_sru_proposals(names: list[str], cache: Cache) -> tuple[dict[str, dict], str]:
    """Alma SRU phrase search + strict heading verification.

    Returns (proposals, status). Status is 'ok' or a reason the live
    channel was unavailable (e.g. Ex Libris maintenance page); failures
    are not cached as empty results.
    """
    cache.data.setdefault("mazal_sru", {})
    todo = [n for n in names if n not in cache.data["mazal_sru"]]
    status = "ok"
    if todo:
        def fetch(name: str) -> tuple[str, list[list[str]] | None]:
            s = requests.Session()
            q = _build_phrase_query(name.replace("׳", "'"))
            try:
                r = s.get(ALMA_SRU_URL, params={
                    "version": "1.2", "operation": "searchRetrieve",
                    "recordSchema": "marcxml", "maximumRecords": 10, "query": q},
                    headers=UA, timeout=25)
                return name, _parse_sru_fields(r.text)
            except requests.RequestException:
                return name, None
        # Probe one first: if SRU is down, don't hammer it 1,400 times.
        probe_name, probe = fetch(todo[0])
        if probe is None:
            status = "sru_unavailable_maintenance_or_error"
            print(f"  MAZAL SRU unavailable (probe {probe_name!r}); skipping live SRU",
                  flush=True)
            todo = []
        else:
            cache.data["mazal_sru"][probe_name] = probe
            with ThreadPoolExecutor(max_workers=4) as pool:
                for name, fields in pool.map(fetch, todo[1:]):
                    if fields is not None:
                        cache.data["mazal_sru"][name] = fields
            cache.save()
    out: dict[str, dict] = {}
    for n in names:
        fields = cache.data["mazal_sru"].get(n) or []
        cands = []
        for _tag, ha, hd in fields:
            ok = strict_marc_person_match(n, ha) or verify_nli_openlib_heading(n, ha)[0]
            if not ok:
                continue
            b, d, _ = parse_marc_date_extended(hd)
            if b is not None:
                cands.append({"heading_a": ha, "raw_d": hd, "birth_year": b,
                              "death_year": d, "count": 1})
        pick, _reason = select_best_mazal_candidate(cands)
        if pick:
            out[n] = {"qid": "", "score": 90, "source": "mazal_sru",
                      "matched_label_ar": "", "label_he": pick["heading_a"],
                      "birth_year": pick["birth_year"], "death_year": pick["death_year"],
                      "arwiki_title": "", "hewiki_title": "", "desc_ar": "",
                      "mazal_j9u": "", "mazal_heading": pick["heading_a"]}
    return out, status


def mazal_iiif_validate(matches: dict[str, dict], cache: Cache) -> int:
    """Cross-check proposed QID matches against MAZAL IIIF MARC (P8189)."""
    cache.data.setdefault("mazal_iiif", {})
    todo = sorted({m["mazal_j9u"] for m in matches.values()
                   if m.get("mazal_j9u") and m["mazal_j9u"] not in cache.data["mazal_iiif"]})
    if todo:
        def fetch(j9u: str) -> tuple[str, dict]:
            s = requests.Session()
            try:
                r = s.get(IIIF_MARC_URL.format(j9u=j9u), headers=UA, timeout=10)
                return j9u, (_parse_iiif_marc_xml(r.text) if r.status_code == 200
                             else {"missing": True})
            except requests.RequestException:
                return j9u, {"missing": True}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for j9u, rec in pool.map(fetch, todo):
                cache.data["mazal_iiif"][j9u] = rec
        cache.save()
    validated = 0
    for m in matches.values():
        rec = cache.data["mazal_iiif"].get(m.get("mazal_j9u", "")) or {}
        if rec.get("missing") or not rec:
            m["mazal_validated"] = ""
            continue
        b, _d, _ = parse_marc_date_extended(
            (rec.get("d_list") or [""])[0], rec.get("f046_f", ""), rec.get("f046_g", ""))
        m["mazal_heading"] = m.get("mazal_heading") or rec.get("heading", "")
        agree = b is not None and m.get("birth_year") is not None and abs(b - m["birth_year"]) <= 3
        m["mazal_validated"] = "birth_agrees" if agree else ("heading_only" if b is None else "birth_differs")
        validated += int(bool(agree))
    return validated


# ---------------------------------------------------------------------------
# Benchmark (~200 labelled names)
# ---------------------------------------------------------------------------
# Pending names with a known correct QID (famous figures from issue #17).
MANUAL_POSITIVE = {
    "עומר בן אלח׳טאב": "Q8467", "אלשאפעי": "Q294281", "אלזהראא": "Q34529",
    "אבו בקר אלסדיק": "Q334923", "אבו בכר אלצדיק": "Q334923",
    "ח׳אלד בן אלוליד": "Q26918", "אבן זיידון": "Q555348",
    "אלג׳זאלי": "Q9546", "אלבוח׳ארי": "Q241026", "עומר בן עבד אל עזיז": "Q184141",
    "בלאל בן רבאח": "Q493136",  # was excluded: pattern lacked בן
}
# Pending Arabic-pattern names that are NOT people: must not match.
MANUAL_NEGATIVE = ["אלהודא", "אלפרדוס", "אלאקסא", "אלבוראק", "אלג׳אמע",
                   "אלרבאט", "אלאימאן", "אלסחאבה", "אלאסראא", "אלרדואן"]


def build_benchmark(rows: list[dict]) -> list[dict]:
    bench: list[dict] = []
    controls = [r for r in rows if r["status"] == "matched"
                and ARABIC_PATTERN.search(r["norm_name"]) and r["arwiki_title"]]
    controls.sort(key=lambda r: r["norm_name"])
    step = max(1, len(controls) // 170)
    for r in controls[::step][:170]:
        bench.append({"norm_name": r["norm_name"], "expected_qid": r["qid"],
                      "kind": "control_matched"})
    by_name = {r["norm_name"]: r for r in rows}
    for name, qid in MANUAL_POSITIVE.items():
        if name in by_name:
            bench.append({"norm_name": name, "expected_qid": qid, "kind": "pending_known"})
    for name in MANUAL_NEGATIVE:
        if name in by_name:
            bench.append({"norm_name": name, "expected_qid": "", "kind": "negative_nonperson"})
    return bench


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(DATA / "person_birth_years.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    session, cache = requests.Session(), Cache()

    if args.benchmark:
        bench = build_benchmark(rows)
        print(f"benchmark: {len(bench)} names", flush=True)
        results = run_lookup([b["norm_name"] for b in bench], session, cache)
        bench_names = [b["norm_name"] for b in bench]
        unresolved_b = [n for n in bench_names if not results[n]]
        alias_b = mazal_alias_proposals(unresolved_b, rows)
        sru_b, sru_status = mazal_sru_proposals(unresolved_b, cache)
        print(f"  MAZAL benchmark: alias={len(alias_b)} sru={len(sru_b)} status={sru_status}")
        for n, m in {**sru_b, **alias_b}.items():
            results[n] = m
        tp = fp = fn = tn = 0
        out = []
        for b in bench:
            got = results[b["norm_name"]]
            got_qid = got["qid"] if got else ""
            if got and got.get("source") == "mazal_sru" and not got_qid:
                # No QID to verify against; report separately below.
                out.append({**b, "got_qid": "", "verdict": "MAZAL_ONLY",
                            "score": got["score"], "matched_label_ar": got["mazal_heading"]})
                continue
            if b["expected_qid"] and got_qid == b["expected_qid"]:
                tp += 1; verdict = "TP"
            elif b["expected_qid"] and got_qid:
                fp += 1; verdict = "FP_wrong_qid"
            elif b["expected_qid"]:
                fn += 1; verdict = "FN"
            elif got_qid:
                fp += 1; verdict = "FP_nonperson"
            else:
                tn += 1; verdict = "TN"
            out.append({**b, "got_qid": got_qid, "verdict": verdict,
                        "score": got["score"] if got else "",
                        "matched_label_ar": got["matched_label_ar"] if got else ""})
        with open(DATA / "arabic_benchmark.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        print(f"benchmark n={len(bench)} TP={tp} FP={fp} FN={fn} TN={tn} "
              f"precision={prec:.3f} recall={rec:.3f}")
        for o in out:
            if o["verdict"].startswith("FP"):
                print("  FP:", o["norm_name"], "expected", o["expected_qid"] or "-",
                      "got", o["got_qid"], o["matched_label_ar"])

    pending = [r for r in rows if r["status"] == "pending"
               and ARABIC_PATTERN.search(r["norm_name"])]
    if args.limit:
        pending = sorted(pending, key=lambda r: -int(r["n_places"]))[:args.limit]
    print(f"pending Arabic-pattern names: {len(pending)}", flush=True)
    results = run_lookup([r["norm_name"] for r in pending], session, cache)
    unresolved = [r["norm_name"] for r in pending if not results[r["norm_name"]]]
    alias_m = mazal_alias_proposals(unresolved, rows)
    sru_m, sru_status = mazal_sru_proposals(
        [n for n in unresolved if n not in alias_m], cache)
    print(f"  MAZAL pending: alias={len(alias_m)} sru={len(sru_m)} status={sru_status}")
    for n, m in {**sru_m, **alias_m}.items():
        results[n] = m
    matched = {n: m for n, m in results.items() if m}
    validated = mazal_iiif_validate(matched, cache)
    print(f"  MAZAL IIIF validated (birth year agrees): {validated}")
    places = sum(int(r["n_places"]) for r in pending if r["norm_name"] in matched)
    print(f"proposed matches: {len(matched)}/{len(pending)} names, {places} places")
    fields = ["norm_name", "category", "n_places", "qid", "score", "source",
              "matched_label_ar", "label_he", "birth_year", "death_year",
              "arwiki_title", "hewiki_title", "desc_ar",
              "mazal_j9u", "mazal_heading", "mazal_validated"]
    with open(DATA / "arabic_translit_matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in sorted(pending, key=lambda r: -int(r["n_places"])):
            m = matched.get(r["norm_name"])
            if m:
                w.writerow({"norm_name": r["norm_name"], "category": r["category"],
                            "n_places": r["n_places"], **{k: m.get(k, "") for k in fields[3:]}})


if __name__ == "__main__":
    main()
