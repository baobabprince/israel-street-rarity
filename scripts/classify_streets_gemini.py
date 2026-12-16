#!/usr/bin/env python3
"""Classify all normalized Israeli street names using Google Gemini Decision 2.

Calls the Gemini Developer API Decisions endpoint:
    POST https://generativelanguage.googleapis.com/v1beta/decisions
    Model: gemini-decision-2

Design notes (following Google's Decisions API guidelines):
  * The shared bilingual (Hebrew + Arabic) classification rubric and disambiguation
    rules are placed once in ``input``.
  * Up to ``--batch-size`` (default 50) street names are evaluated concurrently in a
    single forward pass as isolated ``choice`` questions under ``questions`` (no
    cross-question attention -> zero cross-street contamination and constant batch
    shape for calibrated probabilities).
  * Each street question includes sector hints, sample localities, and raw spelling
    variants from ``streets.json`` so ambiguous Hebrew/Arabic homonyms are resolved
    accurately.
  * Checkpoints incrementally to ``data/street_categories.json`` so interrupted runs
    resume seamlessly and future data refreshes classify only newly added streets.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from categories import (  # noqa: E402
    CATEGORY_ORDER,
    DEFAULT_STREET_CATEGORIES_PATH,
    build_classifier_context,
    classify_street_heuristic,
)
from normalize import load_aliases  # noqa: E402

ROOT = SCRIPT_DIR.parent
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_MODEL = "gemini-decision-2"

SAFETY_ERROR_CODES = frozenset({
    "safety",
    "prohibited_content",
    "blocklist",
    "image_safety",
    "content_blocked",
})

SHARED_RUBRIC_INPUT = """You are an expert on Israeli street names in Hebrew and Arabic (including Arabic names transliterated into Hebrew script across Jewish, Arab, Druze, and Mixed localities in Israel).

Your task is to classify each street name into EXACTLY ONE of the 9 mutually exclusive categories below, using the street's normalized name, raw spelling variants, and locality/sector context.

CATEGORIES & DISAMBIGUATION RULES:
1. persons — Secular, public, political, literary, artistic, scientific, academic, or historical INDIVIDUALS (e.g., גולדה מאיר, הרצל, ביאליק, אילן רמון, זאב ז׳בוטינסקי, אבן סינא, אבן ח׳לדון, אבן רושד, טה חוסיין, ג׳ובראן ח׳ליל ג׳ובראן, אלמותנבי, עומר ח׳יאם, אורד וינגייט, יצחק רבין, חנה סנש, צביה לובטקין, בורוכוב, גיסין).
   * Individual military commanders, fighters, or heroes named by personal name -> persons (NOT security).
   * Arab poets, philosophers, scientists, writers, and historical rulers (unless primarily revered as religious figures/caliphs/saints) -> persons.

2. tradition — Religious figures, traditions, scriptures, holidays, and sacred sites across Judaism, Islam, Christianity, and Druze heritage:
   * Rabbis, sages, tanaim, amoraim, Hasidic rebbes (הרב, רבי, אדמו״ר, רמב״ם, רש״י, רד״ק, רמח״ל, מהר״ל, חזון איש, חפץ חיים, בעל שם טוב).
   * Biblical prophets, patriarchs, matriarchs, kings, judges, tribes (אברהם אבינו, דוד המלך, ישעיהו, בועז, יחזקאל, גדעון, שבט יהודה).
   * Islamic religious figures, companions (Sahaba), rightly guided caliphs, jurists, hadith scholars, prophets, shrines (עלי בן אבי טאלב, עומר בן אלח׳טאב, עות׳מאן בן עפאן, אבו בכר, אלשאפעי, אלבוחארי, אלאקצה, זמזם, אלחלוה, מסגד, נבי שועייב, ח׳דר).
   * Christian/Druze religious names (נוטרדאם, מארון, אלמסיח, כנסייה) and scriptures/holidays/concepts (תורה, תלמוד, שבת, פסח, ביכורים, שירת הים, קראן, רמדאן).

3. nature — Flora, fauna, ecosystems, seasons, sky, and natural phenomena:
   * Trees, flowers, plants, herbs, fruits, crops as plants (הזית, הגפן, הרקפת, הכלנית, חלמונית, אמנון ותמר, שבעת המינים, שריג, אלזיתון, אליאסמין, אלוורוד, אלנרג׳ס, אלזעתר, אלסנדיאן, אלח׳רוב, אלתפאח).
   * Birds, mammals, marine life, insects (הדולפינים, הנשר, הדוכיפת, דיה, חנקן, כחל, אריה, צבי, הצדף, עסאפיר, ימאמה, נורס).
   * Seasons, weather, sun/moon/stars/natural phenomena (אביב, סתיו, השמש, הירח, גשם, טל, נחשול, אלרביע, אלשמס, אלקמר).
   * Standalone plant/animal words that are also personal given names (תמר, הדס, ורד, דבורה, יעל, זאב, אריה, צבי, דליה) -> nature when standalone; persons only when part of a full personal name (דבורה עומר, זאב ז׳בוטינסקי) or tradition when explicitly religious (דבורה הנביאה).

4. geography — Geographic features, regions, settlements, countries, and historic places:
   * Rivers, wadis, springs, wells, mountains, hills, valleys, seas, lakes, beaches, deserts (נחל צין, הר מירון, ואדי אלמשתא, עין גדי, עין מנסורה, אלעין, אלג׳בל, אלואדי, ים המלח, השדות, החוף, האגם, בנטל, זוויתן).
   * Israeli, Arab, Middle Eastern, diaspora, and world cities, towns, villages, regions, countries, and historic sites (ירושלים, אלקודס, יפו/יאפא, חברון, חיפה, ביסאן, חטין, אנדלוס, אלשאם, דמשק, מסקט, אלג׳זאאיר, תמנע, גוש חלב, ורשה, וילנה, מצריים, הלבנון).

5. security — Military units, operations, wars, underground organizations, battles, and collective defense/heroism memorials:
   * IDF corps, brigades, battalions, operations, wars (צה״ל, חטיבת הנח״ל, גולני, גבעתי, מבצע קדש, מלחמת השחרור, ששת הימים, יום הכיפורים, אח״י דקר, השריון, הצנחנים).
   * Pre-state underground & immigration/defense movements and collective memorials (ההגנה, פלמ״ח, אצ״ל, לח״י, ניל״י, המעפיל, עולי הגרדום, חומה ומגדל, לוחמי הגטאות, חללי, יד לבנים, הגבורה, הבריגדה).

6. work_agri — Agriculture, farming, harvests, crafts, trades, professions, industry, labor, and maritime work:
   * Agricultural seasons/activities & tools (הבציר, המסיק, הקציר, החריש, הקטיף, האסיף, גדיד, הגורן, המחרשה, המגל, החרמש, מורג, המטע, הנוטע, החקלאים, אלביאדר, אלמעסרה, אלפלאח).
   * Crafts, trades, guilds, industry, materials, maritime work (המלאכה, העבודה, התעשייה, אזור התעשייה, החרושת, המסגר, הנגר, הנפח, הצורף, החייט, הסנדלר, האורגים, החורטים, הבנאים, הדייגים, המלח, הספנים, העוגן, המסילה, המפרש, התורן, דוגית, החשמל, הרכבת, אלבאבור).

7. culture — Civic/human values, arts, music, literature, science, gemstones, colors, calendar months, and symbolic/Zionist ideals:
   * Values & ideals (שלום/אלסלאם, תקווה/אלאמל, חירות/אלחוריה, אהבה, אחווה, נתינה, אחדות, צדק, ברכה, אלנור, אלמג׳ד, אלרחמה, אלסמאחה, הציונות, החלוץ, המייסדים, הראשונים, העלייה, הגאולה, התחייה, הותיקים, מולדת).
   * Arts, music, instruments, science, education, colors, gemstones (כינור, חליל, נבל, שירה, מחול, אמנות, מדע, תרבות, ספיר, אודם, אופל, יהלום, שוהם, ארגמן, תכלת, שנהב, מזל אריה).
   * Hebrew, Arabic, and historical calendar months/dates (תשרי, ניסן, אייר, איאר, כ״ט בנובמבר, תש״ח).

8. landmarks — Local neighborhoods, housing estates, quarters, civic/communal buildings, institutions, and settlement-internal facilities:
   * Neighborhoods, quarters, housing projects (שיכון עממי, עמידר, רסקו, בנה ביתך, אזור הסיטי, משכנות, חארה, חארת אלשרקיה, מרכז הכפר, הרחבה, קרוונים, המושבה).
   * Civic buildings, local landmarks, kibbutz/town facilities, institutions (מגדל המים, הבריכה, המחלבה, אולפן, אולפן קיבוץ, בית אבות משען, אכסנית אביב, האוניברסיטה, הכנסת, בית העם, המדרסה, אלסאחה, אלמידאן, אלקנטרה, השוק, מרכז מסחרי).

9. other — Use ONLY for bare letters/numbers/alphanumeric codes (יג, רובע H, א 1), generic administrative labels, or genuinely uninterpretable strings. Whenever the Hebrew or Arabic meaning or referent is recognizable, choose the best matching category 1–8 rather than other."""

DECISION_CRITERIA: dict[str, str] = {
    "persons": "Secular/historical/cultural individual person",
    "tradition": "Religious figure, scripture, holiday, shrine",
    "nature": "Plant, animal, season, natural phenomenon",
    "geography": "Landform, region, city, country, place",
    "security": "Military unit, war, operation, underground",
    "work_agri": "Agriculture, harvest, craft, trade, industry",
    "culture": "Values, arts, music, gemstone, calendar",
    "landmarks": "Neighborhood, quarter, building, civic site",
    "other": "Code, letter/number, or uninterpretable",
}


def load_dotenv(path: Path) -> None:
    """Populate os.environ from a local .env file without overriding existing vars."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def build_street_items(
    streets_idx: dict[str, Any],
    data_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract street entries with sector & locality context from ``streets.json`` + ``data.json``."""
    sector_by_code: dict[int, str] = {}
    if data_rows:
        for d in data_rows:
            sector_by_code[int(d["code"])] = str(d.get("sector") or "")

    loc_info: dict[int, tuple[str, str]] = {}
    for i, row in enumerate(streets_idx["loc"]):
        code = int(row[0])
        name = str(row[1])
        sec = sector_by_code.get(code, "")
        loc_info[i] = (name, sec)

    items: list[dict[str, Any]] = []
    for norm, variants, occ in streets_idx["st"]:
        n_jew = n_arab = n_mixed = 0
        sample_locs: list[str] = []
        for item in occ:
            li = item if isinstance(item, int) else item[0]
            loc_name, sec = loc_info.get(li, ("", ""))
            if len(sample_locs) < 4 and loc_name:
                sample_locs.append(loc_name)
            if sec == "יהודי":
                n_jew += 1
            elif sec == "ערבי":
                n_arab += 1
            elif sec == "מעורב":
                n_mixed += 1

        if n_arab > 0 and n_jew == 0 and n_mixed == 0:
            sector_hint = "Arab"
        elif n_jew > 0 and n_arab == 0 and n_mixed == 0:
            sector_hint = "Jewish"
        elif n_arab > n_jew:
            sector_hint = "mostly Arab"
        elif n_jew > n_arab:
            sector_hint = "mostly Jewish"
        elif n_mixed > 0:
            sector_hint = "Mixed"
        else:
            sector_hint = "small/unranked localities"

        distinct_variants = [str(v) for v in variants if str(v) != str(norm)][:3]
        items.append({
            "norm": str(norm),
            "n_places": len(occ),
            "sector_hint": sector_hint,
            "is_arab_majority": n_arab > (n_jew + n_mixed),
            "sample_locs": sample_locs,
            "variants": distinct_variants,
        })
    return items


def format_street_instruction(item: dict[str, Any]) -> str:
    """Build a concise, high-signal per-street classification instruction."""
    parts = [
        f'Classify Israeli street name: "{item["norm"]}"',
        f'({item["n_places"]} localities; sector: {item["sector_hint"]}',
    ]
    if item.get("sample_locs"):
        parts.append(f'examples: {", ".join(item["sample_locs"])}')
    if item.get("variants"):
        parts.append(f'raw forms: {", ".join(item["variants"])}')
    return parts[0] + " " + "; ".join(parts[1:]) + ")."


def build_decision_request(
    batch: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Construct a Gemini Decisions API JSON payload and question-key -> item mapping."""
    if not batch:
        raise ValueError("batch must be non-empty")
    if len(batch) > 1000:
        raise ValueError("Gemini Decisions API allows at most 1000 questions per request")

    questions: dict[str, Any] = {}
    key_map: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(batch):
        qk = f"q{idx}"
        key_map[qk] = item
        questions[qk] = {
            "type": "choice",
            "instructions": format_street_instruction(item),
            "criteria": DECISION_CRITERIA,
        }
    payload = {
        "model": model,
        "input": SHARED_RUBRIC_INPUT,
        "questions": questions,
    }
    return payload, key_map


def parse_decision_response(
    resp_json: dict[str, Any],
    key_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[Any]], int]:
    """Parse ``CreateDecisionResponse`` into ``{norm: [category, confidence]}`` and input token count."""
    answers = resp_json.get("answers")
    if not isinstance(answers, dict):
        raise ValueError(f"Unexpected Decisions API response (missing 'answers'): {resp_json!r}")

    valid = set(CATEGORY_ORDER)
    results: dict[str, list[Any]] = {}
    for qk, item in key_map.items():
        ans = answers.get(qk)
        if not isinstance(ans, dict):
            raise ValueError(f"Missing answer for question key {qk!r} ({item['norm']!r})")
        choice = str(ans.get("choice") or "")
        if choice not in valid:
            raise ValueError(f"Invalid category {choice!r} returned for {item['norm']!r}")
        conf = round(float(ans.get("confidence", 0.0)), 3)
        results[item["norm"]] = [choice, conf]

    usage = resp_json.get("usage") or {}
    input_tokens = int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0)
    return results, input_tokens


class DecisionsAPIError(RuntimeError):
    """Structured error from the Gemini Decisions API."""

    def __init__(self, status_code: int, message: str, error_code: str = "", retry_after: float | None = None):
        super().__init__(f"HTTP {status_code} ({error_code or 'error'}): {message}")
        self.status_code = status_code
        self.message = message
        self.error_code = error_code
        self.retry_after = retry_after

    @property
    def is_safety_block(self) -> bool:
        code = self.error_code.lower()
        msg = self.message.lower()
        return self.status_code == 400 and (
            code in SAFETY_ERROR_CODES
            or any(tok in msg for tok in ("safety", "prohibited", "blocklist", "content_blocked"))
        )

    @property
    def is_retryable(self) -> bool:
        return self.status_code in (408, 429, 500, 502, 503, 504)


def make_http_requester(
    api_key: str,
    timeout: float = 90.0,
    url: str = DECISIONS_URL,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Create a thread-safe pure-stdlib HTTP requester for the Gemini Decisions API."""

    def _post(payload: dict[str, Any]) -> dict[str, Any]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw_err = ""
            try:
                raw_err = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            retry_after: float | None = None
            ra = exc.headers.get("Retry-After") if exc.headers else None
            if ra:
                try:
                    retry_after = float(ra)
                except ValueError:
                    retry_after = None
            err_code = ""
            err_msg = raw_err[:500] or str(exc)
            try:
                err_body = json.loads(raw_err)
                err_obj = err_body.get("error") if isinstance(err_body, dict) else None
                if isinstance(err_obj, dict):
                    err_code = str(err_obj.get("code") or err_obj.get("status") or "")
                    err_msg = str(err_obj.get("message") or err_msg)
            except ValueError:
                pass
            raise DecisionsAPIError(exc.code, err_msg, err_code, retry_after) from exc

    return _post


class SharedRateGate:
    """Thread-safe adaptive pacing gate shared across workers when 429s occur."""

    def __init__(self, min_interval_sec: float = 0.0) -> None:
        self._lock = threading.Lock()
        self._next_allowed = 0.0
        self._min_interval = max(0.0, min_interval_sec)

    def wait_turn(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    if self._min_interval > 0:
                        self._next_allowed = now + self._min_interval
                    return
                sleep_for = self._next_allowed - now
            time.sleep(min(sleep_for, 5.0))

    def backoff(self, delay_sec: float, ramp_interval: bool = False) -> None:
        with self._lock:
            now = time.monotonic()
            target = now + max(0.5, delay_sec)
            if target > self._next_allowed:
                self._next_allowed = target
            if ramp_interval:
                # Gently space out future requests when hitting TPM/RPM ceilings (e.g. Free tier)
                self._min_interval = min(15.0, max(self._min_interval * 1.5, 1.0))


def classify_single_batch(
    batch: list[dict[str, Any]],
    request_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    max_retries: int = 10,
    rate_gate: SharedRateGate | None = None,
    fallback_ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, list[Any]], int, int]:
    """Classify one batch with retries and automatic bisection on 400 safety blocks.

    Returns ``(results_map, input_tokens, fallback_count)``.
    """
    payload, key_map = build_decision_request(batch, model=model)
    last_err: Exception | None = None

    for attempt in range(max_retries):
        if rate_gate is not None:
            rate_gate.wait_turn()
        try:
            resp_json = request_fn(payload)
            res, tokens = parse_decision_response(resp_json, key_map)
            return res, tokens, 0
        except DecisionsAPIError as exc:
            last_err = exc
            if exc.is_safety_block:
                if len(batch) > 1:
                    mid = len(batch) // 2
                    r1, t1, f1 = classify_single_batch(
                        batch[:mid],
                        request_fn,
                        model=model,
                        max_retries=max_retries,
                        rate_gate=rate_gate,
                        fallback_ctx=fallback_ctx,
                    )
                    r2, t2, f2 = classify_single_batch(
                        batch[mid:],
                        request_fn,
                        model=model,
                        max_retries=max_retries,
                        rate_gate=rate_gate,
                        fallback_ctx=fallback_ctx,
                    )
                    r1.update(r2)
                    return r1, t1 + t2, f1 + f2
                item = batch[0]
                fb_cat = (
                    classify_street_heuristic(item["norm"], bool(item["is_arab_majority"]), fallback_ctx)
                    if fallback_ctx is not None
                    else "other"
                )
                print(
                    f"  [safety-fallback] {item['norm']!r} -> {fb_cat} ({exc.message[:120]})",
                    flush=True,
                )
                return {item["norm"]: [fb_cat, 0.0]}, 0, 1

            if not exc.is_retryable or attempt == max_retries - 1:
                raise
            if exc.retry_after is not None:
                base_delay = exc.retry_after
            elif exc.status_code == 429:
                base_delay = min(65.0, (2.0 ** attempt) * 3.0)
            else:
                base_delay = min(45.0, (2.0 ** attempt) * 1.5)
            delay = base_delay + random.uniform(0.2, 1.5)
            if rate_gate is not None:
                rate_gate.backoff(delay, ramp_interval=(exc.status_code == 429))
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if attempt == max_retries - 1:
                raise
            delay = min(45.0, (2.0 ** attempt) * 1.2) + random.uniform(0.1, 1.0)
            time.sleep(delay)

    raise RuntimeError(f"Batch classification failed after {max_retries} attempts: {last_err}")


def save_street_categories_atomic(
    out_path: Path,
    streets_map: dict[str, list[Any]],
    *,
    model: str,
    total_input_tokens: int,
    fallback_count: int,
) -> dict[str, Any]:
    """Atomically write ``data/street_categories.json`` with sorted keys and summary stats."""
    sorted_streets = dict(sorted(streets_map.items(), key=lambda kv: kv[0]))
    confs = [float(v[1]) for v in sorted_streets.values() if isinstance(v, list) and len(v) >= 2 and float(v[1]) > 0]
    by_cat: dict[str, int] = {k: 0 for k in CATEGORY_ORDER}
    for v in sorted_streets.values():
        cat = str(v[0]) if isinstance(v, list) and v else "other"
        if cat in by_cat:
            by_cat[cat] += 1

    payload = {
        "version": 2,
        "model": model,
        "taxonomy": list(CATEGORY_ORDER),
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "stats": {
            "total": len(sorted_streets),
            "gemini": len(sorted_streets) - fallback_count,
            "fallback": fallback_count,
            "mean_confidence": round(sum(confs) / len(confs), 3) if confs else 0.0,
            "total_input_tokens": int(total_input_tokens),
            "category_counts": by_cat,
        },
        "streets": sorted_streets,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return payload


def load_existing_cache(out_path: Path, model: str, force: bool) -> tuple[dict[str, list[Any]], int, int]:
    """Load compatible existing classifications from ``out_path`` unless ``force`` is True."""
    if force or not out_path.exists():
        return {}, 0, 0
    try:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, 0, 0
    if list(existing.get("taxonomy") or []) != list(CATEGORY_ORDER):
        print("Existing cache taxonomy differs from current 9-category taxonomy -> reclassifying all.", flush=True)
        return {}, 0, 0
    if existing.get("model") != model:
        print(f"Existing cache model {existing.get('model')!r} != {model!r} -> reclassifying all.", flush=True)
        return {}, 0, 0

    valid = set(CATEGORY_ORDER)
    kept: dict[str, list[Any]] = {}
    for name, val in (existing.get("streets") or {}).items():
        if isinstance(val, list) and len(val) >= 2 and str(val[0]) in valid:
            kept[str(name)] = [str(val[0]), round(float(val[1]), 3)]
    stats = existing.get("stats") or {}
    return kept, int(stats.get("total_input_tokens") or 0), int(stats.get("fallback") or 0)


def classify_all_streets(
    items: list[dict[str, Any]],
    out_path: Path,
    request_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    batch_size: int = 50,
    workers: int = 6,
    force: bool = False,
    limit: int = 0,
    checkpoint_every: int = 15,
    min_interval_sec: float = 0.0,
    fallback_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify all pending street items using Gemini Decision 2 and persist incrementally."""
    cached, total_tokens, fallback_count = load_existing_cache(out_path, model=model, force=force)
    all_norms = {it["norm"] for it in items}
    # Prune stale street names no longer in streets.json when doing a full pass
    if limit <= 0:
        cached = {k: v for k, v in cached.items() if k in all_norms}

    pending = [it for it in items if it["norm"] not in cached]
    if limit > 0:
        pending = pending[:limit]

    print(
        f"Gemini Decision 2 ({model}): total={len(items)}, cached={len(cached)}, pending={len(pending)}, "
        f"batch_size={batch_size}, workers={workers}",
        flush=True,
    )
    if not pending:
        return save_street_categories_atomic(
            out_path,
            cached,
            model=model,
            total_input_tokens=total_tokens,
            fallback_count=fallback_count,
        )

    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    rate_gate = SharedRateGate(min_interval_sec=min_interval_sec)
    t0 = time.monotonic()
    completed_batches = 0
    completed_streets = 0
    lock = threading.Lock()

    def _run(batch: list[dict[str, Any]]) -> tuple[dict[str, list[Any]], int, int]:
        return classify_single_batch(
            batch,
            request_fn,
            model=model,
            rate_gate=rate_gate,
            fallback_ctx=fallback_ctx,
        )

    max_workers = max(1, min(workers, len(batches)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run, b) for b in batches]
        for fut in as_completed(futures):
            batch_res, batch_tokens, batch_fb = fut.result()
            with lock:
                cached.update(batch_res)
                total_tokens += batch_tokens
                fallback_count += batch_fb
                completed_batches += 1
                completed_streets += len(batch_res)
                if completed_batches == 1:
                    sample_items = list(batch_res.items())[:5]
                    print(
                        f"  [batch 1 OK] {len(batch_res)} streets, tokens={batch_tokens:,}, sample={sample_items}",
                        flush=True,
                    )
                if completed_batches % checkpoint_every == 0 or completed_batches == len(batches):
                    save_street_categories_atomic(
                        out_path,
                        cached,
                        model=model,
                        total_input_tokens=total_tokens,
                        fallback_count=fallback_count,
                    )
                    elapsed = time.monotonic() - t0
                    rate = completed_streets / elapsed if elapsed > 0 else 0.0
                    est_cost = total_tokens / 1_000_000 * 0.10
                    print(
                        f"  [{completed_batches}/{len(batches)}] {completed_streets}/{len(pending)} streets "
                        f"({rate:.1f} st/s, tokens={total_tokens:,}, est_cost=${est_cost:.3f})",
                        flush=True,
                    )

    payload = save_street_categories_atomic(
        out_path,
        cached,
        model=model,
        total_input_tokens=total_tokens,
        fallback_count=fallback_count,
    )
    print(
        f"Done! Classified {payload['stats']['total']} unique streets "
        f"(mean_conf={payload['stats']['mean_confidence']}, fallbacks={payload['stats']['fallback']}, "
        f"tokens={payload['stats']['total_input_tokens']:,}).",
        flush=True,
    )
    print("Category distribution (unique street names):", payload["stats"]["category_counts"], flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Classify Israeli street names via Google Gemini Decision 2 API."
    )
    parser.add_argument("--streets", type=Path, default=ROOT / "streets.json", help="Path to streets.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data.json", help="Path to data.json (for sector hints)")
    parser.add_argument("--output", type=Path, default=DEFAULT_STREET_CATEGORIES_PATH, help="Output JSON cache path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini Decisions model ID (default: gemini-decision-2)")
    parser.add_argument("--batch-size", type=int, default=50, help="Questions per Decisions API call (1-1000, default: 50)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP workers (default: 6)")
    parser.add_argument("--min-interval", type=float, default=0.0, help="Minimum seconds between requests across workers")
    parser.add_argument("--checkpoint-every", type=int, default=15, help="Save cache every N completed batches")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of pending streets to classify (0=all)")
    parser.add_argument("--force", action="store_true", help="Ignore existing cache and reclassify every street")
    parser.add_argument("--dry-run", action="store_true", help="Print sample request payload & token estimate without calling API")
    args = parser.parse_args(argv)

    if not 1 <= args.batch_size <= 1000:
        raise SystemExit("--batch-size must be between 1 and 1000")

    streets_idx = json.loads(args.streets.read_text(encoding="utf-8"))
    data_rows = json.loads(args.data.read_text(encoding="utf-8")) if args.data.exists() else None
    items = build_street_items(streets_idx, data_rows)

    if args.dry_run:
        sample_batch = items[: min(args.batch_size, 5)]
        payload, _ = build_decision_request(sample_batch, model=args.model)
        est_batches = (len(items) + args.batch_size - 1) // args.batch_size
        print(f"Dry run: {len(items)} unique streets -> {est_batches} batches of {args.batch_size} ({args.model})")
        print(json.dumps(payload, ensure_ascii=False, indent=2)[:2500])
        return

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key:
        raise SystemExit(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Set it in the environment, .env, or GitHub Actions secrets."
        )

    aliases = load_aliases(ROOT / "data" / "mazal_aliases.json")
    fallback_ctx = build_classifier_context(aliases, street_categories={})
    request_fn = make_http_requester(api_key)

    classify_all_streets(
        items,
        args.output,
        request_fn,
        model=args.model,
        batch_size=args.batch_size,
        workers=args.workers,
        force=args.force,
        limit=args.limit,
        checkpoint_every=args.checkpoint_every,
        min_interval_sec=args.min_interval,
        fallback_ctx=fallback_ctx,
    )


if __name__ == "__main__":
    main()
