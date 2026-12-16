"""Unit, Gemini Decision 2 pipeline, data-integrity, and dashboard JS checks for street categories."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from categories import (  # noqa: E402
    CATEGORY_ORDER,
    build_classifier_context,
    classify_street,
    load_street_categories,
    summarize_city_streets,
)
from classify_streets_gemini import (  # noqa: E402
    DECISION_CRITERIA,
    DEFAULT_MODEL,
    DecisionsAPIError,
    build_decision_request,
    build_street_items,
    classify_all_streets,
    classify_single_batch,
    parse_decision_response,
)
from explore_categories import (  # noqa: E402
    export_records_csv,
    filter_street_records,
    load_explorer_dataset,
)
from normalize import load_aliases  # noqa: E402


@pytest.fixture(scope="module")
def heuristic_ctx():
    aliases = load_aliases(ROOT / "data" / "mazal_aliases.json")
    return build_classifier_context(aliases, street_categories={})


def test_classify_hebrew_all_9_categories(heuristic_ctx):
    assert len(CATEGORY_ORDER) == 9

    # Nature (plants, animals, seasons)
    assert classify_street("הרקפות", False, heuristic_ctx) == "nature"
    assert classify_street("הזיתים", False, heuristic_ctx) == "nature"
    assert classify_street("חלמונית", False, heuristic_ctx) == "nature"
    assert classify_street("אמנון ותמר", False, heuristic_ctx) == "nature"
    assert classify_street("הדולפינים", False, heuristic_ctx) == "nature"

    # Tradition (rabbis, biblical, Hassidic)
    assert classify_street("הרב קוק", False, heuristic_ctx) == "tradition"
    assert classify_street("רד״ק", False, heuristic_ctx) == "tradition"
    assert classify_street("רמח״ל", False, heuristic_ctx) == "tradition"
    assert classify_street("בועז", False, heuristic_ctx) == "tradition"
    assert classify_street("חסידות חב״ד", False, heuristic_ctx) == "tradition"

    # Security
    assert classify_street("מבצע קדש", False, heuristic_ctx) == "security"
    assert classify_street("המעפיל", False, heuristic_ctx) == "security"
    assert classify_street("צבא הגנה לישראל", False, heuristic_ctx) == "security"

    # Geography
    assert classify_street("נחל צין", False, heuristic_ctx) == "geography"
    assert classify_street("גוש חלב", False, heuristic_ctx) == "geography"
    assert classify_street("נוף הגליל", False, heuristic_ctx) == "geography"

    # Work, agriculture, crafts & industry
    assert classify_street("המלאכה", False, heuristic_ctx) == "work_agri"
    assert classify_street("הבציר", False, heuristic_ctx) == "work_agri"
    assert classify_street("המסגר", False, heuristic_ctx) == "work_agri"
    assert classify_street("החקלאים", False, heuristic_ctx) == "work_agri"

    # Culture & values
    assert classify_street("התקווה", False, heuristic_ctx) == "culture"
    assert classify_street("ארגמן", False, heuristic_ctx) == "culture"
    assert classify_street("כינור", False, heuristic_ctx) == "culture"
    assert classify_street("תשרי", False, heuristic_ctx) == "culture"

    # Local landmarks, neighborhoods & civic institutions
    assert classify_street("מגדל המים", False, heuristic_ctx) == "landmarks"
    assert classify_street("שיכון עממי", False, heuristic_ctx) == "landmarks"
    assert classify_street("בית אבות משען", False, heuristic_ctx) == "landmarks"
    assert classify_street("אזור הסיטי", False, heuristic_ctx) == "landmarks"

    # Persons (including names overlapping with flora/fauna tokens)
    assert classify_street("גולדה מאיר", False, heuristic_ctx) == "persons"
    assert classify_street("כהן יעקב", False, heuristic_ctx) == "persons"
    assert classify_street("זאב ז׳בוטינסקי", False, heuristic_ctx) == "persons"
    assert classify_street("דבורה עומר", False, heuristic_ctx) == "persons"

    # Other
    assert classify_street("שם לא מסווג כלשהו", False, heuristic_ctx) == "other"


def test_classify_arab_and_cross_lingual_fallbacks(heuristic_ctx):
    assert classify_street("אלזיתון", True, heuristic_ctx) == "nature"
    assert classify_street("אלזעתר", True, heuristic_ctx) == "nature"
    assert classify_street("אלביאדר", True, heuristic_ctx) == "work_agri"
    assert classify_street("אלאנדלוס", True, heuristic_ctx) == "geography"
    assert classify_street("אלשאם", True, heuristic_ctx) == "geography"
    assert classify_street("חטין", True, heuristic_ctx) == "geography"
    assert classify_street("חארת אלשרקיה", True, heuristic_ctx) == "landmarks"
    assert classify_street("אלפאראבי", True, heuristic_ctx) == "persons"
    assert classify_street("טה חוסין", True, heuristic_ctx) == "persons"
    assert classify_street("אלחנסאה", True, heuristic_ctx) == "persons"
    assert classify_street("אלשאפעי", True, heuristic_ctx) == "tradition"
    assert classify_street("אלבוחארי", True, heuristic_ctx) == "tradition"
    assert classify_street("אלאקסה", True, heuristic_ctx) == "tradition"
    assert classify_street("אלחלוה", True, heuristic_ctx) == "tradition"
    assert classify_street("אלסלאם", True, heuristic_ctx) == "culture"
    assert classify_street("אלרחמה", True, heuristic_ctx) == "culture"

    # Cross-lingual fallbacks
    assert classify_street("הרקפת", True, heuristic_ctx) == "nature"
    assert classify_street("דוד בן גוריון", True, heuristic_ctx) == "persons"
    assert classify_street("אלזיתון", False, heuristic_ctx) == "nature"
    assert classify_street("אלאקסה", False, heuristic_ctx) == "tradition"


def test_gemini_lookup_overrides_heuristic(tmp_path):
    cache_path = tmp_path / "street_categories.json"
    cache_path.write_text(
        json.dumps(
            {
                "version": 2,
                "model": "gemini-decision-2",
                "taxonomy": list(CATEGORY_ORDER),
                "updated_at": "2026-12-16",
                "streets": {
                    "שם נדיר לדוגמה": ["landmarks", 0.94],
                    "אלע׳אר": ["nature", 0.89],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cats, confs, meta = load_street_categories(cache_path)
    assert cats == {"שם נדיר לדוגמה": "landmarks", "אלע׳אר": "nature"}
    assert confs["שם נדיר לדוגמה"] == pytest.approx(0.94)
    assert meta["model"] == "gemini-decision-2"

    ctx = build_classifier_context({}, street_categories_path=cache_path)
    assert classify_street("שם נדיר לדוגמה", False, ctx) == "landmarks"
    assert classify_street("אלע׳אר", True, ctx) == "nature"
    # Still falls back for unseen streets
    assert classify_street("הרקפות", False, ctx) == "nature"


def test_gemini_decision_2_request_parse_and_resilience(tmp_path, heuristic_ctx):
    streets_idx = {
        "loc": [
            [10, "בני ברק", 32.08, 34.83, "עיר", "תל אביב", 1],
            [20, "אום אל-פחם", 32.51, 35.15, "עיר", "חיפה", 1],
        ],
        "st": [
            ["הרב קוק", ["הרב קוק", "רחוב הרב קוק"], [0]],
            ["אלביאדר", ["אלביאדר", "אל ביאדר"], [1]],
            ["שמות בעייתי", ["שמות בעייתי"], [0]],
        ],
    }
    data_rows = [
        {"code": 10, "sector": "יהודי"},
        {"code": 20, "sector": "ערבי"},
    ]
    items = build_street_items(streets_idx, data_rows)
    assert len(items) == 3
    assert items[0]["sector_hint"] == "Jewish"
    assert items[1]["sector_hint"] == "Arab"
    assert items[1]["is_arab_majority"] is True

    # Schema check for POST /v1beta/decisions
    payload, key_map = build_decision_request(items[:2], model=DEFAULT_MODEL)
    assert payload["model"] == "gemini-decision-2"
    assert isinstance(payload["input"], str) and len(payload["input"]) > 100
    assert set(payload["questions"]) == {"q0", "q1"}
    for qk, qobj in payload["questions"].items():
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", qk)
        assert qobj["type"] == "choice"
        assert set(qobj["criteria"]) == set(CATEGORY_ORDER) == set(DECISION_CRITERIA)

    fake_resp = {
        "answers": {
            "q0": {"type": "choice", "choice": "tradition", "confidence": 0.9912},
            "q1": {"type": "choice", "choice": "work_agri", "confidence": 0.9346},
        },
        "usage": {"total_input_tokens": 1234, "total_output_tokens": 0},
    }
    parsed, toks = parse_decision_response(fake_resp, key_map)
    assert parsed == {"הרב קוק": ["tradition", 0.991], "אלביאדר": ["work_agri", 0.935]}
    assert toks == 1234

    # Safety-block bisection: a 400 safety error on a 3-street batch isolates only the blocked item
    calls = 0

    def fake_requester(req_payload):
        nonlocal calls
        calls += 1
        qs = req_payload["questions"]
        if any("שמות בעייתי" in q["instructions"] for q in qs.values()):
            raise DecisionsAPIError(400, "Blocked due to safety policy", "safety")
        answers = {}
        for qk, q in qs.items():
            if "הרב קוק" in q["instructions"]:
                answers[qk] = {"type": "choice", "choice": "tradition", "confidence": 0.99}
            else:
                answers[qk] = {"type": "choice", "choice": "work_agri", "confidence": 0.92}
        return {"answers": answers, "usage": {"total_input_tokens": 500, "total_output_tokens": 0}}

    res, toks2, fb = classify_single_batch(items, fake_requester, fallback_ctx=heuristic_ctx)
    assert res["הרב קוק"] == ["tradition", 0.99]
    assert res["אלביאדר"] == ["work_agri", 0.92]
    assert res["שמות בעייתי"] == ["other", 0.0]
    assert fb == 1
    assert toks2 > 0

    # Incremental caching & resume
    out_file = tmp_path / "street_categories.json"
    calls_before = calls
    p1 = classify_all_streets(
        items[:2],
        out_file,
        fake_requester,
        batch_size=2,
        workers=1,
        fallback_ctx=heuristic_ctx,
    )
    assert p1["stats"]["total"] == 2
    assert calls == calls_before + 1

    # Second pass with identical items makes 0 API calls
    calls_mid = calls
    p2 = classify_all_streets(
        items[:2],
        out_file,
        fake_requester,
        batch_size=2,
        workers=1,
        fallback_ctx=heuristic_ctx,
    )
    assert p2["stats"]["total"] == 2
    assert calls == calls_mid


def test_summarize_city_streets_invariants_and_edge_cases(heuristic_ctx):
    sample = ["גולדה מאיר", "הרצל", "הרקפות", "נחל צין", "הבציר", "מגדל המים", "לא ידוע בעליל"]
    res = summarize_city_streets(sample, is_arab=False, ctx=heuristic_ctx)
    assert set(res["categories"]) == set(CATEGORY_ORDER)
    assert set(res["category_counts"]) == set(CATEGORY_ORDER)
    assert sum(res["category_counts"].values()) == len(sample)
    assert abs(sum(res["categories"].values()) - 100.0) <= 0.5
    assert res["top_category"] == "persons"
    assert res["classified_pct"] == pytest.approx(85.7, abs=0.2)

    all_other = summarize_city_streets(["אחת שתים שלוש", "רביעי חמישי"], False, heuristic_ctx)
    assert all_other["top_category"] == "other"
    assert all_other["top_category_pct"] == 100.0
    assert all_other["classified_pct"] == 0.0

    empty = summarize_city_streets([], False, heuristic_ctx)
    assert empty["top_category"] == "other"
    assert sum(empty["category_counts"].values()) == 0
    assert empty["classified_pct"] == 0.0


def test_generated_city_categories_data_integrity():
    data = json.loads((ROOT / "data.json").read_text(encoding="utf-8"))
    data_min = json.loads((ROOT / "data.min.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "meta.json").read_text(encoding="utf-8"))
    streets_idx = json.loads((ROOT / "streets.json").read_text(encoding="utf-8"))
    examples = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))

    assert data == data_min
    assert len(data) >= 180

    for d in data:
        assert "categories" in d and "category_counts" in d, d["name"]
        assert set(d["categories"]) == set(CATEGORY_ORDER), d["name"]
        assert set(d["category_counts"]) == set(CATEGORY_ORDER), d["name"]
        assert sum(d["category_counts"].values()) == d["streets"], d["name"]
        assert all(0.0 <= v <= 100.0 for v in d["categories"].values()), d["name"]
        assert 99.5 <= sum(d["categories"].values()) <= 100.5, d["name"]
        assert d["top_category"] in CATEGORY_ORDER, d["name"]
        assert 0.0 <= d["top_category_pct"] <= 100.0, d["name"]
        assert 0.0 <= d["classified_pct"] <= 100.0, d["name"]

    # Per-street categories & confidence parallel arrays in streets.json
    assert tuple(streets_idx.get("cat_order", [])) == CATEGORY_ORDER
    assert len(streets_idx.get("st_cat", [])) == len(streets_idx["st"])
    assert all(isinstance(ci, int) and 0 <= ci < len(CATEGORY_ORDER) for ci in streets_idx["st_cat"])
    assert len(streets_idx.get("st_conf", [])) == len(streets_idx["st"])
    assert all(isinstance(cf, int) and (-1 <= cf <= 100) for cf in streets_idx["st_conf"])

    # Examples & top_shared carry valid categories
    assert all(ex.get("category") in CATEGORY_ORDER for ex in examples)
    assert all(ts.get("category") in CATEGORY_ORDER for ts in meta.get("top_shared", []))

    cat_meta = meta.get("categories")
    assert isinstance(cat_meta, dict)
    assert tuple(cat_meta["order"]) == CATEGORY_ORDER
    assert set(cat_meta["labels"]) == set(CATEGORY_ORDER)
    assert set(cat_meta["national_pct"]) == set(CATEGORY_ORDER)
    assert set(cat_meta["city_avg_pct"]) == set(CATEGORY_ORDER)
    assert {"יהודי", "ערבי", "מעורב"} <= set(cat_meta["sector_avg_pct"])
    assert set(cat_meta.get("per_category_stats", {})) == set(CATEGORY_ORDER)
    assert sum(v["unique_streets"] for v in cat_meta["per_category_stats"].values()) == len(streets_idx["st"])
    buckets = cat_meta.get("confidence_buckets") or []
    assert len(buckets) == 6
    if cat_meta.get("classifier") == "gemini-decision-2":
        assert sum(b["count"] for b in buckets) == len(streets_idx["st"])

    # Coverage thresholds per sector (higher floor when Gemini Decision 2 cache is populated)
    non_arab = [d for d in data if not d["is_arab"]]
    arab = [d for d in data if d["is_arab"]]
    na_cls = sum(d["streets"] - d["category_counts"]["other"] for d in non_arab) / sum(d["streets"] for d in non_arab) * 100
    ar_cls = sum(d["streets"] - d["category_counts"]["other"] for d in arab) / sum(d["streets"] for d in arab) * 100
    if cat_meta.get("classifier") == "gemini-decision-2":
        assert na_cls >= 85.0
        assert ar_cls >= 75.0
        assert cat_meta["gemini_classified_unique"] >= len(streets_idx["st"]) * 0.99
    else:
        assert na_cls >= 70.0
        assert ar_cls >= 45.0

    # Domain sanity checks
    by_name = {d["name"]: d for d in data}
    assert by_name["אליכין"]["top_category"] == "nature"
    assert by_name["אלעד"]["top_category"] == "tradition"
    assert by_name["בני ברק"]["top_category"] == "tradition"
    assert by_name["מצפה רמון"]["top_category"] == "geography"


def test_explore_categories_cli_helpers(tmp_path):
    ds = load_explorer_dataset(ROOT)
    assert len(ds["records"]) > 10000
    low = filter_street_records(ds["records"], max_conf=0.54, sort_by="conf_asc")
    assert low and all(r["confidence"] <= 0.54 for r in low)
    arab_work = filter_street_records(ds["records"], category="work_agri", sector="ערבי", sort_by="common")
    assert arab_work and all(r["category"] == "work_agri" and r["sector"] == "ערבי" for r in arab_work)
    csv_out = tmp_path / "slice.csv"
    export_records_csv(arab_work[:10], csv_out)
    lines = csv_out.read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == min(10, len(arab_work)) + 1


def test_dashboard_html_and_js_syntax():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    for req_id in (
        "sec-categories",
        "cCatOverviewPie",
        "cCatSectors",
        "cat-sec-legend",
        "cmp-city-a",
        "cmp-city-b",
        "cCmpA",
        "cCmpB",
        "cmp-legend",
        "cCmpDiff",
        "cat-leaderboard",
        "cCatLeaders",
        "cat-diagnostics",
        "cCatConfHist",
        "cat-depth-tb",
        "cat-explorer",
        "exp-cat-pills",
        "exp-q",
        "exp-sec",
        "exp-rarity",
        "exp-conf",
        "exp-sort",
        "exp-tb",
        "exp-csv",
        "exp-audit-btn",
        "map-cat-focus",
        "fc",
        "ex-cat-filter",
        "modal-compare",
    ):
        assert f'id="{req_id}"' in html, f"Missing element id={req_id!r} in index.html"

    # Mobile & layout regression guards
    style_match = re.search(r"<style>(.*?)</style>", html, re.S)
    assert style_match is not None
    css = style_match.group(1)
    assert "overflow-x:clip" in css
    assert "overflow-x:hidden" not in css
    assert "#sec-table table{min-width:640px" in css
    assert "#sec-table thead th:nth-child(1)" in css
    assert "table{min-width:650px" not in css
    assert "\n  thead th:nth-child(1)" not in css
    assert ".grid-2,.map-layout,.cat-overview-grid,.cmp-grid{grid-template-columns:minmax(0,1fr)}" in css

    scripts = re.findall(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    node_bin = shutil.which("node")
    assert node_bin is not None, "node executable is required to syntax-check index.html"
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as tmp:
        tmp.write(scripts[0])
        tmp.flush()
        subprocess.check_call([node_bin, "--check", tmp.name])
