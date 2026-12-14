"""Unit, data-integrity, and dashboard JS checks for per-city street categories."""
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
    summarize_city_streets,
)
from normalize import load_aliases  # noqa: E402


@pytest.fixture(scope="module")
def cat_ctx():
    aliases = load_aliases(ROOT / "data" / "mazal_aliases.json")
    return build_classifier_context(aliases)


def test_classify_hebrew_all_categories(cat_ctx):
    # Nature (singular, plural, irregular, multi-word)
    assert classify_street("הרקפות", False, cat_ctx) == "nature"
    assert classify_street("הזיתים", False, cat_ctx) == "nature"
    assert classify_street("חלמונית", False, cat_ctx) == "nature"
    assert classify_street("אמנון ותמר", False, cat_ctx) == "nature"

    # Tradition (rabbis, biblical, Hassidic)
    assert classify_street("הרב קוק", False, cat_ctx) == "tradition"
    assert classify_street("רד״ק", False, cat_ctx) == "tradition"
    assert classify_street("בועז", False, cat_ctx) == "tradition"
    assert classify_street("חסידות חב״ד", False, cat_ctx) == "tradition"

    # Security
    assert classify_street("מבצע קדש", False, cat_ctx) == "security"
    assert classify_street("המעפיל", False, cat_ctx) == "security"
    assert classify_street("צבא הגנה לישראל", False, cat_ctx) == "security"

    # Geography
    assert classify_street("נחל צין", False, cat_ctx) == "geography"
    assert classify_street("גוש חלב", False, cat_ctx) == "geography"
    assert classify_street("נוף הגליל", False, cat_ctx) == "geography"

    # Culture & values
    assert classify_street("התקווה", False, cat_ctx) == "culture"
    assert classify_street("ארגמן", False, cat_ctx) == "culture"
    assert classify_street("המלאכה", False, cat_ctx) == "culture"

    # Persons (including names that overlap with animal/plant tokens)
    assert classify_street("גולדה מאיר", False, cat_ctx) == "persons"
    assert classify_street("כהן יעקב", False, cat_ctx) == "persons"
    assert classify_street("זאב ז׳בוטינסקי", False, cat_ctx) == "persons"
    assert classify_street("דבורה עומר", False, cat_ctx) == "persons"

    # Other
    assert classify_street("שם לא מסווג כלשהו", False, cat_ctx) == "other"


def test_classify_arab_and_cross_lingual_fallbacks(cat_ctx):
    assert classify_street("אלזיתון", True, cat_ctx) == "nature"
    assert classify_street("אלזעתר", True, cat_ctx) == "nature"
    assert classify_street("אלאנדלוס", True, cat_ctx) == "geography"
    assert classify_street("אלשאם", True, cat_ctx) == "geography"
    assert classify_street("חטין", True, cat_ctx) == "geography"
    assert classify_street("אלפאראבי", True, cat_ctx) == "persons"
    assert classify_street("טה חוסין", True, cat_ctx) == "persons"
    assert classify_street("אלחנסאה", True, cat_ctx) == "persons"
    assert classify_street("אלשאפעי", True, cat_ctx) == "tradition"
    assert classify_street("אלבוחארי", True, cat_ctx) == "tradition"
    assert classify_street("אלאקסה", True, cat_ctx) == "tradition"
    assert classify_street("אלחלוה", True, cat_ctx) == "tradition"
    assert classify_street("אלסלאם", True, cat_ctx) == "culture"
    assert classify_street("אלרחמה", True, cat_ctx) == "culture"

    # Cross-lingual fallbacks: Hebrew street in Arab town, Arabic street in Mixed city
    assert classify_street("הרקפת", True, cat_ctx) == "nature"
    assert classify_street("דוד בן גוריון", True, cat_ctx) == "persons"
    assert classify_street("אלזיתון", False, cat_ctx) == "nature"
    assert classify_street("אלאקסה", False, cat_ctx) == "tradition"


def test_summarize_city_streets_invariants_and_edge_cases(cat_ctx):
    sample = ["גולדה מאיר", "הרצל", "הרקפות", "נחל צין", "התקווה", "לא ידוע בעליל"]
    res = summarize_city_streets(sample, is_arab=False, ctx=cat_ctx)
    assert set(res["categories"]) == set(CATEGORY_ORDER)
    assert set(res["category_counts"]) == set(CATEGORY_ORDER)
    assert sum(res["category_counts"].values()) == len(sample)
    assert abs(sum(res["categories"].values()) - 100.0) <= 0.5
    assert res["top_category"] == "persons"
    assert res["classified_pct"] == pytest.approx(83.3, abs=0.2)

    all_other = summarize_city_streets(["אחת שתים שלוש", "רביעי חמישי"], False, cat_ctx)
    assert all_other["top_category"] == "other"
    assert all_other["top_category_pct"] == 100.0
    assert all_other["classified_pct"] == 0.0

    empty = summarize_city_streets([], False, cat_ctx)
    assert empty["top_category"] == "other"
    assert sum(empty["category_counts"].values()) == 0
    assert empty["classified_pct"] == 0.0


def test_generated_city_categories_data_integrity():
    data = json.loads((ROOT / "data.json").read_text(encoding="utf-8"))
    data_min = json.loads((ROOT / "data.min.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "meta.json").read_text(encoding="utf-8"))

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

    cat_meta = meta.get("categories")
    assert isinstance(cat_meta, dict)
    assert tuple(cat_meta["order"]) == CATEGORY_ORDER
    assert set(cat_meta["labels"]) == set(CATEGORY_ORDER)
    assert set(cat_meta["national_pct"]) == set(CATEGORY_ORDER)
    assert set(cat_meta["city_avg_pct"]) == set(CATEGORY_ORDER)
    assert {"יהודי", "ערבי", "מעורב"} <= set(cat_meta["sector_avg_pct"])

    # Coverage thresholds per sector
    non_arab = [d for d in data if not d["is_arab"]]
    arab = [d for d in data if d["is_arab"]]
    na_cls = sum(d["streets"] - d["category_counts"]["other"] for d in non_arab) / sum(d["streets"] for d in non_arab) * 100
    ar_cls = sum(d["streets"] - d["category_counts"]["other"] for d in arab) / sum(d["streets"] for d in arab) * 100
    assert na_cls >= 70.0
    assert ar_cls >= 45.0

    # Domain sanity checks
    by_name = {d["name"]: d for d in data}
    assert by_name["אליכין"]["top_category"] == "nature"
    assert by_name["אלעד"]["top_category"] == "tradition"
    assert by_name["בני ברק"]["top_category"] == "tradition"
    assert by_name["מצפה רמון"]["top_category"] == "geography"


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
        "fc",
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
