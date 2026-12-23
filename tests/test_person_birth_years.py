"""Unit and data-integrity tests for person birth year enrichment pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_person_birth_years import (  # noqa: E402
    CONFIRMED_LIVING_HONOREES,
    evaluate_living_homonym,
    generate_title_candidates,
    parse_hewiki_birth_cat,
    parse_hewiki_death_cat,
    parse_hewiki_extract_dates,
    parse_marc_date,
    parse_wikidata_time_claims,
    tokens_match_title,
)
from mazal_birth_lookup import (  # noqa: E402
    parse_marc_date_extended,
    parse_openlib_dc_string,
    select_best_mazal_candidate,
    strict_marc_person_match,
    verify_nli_openlib_heading,
)

STREETS_JSON = ROOT / "streets.json"
OUT_CSV = ROOT / "data" / "person_birth_years.csv"
CITY_CSV = ROOT / "data" / "diversity_analysis" / "city_person_birth_years.csv"
SUMMARY_JSON = ROOT / "data" / "diversity_analysis" / "person_birth_years_summary.json"
CHART_HTML = ROOT / "data" / "diversity_analysis" / "chart_person_birth_years.html"


# ---------------------------------------------------------------------------
# Unit tests for parsers & guards
# ---------------------------------------------------------------------------
def test_parse_wikidata_time_claims_rank_and_precision() -> None:
    claims = [
        {
            "rank": "deprecated",
            "mainsnak": {
                "snaktype": "value",
                "datavalue": {"type": "time", "value": {"time": "-0907-00-00T00:00:00Z", "precision": 9}},
            },
        },
        {
            "rank": "normal",
            "mainsnak": {
                "snaktype": "value",
                "datavalue": {"type": "time", "value": {"time": "-1040-00-00T00:00:00Z", "precision": 9}},
            },
        },
        {
            "rank": "preferred",
            "mainsnak": {
                "snaktype": "value",
                "datavalue": {"type": "time", "value": {"time": "-1039-00-00T00:00:00Z", "precision": 9}},
            },
        },
    ]
    res = parse_wikidata_time_claims(claims)
    assert res["year"] == -1039
    assert res["precision"] == "exact"
    assert res["rank"] == "preferred"

    century_claim = [
        {
            "rank": "normal",
            "mainsnak": {
                "snaktype": "value",
                "datavalue": {"type": "time", "value": {"time": "+0150-00-00T00:00:00Z", "precision": 7}},
            },
        }
    ]
    res_c = parse_wikidata_time_claims(century_claim)
    assert res_c["year"] == 150
    assert res_c["precision"] == "century"

    decade_claim = [
        {
            "rank": "normal",
            "mainsnak": {
                "snaktype": "value",
                "datavalue": {"type": "time", "value": {"time": "+1880-00-00T00:00:00Z", "precision": 8}},
            },
        }
    ]
    assert parse_wikidata_time_claims(decade_claim)["precision"] == "decade"


def test_parse_hewiki_categories() -> None:
    assert parse_hewiki_birth_cat(["קטגוריה:ישראלים שנולדו ב-1933"]) == (1933, "exact", None)
    assert parse_hewiki_birth_cat(["קטגוריה:ילידי 980"]) == (980, "exact", None)
    assert parse_hewiki_birth_cat(['קטגוריה:ילידי 356 לפנה"ס']) == (-356, "exact", None)
    assert parse_hewiki_birth_cat(["קטגוריה:ילידי המאה ה-11"]) == (None, "century", 1050)
    assert parse_hewiki_death_cat(["קטגוריה:נפטרים ב-1204"]) == 1204
    assert parse_hewiki_death_cat(['קטגוריה:נפטרים ב-44 לפנה"ס']) == -44


def test_parse_hewiki_extract_dates() -> None:
    b, d = parse_hewiki_extract_dates(
        'דוד בן-גוריון (16 באוקטובר 1886, י"ז בתשרי ה\'תרמ"ז – 1 בדצמבר 1973, ו\' בכסלו ה\'תשל"ד) היה פוליטיקאי.'
    )
    assert (b, d) == (1886, 1973)

    b2, d2 = parse_hewiki_extract_dates(
        'רבי שלמה יצחקי, רש"י (ד\'ת"ת, 1040 בערך – כ"ט בתמוז ד\'תתס"ה, 13 ביולי 1105), היה תלמיד חכם.'
    )
    assert (b2, d2) == (1040, 1105)

    b3, d3 = parse_hewiki_extract_dates('עלי בן אבי טאלב (599 (600) – 661 לערך) היה בן דודו.')
    assert (b3, d3) == (599, 661)

    b4, d4 = parse_hewiki_extract_dates('דוד ("דדי") שמחי (נולד ב-25 במרץ 1965) הוא קצין צבא ישראלי.')
    assert (b4, d4) == (1965, None)


def test_parse_marc_date() -> None:
    assert parse_marc_date("1876-1919") == (1876, 1919)
    assert parse_marc_date("1918-") == (1918, None)
    assert parse_marc_date("נפטר בערך 560") == (None, 560)


def test_tokens_match_title_and_abu_guard() -> None:
    assert tokens_match_title("יצחק שדה", "יצחק שדה")
    assert tokens_match_title("מנוחין אוריאל", "אוריאל מנוחין")
    assert tokens_match_title("דוד בן גוריון", "דוד בן-גוריון")
    assert tokens_match_title("אבו בכר", "אבו בכר")
    # Kunya adjacency guard blocks reversed 'סברי אבו עלם'
    assert not tokens_match_title("אבו סברי", "סברי אבו עלם")
    # Reject partial match
    assert not tokens_match_title("יצחק שדה", "יצחק רבין")


def test_generate_title_candidates_blocks_bare_baron_collapse() -> None:
    cands = generate_title_candidates("ברון עקיבא", "persons", ["ברון עקיבא"])
    assert "עקיבא" not in cands
    rab_cands = generate_title_candidates("רבי עקיבא", "tradition", ["רבי עקיבא"])
    assert "עקיבא" in rab_cands


def test_evaluate_living_homonym() -> None:
    assert evaluate_living_homonym(
        birth_year=1954, has_death_evidence=False, raw_variants=['ד"ר מלכה שפיגל'], desc_he="זמרת ישראלית"
    )
    assert not evaluate_living_homonym(
        birth_year=1964, has_death_evidence=True, raw_variants=["רונית אלקבץ"], desc_he="שחקנית ובמאית ישראלית"
    )
    assert not evaluate_living_homonym(
        birth_year=1886, has_death_evidence=False, raw_variants=["דוד בן גוריון"], desc_he="מדינאי ישראלי"
    )


# ---------------------------------------------------------------------------
# Output data integrity tests
# ---------------------------------------------------------------------------
def test_outputs_exist_and_match_streets_count() -> None:
    for p in (OUT_CSV, CITY_CSV, SUMMARY_JSON, CHART_HTML):
        assert p.exists(), f"Missing output: {p}"

    st = json.loads(STREETS_JSON.read_text(encoding="utf-8"))
    cat_order = st["cat_order"]
    expected = sum(1 for c in st["st_cat"] if cat_order[c] in ("persons", "tradition"))

    df = pd.read_csv(OUT_CSV)
    assert len(df) == expected == 9060

    city_df = pd.read_csv(CITY_CSV)
    assert len(city_df) == 194

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert summary["coverage"]["persons"]["matched_exact_occ_pct"] >= 60.0

    html = CHART_HTML.read_text(encoding="utf-8")
    assert "<svg" in html
    assert "NaN" not in html
    assert "undefined" not in html


def test_anchor_figures_and_negative_guards() -> None:
    df = pd.read_csv(OUT_CSV).set_index("norm_name")

    expected_exact = {
        "דוד בן גוריון": {1886},
        "בנימין זאב הרצל": {1860},
        "חיים נחמן ביאליק": {1873},
        "נעמי שמר": {1930},
        "רמב״ם": {1135, 1138},
        "רש״י": {1040},
        "אבן סינא": {980},
        "שבזי": {1619},
        "מנוחין אוריאל": {1933},
        "רונית אלקבץ": {1964},
        "בר יהודה": {1895, 1897},
        "נחום ניר רפאלקס": {1884},
        "יעקב פרי": {1915},
        "אהרן צ׳חנובר": {1947},
    }
    for name, valid_years in expected_exact.items():
        row = df.loc[name]
        assert row["status"] == "matched", f"{name} status={row['status']}"
        assert int(row["birth_year"]) in valid_years, f"{name} got {row['birth_year']}"

    abu_ubayda = df.loc["אבו עוביידה"]
    assert abu_ubayda["status"] == "matched"
    assert 575 <= int(abu_ubayda["birth_year"]) <= 595

    for blocked in (
        "יעלון",
        "מלכה שפיגל",
        "מנדלה",
        "פיק״א",
        "שבטי ישראל",
        "שבת",
        "שמחי דוד",
        "ברון עקיבא",
        "אבו סברי",
        "אבו ג׳לאל",
    ):
        row = df.loc[blocked]
        assert row["status"] != "matched", f"{blocked} should not be matched (got {row['birth_year']} -> {row['hewiki_title']})"


def test_birth_year_bounds_lifespans_and_living_guard() -> None:
    df = pd.read_csv(OUT_CSV)
    m = df[df["status"] == "matched"].copy()
    assert len(m) > 2500

    by = pd.to_numeric(m["birth_year"])
    assert (by >= -2500).all()
    assert (by <= 2020).all()

    both = m[(m["is_biblical"] == 0) & m["death_year"].notna()].copy()
    span = pd.to_numeric(both["death_year"]) - pd.to_numeric(both["birth_year"])
    assert (span >= 0).all()
    assert (span <= 125).all()

    # Check non-allowlisted matches born >= 1940 have death evidence
    post1940 = m[(by >= 1940) & (m["has_death_evidence"] == 0)]
    bad = post1940[~post1940["norm_name"].isin(CONFIRMED_LIVING_HONOREES)]
    assert len(bad) == 0, f"Unexpected living matches: {bad[['norm_name', 'birth_year', 'hewiki_title']].to_dict('records')}"


# ---------------------------------------------------------------------------
# NLI MAZAL (מז״ל) unit & data integrity tests
# ---------------------------------------------------------------------------
def test_parse_marc_date_extended() -> None:
    assert parse_marc_date_extended("", "1876-05-21", "1919-05-15") == (1876, 1919, "046")
    assert parse_marc_date_extended("", "-0160", "") == (-160, None, "046")
    assert parse_marc_date_extended("1880-1937")[0:2] == (1880, 1937)
    assert parse_marc_date_extended("1953-")[0:2] == (1953, None)
    assert parse_marc_date_extended("בערך 1450-בערך 1516")[0:2] == (1450, 1516)
    assert parse_marc_date_extended("1210 or 1211-1288")[0:2] == (1210, 1288)
    # Death-only & century-only must NOT yield birth years
    assert parse_marc_date_extended("-135")[0] is None
    assert parse_marc_date_extended("נפטר 1937")[0] is None
    assert parse_marc_date_extended("המאה ה-14")[0] is None
    assert parse_marc_date_extended("active 2nd century")[0] is None
    assert parse_marc_date_extended("", "01", "")[0] is None


def test_strict_marc_person_match() -> None:
    assert strict_marc_person_match("ארגוב אליעזר", "ארגוב, אליעזר,")
    assert strict_marc_person_match("ד״ר אלי נחמיאס", "נחמיאס, אלי,")
    assert strict_marc_person_match("הרב אליהו זוזות", "זוזות, אליהו בן ברוך,")
    assert strict_marc_person_match("פרץ י ל", "פרץ, יצחק ליבוש,")
    # Patronymic collisions rejected
    assert not strict_marc_person_match("אפרתי שמחה", "אפרתי, שמעון בן שמחה,")
    assert not strict_marc_person_match("אלשיך יוסף", "אלשיך, שלום בן יוסף,")
    # Kin-word first given-name guard
    assert not strict_marc_person_match("רבי יהושע בן חנניה", "יהושע, יעקב בן חנניה,")
    # Surname mismatch rejected
    assert not strict_marc_person_match("יוסף גרשון", "הורביץ, יוסף גרשון,")
    # Compound-surname bare 2-word guard
    assert not strict_marc_person_match("בן אריה", "בן אריה (אפק)")
    assert not strict_marc_person_match("בן אריה", "בן אריה,")
    # Vowel/double-letter false matches rejected
    assert not strict_marc_person_match("גרין יונה", "גורן, יונה,")
    assert not strict_marc_person_match("א דורי", "דרורי, אמיר,")
    assert not strict_marc_person_match("ביילי חיים", "בלוי, יוסף חיים,")
    assert not strict_marc_person_match("קול יהודה", "קיל, יהודה,")


def test_select_best_mazal_candidate() -> None:
    pick, reason = select_best_mazal_candidate([
        {"heading_a": "שטרן, יאיר,", "raw_d": "1942-", "birth_year": 1942, "death_year": None, "count": 2},
    ])
    assert pick is None and reason == "living_or_undated"

    pick, reason = select_best_mazal_candidate([
        {"heading_a": "שטרן, יאיר,", "raw_d": "1907-1942", "birth_year": 1907, "death_year": 1942, "count": 1},
        {"heading_a": "שטרן, יאיר,", "raw_d": "1942-", "birth_year": 1942, "death_year": None, "count": 2},
    ])
    assert pick is not None and pick["birth_year"] == 1907 and reason == "unique"

    pick, reason = select_best_mazal_candidate([
        {"heading_a": "איש, פלוני,", "raw_d": "1880-1950", "birth_year": 1880, "death_year": 1950, "count": 1},
        {"heading_a": "איש, פלוני,", "raw_d": "1920-1990", "birth_year": 1920, "death_year": 1990, "count": 1},
    ])
    assert pick is None and reason == "mazal_ambiguous"

    # Competing living homonym requires explicit death_year on surviving candidates
    pick, reason = select_best_mazal_candidate([
        {"heading_a": "הלל, יעקב בן משה", "raw_d": "1945-", "birth_year": 1945, "death_year": None, "count": 3},
        {"heading_a": "הלל, יעקב", "raw_d": "1913-", "birth_year": 1913, "death_year": None, "count": 1},
    ])
    assert pick is None and reason == "living_or_undated"


def test_mazal_anchors_guards_and_summary() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert "mazal_enrichment" in summary
    me = summary["mazal_enrichment"]
    assert me["newly_matched_unique"] >= 150

    df = pd.read_csv(OUT_CSV).set_index("norm_name")
    assert {"mazal_heading", "mazal_j9u"}.issubset(df.columns)

    expected = {
        "ד״ר אלי נחמיאס": 1948,
        "סטרכילביץ צבי": 1880,
        "ראובן מס": 1894,
        "ארגוב אליעזר": 1920,
        "הרב אליהו זוזות": 1916,
        "יאיר שטרן": 1907,
        "חנית קיקוס": 1976,
        "גרין יונה": 1917,
    }
    for name, yr in expected.items():
        row = df.loc[name]
        assert row["status"] == "matched", f"{name} status={row['status']}"
        assert int(row["birth_year"]) == yr, f"{name} got {row['birth_year']}"

    # Patronymic / namesake / Hamas / compound-surname rejections
    assert df.loc["אפרתי שמחה"]["birth_year"] != 1920
    assert df.loc["אלשיך יוסף"]["birth_year"] != 1859
    assert df.loc["אבו עובדיה"]["status"] != "matched"
    assert df.loc["בן אריה"]["status"] != "matched"
    assert df.loc["חיים שפירא (מתמטיקאי)"]["status"] != "matched"
    assert df.loc["רבי יהושע בן חנניה"]["status"] != "matched"
    assert df.loc["רבי פינחס בן יאיר"]["status"] != "matched"
    assert df.loc["א דורי"]["status"] != "matched"
    assert df.loc["יוסף גרשון"]["status"] != "matched"


def test_parse_openlib_dc_and_extended_dates() -> None:
    assert parse_marc_date_extended("1210 أو 1211-1288")[0:2] == (1210, 1288)
    assert parse_marc_date_extended("approximately 1515-approximately 1580")[0:2] == (1515, 1580)
    assert parse_openlib_dc_string("Unterman, Isser Yehuda, 1886-1976 -- Photographs") == [
        ("Unterman, Isser Yehuda", "1886-1976")
    ]
    assert parse_openlib_dc_string("ابن النفيس، علي بن ابي الحزم، 1210 أو 1211-1288") == [
        ("ابن النفيس، علي بن ابي الحزم", "1210 أو 1211-1288")
    ]
    assert parse_openlib_dc_string("ישראל, מסלנט, 1810-1883$$Qישראל, מסלנט, 1810-1883") == [
        ("ישראל, מסלנט", "1810-1883")
    ]
    assert parse_openlib_dc_string("Soviet Union -- History -- 1925-1953") == []


def test_verify_nli_openlib_heading_multilingual() -> None:
    pos = [
        ("א שאפיעי", "الشافعي، محمد بن ادريس", "ara_epithet"),
        ("הרב אונטרמן", "Unterman, Isser Yehuda", "lat_rabbinic"),
        ("הרב מסלנט", "ישראל, מסלנט", "heb_rabbinic"),
        ("אבן אלנפיס", "ابن النفيس، علي بن ابي الحزم", "ara"),
        ("ח׳ליל אלסכאכיני", "السكاكينى، خليل", "ara"),
        ("אל פראבי", "الفارابي", "ara_epithet"),
        ("יוסף הנשיא", "Nasi, Joseph", "lat"),
        ("הרב אלמושנינו", "אלמושנינו, משה בן ברוך", "heb_rabbinic"),
        ("לוין אפשטין", "לוין-אפשטין, אליהו זאב בן שמואל", "heb_compound"),
        ("נלסון מנדילא", "Mandela, Nelson", "lat"),
        ("כהן דוד הנזיר", "כהן, דוד בן יוסף יוזפא", "heb"),
    ]
    for street, head, exp_kind in pos:
        ok, kind = verify_nli_openlib_heading(street, head)
        assert ok and kind == exp_kind, f"{street} vs {head}: got ({ok}, {kind})"

    neg = [
        ("שחם מאיר", "שחם, רינה"),
        ("שחם מאיר", "ינאי, מאיר"),
        ("גולד יעקב", "Gold, Wolf"),
        ("יוסף שהרי", "Stalin, Joseph"),
        ("הרב שאולזון", "בר שאול, אלימלך"),
        ("אבו זאיד", "Zāyid ibn Sulṭān Āl Nahayyān"),
        ("אבו חצירה", "אבוחצירא, אהרן"),
        ("דמשק אליעזר", "דמשק, יוסף בן אליעזר"),
        ("הרב טולידנו", "טולידאנו, שלמה בן חביב"),
        ("הרב גביזון", "גביזון, רות"),
        ("הרב קוסובסקי", "קוסובסקי-שחור, יצחק בן שאול"),
    ]
    for street, head in neg:
        ok, _ = verify_nli_openlib_heading(street, head)
        assert not ok, f"False positive: {street} vs {head}"


def test_m4_openlib_cached_anchors_and_guards() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    me = summary["mazal_enrichment"]
    assert me["by_channel"]["nli_openlibrary_api"] >= 20
    assert me["nli_openlib_cached_total"] >= 500
    assert me["nli_openlib_remaining_uncached"] == 0

    df = pd.read_csv(OUT_CSV).set_index("norm_name")
    m4_expected = {
        "א שאפיעי": 767,
        "אבן אלנפיס": 1210,
        "אחמד בן חנבל": 780,
        "אבן סירין": 653,
        "אבן אלרושד": 1126,
        "אום קולת׳ום": 1898,
        "איבראהים טוקאן": 1905,
        "הרב אונטרמן יהודה": 1886,
        "אביר מרק": 1928,
        "אבן חביב": 1654,
        "אל בוח׳ארי": 810,
        "הרב אונטרמן": 1886,
        "יוסף הנשיא": 1520,
        "אל פראבי": 874,
        "ח׳ליל אלסכאכיני": 1878,
        "אמיל גרינצוויג": 1948,
        "אסנת בראזני": 1590,
        "גברן חליל גברן": 1883,
        "ויל קורט": 1900,
        "חאפז אברהים": 1871,
        "טאהה חוסיין": 1889,
        "יהודה ברקאן": 1945,
        "יוסף רוט": 1894,
        "כהן דוד הנזיר": 1887,
        "כי טוב": 1912,
        "דלה פרגולה": 1876,
        "חמיאל יצחק": 1917,
        "חן ארנסט": 1906,
        "נלסון מנדילא": 1918,
        "סולטן סולימאן": 1494,
        "עלי אבי טאלב": 600,
        "עבד אלנאסר": 1918,
        "סולטאן אלאטרש": 1891,
        "קרוק גלעד דורותיה": 1920,
        "שמידט יוסף": 1904,
        "רבי משה אלבז": 1823,
    }
    for name, yr in m4_expected.items():
        row = df.loc[name]
        assert row["status"] == "matched", f"{name} status={row['status']}"
        assert int(row["birth_year"]) == yr, f"{name} got {row['birth_year']}"

    for blocked in (
        "שחם מאיר",
        "גולד יעקב",
        "יוסף שהרי",
        "הרב שאולזון",
        "אבו זאיד",
        "אבו חצירה",
        "דמשק אליעזר",
        "בריקת עלי",
        "הרב גביזון",
        "הרב קוסובסקי",
        "הרב צוקרמן",
        "הרב זילברמן",
        "הרב אורנשטיין",
        "הרב גריינימן",
        "הרב רוזנטל דוד",
        "הלל יעקב",
        "הרב יעקב גבאי",
        "בורנשטיין צבי",
    ):
        assert df.loc[blocked]["status"] != "matched", f"{blocked} should not be matched"
