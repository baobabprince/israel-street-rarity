"""Unit tests for the Arabic-transliteration lookup (issue #17). Offline."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import arabic_translit_lookup  # noqa: E402
from arabic_translit_lookup import (  # noqa: E402
    ARABIC_PATTERN,
    arabic_variants,
    build_benchmark,
    evaluate,
    match_score,
    norm_arabic,
)


def _has(name: str, expected_arabic: str) -> bool:
    return norm_arabic(expected_arabic) in [norm_arabic(v) for v in arabic_variants(name)]


def test_primary_transliteration() -> None:
    assert arabic_variants("עומר בן אלח׳טאב")[0] == "عمر بن الخطاب"
    assert arabic_variants("אלשאפעי")[0] == "الشافعي"
    assert arabic_variants("אלזהראא")[0] == "الزهراء"
    assert arabic_variants("ח׳אלד בן אלוליד")[0] == "خالد بن الوليد"


def test_ambiguous_letter_variants() -> None:
    # ק->ك in one token + ס->ص in another
    assert _has("אבו בקר אלסדיק", "أبو بكر الصديق")
    assert _has("אבו בכר אלצדיק", "أبو بكر الصديق")
    # ג׳ spelled for غ
    assert _has("אלג׳זאלי", "الغزالي")
    # mater lectionis dropped
    assert _has("אלבוח׳ארי", "البخاري")
    # standalone article joined
    assert _has("אל אח׳טל", "الأخطل")


def test_match_score() -> None:
    assert match_score("عمر بن الخطاب", "عمر بن الخطاب") == 100
    assert match_score("الرازي", "أبو بكر الرازي") == 85
    assert match_score("الهدى", "توفيق أبو الهدى") == 85  # subset; evaluate() guards single-token
    assert match_score("الشافعي", "محمد بن إدريس الشافعي") == 85


def _ent(label_ar: str, human: bool = True, birth: int | None = 600) -> dict:
    return {"label_ar": label_ar, "label_he": "", "aliases_ar": [], "desc_ar": "",
            "is_human": human, "birth_year": birth, "death_year": None,
            "arwiki": label_ar, "hewiki": ""}


def test_evaluate_rejects_non_human() -> None:
    ents = {"Q1": _ent("الهدى", human=False, birth=None)}
    assert evaluate("אלהודא", arabic_variants("אלהודא"), ["Q1"], ents) is None


def test_evaluate_accepts_exact_human() -> None:
    ents = {"Q8467": _ent("عمر بن الخطاب", birth=584)}
    got = evaluate("עומר בן אלח׳טאב", arabic_variants("עומר בן אלח׳טאב"),
                   ["Q8467"], ents)
    assert got and got["qid"] == "Q8467" and got["score"] == 100


def test_evaluate_rejects_ambiguous() -> None:
    ents = {"Q1": _ent("الرشيد", birth=763), "Q2": _ent("الرشيد", birth=1900)}
    assert evaluate("אלרשיד", arabic_variants("אלרשיד"), ["Q1", "Q2"], ents) is None


def test_benchmark_shape() -> None:
    import csv
    with open(ROOT / "data" / "person_birth_years.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    bench = build_benchmark(rows)
    assert 150 <= len(bench) <= 220
    kinds = {b["kind"] for b in bench}
    assert kinds == {"control_matched", "pending_known", "negative_nonperson"}


def test_pattern_includes_ben() -> None:
    # Regression: בן was missing, silently excluding בלאל בן רבאח et al.
    assert ARABIC_PATTERN.search("בלאל בן רבאח")
    assert ARABIC_PATTERN.search("אוסאמה בן זייד")
    assert not ARABIC_PATTERN.search("בנימין")


def test_ben_ibn_and_nisba_variants() -> None:
    assert _has("בלאל בן רבאח", "بلال بن رباح")
    assert _has("בלאל אבן רבאח", "بلال بن رباح")
    assert _has("בלאל בן רבאח", "بلال ابن رباح")
    # label carrying only an extra nisba suffix scores above plain subset
    assert match_score("بلال بن رباح", "بلال بن رباح الحبشي") == 90
    assert match_score("بلال ابن رباح", "بلال بن رباح") == 85


def test_evaluate_accepts_bilal_with_nisba_label() -> None:
    ents = {"Q493136": _ent("بلال بن رباح الحبشي", birth=580)}
    got = evaluate("בלאל בן רבאח", arabic_variants("בלאל בן רבאח"),
                   ["Q493136"], ents)
    assert got and got["qid"] == "Q493136" and got["score"] == 90


def test_mazal_alias_proposal():
    rows = [{"norm_name": "עומר בן אלחטאב", "status": "matched", "qid": "Q8467",
             "birth_year": "584", "death_year": "644", "arwiki_title": "عمر بن الخطاب",
             "hewiki_title": "", "mazal_j9u": "", "mazal_heading": ""}]
    # alias map is the real file; unknown variant yields nothing, no crash
    assert arabic_translit_lookup.mazal_alias_proposals(["שם לא קיים בכלל"], rows) == {}


def test_parse_sru_fields_maintenance():
    assert arabic_translit_lookup._parse_sru_fields("<html>maintenance</html>") is None
