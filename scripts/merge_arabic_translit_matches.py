#!/usr/bin/env python3
"""Merge reviewed Arabic-transliteration proposals into person_birth_years.csv.

Reads data/arabic_translit_matches.csv (proposals from
arabic_translit_lookup.py) and updates the matching pending rows in
data/person_birth_years.csv in place. Existing non-pending rows are never
overwritten. Doubtful proposals are left pending and listed in
data/arabic_translit_merge_report.json.

Merge rules (conservative):
- score 100, or MAZAL-validated (birth_agrees/heading_only), or mazal_sru.
- mazal_validated=birth_differs: identity is certain but sources disagree
  slightly on the year -> merged as matched_approx (birth_year_approx).
- REJECTED below: non-person / ambiguous / likely wrong identity.
"""
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

REJECTED = {
    "אל עומראן": "family (Qur'anic clan), not a person",
    "אל עמראן": "family (Qur'anic clan), not a person",
    "אלארקם": "tribal ancestor, identity as street honoree unclear",
    "עג׳לאן": "no description/label to verify identity",
    "פארס ח׳ורי": "matched an entomologist; street almost certainly Fares al-Khoury the politician",
    "אבו אלהיתם": "score 85, no MAZAL validation",
    "אל מהנא": "score 85, no MAZAL validation",
    "זייד ת׳אבת": "score 85, no MAZAL validation",
    "אבו חצירה": "family name; existing living-homonym guard blocks matching",
}


def era_bucket(year):
    if year is None:
        return "unknown"
    if year < 0:
        return "biblical_ancient"
    if year < 1000:
        return "0_999"
    if year < 1500:
        return "1000_1499"
    if year < 1800:
        return "1500_1799"
    if year < 1850:
        return "1800_1849"
    if year < 1900:
        return "1850_1899"
    if year < 1950:
        return "1900_1949"
    return "1950_plus"


def main():
    with open(DATA / "arabic_translit_matches.csv", encoding="utf-8-sig") as f:
        proposals = list(csv.DictReader(f))
    with open(DATA / "person_birth_years.csv", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    by_name = {r["norm_name"]: r for r in rows}

    merged, rejected, skipped = [], [], []
    for p in proposals:
        name = p["norm_name"]
        row = by_name.get(name)
        if row is None or row["status"] != "pending":
            skipped.append({"norm_name": name, "reason": "not pending"})
            continue
        if name in REJECTED:
            rejected.append({"norm_name": name, "reason": REJECTED[name]})
            continue
        score = int(p["score"] or 0)
        if not (score == 100 or p["mazal_validated"] or p["source"] == "mazal_sru"):
            rejected.append({"norm_name": name, "reason": f"score {score}, no MAZAL validation"})
            continue

        birth = int(p["birth_year"]) if p["birth_year"] else None
        death = int(p["death_year"]) if p["death_year"] else None
        if birth is not None and death is not None and not (0 <= death - birth <= 125):
            birth = None  # implausible lifespan: keep identity, drop year
        if birth is not None and birth >= 1940 and death is None:
            rejected.append({"norm_name": name,
                             "reason": "born >=1940 without death evidence (living guard)"})
            continue
        differs = p["mazal_validated"] == "birth_differs"
        row["match_stage"] = "stage5_arabic_translit"
        row["qid"] = p["qid"]
        row["hewiki_title"] = p["hewiki_title"]
        row["label_he"] = p["label_he"]
        row["arwiki_title"] = p["arwiki_title"]
        row["mazal_heading"] = p["mazal_heading"]
        row["mazal_j9u"] = p["mazal_j9u"]
        row["death_year"] = str(death) if death else ""
        row["has_death_evidence"] = "1" if death else "0"
        if birth is not None and differs:
            row["status"] = "matched_approx"
            row["birth_year"] = ""
            row["birth_year_approx"] = str(birth)
            row["birth_precision"] = "decade"
            row["birth_source"] = "wikidata (mazal_diff)"
        elif birth is not None:
            row["status"] = "matched"
            row["birth_year"] = str(birth)
            row["birth_precision"] = "exact"
            row["birth_source"] = "nli_mazal_sru" if p["source"] == "mazal_sru" else "wikidata+arwiki"
            row["wd_birth_year"] = str(birth) if p["source"] != "mazal_sru" else ""
        else:
            row["status"] = "matched_no_birth"
            row["birth_precision"] = "missing"
            row["birth_source"] = "missing"
        row["era_bucket"] = era_bucket(birth)
        merged.append({"norm_name": name, "status": row["status"], "birth_year": birth,
                       "mazal_validated": p["mazal_validated"]})

    with open(DATA / "person_birth_years.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Refresh summary counts/coverage from the CSV (other sections need a
    # full fetch_person_birth_years.py run).
    summary_path = DATA / "diversity_analysis" / "person_birth_years_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary["status_counts"] = dict(Counter(r["status"] for r in rows))
    summary["match_stage_counts"] = dict(Counter(r["match_stage"] for r in rows))
    summary["source_counts"] = dict(Counter(
        r["birth_source"] for r in rows if r["birth_source"] != "missing"))
    for key, subset in [("combined", rows),
                        ("persons", [r for r in rows if r["category"] == "persons"]),
                        ("tradition", [r for r in rows if r["category"] == "tradition"])]:
        exact = [r for r in subset if r["status"] == "matched"]
        years = sorted(int(r["birth_year"]) for r in exact if r["birth_year"])
        cov = summary["coverage"][key]
        cov.update({
            "total_unique": len(subset),
            "matched_exact_unique": len(exact),
            "matched_exact_pct": round(100 * len(exact) / len(subset), 1) if subset else 0,
            "matched_incl_approx_unique": len(exact) + sum(
                1 for r in subset if r["status"] == "matched_approx"),
            "total_occurrences": sum(int(r["n_places"]) for r in subset),
            "matched_exact_occurrences": sum(int(r["n_places"]) for r in exact),
            "total_osm_km": round(sum(float(r["total_osm_km"] or 0) for r in subset), 1),
            "matched_osm_km": round(sum(float(r["total_osm_km"] or 0) for r in exact), 1),
        })
        cov["matched_exact_occ_pct"] = round(
            100 * cov["matched_exact_occurrences"] / cov["total_occurrences"], 1)
        cov["matched_osm_km_pct"] = round(
            100 * cov["matched_osm_km"] / cov["total_osm_km"], 1) if cov["total_osm_km"] else 0
        if years:
            cov["median_birth_year"] = float(median(years))
            cov["mean_birth_year"] = round(mean(years), 1)
            cov["q25_birth_year"] = float(years[len(years) // 4])
            cov["q75_birth_year"] = float(years[3 * len(years) // 4])
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {"merged": len(merged), "rejected": rejected, "skipped": skipped,
              "merged_by_status": dict(Counter(m["status"] for m in merged)),
              "coverage_combined": summary["coverage"]["combined"]}
    (DATA / "arabic_translit_merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
