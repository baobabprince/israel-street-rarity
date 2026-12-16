#!/usr/bin/env python3
"""Interactive CLI explorer & audit tool for Gemini Decision 2 street classifications.

Pure Python stdlib (reads ``streets.json``, ``data.json``, ``meta.json``, and
``data/street_categories.json``).

Examples:
    python scripts/explore_categories.py --summary
    python scripts/explore_categories.py --audit --limit 30
    python scripts/explore_categories.py --category work_agri --sector ערבי --limit 25
    python scripts/explore_categories.py --search "מגדל" --max-conf 0.7
    python scripts/explore_categories.py --city "נצרת" --category landmarks
    python scripts/explore_categories.py --leaders culture --min-streets 30
    python scripts/explore_categories.py --max-conf 0.5 --export low_conf_audit.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from categories import CATEGORY_LABELS, CATEGORY_ORDER  # noqa: E402

ROOT = SCRIPT_DIR.parent


def load_explorer_dataset(root: Path = ROOT) -> dict[str, Any]:
    """Load streets, city metadata, and per-street classification records into memory."""
    streets_idx = json.loads((root / "streets.json").read_text(encoding="utf-8"))
    data_rows = json.loads((root / "data.json").read_text(encoding="utf-8"))
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))

    city_by_code = {int(d["code"]): d for d in data_rows}
    loc_rows = streets_idx["loc"]
    cat_order = streets_idx.get("cat_order") or list(CATEGORY_ORDER)
    st_cat = streets_idx.get("st_cat") or []
    st_conf = streets_idx.get("st_conf") or []

    records: list[dict[str, Any]] = []
    for i, (norm, variants, occ) in enumerate(streets_idx["st"]):
        cat = cat_order[st_cat[i]] if i < len(st_cat) else "other"
        conf_pct = int(st_conf[i]) if i < len(st_conf) else -1
        loc_names: list[str] = []
        loc_codes: list[int] = []
        sec_counts: Counter[str] = Counter()
        for item in occ:
            li = item if isinstance(item, int) else item[0]
            lr = loc_rows[li]
            code = int(lr[0])
            loc_codes.append(code)
            loc_names.append(str(lr[1]))
            city = city_by_code.get(code)
            if city:
                sec_counts[str(city.get("sector") or "אחר")] += 1
            else:
                sec_counts["קטן"] += 1

        if sec_counts["ערבי"] > 0 and sec_counts["יהודי"] == 0 and sec_counts["מעורב"] == 0:
            dom_sector = "ערבי"
        elif sec_counts["יהודי"] > 0 and sec_counts["ערבי"] == 0 and sec_counts["מעורב"] == 0:
            dom_sector = "יהודי"
        elif sec_counts["מעורב"] > 0 and sec_counts["יהודי"] == 0 and sec_counts["ערבי"] == 0:
            dom_sector = "מעורב"
        elif sec_counts["יהודי"] >= sec_counts["ערבי"] and sec_counts["יהודי"] > 0:
            dom_sector = "יהודי"
        elif sec_counts["ערבי"] > 0:
            dom_sector = "ערבי"
        elif sec_counts["מעורב"] > 0:
            dom_sector = "מעורב"
        else:
            dom_sector = "קטן"

        records.append({
            "name": str(norm),
            "variants": [str(v) for v in variants if str(v) != str(norm)],
            "category": cat,
            "confidence": (conf_pct / 100.0) if conf_pct >= 0 else None,
            "confidence_pct": conf_pct,
            "n_places": len(occ),
            "sector": dom_sector,
            "sectors_present": set(sec_counts.keys()),
            "loc_names": loc_names,
            "loc_codes": set(loc_codes),
        })

    return {
        "records": records,
        "cities": data_rows,
        "city_by_code": city_by_code,
        "meta": meta,
    }


def filter_street_records(
    records: list[dict[str, Any]],
    *,
    category: str | None = None,
    sector: str | None = None,
    city: str | None = None,
    search: str | None = None,
    rarity: str | None = None,
    min_conf: float | None = None,
    max_conf: float | None = None,
    sort_by: str = "common",
) -> list[dict[str, Any]]:
    """Filter and sort street classification records across all facets."""
    out = records
    if category and category != "all":
        out = [r for r in out if r["category"] == category]
    if sector and sector != "all":
        out = [r for r in out if r["sector"] == sector]
    if city:
        cq = city.strip()
        out = [r for r in out if any(cq in ln for ln in r["loc_names"])]
    if search:
        sq = search.strip()
        out = [
            r for r in out
            if sq in r["name"]
            or any(sq in v for v in r["variants"])
            or any(sq in ln for ln in r["loc_names"])
        ]
    if rarity and rarity != "all":
        if rarity == "unique":
            out = [r for r in out if r["n_places"] == 1]
        elif rarity == "rare":
            out = [r for r in out if 2 <= r["n_places"] <= 10]
        elif rarity == "mid":
            out = [r for r in out if 11 <= r["n_places"] <= 40]
        elif rarity == "common":
            out = [r for r in out if r["n_places"] >= 41]
    if min_conf is not None:
        out = [r for r in out if r["confidence"] is not None and r["confidence"] >= min_conf]
    if max_conf is not None:
        out = [r for r in out if r["confidence"] is not None and r["confidence"] <= max_conf]

    if sort_by == "common":
        out = sorted(out, key=lambda r: (-r["n_places"], r["name"]))
    elif sort_by == "unique":
        out = sorted(out, key=lambda r: (r["n_places"], r["name"]))
    elif sort_by == "conf_asc":
        out = sorted(out, key=lambda r: (r["confidence_pct"] if r["confidence_pct"] >= 0 else 999, -r["n_places"], r["name"]))
    elif sort_by == "conf_desc":
        out = sorted(out, key=lambda r: (-(r["confidence_pct"] if r["confidence_pct"] >= 0 else -1), -r["n_places"], r["name"]))
    elif sort_by == "alpha":
        out = sorted(out, key=lambda r: r["name"])
    return out


def export_records_csv(records: list[dict[str, Any]], out_path: Path) -> None:
    """Write filtered street records to an Excel-compatible UTF-8-SIG CSV."""
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "category", "category_he", "confidence_pct", "n_places", "sector", "sample_localities", "raw_variants"])
        for r in records:
            w.writerow([
                r["name"],
                r["category"],
                CATEGORY_LABELS.get(r["category"], r["category"]),
                r["confidence_pct"] if r["confidence_pct"] >= 0 else "",
                r["n_places"],
                r["sector"],
                " | ".join(r["loc_names"][:6]),
                " | ".join(r["variants"][:4]),
            ])


def print_summary(ds: dict[str, Any]) -> None:
    meta_cats = ds["meta"].get("categories") or {}
    print(f"Classifier : {meta_cats.get('classifier', 'unknown')}  (updated: {meta_cats.get('classified_at', 'n/a')})")
    print(f"Coverage   : {meta_cats.get('classified_pct')}% of {meta_cats.get('total_ranked_streets'):,} ranked city-street occurrences")
    print(f"Unique st. : {len(ds['records']):,}  (mean confidence: {meta_cats.get('mean_confidence')})")
    print()
    print(f"{'Category':12s} {'Unique':>7s} {'Occurs':>8s} {'Excl%':>7s} {'Conf%':>7s} {'<55%':>6s}  Label")
    print("-" * 74)
    pstats = meta_cats.get("per_category_stats") or {}
    for k in meta_cats.get("order", CATEGORY_ORDER):
        s = pstats.get(k) or {}
        mc = f"{s['mean_confidence']:.1f}%" if s.get("mean_confidence") is not None else "  n/a"
        print(
            f"{k:12s} {s.get('unique_streets', 0):7d} {s.get('total_occurrences', 0):8d} "
            f"{s.get('exclusive_pct', 0.0):6.1f}% {mc:>7s} {s.get('low_conf_count', 0):6d}  {CATEGORY_LABELS.get(k, k)}"
        )
    print("\nConfidence histogram:")
    for b in meta_cats.get("confidence_buckets") or []:
        bar = "#" * int(round(b["pct"] / 2.0))
        print(f"  {b['label']:8s} {b['count']:6d} ({b['pct']:4.1f}%)  {bar}")


def print_leaders(ds: dict[str, Any], cat: str, min_streets: int, sector: str | None, limit: int) -> None:
    cities = [c for c in ds["cities"] if c["streets"] >= min_streets]
    if sector and sector != "all":
        cities = [c for c in cities if c.get("sector") == sector]
    top = sorted(cities, key=lambda c: (-c["categories"].get(cat, 0.0), -c["streets"]))[:limit]
    print(f"Top {len(top)} localities for {cat} ({CATEGORY_LABELS.get(cat, cat)}, >= {min_streets} streets):")
    for i, c in enumerate(top, 1):
        print(
            f"  {i:2d}. {c['name']:22s} [{c['sector']:5s}] "
            f"{c['categories'].get(cat, 0.0):5.1f}% ({c['category_counts'].get(cat, 0):4d}/{c['streets']:4d})"
        )


def print_records(rows: list[dict[str, Any]], limit: int) -> None:
    print(f"Matched {len(rows):,} unique streets (showing {min(len(rows), limit)}):")
    print(f"{'Category':11s} {'Conf':>5s} {'Locs':>5s} {'Sec':6s}  {'Street':24s}  Sample localities")
    print("-" * 90)
    for r in rows[:limit]:
        cf = f"{r['confidence_pct']:3d}%" if r["confidence_pct"] >= 0 else " n/a"
        locs = ", ".join(r["loc_names"][:3]) + (f" (+{r['n_places'] - 3})" if r["n_places"] > 3 else "")
        print(f"{r['category']:11s} {cf:>5s} {r['n_places']:5d} {r['sector']:6s}  {r['name']:24s}  {locs}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explore & audit Israeli street-name classifications.")
    parser.add_argument("--summary", action="store_true", help="Print national, category, and confidence summary")
    parser.add_argument("--audit", action="store_true", help="Print most widespread borderline (<55% conf) and 'other' streets")
    parser.add_argument("--leaders", choices=list(CATEGORY_ORDER), help="Show top cities for a category")
    parser.add_argument("--min-streets", type=int, default=30, help="Min streets for --leaders (default: 30)")
    parser.add_argument("--category", choices=["all", *CATEGORY_ORDER], default="all")
    parser.add_argument("--sector", choices=["all", "יהודי", "ערבי", "מעורב", "קטן"], default="all")
    parser.add_argument("--city", default="", help="Filter streets appearing in localities matching this substring")
    parser.add_argument("--search", default="", help="Substring search across street names, raw variants, and localities")
    parser.add_argument("--rarity", choices=["all", "unique", "rare", "mid", "common"], default="all")
    parser.add_argument("--min-conf", type=float, default=None, help="Minimum confidence in [0, 1]")
    parser.add_argument("--max-conf", type=float, default=None, help="Maximum confidence in [0, 1]")
    parser.add_argument("--sort", choices=["common", "unique", "conf_asc", "conf_desc", "alpha"], default="common")
    parser.add_argument("--limit", type=int, default=30, help="Max rows to print (default: 30)")
    parser.add_argument("--export", type=Path, default=None, help="Optional path to export filtered rows as CSV")
    args = parser.parse_args(argv)

    ds = load_explorer_dataset(ROOT)

    has_query = any([
        args.category != "all",
        args.sector != "all",
        bool(args.city),
        bool(args.search),
        args.rarity != "all",
        args.min_conf is not None,
        args.max_conf is not None,
        args.export is not None,
    ])

    if args.summary or (not has_query and not args.audit and not args.leaders):
        print_summary(ds)
        return

    if args.leaders:
        print_leaders(ds, args.leaders, args.min_streets, args.sector, args.limit)
        return

    if args.audit:
        print("=== Most widespread borderline classifications (conf < 55%) ===")
        borderline = filter_street_records(ds["records"], max_conf=0.54, sort_by="common")
        print_records(borderline, args.limit)
        print("\n=== Most widespread 'other' streets ===")
        others = filter_street_records(ds["records"], category="other", sort_by="common")
        print_records(others, args.limit)
        return

    rows = filter_street_records(
        ds["records"],
        category=args.category,
        sector=args.sector,
        city=args.city or None,
        search=args.search or None,
        rarity=args.rarity,
        min_conf=args.min_conf,
        max_conf=args.max_conf,
        sort_by=args.sort,
    )
    print_records(rows, args.limit)
    if args.export:
        export_records_csv(rows, args.export)
        print(f"\nExported {len(rows):,} rows to {args.export}")


if __name__ == "__main__":
    main()
