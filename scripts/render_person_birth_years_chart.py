#!/usr/bin/env python3
"""Render interactive RTL Hebrew visualization of Israeli street-person birth years."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from render_network_charts import SHARED_CSS, esc, rtl_svg  # noqa: E402

ROOT = SCRIPT_DIR.parent
SUMMARY_JSON = ROOT / "data" / "diversity_analysis" / "person_birth_years_summary.json"
OUT_HTML = ROOT / "data" / "diversity_analysis" / "chart_person_birth_years.html"

PRE1800_META = [
    ("biblical_ancient", "מקראי / לפנה״ס", "var(--chart-5)"),
    ("0_999", "0–999", "var(--chart-3)"),
    ("1000_1499", "1000–1499", "var(--chart-2)"),
    ("1500_1799", "1500–1799", "var(--chart-4)"),
]


def fmt_year(y: float | int | None) -> str:
    if y is None:
        return "—"
    v = float(y)
    if v < 0:
        return f"{int(round(abs(v)))} לפנה״ס"
    if abs(v - round(v)) < 0.05:
        return str(int(round(v)))
    return f"{v:.1f}"


def build_html(summary: dict) -> str:
    cov = summary["coverage"]
    comb = cov["combined"]
    pers = cov["persons"]
    trad = cov["tradition"]
    agree = summary["wikidata_hewiki_agreement"]
    decades = summary["decade_histogram_1800_1999"]
    eras = {e["era"]: e for e in summary["era_breakdown"]}
    gen = summary["gender_comparison"]
    secs = summary["sector_comparison"]
    oldest_cities = summary["oldest_cities_min20"][:10]
    youngest_cities = summary["youngest_cities_min20"][:10]
    youngest_people = summary["youngest_matched"][:8]
    mz_enr = summary.get("mazal_enrichment", {})
    mz_new = int(mz_enr.get("newly_matched_unique", 0) or 0)
    mz_kpi_note = f" (כולל +{mz_new} ממז״ל)" if mz_new else ""

    # ------------------------------------------------------------------
    # Box 1: SVG Decade Histogram (default static render = unique counts)
    # ------------------------------------------------------------------
    w, h = 684, 246
    pad_l, pad_r, pad_t, pad_b = 40.0, 14.0, 18.0, 42.0
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    n_dec = len(decades)
    slot_w = pw / n_dec
    bar_w = slot_w * 0.72

    max_u = max(d["unique_total"] for d in decades)
    max_o = max(d["occ_total"] for d in decades)
    y_max_u = 400.0
    y_max_o = 1100.0

    # Gridlines (unique default)
    grid_lines: list[str] = []
    for tick in (0, 100, 200, 300, 400):
        yy = pad_t + ph * (1.0 - tick / y_max_u)
        grid_lines.append(
            f'<line x1="{pad_l:.1f}" y1="{yy:.1f}" x2="{w - pad_r:.1f}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="{"" if tick == 0 else "3,3"}" />'
            f'<text class="y-tick" data-idx="{tick // 100}" x="{pad_l - 6:.1f}" y="{yy + 3.5:.1f}" '
            f'text-anchor="end" font-size="10" fill="var(--muted-foreground)" '
            f'font-family="var(--font-mono, monospace)">{tick}</text>'
        )

    bars_svg: list[str] = []
    for i, d in enumerate(decades):
        cx = pad_l + i * slot_w + slot_w / 2.0
        x = cx - bar_w / 2.0
        hp = (d["unique_persons"] / y_max_u) * ph
        ht = (d["unique_tradition"] / y_max_u) * ph
        yp = pad_t + ph - hp
        yt = yp - ht
        bars_svg.append(
            f'<g class="dec-bar" data-idx="{i}" role="button" tabindex="0" style="cursor:pointer">'
            f'<rect class="hit" x="{pad_l + i * slot_w:.1f}" y="{pad_t:.1f}" width="{slot_w:.1f}" height="{ph:.1f}" fill="transparent" />'
            f'<rect class="seg-p" x="{x:.1f}" y="{yp:.1f}" width="{bar_w:.1f}" height="{max(hp, 0):.1f}" rx="2" fill="var(--chart-1)" />'
            f'<rect class="seg-t" x="{x:.1f}" y="{yt:.1f}" width="{bar_w:.1f}" height="{max(ht, 0):.1f}" rx="2" fill="var(--chart-4)" />'
            f'</g>'
        )
        if i % 2 == 0 or i == n_dec - 1:
            bars_svg.append(
                f'<text x="{cx:.1f}" y="{pad_t + ph + 16:.1f}" text-anchor="middle" '
                f'font-size="9.5" fill="var(--muted-foreground)" '
                f'font-family="var(--font-mono, monospace)">{d["decade"]}</text>'
            )

    hist_svg = (
        f'<svg id="dec-svg" viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        f'style="display:block;max-width:100%" direction="ltr" aria-label="היסטוגרמת שנות לידה לפי עשור">'
        + "".join(grid_lines)
        + "".join(bars_svg)
        + f'<text x="{pad_l + pw / 2:.1f}" y="{h - 6:.1f}" text-anchor="middle" '
        f'font-size="10.5" fill="var(--muted-foreground)">{rtl_svg("עשור לידה (1800–1999)")}</text>'
        + "</svg>"
    )

    # Pre-1800 compact era strip
    pre_total_u = sum(eras[k]["unique_total"] for k, _, _ in PRE1800_META)
    pre_total_o = sum(eras[k]["occ_total"] for k, _, _ in PRE1800_META)
    pre_rows_html: list[str] = []
    for key, lbl, color in PRE1800_META:
        e = eras[key]
        pct_u = e["unique_total"] / max(pre_total_u, 1) * 100.0
        pre_rows_html.append(
            f'<div class="era-item" data-era="{key}">'
            f'<div class="era-top"><span class="dot-swatch" style="background:{color}"></span>'
            f'<span class="era-lbl">{esc(lbl)}</span>'
            f'<span class="era-val">{e["unique_total"]} שמות ({e["occ_total"]:,} מופעים)</span></div>'
            f'<div class="track"><div class="fill" style="width:{pct_u:.1f}%;background:{color}"></div></div>'
            f'</div>'
        )

    # ------------------------------------------------------------------
    # Box 2 Left: Gender comparison
    # ------------------------------------------------------------------
    f_g = gen["female"]
    m_g = gen["male"]
    gen_tot_u = f_g["unique"] + m_g["unique"]
    f_share_u = 100.0 * f_g["unique"] / max(gen_tot_u, 1)
    m_share_u = 100.0 * m_g["unique"] / max(gen_tot_u, 1)

    # Mini range bar (1800 to 1950)
    def pct_1800_1950(y: float) -> float:
        return max(0.0, min(100.0, (y - 1800.0) / 150.0 * 100.0))

    gender_html = f"""
      <div class="box">
        <div class="box-title">נשים מול גברים</div>
        <div class="box-sub">חציון וטווח בין־רבעוני (IQR) של שנת לידה; הנשים נולדו בממוצע חציוני 14.5 שנים מאוחר יותר</div>
        <div class="g-row">
          <div class="g-head">
            <span><span class="dot-swatch" style="background:var(--chart-6)"></span> <strong>נשים</strong></span>
            <span class="mono">{f_g["unique"]:,} ({f_share_u:.1f}%) · {f_g["occ"]:,} מופעים</span>
          </div>
          <div class="iqr-track">
            <div class="iqr-band" style="right:{100 - pct_1800_1950(f_g['q75']):.1f}%;width:{pct_1800_1950(f_g['q75']) - pct_1800_1950(f_g['q25']):.1f}%;background:var(--chart-6)"></div>
            <div class="iqr-med" style="right:{100 - pct_1800_1950(f_g['median_birth_year']):.1f}%" title="חציון {fmt_year(f_g['median_birth_year'])}"></div>
          </div>
          <div class="g-meta">
            <span>חציון: <strong>{fmt_year(f_g['median_birth_year'])}</strong> ({fmt_year(f_g['q25'])}–{fmt_year(f_g['q75'])})</span>
            <span>נולדו 1900+: <strong>{f_g['pct_1900_plus']:.1f}%</strong></span>
          </div>
        </div>
        <div class="g-row">
          <div class="g-head">
            <span><span class="dot-swatch" style="background:var(--chart-1)"></span> <strong>גברים</strong></span>
            <span class="mono">{m_g["unique"]:,} ({m_share_u:.1f}%) · {m_g["occ"]:,} מופעים</span>
          </div>
          <div class="iqr-track">
            <div class="iqr-band" style="right:{100 - pct_1800_1950(m_g['q75']):.1f}%;width:{pct_1800_1950(m_g['q75']) - pct_1800_1950(m_g['q25']):.1f}%;background:var(--chart-1)"></div>
            <div class="iqr-med" style="right:{100 - pct_1800_1950(m_g['median_birth_year']):.1f}%" title="חציון {fmt_year(m_g['median_birth_year'])}"></div>
          </div>
          <div class="g-meta">
            <span>חציון: <strong>{fmt_year(m_g['median_birth_year'])}</strong> ({fmt_year(m_g['q25'])}–{fmt_year(m_g['q75'])})</span>
            <span>נולדו 1900+: <strong>{m_g['pct_1900_plus']:.1f}%</strong></span>
          </div>
        </div>
        <div class="axis-1800"><span>1950</span><span>1900</span><span>1850</span><span>1800</span></div>
        <div class="pill-row">
          <span class="pill">נשים שנולדו לפני 1800: {f_g['pct_pre_1800']:.1f}%</span>
          <span class="pill">גברים לפני 1800: {m_g['pct_pre_1800']:.1f}%</span>
        </div>
      </div>
    """

    # ------------------------------------------------------------------
    # Box 2 Right: Sector comparison (stacked horizontal era bars)
    # ------------------------------------------------------------------
    sec_rows: list[str] = []
    for sec_name in ("יהודי", "מעורב", "ערבי"):
        s = secs.get(sec_name)
        if not s:
            continue
        sec_rows.append(
            f'<div class="sec-row">'
            f'<div class="g-head"><strong>{esc(sec_name)}</strong>'
            f'<span class="mono">חציון {fmt_year(s["median_birth_year"])} · {s["occ_matched"]:,} מופעים</span></div>'
            f'<div class="stk-track">'
            f'<div style="width:{s["pct_pre_1500"]:.1f}%;background:var(--chart-5)" title="לפני 1500: {s["pct_pre_1500"]}%"></div>'
            f'<div style="width:{s["pct_1500_1799"]:.1f}%;background:var(--chart-4)" title="1500–1799: {s["pct_1500_1799"]}%"></div>'
            f'<div style="width:{s["pct_1800_1899"]:.1f}%;background:var(--chart-2)" title="1800–1899: {s["pct_1800_1899"]}%"></div>'
            f'<div style="width:{s["pct_1900_plus"]:.1f}%;background:var(--chart-1)" title="1900+: {s["pct_1900_plus"]}%"></div>'
            f'</div>'
            f'<div class="g-meta"><span>לפני 1500: <strong>{s["pct_pre_1500"]:.1f}%</strong></span>'
            f'<span>1800+: <strong>{s["pct_1800_1899"] + s["pct_1900_plus"]:.1f}%</strong></span></div>'
            f'</div>'
        )

    sector_html = f"""
      <div class="box">
        <div class="box-title">התפלגות תקופות לפי מגזר יישוב</div>
        <div class="box-sub">המופעים המותאמים ביישובים המדורגים ({secs["יהודי"]["occ_matched"] + secs["מעורב"]["occ_matched"] + secs["ערבי"]["occ_matched"]:,} מופעים)</div>
        <div class="legend" style="margin-bottom:10px">
          <span class="leg-item"><span class="swatch" style="background:var(--chart-5)"></span>לפני 1500</span>
          <span class="leg-item"><span class="swatch" style="background:var(--chart-4)"></span>1500–1799</span>
          <span class="leg-item"><span class="swatch" style="background:var(--chart-2)"></span>1800–1899</span>
          <span class="leg-item"><span class="swatch" style="background:var(--chart-1)"></span>1900+</span>
        </div>
        {"".join(sec_rows)}
      </div>
    """

    # ------------------------------------------------------------------
    # Box 3: Oldest vs Youngest Cities (Top 10 each, n >= 20)
    # ------------------------------------------------------------------
    def city_table(rows: list[dict], heading: str, sub: str) -> str:
        trs = []
        for idx, c in enumerate(rows, 1):
            trs.append(
                f'<tr>'
                f'<td class="num">{idx}</td>'
                f'<td>{esc(c["name"])}</td>'
                f'<td><span class="sec-badge">{esc(c["sector"])}</span></td>'
                f'<td class="num">{int(c["n_matched_birth"])}</td>'
                f'<td class="num"><strong>{fmt_year(c["median_birth_year"])}</strong></td>'
                f'<td class="num">{float(c["pct_pre_1800"]):.0f}%</td>'
                f'</tr>'
            )
        return (
            f'<div class="tbl-col">'
            f'<div class="tbl-title">{esc(heading)}</div>'
            f'<div class="tbl-sub">{esc(sub)}</div>'
            f'<div class="tbl-scroll"><table>'
            f'<thead><tr><th class="num">#</th><th>יישוב</th><th>מגזר</th>'
            f'<th class="num">נמצאו</th><th class="num">חציון</th><th class="num">לפני 1800</th></tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table></div></div>'
        )

    young_pills = "".join(
        f'<span class="pill">{esc(p["norm_name"])} '
        f'<span class="mono">({int(p["by"])}{"–" + str(int(p["death_year"])) if p.get("death_year") else ""})</span></span>'
        for p in youngest_people
    )

    payload_json = json.dumps(
        {
            "decades": decades,
            "yMaxU": y_max_u,
            "yMaxO": y_max_o,
            "padT": pad_t,
            "ph": ph,
            "maxU": max_u,
            "maxO": max_o,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    default_dec = next((d for d in decades if d["decade"] == 1910), decades[0])
    default_ex = " · ".join(
        f'{esc(e["name"])} ({e["year"]}, {e["n_places"]} יישובים)'
        for e in default_dec["examples"]
    )

    extra_css = """
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  @media (max-width: 620px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 12px 13px;
  }
  .kpi-lbl {
    font-size: 11px;
    color: var(--muted-foreground, var(--muted));
    margin-bottom: 4px;
  }
  .kpi-val {
    font-size: 19px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    color: var(--foreground);
  }
  .kpi-sub {
    font-size: 10.5px;
    color: var(--muted-foreground, var(--muted));
    margin-top: 3px;
  }
  .head-row {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }
  .seg-btn {
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: var(--secondary);
  }
  .seg-btn button {
    border: 0;
    background: transparent;
    color: var(--muted-foreground, var(--muted));
    font-family: inherit;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 10px;
    cursor: pointer;
  }
  .seg-btn button.is-active {
    background: var(--primary);
    color: var(--primary-foreground);
  }
  .dec-detail {
    margin-top: 8px;
    padding: 8px 11px;
    border-radius: 8px;
    background: var(--secondary);
    border: 1px solid var(--border);
    font-size: 11.5px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    align-items: center;
  }
  .era-strip {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  .era-title {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted-foreground, var(--muted));
    margin-bottom: 8px;
  }
  .era-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  @media (max-width: 620px) {
    .era-grid { grid-template-columns: repeat(2, 1fr); }
  }
  .era-top {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    margin-bottom: 4px;
    flex-wrap: wrap;
  }
  .era-lbl { font-weight: 600; }
  .era-val {
    color: var(--muted-foreground, var(--muted));
    font-size: 10px;
    margin-right: auto;
  }
  .track, .stk-track, .iqr-track {
    position: relative;
    height: 9px;
    border-radius: 999px;
    background: var(--secondary);
    overflow: hidden;
    display: flex;
  }
  .fill { height: 100%; border-radius: 999px; }
  .g-row, .sec-row { margin-bottom: 11px; }
  .g-row:last-child, .sec-row:last-child { margin-bottom: 0; }
  .g-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    margin-bottom: 5px;
    gap: 8px;
  }
  .g-meta {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: var(--muted-foreground, var(--muted));
    margin-top: 3px;
  }
  .iqr-band {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 999px;
    opacity: 0.78;
  }
  .iqr-med {
    position: absolute;
    top: -1px;
    bottom: -1px;
    width: 2.5px;
    background: var(--foreground);
    transform: translateX(50%);
  }
  .axis-1800 {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono, monospace);
    font-size: 10px;
    color: var(--muted-foreground, var(--muted));
    margin-top: 4px;
    margin-bottom: 8px;
  }
  .mono {
    font-family: var(--font-mono, monospace);
    font-size: 11px;
    direction: ltr;
    unicode-bidi: isolate;
  }
  .tbl-title { font-size: 13px; font-weight: 700; margin-bottom: 2px; }
  .tbl-sub { font-size: 11px; color: var(--muted-foreground, var(--muted)); margin-bottom: 8px; }
  .tbl-scroll { overflow-x: auto; }
  .sec-badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10px;
    background: var(--secondary);
    border: 1px solid var(--border);
    white-space: nowrap;
  }
  .dec-bar.is-selected .seg-p,
  .dec-bar.is-selected .seg-t {
    stroke: var(--foreground);
    stroke-width: 1.2;
  }
  .foot-note {
    font-size: 11px;
    color: var(--muted-foreground, var(--muted));
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
  }
"""

    return f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>שנות לידה של אישים ברחובות ישראל</title>
<style>
{SHARED_CSS}
{extra_css}
</style>
</head>
<body>
<div class="stack">
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">רחובות שאומתו (שנת לידה מדויקת)</div>
      <div class="kpi-val">{comb["matched_exact_unique"]:,}</div>
      <div class="kpi-sub">אישים: {pers["matched_exact_occ_pct"]:.1f}% · מסורת: {trad["matched_exact_occ_pct"]:.1f}%{mz_kpi_note}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">חציון שנת לידה (אישים / מסורת)</div>
      <div class="kpi-val">{fmt_year(pers["median_birth_year"])} / {fmt_year(trad["median_birth_year"])}</div>
      <div class="kpi-sub">סה״כ {comb["matched_exact_occurrences"]:,} מופעים ({comb["matched_osm_km_pct"]:.1f}% מאורך הכבישים)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">הסכמה ויקיפדיה ↔ ויקידאטא</div>
      <div class="kpi-val">{agree["agree_exact_pct"]:.1f}%</div>
      <div class="kpi-sub">{agree["agree_within_3y_pct"]:.1f}% בפער ≤3 שנים (n={agree["both_present"]:,})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">פער מגזרי (חציון שנת לידה)</div>
      <div class="kpi-val">{fmt_year(secs["ערבי"]["median_birth_year"])} ↔ {fmt_year(secs["יהודי"]["median_birth_year"])}</div>
      <div class="kpi-sub">יישובים ערביים ({secs["ערבי"]["pct_pre_1500"]:.0f}% לפני 1500) מול יהודיים</div>
    </div>
  </div>

  <div class="box">
    <div class="head-row">
      <div>
        <div class="box-title">התפלגות שנות לידה של אישים ברחובות ישראל (1800–1999)</div>
        <div class="box-sub">לחצו או רחפו מעל עשור כדי לראות את האישים הנפוצים ביותר שנולדו בו · נתונים מוויקידאטא, מוויקיפדיה העברית וממז״ל הספרייה הלאומית</div>
      </div>
      <div class="seg-btn" role="tablist" aria-label="מצב ספירה">
        <button id="btn-uniq" class="is-active" type="button" data-mode="unique">שמות ייחודיים</button>
        <button id="btn-occ" type="button" data-mode="occ">מופעים בארץ</button>
      </div>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="swatch" style="background:var(--chart-1)"></span>אישים כלליים ({pers["matched_exact_unique"]:,} שמות · {pers["matched_exact_occurrences"]:,} מופעים)</span>
      <span class="leg-item"><span class="swatch" style="background:var(--chart-4)"></span>רבנים ומסורת ({trad["matched_exact_unique"]:,} שמות · {trad["matched_exact_occurrences"]:,} מופעים)</span>
    </div>
    <div class="svg-wrap">{hist_svg}</div>
    <div id="dec-detail" class="dec-detail">
      <strong>עשור {default_dec["label"]}:</strong>
      <span>{default_dec["unique_total"]} שמות ({default_dec["unique_persons"]} אישים, {default_dec["unique_tradition"]} מסורת)</span>
      <span style="color:var(--muted-foreground)">·</span>
      <span>דוגמאות: {default_ex}</span>
    </div>
    <div class="era-strip">
      <div class="era-title">לפני 1800 (סה״כ {pre_total_u:,} דמויות מדויקות/משוערות · {pre_total_o:,} מופעים)</div>
      <div class="era-grid">{"".join(pre_rows_html)}</div>
    </div>
  </div>

  <div class="two-col">
    {gender_html}
    {sector_html}
  </div>

  <div class="box">
    <div class="box-title">היישובים עם חציון שנות הלידה הקדום והמאוחר ביותר</div>
    <div class="box-sub">מתוך היישובים המדורגים עם לפחות 20 רחובות על שם אישים שאומתה להם שנת לידה מדויקת</div>
    <div class="two-col">
      {city_table(oldest_cities, "10 הקדומים ביותר", "ממוצע חציוני של שנת הלידה המוקדמת ביותר")}
      {city_table(youngest_cities, "10 המאוחרים ביותר", "ממוצע חציוני של שנת הלידה העדכנית ביותר")}
    </div>
    <div class="foot-note">
      <div style="margin-bottom:6px"><strong>הצעירים ביותר שמאומתים ברחובות ישראל:</strong></div>
      <div class="pill-row">{young_pills}</div>
    </div>
  </div>
</div>

<script>
(function() {{
  const DATA = {payload_json};
  let mode = "unique";
  let selectedIdx = 11; // 1910s default

  const svg = document.getElementById("dec-svg");
  const detail = document.getElementById("dec-detail");
  const btnU = document.getElementById("btn-uniq");
  const btnO = document.getElementById("btn-occ");
  const bars = Array.from(svg.querySelectorAll(".dec-bar"));
  const yTicks = Array.from(svg.querySelectorAll(".y-tick"));

  function updateDetail(idx) {{
    selectedIdx = idx;
    const d = DATA.decades[idx];
    bars.forEach((b, i) => b.classList.toggle("is-selected", i === idx));
    const tot = mode === "unique" ? d.unique_total : d.occ_total;
    const p = mode === "unique" ? d.unique_persons : d.occ_persons;
    const t = mode === "unique" ? d.unique_tradition : d.occ_tradition;
    const unit = mode === "unique" ? "שמות" : "מופעים";
    const exText = d.examples && d.examples.length
      ? d.examples.map(e => `${{e.name}} (${{e.year}}, ${{e.n_places}} יישובים)`).join(" · ")
      : "אין דוגמאות";
    detail.innerHTML =
      `<strong>עשור ${{d.label}}:</strong> ` +
      `<span>${{tot.toLocaleString("en-US")}} ${{unit}} (${{p.toLocaleString("en-US")}} אישים, ${{t.toLocaleString("en-US")}} מסורת)</span>` +
      `<span style="color:var(--muted-foreground)">·</span>` +
      `<span>דוגמאות: ${{exText}}</span>`;
  }}

  function renderMode(nextMode) {{
    mode = nextMode;
    btnU.classList.toggle("is-active", mode === "unique");
    btnO.classList.toggle("is-active", mode === "occ");
    const yMax = mode === "unique" ? DATA.yMaxU : DATA.yMaxO;
    const ticks = mode === "unique" ? [0, 100, 200, 300, 400] : [0, 275, 550, 825, 1100];
    yTicks.forEach((el, i) => {{ el.textContent = String(ticks[i]); }});
    bars.forEach((g, i) => {{
      const d = DATA.decades[i];
      const vp = mode === "unique" ? d.unique_persons : d.occ_persons;
      const vt = mode === "unique" ? d.unique_tradition : d.occ_tradition;
      const hp = (vp / yMax) * DATA.ph;
      const ht = (vt / yMax) * DATA.ph;
      const yp = DATA.padT + DATA.ph - hp;
      const yt = yp - ht;
      const sp = g.querySelector(".seg-p");
      const st = g.querySelector(".seg-t");
      sp.setAttribute("y", yp.toFixed(1));
      sp.setAttribute("height", Math.max(hp, 0).toFixed(1));
      st.setAttribute("y", yt.toFixed(1));
      st.setAttribute("height", Math.max(ht, 0).toFixed(1));
    }});
    updateDetail(selectedIdx);
  }}

  bars.forEach((g, i) => {{
    g.addEventListener("mouseenter", () => updateDetail(i));
    g.addEventListener("click", () => updateDetail(i));
    g.addEventListener("keydown", (ev) => {{
      if (ev.key === "Enter" || ev.key === " ") {{ ev.preventDefault(); updateDetail(i); }}
    }});
  }});
  btnU.addEventListener("click", () => renderMode("unique"));
  btnO.addEventListener("click", () => renderMode("occ"));
  updateDetail(selectedIdx);
}})();
</script>
</body>
</html>
"""


def main() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    html_out = build_html(summary)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html_out):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
