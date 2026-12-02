#!/usr/bin/env python3
"""Beta-diversity (pairwise dissimilarity) between Israeli localities.

For every pair of localities the script computes:

  * Jaccard dissimilarity        1 - |A n B| / |A u B|          (classic binary)
  * Sørensen-Dice dissimilarity  1 - 2|A n B| / (|A| + |B|)     (binary, shared
                                                                 names weighted x2)
  * Cosine distance on Norm-IDF  1 - <wA,wB> / (||wA|| ||wB||)  (rarity-weighted;
                                                                 w = Norm-IDF of
                                                                 each street name)
  * Baselga (2010) decomposition:
        turnover    beta_sim = 1 - |A n B| / min(|A|,|B|)   (Simpson, size-neutral)
        nestedness  beta_sne = beta_sor - beta_sim

Inputs : streets.json (presence/absence index) + data.json (sector labels).
Output : beta_diversity.json — full matrices (cities + districts) + summary.

Usage:
    python scripts/beta_diversity.py                 # ranked places (default)
    python scripts/beta_diversity.py --scope all     # all localities (big file)
    python scripts/beta_diversity.py --summary-only  # skip the big matrices
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from normalize import norm_idf_weight  # noqa: E402

METRICS = ("jaccard", "sorensen", "cosine_idf", "turnover", "nestedness")
TOP_K = 15

FORMULAS = {
    "jaccard": "1 - |A n B| / |A u B|",
    "sorensen": "1 - 2|A n B| / (|A| + |B|)",
    "cosine_idf": "1 - <wA, wB> / (||wA|| * ||wB||), w = Norm-IDF weight of the "
                  "street name (log(N/n)/log(N))",
    "turnover": "beta_sim = 1 - |A n B| / min(|A|, |B|)   (Baselga 2010, Simpson "
                "dissimilarity)",
    "nestedness": "beta_sne = beta_sor - beta_sim",
}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_presence(idx: dict, scope: str):
    """Binary locality x street-name matrix (+ Norm-IDF weight per name).

    scope='ranked' keeps only places flagged in the ranking (data.json);
    scope='all' keeps every locality of the corpus.
    """
    loc = idx["loc"]
    if scope == "ranked":
        sel = [i for i, row in enumerate(loc) if row[6]]
    else:
        sel = list(range(len(loc)))

    remap = np.full(len(loc), -1, dtype=np.int32)
    for r, li in enumerate(sel):
        remap[li] = r

    codes = [loc[li][0] for li in sel]
    names = [loc[li][1] for li in sel]
    districts = [loc[li][5] for li in sel]

    streets = idx["st"]
    n_rows, n_names = len(sel), len(streets)
    X = np.zeros((n_rows, n_names), dtype=np.float32)
    weights = np.empty(n_names, dtype=np.float64)
    corpus_n = int(idx["N"])

    for j, (_norm, _variants, occ) in enumerate(streets):
        # Same Norm-IDF definition & corpus as scripts/build_data.py
        weights[j] = norm_idf_weight(len(occ), corpus_n)
        for item in occ:
            li = item if isinstance(item, int) else item[0]
            row = remap[li]
            if row >= 0:
                X[row, j] = 1.0

    return codes, names, districts, X, weights


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _finish(M: np.ndarray) -> np.ndarray:
    """Symmetrise, zero the diagonal, clip to [0, 1], round for compact JSON."""
    M = (M + M.T) * 0.5
    np.fill_diagonal(M, 0.0)
    M = np.clip(M, 0.0, 1.0)
    return np.round(M.astype(np.float64), 4)


def binary_matrices(X: np.ndarray) -> dict[str, np.ndarray]:
    """Jaccard / Sørensen / turnover (beta_sim) / nestedness (beta_sne)."""
    X = np.asarray(X, dtype=np.float32)
    sizes = X.sum(axis=1)                       # |A| per row (exact in float32)
    inter = X @ X.T                             # |A n B|
    sizes_c = sizes[:, None]
    sizes_r = sizes[None, :]
    min_sz = np.minimum(sizes_c, sizes_r)
    union = sizes_c + sizes_r - inter
    sor_den = sizes_c + sizes_r

    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(union > 0, 1.0 - inter / union, 0.0)
        sorensen = np.where(sor_den > 0, 1.0 - 2.0 * inter / sor_den, 0.0)
        # beta_sim: both empty -> 0, exactly one empty -> 1, otherwise Simpson
        turnover = np.where(
            min_sz > 0,
            1.0 - inter / min_sz,
            np.where(sizes_c == sizes_r, 0.0, 1.0),
        )

    nestedness = np.clip(sorensen - turnover, 0.0, 1.0)
    return {
        "jaccard": _finish(jaccard),
        "sorensen": _finish(sorensen),
        "turnover": _finish(turnover),
        "nestedness": _finish(nestedness),
    }


def cosine_matrix(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Cosine distance between Norm-IDF weighted presence vectors."""
    W = np.asarray(X, dtype=np.float64) * weights[None, :]
    norms = np.linalg.norm(W, axis=1)
    outer = np.outer(norms, norms)
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(outer > 0, (W @ W.T) / outer, 0.0)
    # both-zero rows are identical (distance 0); one-zero rows are disjoint (1)
    one_zero = (norms[:, None] == 0) ^ (norms[None, :] == 0)
    sim = np.where(one_zero, 0.0, sim)
    return _finish(1.0 - sim)


def compute_matrices(X: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    mats = binary_matrices(X)
    mats["cosine_idf"] = cosine_matrix(X, weights)
    return mats


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def _pair_records(names: list[str], M: np.ndarray, order: np.ndarray, k: int) -> list[dict]:
    iu = np.triu_indices(len(names), k=1)
    vals = M[iu]
    take = order[:k] if order is not None else np.arange(min(k, len(vals)))
    return [
        {"a": names[iu[0][t]], "b": names[iu[1][t]], "value": float(vals[t])}
        for t in take
    ]


def _top_pairs(names: list[str], M: np.ndarray, k: int) -> tuple[list[dict], list[dict]]:
    iu = np.triu_indices(len(names), k=1)
    vals = M[iu]
    asc = np.argsort(vals, kind="stable")
    closest = _pair_records(names, M, asc, k)
    farthest = _pair_records(names, M, asc[::-1], k)
    return closest, farthest


def _mean_offdiag(M: np.ndarray) -> float:
    n = M.shape[0]
    if n < 2:
        return 0.0
    iu = np.triu_indices(n, k=1)
    return float(M[iu].mean())


def build_summary(
    names: list[str],
    districts: list[str | None],
    sectors: list[str | None],
    mats: dict[str, np.ndarray],
) -> dict:
    n = len(names)
    iu = np.triu_indices(n, k=1)

    summary: dict = {
        "means": {m: round(_mean_offdiag(mats[m]), 4) for m in METRICS},
        "medians": {},
        "closest_pairs": {},
        "farthest_pairs": {},
    }
    for m in METRICS:
        summary["medians"][m] = round(float(np.median(mats[m][iu])), 4)

    for m in ("jaccard", "cosine_idf"):
        closest, farthest = _top_pairs(names, mats[m], TOP_K)
        summary["closest_pairs"][m] = closest
        summary["farthest_pairs"][m] = farthest

    # Turnover vs nestedness (Baselga split of beta_sor)
    sim, sne = mats["turnover"][iu], mats["nestedness"][iu]
    mean_sim, mean_sne = float(sim.mean()), float(sne.mean())
    summary["turnover_vs_nestedness"] = {
        "mean_beta_sim": round(mean_sim, 4),
        "mean_beta_sne": round(mean_sne, 4),
        "turnover_share_of_total_beta": round(
            mean_sim / (mean_sim + mean_sne), 4
        ) if (mean_sim + mean_sne) > 0 else 0.0,
        "pct_pairs_turnover_dominant": round(
            float((sim > sne).mean()) * 100.0, 1
        ),
    }

    # Same vs different district / sector
    groups: dict = {}
    if n >= 2:
        d = districts
        both_d = np.array([d[a] is not None and d[b] is not None for a, b in zip(*iu)])
        same_d = both_d & np.array([d[a] == d[b] for a, b in zip(*iu)])
        diff_d = both_d & ~same_d
        for label, mask in (("same_district", same_d), ("different_district", diff_d)):
            if mask.any():
                for m in ("jaccard", "cosine_idf"):
                    groups[f"{label}_{m}"] = round(
                        float(mats[m][iu[0][mask], iu[1][mask]].mean()), 4
                    )

        s = sectors
        both_s = np.array([s[a] is not None and s[b] is not None for a, b in zip(*iu)])
        same_s = both_s & np.array([s[a] == s[b] for a, b in zip(*iu)])
        cross_s = both_s & ~same_s
        for label, mask in (("same_sector", same_s), ("cross_sector", cross_s)):
            if mask.any():
                for m in ("jaccard", "cosine_idf"):
                    groups[f"{label}_{m}"] = round(
                        float(mats[m][iu[0][mask], iu[1][mask]].mean()), 4
                    )

        # Per sector-pair combination
        sector_pairs: dict = {}
        for a, b in zip(*iu):
            if s[a] is None or s[b] is None:
                continue
            key = "–".join(sorted((s[a], s[b])))
            rec = sector_pairs.setdefault(key, {"n_pairs": 0, "jaccard": 0.0, "cosine_idf": 0.0})
            rec["n_pairs"] += 1
            rec["jaccard"] += float(mats["jaccard"][a, b])
            rec["cosine_idf"] += float(mats["cosine_idf"][a, b])
        for rec in sector_pairs.values():
            cnt = rec.pop("n_pairs")
            rec["n_pairs"] = cnt
            rec["jaccard"] = round(rec["jaccard"] / cnt, 4)
            rec["cosine_idf"] = round(rec["cosine_idf"] / cnt, 4)
        if sector_pairs:
            summary["sector_pair_means"] = dict(sorted(sector_pairs.items()))
    if groups:
        summary["group_means"] = groups

    # Per-city mean distance to all the others (beta "distinctiveness")
    per_city = []
    for i, name in enumerate(names):
        others = np.concatenate([mats["jaccard"][i, :i], mats["jaccard"][i, i + 1:]])
        rec = {"name": name, "jaccard_mean": round(float(others.mean()), 4)}
        cos_row = np.concatenate([mats["cosine_idf"][i, :i], mats["cosine_idf"][i, i + 1:]])
        rec["cosine_idf_mean"] = round(float(cos_row.mean()), 4)
        per_city.append(rec)
    per_city.sort(key=lambda r: r["jaccard_mean"])
    summary["per_city_mean_distance"] = per_city

    return summary


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def district_presence(districts: list[str | None], X: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Union of member street sets per district (rows in the same order)."""
    order = sorted({d for d in districts if d})
    row_of = {d: i for i, d in enumerate(order)}
    D = np.zeros((len(order), X.shape[1]), dtype=np.float32)
    for d, row in zip(districts, X):
        if d is not None:
            np.maximum(D[row_of[d]], row, out=D[row_of[d]])
    return order, D


def main() -> None:
    ap = argparse.ArgumentParser(description="Beta-diversity between Israeli localities")
    ap.add_argument("--root", type=Path, default=ROOT, help="repo root")
    ap.add_argument("--scope", choices=("ranked", "all"), default="ranked",
                    help="ranked places (data.json, default) or every locality")
    ap.add_argument("--out", type=Path, default=None, help="output JSON path")
    ap.add_argument("--summary-only", action="store_true",
                    help="write only summary + district matrices (no city matrices)")
    args = ap.parse_args()

    root: Path = args.root
    idx = load_json(root / "streets.json")
    codes, names, districts, X, weights = build_presence(idx, args.scope)

    sectors_by_code: dict[int, str] = {}
    data_path = root / "data.json"
    if data_path.exists():
        for rec in load_json(data_path):
            sectors_by_code[int(rec["code"])] = str(rec.get("sector") or "")
    sectors = [sectors_by_code.get(c) or None for c in codes]

    print(f"Building presence matrix: scope={args.scope}, "
          f"places={len(names)}, street names={X.shape[1]} ...")
    mats = compute_matrices(X, weights)

    dist_names, D = district_presence(districts, X)
    dist_mats = compute_matrices(D, weights)
    print(f"Districts: {len(dist_names)} -> {', '.join(dist_names)}")

    summary = build_summary(names, districts, sectors, mats)

    out_path = args.out or (root / "beta_diversity.json")
    payload: dict = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "source_updated_at": idx.get("updated_at"),
        "scope": args.scope,
        "n_places": len(names),
        "n_street_names": int(X.shape[1]),
        "idf_corpus_localities": int(idx["N"]),
        "formulas": FORMULAS,
        "places": names,
        "districts": {
            "names": dist_names,
            "matrices": {m: dist_mats[m].tolist() for m in METRICS},
        },
        "summary": summary,
    }
    if not args.summary_only:
        payload["matrices"] = {m: mats[m].tolist() for m in METRICS}
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # ---- human-readable console summary ----
    print(f"\nBeta diversity — scope={args.scope}, places={len(names)}, "
          f"street names={X.shape[1]}")
    print(f"  mean Jaccard       {summary['means']['jaccard']:.4f}"
          f"   (median {summary['medians']['jaccard']:.4f})")
    print(f"  mean Sørensen      {summary['means']['sorensen']:.4f}")
    print(f"  mean Cosine-IDF    {summary['means']['cosine_idf']:.4f}")
    tvn = summary["turnover_vs_nestedness"]
    print(f"  mean turnover b_sim    {tvn['mean_beta_sim']:.4f}"
          f"   nestedness b_sne {tvn['mean_beta_sne']:.4f}"
          f"   (turnover share {tvn['turnover_share_of_total_beta']:.1%},"
          f" turnover-dominant in {tvn['pct_pairs_turnover_dominant']:.0f}% of pairs)")
    for m, label in (("jaccard", "Jaccard"), ("cosine_idf", "Cosine-IDF")):
        c = summary["closest_pairs"][m][0]
        f = summary["farthest_pairs"][m][0]
        print(f"  closest  {label}: {c['a']} ~ {c['b']} = {c['value']:.4f}")
        print(f"  farthest {label}: {f['a']} ~ {f['b']} = {f['value']:.4f}")
    size_mb = out_path.stat().st_size / 1e6
    print(f"\nWrote {out_path.name} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
