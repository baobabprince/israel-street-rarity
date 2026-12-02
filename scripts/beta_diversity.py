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
# PCoA / MDS + dashboard payload for the web UI
# --------------------------------------------------------------------------- #
def pcoa(D: np.ndarray) -> tuple[np.ndarray, float]:
    """Classical multidimensional scaling (PCoA) on a symmetric distance matrix.

    Returns (coords, explained) where coords is n x 2 (top-2 positive
    eigenvalues of the double-centered Gram matrix) and explained is the
    share of positive eigenvalue mass carried by those two axes.
    """
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    B = -0.5 * (D ** 2 - (D ** 2).mean(axis=0, keepdims=True)
                - (D ** 2).mean(axis=1, keepdims=True) + (D ** 2).mean())
    evals, evecs = np.linalg.eigh(B)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    pos = evals > 1e-10
    total = float(evals[pos].sum())
    k = min(2, int(pos.sum()))
    coords = evecs[:, :k] * np.sqrt(np.maximum(evals[:k], 0.0))
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    explained = float(evals[:k][evals[:k] > 0].sum() / total) if total > 0 else 0.0
    return coords, explained


# MDS presets: (id, label, predicate over street counts)
_MDS_PRESETS = (
    ("all", "all", lambda c: np.ones_like(c, dtype=bool)),
    ("s5", "5+", lambda c: c >= 5),
    ("s10", "10+", lambda c: c >= 10),
    ("s25", "25+", lambda c: c >= 25),
    ("ranked", "ranked", lambda c: c >= 0),  # replaced below by ranked flag
)


def build_dashboard(root: Path, out_path: Path) -> dict:
    """Compact all-localities payload for the dashboard (MDS, profiles, tables)."""
    idx = load_json(root / "streets.json")
    codes, names, districts, X, weights = build_presence(idx, "all")
    n = len(names)
    loc = idx["loc"]
    kinds = [loc[i][4] for i in range(n)]
    ranked_flags = [bool(loc[i][6]) for i in range(n)]
    street_counts = (X > 0).sum(axis=1).astype(int)

    sectors_by_code: dict[int, str] = {}
    data_path = root / "data.json"
    if data_path.exists():
        for rec in load_json(data_path):
            sectors_by_code[int(rec["code"])] = str(rec.get("sector") or "")
    sectors = [sectors_by_code.get(c) or None for c in codes]

    print(f"Dashboard: computing matrices over {n} localities ...")
    mats = compute_matrices(X, weights)
    jm, cm = mats["jaccard"], mats["cosine_idf"]
    tm, nm = mats["turnover"], mats["nestedness"]

    places = [
        {"code": int(c), "name": names[i], "district": districts[i],
         "kind": kinds[i], "streets": int(street_counts[i]),
         "ranked": ranked_flags[i], "sector": sectors[i]}
        for i, c in enumerate(codes)
    ]

    # ---- MDS presets (PCoA on the Jaccard submatrix of each subset) ----
    ranked_mask = np.array(ranked_flags, dtype=bool)
    presets = []
    for pid, label, pred in _MDS_PRESETS:
        if pid == "ranked":
            sel = np.where(ranked_mask)[0]
        else:
            sel = np.where(pred(street_counts))[0]
        if len(sel) < 3:
            continue
        coords, explained = pcoa(jm[np.ix_(sel, sel)])
        presets.append({
            "id": pid, "label": label, "n": int(len(sel)),
            "explained": round(explained, 4),
            "idx": sel.tolist(),
            "xy": [[round(float(x), 3), round(float(y), 3)] for x, y in coords],
        })

    # ---- per-place profile (means over ALL other localities) ----
    big = street_counts >= 10
    jm_c = jm.copy()
    np.fill_diagonal(jm_c, np.nan)
    cm_c = cm.copy()
    np.fill_diagonal(cm_c, np.nan)
    tm_c = tm.copy()
    np.fill_diagonal(tm_c, np.nan)
    nm_c = nm.copy()
    np.fill_diagonal(nm_c, np.nan)
    jm_mean = np.nanmean(jm_c, axis=1)
    cm_mean = np.nanmean(cm_c, axis=1)
    tm_mean = np.nanmean(tm_c, axis=1)
    nm_mean = np.nanmean(nm_c, axis=1)

    # twins / farthest restricted to >=10-street peers, self excluded
    twin_idx = np.where(big)[0]
    # mean Jaccard distance vs >=10-street peers (distinctiveness, floor-aware)
    jm10 = np.full(n, np.nan)
    for i in range(n):
        peers = twin_idx[twin_idx != i]
        if len(peers):
            jm10[i] = float(jm[i, peers].mean())
    profiles = []
    for i in range(n):
        peers = twin_idx[twin_idx != i]
        if len(peers):
            jrow, crow = jm[i, peers], cm[i, peers]
            jorder = np.argsort(jrow, kind="stable")
            corder = np.argsort(crow, kind="stable")
            tw = [[int(peers[t]), round(float(jrow[t]), 4)] for t in jorder[:5]]
            twc = [[int(peers[t]), round(float(crow[t]), 4)] for t in corder[:5]]
            far = [[int(peers[t]), round(float(jrow[t]), 4)]
                   for t in jorder[::-1][:3]]
        else:
            tw, twc, far = [], [], []
        profiles.append({
            "jm": round(float(jm_mean[i]), 4),
            "jm10": round(float(jm10[i]), 4) if np.isfinite(jm10[i]) else None,
            "cm": round(float(cm_mean[i]), 4),
            "tm": round(float(tm_mean[i]), 4),
            "nm": round(float(nm_mean[i]), 4),
            "tw": tw, "twc": twc, "far": far,
        })

    # ---- presentation tables (>=10-street floor on BOTH sides) ----
    floor = big[:, None] & big[None, :]
    np.fill_diagonal(floor, False)
    iu = np.where(np.triu(floor, k=1))
    jvals = jm[iu]
    order_asc = np.argsort(jvals, kind="stable")

    def _pairs(k: int, rev: bool) -> list:
        take = order_asc[::-1][:k] if rev else order_asc[:k]
        return [[int(iu[0][t]), int(iu[1][t]), round(float(jvals[t]), 4),
                 round(float(cm[iu[0][t], iu[1][t]]), 4)] for t in take]

    closest = _pairs(15, rev=False)
    farthest = _pairs(15, rev=True)

    # distinctive = highest mean Jaccard distance vs >=10-street peers
    big_positions = np.where(big)[0]
    dist_order = big_positions[np.argsort(-np.nan_to_num(jm10[big_positions],
                                                         nan=-1.0))]
    distinctive = [[int(i), round(float(jm10[i]), 4)] for i in dist_order[:15]]

    # sector-pair means (ranked localities only — sector is a ranked attribute)
    iu_r = np.triu_indices(n, k=1)
    both_r = ranked_mask[iu_r[0]] & ranked_mask[iu_r[1]]
    sector_pairs: dict = {}
    for a, b, keep in zip(iu_r[0], iu_r[1], both_r):
        if not keep:
            continue
        sa, sb = sectors[a], sectors[b]
        if sa is None or sb is None:
            continue
        key = "–".join(sorted((sa, sb)))
        rec = sector_pairs.setdefault(key, {"n_pairs": 0, "jaccard": 0.0,
                                            "cosine_idf": 0.0})
        rec["n_pairs"] += 1
        rec["jaccard"] += float(jm[a, b])
        rec["cosine_idf"] += float(cm[a, b])
    for rec in sector_pairs.values():
        cnt = rec.pop("n_pairs")
        rec["n_pairs"] = cnt
        rec["jaccard"] = round(rec["jaccard"] / cnt, 4)
        rec["cosine_idf"] = round(rec["cosine_idf"] / cnt, 4)

    # turnover vs nestedness over the >=10-street presentation pairs
    sim_all, sne_all = tm[iu], nm[iu]
    mean_sim, mean_sne = float(sim_all.mean()), float(sne_all.mean())

    summary = {
        "n_places": n,
        "n_ge10": int(big.sum()),
        "means": {
            "jaccard": round(float(jvals.mean()), 4),
            "jaccard_all_pairs": round(_mean_offdiag(jm), 4),
            "cosine_idf": round(_mean_offdiag(cm), 4),
            "turnover": round(mean_sim, 4),
            "nestedness": round(mean_sne, 4),
        },
        "medians": {"jaccard": round(float(np.median(jvals)), 4)},
        "closest": closest,
        "farthest": farthest,
        "distinctive": distinctive,
        "turnover_vs_nestedness": {
            "mean_beta_sim": round(mean_sim, 4),
            "mean_beta_sne": round(mean_sne, 4),
            "turnover_share_of_total_beta": round(
                mean_sim / (mean_sim + mean_sne), 4)
            if (mean_sim + mean_sne) > 0 else 0.0,
            "pct_pairs_turnover_dominant": round(
                float((sim_all > sne_all).mean()) * 100.0, 1),
        },
        "sector_pair_means": dict(sorted(sector_pairs.items())),
    }

    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "source_updated_at": idx.get("updated_at"),
        "n_places": n,
        "places": places,
        "mds": {"metric": "jaccard", "presets": presets},
        "profiles": profiles,
        "summary": summary,
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Wrote {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB), "
          f"presets: " + ", ".join(f"{p['id']}={p['n']}" for p in presets))
    return payload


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
    ap.add_argument("--dashboard", action="store_true",
                    help="also write beta_dashboard.json (MDS + profiles for the UI)")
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

    if args.dashboard:
        build_dashboard(root, root / "beta_dashboard.json")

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
