"""Unit + data-integrity tests for scripts/beta_diversity.py (Baselga 2010)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from beta_diversity import (  # noqa: E402
    binary_matrices,
    build_presence,
    compute_matrices,
    cosine_matrix,
    district_presence,
)


def sets_to_matrix(sets: list[set[str]]) -> np.ndarray:
    """Presence matrix for a tiny hand-built universe of street names."""
    universe = sorted(set().union(*sets))
    X = np.zeros((len(sets), len(universe)), dtype=np.float32)
    for i, s in enumerate(sets):
        for name in s:
            X[i, universe.index(name)] = 1.0
    return X


# --------------------------------------------------------------------------- #
# Hand-computed Baselga examples
# --------------------------------------------------------------------------- #
def test_jaccard_and_sorensen_known_values():
    # A = {a,b,c,d}, B = {b,c,e}: |A| = 4, |B| = 3, |A n B| = 2, |A u B| = 5
    X = sets_to_matrix([{"a", "b", "c", "d"}, {"b", "c", "e"}])
    mats = binary_matrices(X)
    assert mats["jaccard"][0, 1] == pytest.approx(1 - 2 / 5, abs=1e-4)
    # Sorensen: 1 - 2*2/(4+3) = 3/7
    assert mats["sorensen"][0, 1] == pytest.approx(1 - 4 / 7, abs=1e-4)


def test_identical_and_disjoint_sets():
    X = sets_to_matrix([{"a", "b"}, {"a", "b"}, {"z"}])
    mats = binary_matrices(X)
    assert mats["jaccard"][0, 1] == 0.0
    assert mats["sorensen"][0, 1] == 0.0
    assert mats["jaccard"][0, 2] == 1.0
    assert mats["sorensen"][0, 2] == 1.0
    assert mats["turnover"][0, 2] == 1.0
    assert mats["nestedness"][0, 2] == 0.0


def test_baselga_decomposition_pure_nestedness():
    # B is a strict subset of A -> turnover must be 0, all difference is nestedness
    X = sets_to_matrix([{"a", "b", "c", "d"}, {"b", "c"}])
    mats = binary_matrices(X)
    assert mats["turnover"][0, 1] == pytest.approx(0.0, abs=1e-4)
    # beta_sor = 1 - 2*2/(4+2) = 1/3, beta_sne = beta_sor - 0
    assert mats["nestedness"][0, 1] == pytest.approx(1 / 3, abs=1e-4)
    assert mats["nestedness"][0, 1] == pytest.approx(
        mats["sorensen"][0, 1] - mats["turnover"][0, 1], abs=1e-4
    )


def test_baselga_decomposition_pure_turnover():
    # Same size, disjoint -> Simpson turnover = 1, nestedness = 0
    X = sets_to_matrix([{"a", "b"}, {"c", "d"}])
    mats = binary_matrices(X)
    assert mats["turnover"][0, 1] == 1.0
    assert mats["nestedness"][0, 1] == 0.0
    # Partial replacement: |A n B| = 1, min size = 2 -> beta_sim = 1 - 1/2
    X = sets_to_matrix([{"a", "b"}, {"b", "c"}])
    mats = binary_matrices(X)
    assert mats["turnover"][0, 1] == pytest.approx(0.5, abs=1e-4)


def test_baselga_identity_holds_everywhere():
    rng = np.random.default_rng(42)
    for _ in range(20):
        X = (rng.random((8, 40)) < 0.3).astype(np.float32)
        mats = binary_matrices(X)
        diff = mats["sorensen"] - mats["turnover"] - mats["nestedness"]
        assert np.abs(diff).max() <= 2e-4  # 4-decimal rounding on each matrix


def test_matrix_invariants():
    rng = np.random.default_rng(7)
    X = (rng.random((12, 60)) < 0.25).astype(np.float32)
    w = rng.random(60)
    for M in compute_matrices(X, w).values():
        assert M.shape == (12, 12)
        assert np.allclose(M, M.T, atol=1e-9)          # symmetric
        assert np.allclose(np.diag(M), 0.0)            # zero diagonal
        assert M.min() >= 0.0 and M.max() <= 1.0       # within [0, 1]
        # nestedness never exceeds Sørensen (it is a part of it)
    mats = compute_matrices(X, w)
    assert np.all(mats["nestedness"] <= mats["sorensen"] + 1e-9)
    assert np.all(mats["turnover"] <= mats["sorensen"] + 1e-9)


# --------------------------------------------------------------------------- #
# Cosine on Norm-IDF vectors
# --------------------------------------------------------------------------- #
def test_cosine_identical_and_orthogonal():
    X = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    w = np.array([0.5, 0.5])
    D = cosine_matrix(X, w)
    assert D[0, 1] == pytest.approx(0.0, abs=1e-4)   # identical profiles
    assert D[0, 2] == pytest.approx(1.0, abs=1e-4)   # no shared name at all


def test_cosine_rare_shared_names_beat_common_shared_names():
    # Two pairs, each sharing exactly one street; pair 1 shares a rare name
    # (weight 1.0), pair 2 shares a ubiquitous name (weight ~0.05).
    X = np.array([
        [1.0, 0.0, 1.0],   # city A: rare + filler
        [1.0, 0.0, 0.0],   # city B: rare only
        [0.0, 1.0, 1.0],   # city C: common + filler
        [0.0, 1.0, 0.0],   # city D: common only
    ], dtype=np.float32)
    w = np.array([1.0, 0.05, 0.4])
    D = cosine_matrix(X, w)
    # Sharing the rare name must be *more similar* (smaller distance)
    assert D[0, 1] < D[2, 3]


def test_cosine_zero_vector_edge_case():
    X = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    w = np.array([1.0, 1.0])
    D = cosine_matrix(X, w)
    assert D[0, 0] == 0.0
    assert D[0, 1] == 1.0  # empty vs non-empty -> maximal distance


# --------------------------------------------------------------------------- #
# District aggregation
# --------------------------------------------------------------------------- #
def test_district_presence_is_union():
    X = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ], dtype=np.float32)
    districts = ["צפון", "צפון", "דרום"]
    names, D = district_presence(districts, X)
    assert names == ["דרום", "צפון"]
    assert D.shape == (2, 3)
    # צפון = union of rows 0,1 -> {1,1,1}; דרום = row 2 -> {1,1,0}
    assert D[0].tolist() == [1.0, 1.0, 0.0]
    assert D[1].tolist() == [1.0, 1.0, 1.0]


# --------------------------------------------------------------------------- #
# Integration with the generated repo data
# --------------------------------------------------------------------------- #
def test_presence_matrix_matches_data_json_street_counts():
    if not (ROOT / "streets.json").exists() or not (ROOT / "data.json").exists():
        pytest.skip("generated data not present")
    idx = json.loads((ROOT / "streets.json").read_text(encoding="utf-8"))
    codes, names, _, X, _ = build_presence(idx, "ranked")
    data = {d["code"]: d for d in json.loads((ROOT / "data.json").read_text(encoding="utf-8"))}
    assert len(names) >= 180
    for i, code in enumerate(codes):
        assert int(X[i].sum()) == data[code]["streets"], names[i]


@pytest.mark.skipif(not (ROOT / "beta_diversity.json").exists(),
                    reason="beta_diversity.json not generated")
def test_beta_diversity_output_integrity():
    out = json.loads((ROOT / "beta_diversity.json").read_text(encoding="utf-8"))
    assert out["scope"] == "ranked"
    n = out["n_places"]
    assert n >= 180
    assert "matrices" in out, "full matrices missing (re-run without --summary-only)"

    data_names = {d["name"] for d in json.loads((ROOT / "data.json").read_text(encoding="utf-8"))}
    assert set(out["places"]) == data_names

    for metric, M in out["matrices"].items():
        assert len(M) == n, metric
        for row in M:
            assert len(row) == n, metric
        Ma = np.array(M, dtype=float)
        assert np.allclose(Ma, Ma.T, atol=1e-9), metric
        assert np.allclose(np.diag(Ma), 0.0), metric
        assert Ma.min() >= 0.0 and Ma.max() <= 1.0, metric

    # Baselga identity on the real output
    sor = np.array(out["matrices"]["sorensen"])
    sim = np.array(out["matrices"]["turnover"])
    sne = np.array(out["matrices"]["nestedness"])
    assert np.abs(sor - sim - sne).max() <= 3e-4

    # Summary means sit inside [0, 1] and turnover share is sane
    for key, val in out["summary"]["means"].items():
        assert 0.0 <= val <= 1.0, key
    share = out["summary"]["turnover_vs_nestedness"]["turnover_share_of_total_beta"]
    assert 0.0 <= share <= 1.0
    # District matrices: 7 districts
    assert len(out["districts"]["names"]) == 7


# --------------------------------------------------------------------------- #
# PCoA (classical MDS)
# --------------------------------------------------------------------------- #
def test_pcoa_line_preserves_distances():
    from beta_diversity import pcoa
    D = np.array([[0.0, 1.0, 2.0],
                  [1.0, 0.0, 1.0],
                  [2.0, 1.0, 0.0]])
    coords, explained = pcoa(D)
    assert coords.shape == (3, 2)
    assert explained == pytest.approx(1.0, abs=1e-6)
    # collinear points are perfectly representable in 1D -> distances match
    for i in range(3):
        for j in range(3):
            d_emb = float(np.linalg.norm(coords[i] - coords[j]))
            assert d_emb == pytest.approx(D[i, j], abs=1e-6)


def test_pcoa_equilateral_triangle():
    from beta_diversity import pcoa
    D = np.array([[0.0, 1.0, 1.0],
                  [1.0, 0.0, 1.0],
                  [1.0, 1.0, 0.0]])
    coords, explained = pcoa(D)
    assert coords.shape == (3, 2)
    # a planar triangle carries all its variance in the two axes
    assert explained == pytest.approx(1.0, abs=1e-6)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        d_emb = float(np.linalg.norm(coords[i] - coords[j]))
        assert d_emb == pytest.approx(1.0, abs=1e-6)


def test_pcoa_zero_distance_matrix():
    from beta_diversity import pcoa
    coords, explained = pcoa(np.zeros((4, 4)))
    assert coords.shape == (4, 2)
    assert np.allclose(coords, 0.0)
    assert explained == 0.0


# --------------------------------------------------------------------------- #
# beta_dashboard.json payload (web UI)
# --------------------------------------------------------------------------- #
DASH = ROOT / "beta_dashboard.json"


@pytest.mark.skipif(not DASH.exists(), reason="beta_dashboard.json not built yet")
def test_dashboard_payload_integrity():
    b = json.loads(DASH.read_text(encoding="utf-8"))
    places = b["places"]
    n = b["n_places"]
    # Cross-check against the street index instead of a hardcoded total — the
    # corpus size moves as localities are added and as article variants merge.
    idx_path = ROOT / "streets.json"
    if idx_path.exists():
        assert n == json.loads(idx_path.read_text(encoding="utf-8"))["N"]
    else:
        assert n >= 800
    assert len(places) == n == len(b["profiles"])

    # Counts derived from the payload itself (presets/summary must agree with it)
    n_ranked = sum(1 for p in places if p["ranked"])
    n_ge5 = sum(1 for p in places if p["streets"] >= 5)
    n_ge10 = sum(1 for p in places if p["streets"] >= 10)
    n_ge25 = sum(1 for p in places if p["streets"] >= 25)

    # place rows carry everything the UI needs
    for p in places:
        assert isinstance(p["code"], int)
        assert p["name"]
        assert p["streets"] >= 1
        assert p["ranked"] in (True, False)
        assert p["sector"] is None or p["sector"] in ("יהודי", "ערבי", "מעורב")

    # MDS presets: ids, index/coord alignment, explained share in (0, 1]
    presets = {ps["id"]: ps for ps in b["mds"]["presets"]}
    assert set(presets) == {"all", "s5", "s10", "s25", "ranked"}
    assert presets["all"]["n"] == n
    assert presets["s5"]["n"] == n_ge5
    assert presets["s10"]["n"] == n_ge10
    assert presets["s25"]["n"] == n_ge25
    assert presets["ranked"]["n"] == n_ranked
    for ps in presets.values():
        assert len(ps["idx"]) == ps["n"] == len(ps["xy"])
        assert len(set(ps["idx"])) == ps["n"]
        assert 0.0 < ps["explained"] <= 1.0
        for i, (x, y) in zip(ps["idx"], ps["xy"]):
            assert 0 <= i < n
            assert isinstance(x, float) and isinstance(y, float)

    # profiles: means in [0,1], twins exclude self and use >=10-street peers
    for i, pr in enumerate(b["profiles"]):
        for key in ("jm", "cm", "tm", "nm", "jm10"):
            assert pr[key] is not None and 0.0 <= pr[key] <= 1.0, (i, key)
        for group in ("tw", "twc", "far"):
            for t, val in pr[group]:
                assert t != i
                assert places[t]["streets"] >= 10, (i, group, t)
                assert 0.0 <= val <= 1.0
        # ordered: tw/twc ascending (closest first), far descending
        assert all(pr["tw"][k][1] <= pr["tw"][k + 1][1]
                   for k in range(len(pr["tw"]) - 1))
        assert all(pr["far"][k][1] >= pr["far"][k + 1][1]
                   for k in range(len(pr["far"]) - 1))

    s = b["summary"]
    assert s["n_places"] == n
    assert s["n_ge10"] == n_ge10
    for key, val in s["means"].items():
        assert 0.0 <= val <= 1.0, key
    # closest/farthest tables: >=10-street floor on both sides
    for group in ("closest", "farthest"):
        assert len(s[group]) == 15
        for a, c, j, cos in s[group]:
            assert places[a]["streets"] >= 10 and places[c]["streets"] >= 10
            assert 0.0 <= j <= 1.0 and 0.0 <= cos <= 1.0
    # closest strictly <= farthest overall
    assert s["closest"][0][2] <= s["farthest"][-1][2]
    # distinctive: top-15 by mean distance among >=10-street places
    assert len(s["distinctive"]) == 15
    for i, val in s["distinctive"]:
        assert places[i]["streets"] >= 10
        assert 0.0 <= val <= 1.0
    # turnover share sane
    tvn = s["turnover_vs_nestedness"]
    assert 0.0 <= tvn["turnover_share_of_total_beta"] <= 1.0
    assert 0.0 <= tvn["pct_pairs_turnover_dominant"] <= 100.0
    # sector pairs cover every ranked pair exactly once (C(n_ranked, 2))
    assert sum(r["n_pairs"] for r in s["sector_pair_means"].values()) == n_ranked * (n_ranked - 1) // 2
    for key, rec in s["sector_pair_means"].items():
        parts = key.split("–")
        assert len(parts) == 2 and parts == sorted(parts)
        assert 0.0 <= rec["jaccard"] <= 1.0
        assert 0.0 <= rec["cosine_idf"] <= 1.0
