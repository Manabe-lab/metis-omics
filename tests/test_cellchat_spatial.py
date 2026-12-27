"""Unit tests of cellchat_spatial.py. Run: python -m pytest tests/test_cellchat_spatial.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cellchat_spatial as cs


def grid(x0, n=5, pitch=16.0):
    g = np.arange(n) * pitch
    return np.array([(x0 + x, y) for x in g for y in g])


def test_barcodes_give_microns():
    xy, b = cs.parse_visium_hd_barcodes(["D1_s_016um_00297_00147-1", "s_016um_00000_00001-1"])
    assert b == 16 and xy.tolist() == [[147 * 16, 297 * 16], [16, 0]]
    assert cs.parse_visium_hd_barcodes(["AAACCTG-1"]) is None
    assert cs.parse_visium_hd_barcodes(["s_016um_00001_00001-1", "s_008um_00001_00001-1"]) is None


def test_spacing_and_overlapping_sections():
    xy = grid(0)
    assert cs.nearest_spacing(xy, np.zeros(25)) == 16
    two = np.vstack([xy, xy])
    assert cs.nearest_spacing(two, np.repeat(["a", "b"], 25)) == 16
    with pytest.raises(ValueError, match="same coordinates"):
        cs.nearest_spacing(two, np.zeros(50))


def test_distance_and_contact():
    # A and B are adjacent (gap 16); C is more than 1000 µm away
    xy = np.vstack([grid(0), grid(80), grid(1200)])
    lab = np.repeat(["A", "B", "C"], 25)
    d, adj = cs.region_distance(xy, lab, ["A", "B", "C"], contact_range=16, tol=8, k_min=5)
    # 10% trimmed mean: distances 16..80, 5 each, 2 dropped at each end -> 48
    assert d[0, 1] == d[1, 0] == pytest.approx(48)
    assert np.isnan(d[0, 2]) and np.isnan(d[2, 1])
    assert adj[0, 1] == 1 and adj[0, 2] == 0 and adj[0, 0] == 1
    # No contact if k_min is not reached
    assert cs.region_distance(xy, lab, ["A", "B", "C"], contact_range=16, tol=8, k_min=6)[1][0, 1] == 0


def test_samples_are_not_mixed():
    xy = np.vstack([grid(0), grid(80)])
    d, _ = cs.region_distance(xy, np.repeat(["A", "B"], 25), ["A", "B"],
                              samples=np.repeat(["s1", "s2"], 25), k_min=1)
    assert np.isnan(d[0, 1])


def test_spatial_factor():
    d = np.array([[0, 48, np.nan], [48, 0, 30], [np.nan, 30, 0]])
    s = cs.suggest_scale_distance(d)
    assert 1 <= 30 * s < 1.1
    P = cs.spatial_factor(d, True, s)
    assert P[0, 2] == 0 and P[1, 2] == P.max() == P[0, 0]
    with pytest.raises(ValueError, match="scale.distance"):
        cs.spatial_factor(d, True, 0.01)
    assert cs.spatial_factor(d, False).tolist() == [[1, 1, 0], [1, 1, 1], [0, 1, 1]]
    with pytest.raises(ValueError, match="is within interaction.range"):
        cs.spatial_factor(np.array([[0, np.nan], [np.nan, 0]]))


def test_contact_mask_only_for_contact_pairs():
    prob, pval = np.ones((2, 2, 2)), np.zeros((2, 2, 2))
    p, v = cs.apply_spatial(prob, pval, ["Secreted Signaling", cs.CONTACT],
                            np.full((2, 2), .5), np.eye(2))
    assert (p[:, :, 0] == .5).all() and p[0, 1, 1] == 0 and v[0, 1, 1] == 1 and v[0, 0, 1] == 0


def test_barcode_sources():
    assert cs.n_barcode_sources(["s_016um_00001_00001-1", "s_016um_00002_00001-1"]) == 1
    assert cs.n_barcode_sources(["s_016um_00001_00001-1", "s_016um_00001_00001-2"]) == 2
