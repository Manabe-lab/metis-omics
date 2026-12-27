"""Tests of commot_spatial.py (commot_env is required). Run: python -m pytest tests/test_commot_spatial.py"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import commot_spatial as cm


def lr(rows):
    return pd.DataFrame(rows, columns=["ligand", "receptor", "pathway", "range_um"])


def test_lr_table_needs_all_subunits():
    cx = pd.DataFrame({"s1": ["R1"], "s2": ["R2"], "s3": [""]}, index=["R_cx"])
    res = pd.DataFrame({"ligand": ["L", "L", "M"], "receptor": ["R_cx", "Q", "R1"],
                        "pathway_name": "P", "annotation": "Secreted Signaling"}, index=["x", "y", "z"])
    t = cm.lr_table(res, cx, {"L": .5, "R1": .2, "R2": .1, "M": .9})
    assert t[["ligand", "receptor"]].values.tolist() == [["L", "R1+R2"], ["M", "R1"]]
    assert t["pct"].tolist() == [.1, .2]


def test_documented_example():
    # Example in the commot docstring: 4 cells, range 1.1. Only cell 0 -> 2 is non-zero, 0.6 and 0.9
    X = np.array([[1, 0, 0, 0], [2, 0, 0, 0], [0, 1, 1, 4], [0, 3, 4, 1]], float)
    r = cm.run(X, ["LigA", "RecA", "RecB", "RecC"], [[0, 0], [1, 0], [0, 1], [1, 2]], list("aabb"),
               lr([["LigA", "RecA+RecB", "PA", 1.1], ["LigA", "RecC", "PA", 1.1]]), 1.0, n_perm=10)
    assert r["keys"]["kind"].tolist() == ["pair", "pair", "pathway", "total"]
    assert r["sender"][0] == pytest.approx([.6, .9, 1.5, 1.5], abs=1e-6)
    assert r["receiver"][2] == pytest.approx([.6, .9, 1.5, 1.5], abs=1e-6)
    assert r["sender"][1:].sum() == 0
    assert r["sender_vf"][3, 0] == pytest.approx([0, 1.5], abs=1e-6)       # 0 -> 2 points to +y
    assert r["comm"][3, 0, 1] == pytest.approx(1.5 / 4, abs=1e-6)          # mean of a -> b


def test_range_per_pair_and_position_test():
    rng = np.random.default_rng(0)
    xy = np.array([[i * 10., j * 10.] for i in range(12) for j in range(12)])
    X = rng.poisson(1.0, (144, 3)).astype(float)
    g = np.where(xy[:, 0] < 60, "left", "right")
    t = lr([["L", "R", "P", 45.], ["L", "C", "Q", 12.]])
    r = cm.run(X, ["L", "R", "C"], xy, g, t, 10., test="position", n_perm=10, n_jobs=2)
    assert r["comm"].shape == (5, 2, 2) and ((r["pval"] >= 0) & (r["pval"] <= 1)).all()
    again = cm.run(X, ["L", "R", "C"], xy, g, t, 10., test="position", n_perm=10, n_jobs=1)
    assert (r["pval"] == again["pval"]).all()          # does not depend on the number of processes
    with pytest.raises(ValueError, match="distance limit"):
        cm.run(X, ["L", "R", "C"], xy, g, t.assign(range_um=5.), 10.)


def test_grid_arrows():
    p, v = cm.grid_arrows(np.array([[0., 0], [1, 1], [50, 0]]), np.array([[1., 0], [3, 0], [0, 0]]), 10)
    assert p.tolist() == [[.5, .5]] and v.tolist() == [[4, 0]]
