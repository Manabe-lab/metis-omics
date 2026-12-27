"""Runs COMMOT (Cang et al., Nat Methods 2023) from metis (used by pages/commot_spatial_page.py).

The computation is done by commot_worker.py in its own environment, commot_env, so that the
libraries commot requires stay out of the metis environment. Override the interpreter with COMMOT_PYTHON.
"""
import json
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import scipy.sparse

SEP = "+"     # separator of complex subunits
PYTHON = os.environ.get("COMMOT_PYTHON", os.path.expanduser("~/anaconda3/envs/commot_env/bin/python"))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "commot_worker.py")
CONTACT = "Cell-Cell Contact"


def subunits(name, complexes):
    """Ligand / receptor name -> its component genes."""
    if name in complexes.index:
        return [str(g) for g in complexes.loc[name] if pd.notna(g) and str(g) != ""]
    return [str(name)]


def lr_table(resource, complexes, detected):
    """CellChatDB table -> LR table passed to COMMOT.

    detected: gene -> fraction of expressing bins. Only pairs with all subunits in the data are kept.
    pct = smallest fraction among all ligand and receptor subunits (same criterion as commot's filter_lr_database)."""
    rows = []
    for name, r in resource.iterrows():
        lig, rec = subunits(r["ligand"], complexes), subunits(r["receptor"], complexes)
        if all(g in detected for g in lig + rec):
            rows.append((SEP.join(lig), SEP.join(rec), r["pathway_name"], r["annotation"],
                         min(detected[g] for g in lig + rec), name))
    t = pd.DataFrame(rows, columns=["ligand", "receptor", "pathway", "annotation", "pct",
                                    "interaction_name"])
    return t.drop_duplicates(["ligand", "receptor"]).reset_index(drop=True)


def detection(X, genes):
    """Fraction of expressing bins for each gene."""
    n = X.getnnz(axis=0) if scipy.sparse.issparse(X) and not (X.data == 0).any() else \
        np.asarray((X > 0).sum(axis=0)).ravel()
    return dict(zip(genes, n / X.shape[0]))


def run(X, genes, coords_um, groups, lr, spacing_um, k=5, test="label", n_perm=100, seed=1,
        n_jobs=8, progress=None):
    """Run COMMOT. lr: rows of lr_table + range_um (distance limit).

    Returns: keys (table of kind, a, b), sender / receiver (bins x key), *_vf (key x bins x 2),
    comm / pval (key x group x group), groups."""
    import anndata as ad
    if not os.path.isfile(PYTHON):
        raise RuntimeError(f"COMMOT environment not found: {PYTHON}")
    if lr.empty:
        raise ValueError("No LR pairs.")
    if (lr["range_um"] < spacing_um).any():
        raise ValueError(f"The distance limit is smaller than the distance to the nearest bin ({spacing_um:.1f} µm).")
    X = scipy.sparse.csr_matrix(X, dtype=float)
    if X.nnz and (X.data.min() < 0 or not np.isfinite(X.data).all()):
        raise ValueError("The expression contains negative or missing values. Use normalized data before scaling.")
    use = sorted({g for c in ("ligand", "receptor") for v in lr[c] for g in v.split(SEP)})
    at = {g: i for i, g in enumerate(genes)}
    a = ad.AnnData(X[:, [at[g] for g in use]], var=pd.DataFrame(index=use),
                   obs=pd.DataFrame({"group": np.asarray(groups).astype(str)},
                                    index=[str(i) for i in range(X.shape[0])]))
    a.obsm["spatial"] = np.asarray(coords_um, float)
    with tempfile.TemporaryDirectory(prefix="commot_") as d:
        a.write_h5ad(os.path.join(d, "input.h5ad"))
        lr.to_csv(os.path.join(d, "lr.csv"), index=False)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(dict(k=k, test=test, n_perm=n_perm, seed=seed, n_jobs=n_jobs), f)
        env = {**os.environ, "PYTHONNOUSERSITE": "1", "MPLBACKEND": "Agg"}
        env.pop("PYTHONPATH", None)
        proc = subprocess.Popen([PYTHON, WORKER, d], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
        log = []
        try:
            for line in proc.stdout:
                if line.startswith("PROGRESS "):
                    if progress:
                        progress(line[9:].strip())
                else:
                    log = (log + [line])[-40:]
            code = proc.wait()
        finally:                       # stop the computation if the page is interrupted
            if proc.poll() is None:
                os.killpg(proc.pid, 15)
                proc.wait()
        if code != 0:
            raise RuntimeError("The COMMOT computation stopped.\n" + "".join(log))
        with np.load(os.path.join(d, "result.npz")) as z:
            out = {k_: z[k_] for k_ in z.files}
    out["keys"] = pd.DataFrame({c: out.pop(c) for c in ("kind", "a", "b")})
    out["groups"] = [str(g) for g in out["groups"]]
    return out


def label(kind, a, b):
    return f"{a} → {b}" if kind == "pair" else f"Pathway: {a}" if kind == "pathway" else "Total of selected LR pairs"


def cluster_table(res, min_bins, sizes):
    """Long table of strength and p-value between cell groups. Groups with fewer than min_bins bins are dropped."""
    keep = [i for i, g in enumerate(res["groups"]) if sizes.get(g, 0) >= min_bins]
    rows = []
    for n, (kind, a, b) in enumerate(res["keys"].itertuples(index=False)):
        for i in keep:
            for j in keep:
                rows.append((label(kind, a, b), kind, res["groups"][i], res["groups"][j],
                             res["comm"][n, i, j], res["pval"][n, i, j]))
    return pd.DataFrame(rows, columns=["signal", "kind", "source", "target", "score", "pval"])


def grid_arrows(coords, vec, cell):
    """Sum the vectors in each grid cell (side: cell µm) for drawing arrows.

    With a mean, only the arrows of grid cells with few bins would be long, so the total is used.
    The position is the centroid of the bins in the grid cell."""
    ij = np.floor((coords - coords.min(0)) / cell).astype(int)
    _, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.ravel()
    total = lambda v: np.column_stack([np.bincount(inv, v[:, c]) for c in (0, 1)])
    p, v = total(coords) / np.bincount(inv)[:, None], total(vec)
    ok = np.hypot(*v.T) > 0
    return p[ok], v[ok]
