"""Runs COMMOT (with the python of commot_env; called by commot_spatial.run).

Usage : python commot_worker.py <dir>
Input : input.h5ad (expression, obsm['spatial'] = µm, obs['group']), lr.csv, config.json
Output: result.npz. Progress is printed to stdout as "PROGRESS ..." lines.

All computation uses commot's own functions. Only the distances are passed as a sparse matrix of the
pairs within range (same result as a dense matrix, and feasible with many bins).
"""
import ctypes
import json
import multiprocessing as mp
import os
import signal
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"   # parallelism is by process

import anndata as ad
import commot as ct
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DB, SEP = "db", "+"
A = LR = CFG = THR = None      # read by the forked child processes


def die_with_parent():
    """Stop when the parent ends (Linux prctl PR_SET_PDEATHSIG), so that no computation is left behind."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def say(text):
    print("PROGRESS " + text, flush=True)


def workers(n_tasks):
    """Number of processes. Estimates memory per process from the distance matrix and stays within half of the free memory."""
    with open("/proc/meminfo") as f:
        free = next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable"))
    each = 3e8 + 150 * A.obsp["spatial_distance"].nnz
    return max(1, min(CFG["n_jobs"], n_tasks, int(free * .5 / each)))


def thresholds():
    """Distance limit per LR pair. Given a dict, commot looks up every combination, so all are filled in."""
    rng = {(l, r): d for l, r, d in zip(LR["ligand"], LR["receptor"], LR["range_um"])}
    if len(set(rng.values())) == 1:
        return next(iter(rng.values()))
    low = min(rng.values())
    return {(l, r): rng.get((l, r), low) for l in set(LR["ligand"]) for r in set(LR["receptor"])}


def select(key):
    kind, a, b = key
    return dict(lr_pair=(a, b)) if kind == "pair" else \
        dict(pathway_name=a) if kind == "pathway" else {}


def slot(key):
    kind, a, b = key
    return f"{DB}-{a}-{b}" if kind == "pair" else f"{DB}-{a}" if kind == "pathway" else f"{DB}-total-total"


def summarize(key):
    """Direction of one LR pair (pathway), and strength and label-permutation p-value between cell groups."""
    ct.tl.communication_direction(A, database_name=DB, k=CFG["k"], **select(key))
    n = CFG["n_perm"] if CFG["test"] == "label" else 1
    ct.tl.cluster_communication(A, database_name=DB, clustering="group", n_permutations=n,
                                random_seed=CFG["seed"], **select(key))
    u = A.uns["commot_cluster-group-" + slot(key)]
    return (A.obsm["commot_sender_vf-" + slot(key)], A.obsm["commot_receiver_vf-" + slot(key)],
            u["communication_matrix"].to_numpy(), u["communication_pvalue"].to_numpy())


def permute_positions(job):
    """Position permutation (shuffle bin positions within each cell group and recompute the transport)."""
    seed, n, keys = job
    b = ad.AnnData(A.X, obs=A.obs, var=A.var)
    b.obsp["spatial_distance"] = A.obsp["spatial_distance"]
    ct.tl.cluster_communication_spatial_permutation(
        b, df_ligrec=LR[["ligand", "receptor", "pathway"]], database_name=DB, heteromeric=True,
        heteromeric_delimiter=SEP, dis_thr=THR, clustering="group", n_permutations=n,
        random_seed=seed, verbose=False)
    pre = "commot_cluster_spatial_permutation-group-"
    return n, np.stack([b.uns[pre + slot(k)]["communication_pvalue"].to_numpy() for k in keys])


def main(d):
    global A, LR, CFG, THR
    die_with_parent()
    with open(os.path.join(d, "config.json")) as f:
        CFG = json.load(f)
    A = ad.read_h5ad(os.path.join(d, "input.h5ad"))
    LR = pd.read_csv(os.path.join(d, "lr.csv"), keep_default_na=False)
    LR["range_um"] = LR["range_um"].astype(float)
    THR = thresholds()
    tree = cKDTree(A.obsm["spatial"])
    # Self pairs (distance 0) are stored explicitly; commot treats absent elements of a sparse matrix as out of range
    A.obsp["spatial_distance"] = tree.sparse_distance_matrix(
        tree, LR["range_um"].max(), output_type="coo_matrix").tocsr()

    say(f"Computing optimal transport ({A.n_obs:,} bins x {len(LR)} LR pairs)")
    ct.tl.spatial_communication(A, database_name=DB, df_ligrec=LR[["ligand", "receptor", "pathway"]],
                                dis_thr=THR, heteromeric=True, heteromeric_delimiter=SEP,
                                pathway_sum=True)
    keys = ([("pair", l, r) for l, r in zip(LR["ligand"], LR["receptor"])]
            + [("pathway", p, "") for p in sorted(set(LR["pathway"]))] + [("total", "", "")])
    sender = A.obsm[f"commot-{DB}-sum-sender"]
    receiver = A.obsm[f"commot-{DB}-sum-receiver"]
    col = [slot(k)[len(DB) + 1:] for k in keys]

    fork = mp.get_context("fork")
    say("Computing directions and strength between cell groups")
    with fork.Pool(workers(len(keys)), die_with_parent) as pool:
        out = pool.map(summarize, keys, chunksize=1)
    comm = np.stack([o[2] for o in out])
    p = np.stack([o[3] for o in out]) if CFG["test"] == "label" else np.full(comm.shape, np.nan)

    if CFG["test"] == "position":
        n, step = CFG["n_perm"], 5
        jobs = [(CFG["seed"] * 100003 + i, min(step, n - s), keys)
                for i, s in enumerate(range(0, n, step))]
        done, hits = 0, 0
        with fork.Pool(workers(len(jobs)), die_with_parent) as pool:
            for m, q in pool.imap_unordered(permute_positions, jobs):
                hits, done = hits + q * m, done + m
                say(f"Position permutation {done} / {n}")
        p = hits / n

    np.savez(os.path.join(d, "result.npz"), kind=[k[0] for k in keys], a=[k[1] for k in keys],
             b=[k[2] for k in keys], groups=sorted(A.obs["group"].astype(str).unique()),
             sender=sender[["s-" + c for c in col]].to_numpy("f4"),
             receiver=receiver[["r-" + c for c in col]].to_numpy("f4"),
             sender_vf=np.stack([o[0] for o in out]).astype("f4"),
             receiver_vf=np.stack([o[1] for o in out]).astype("f4"), comm=comm, pval=p)


if __name__ == "__main__":
    main(sys.argv[1])
