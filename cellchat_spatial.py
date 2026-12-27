"""Computation of CellChat for spatial transcriptomics (used by pages/cellchat_spatial_rust.py).

Port of computeCommunProb (datatype = "spatial") / computeRegionDistance of R CellChat 2.2.0.
The only difference from the non-spatial version is that the communication probability is multiplied
by a factor for the distance between cell groups, P.spatial (and by 0/1 for contact):

    Prob = P1*P2*P3*P4 * P.spatial        Pboot = P1b*P2b*P3b*P4b * P.spatial

P.spatial is a non-negative constant that does not change with permutation, so for non-zero pairs
#{Pboot > Prob} is the same as before multiplication. The test therefore uses cellchat_analysis of
pages/cellchat_rust.py (Rust kernels) as is, and the factor is applied to the resulting
probabilities (pairs that become 0 get p = 1, as in R).

Differences from R:
* The nearest-neighbour search is exact (scipy cKDTree). R uses an approximate method (Annoy).
* contact.knn.k is not supported. The R implementation compares within-sample indices with
  within-group indices.
* The contact constraint follows the annotation of each LR pair. R assumes an order
  (diffusible signaling first).
"""
import math
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import trim_mean

CONTACT = "Cell-Cell Contact"
_HD_BARCODE = re.compile(r"s_(\d{3})um_(\d{5})_(\d{5})")


# ---- Coordinates -------------------------------------------------------------------
def parse_visium_hd_barcodes(names):
    """Visium HD bin barcodes (s_016um_00297_00147-1) -> (coordinates in µm, bin size in µm).

    The numbers are the row and column of the bin grid, so multiplying by the bin size gives µm
    without any pixel conversion.
    None if any barcode cannot be parsed or bin sizes are mixed."""
    out = np.empty((len(names), 2))
    bins = set()
    for i, name in enumerate(names):
        m = _HD_BARCODE.search(str(name))
        if m is None:
            return None
        b = int(m.group(1))
        bins.add(b)
        out[i] = (int(m.group(3)) * b, int(m.group(2)) * b)   # x = column, y = row
    if len(bins) != 1:
        return None
    return out, float(bins.pop())


def n_barcode_sources(names):
    """Number of distinct barcode parts (prefix/suffix) outside s_016um_row_col."""
    return len({_HD_BARCODE.sub("", str(n)) for n in names})


def microns_per_pixel_from_uns(adata):
    """µm/pixel from the scalefactors in uns['spatial']. None if missing or different between samples."""
    sp = adata.uns.get("spatial", None)
    if not hasattr(sp, "values"):
        return None
    vals = set()
    for lib in sp.values():
        sf = lib.get("scalefactors", {}) if hasattr(lib, "get") else {}
        if sf.get("microns_per_pixel"):
            vals.add(round(float(sf["microns_per_pixel"]), 6))
        elif sf.get("bin_size_um") and sf.get("spot_diameter_fullres"):
            vals.add(round(float(sf["bin_size_um"]) / float(sf["spot_diameter_fullres"]), 6))
        else:
            return None
    return vals.pop() if len(vals) == 1 else None


def nearest_spacing(coords, samples):
    """Median nearest center-to-center distance within a sample (same unit as the coordinates).
    Used to check that the conversion is right.
    ValueError if a sample has duplicate coordinates (sample column not specified)."""
    d = []
    samples = np.asarray(samples)
    for s in pd.unique(samples):
        xy = coords[samples == s]
        if len(xy) < 2:
            continue
        near = cKDTree(xy).query(xy, k=2, workers=-1)[0][:, 1]
        if (near == 0).any():
            raise ValueError(
                f"Sample '{s}' contains bins with the same coordinates. If the file contains several sections, "
                "choose the column that identifies the section (sample).")
        d.append(near)
    if not d:
        raise ValueError("Not enough coordinates (at least 2 are needed per sample).")
    return float(np.median(np.concatenate(d)))


# ---- Distance between cell groups (computeRegionDistance) -------------------------------------
def region_distance(coords_um, labels, cell_types, samples=None, interaction_range=250.0,
                    contact_range=None, tol=5.0, k_min=10):
    """Distance between cell groups (µm, NaN for pairs that are not near) and the 0/1 contact matrix.

    Uses the distance from each bin of group i to its nearest bin of group j. Distance = 10% trimmed mean;
    "near" = at least k_min distinct bins of group j are a nearest neighbour within range.
    contact_range=None means no contact constraint (all 1)."""
    coords_um = np.asarray(coords_um, dtype=float)
    if not np.isfinite(coords_um).all():
        raise ValueError("The coordinates contain missing values.")
    labels = np.asarray(labels)
    samples = np.zeros(len(labels), int) if samples is None else np.asarray(samples)
    K, S = len(cell_types), pd.unique(samples)
    d = np.full((K, K, len(S)), np.nan)
    near = np.zeros((K, K), bool)
    contact = np.zeros((K, K), bool)
    for s, sample in enumerate(S):
        idx = [np.flatnonzero((labels == c) & (samples == sample)) for c in cell_types]
        for j in range(K):
            if len(idx[j]) == 0:
                continue
            tree = cKDTree(coords_um[idx[j]])
            for i in range(K):
                if len(idx[i]) == 0:
                    continue
                dist, nn = tree.query(coords_um[idx[i]], k=1, workers=-1)
                near[i, j] |= len(np.unique(nn[dist - interaction_range < tol])) >= k_min
                if contact_range is not None:
                    contact[i, j] |= len(np.unique(nn[dist - contact_range < tol])) >= k_min
                d[i, j, s] = trim_mean(dist, 0.1)
    has = np.isfinite(d)
    d = np.where(has.any(2), np.where(has, d, 0).sum(2) / np.maximum(has.sum(2), 1), np.nan)
    d = (d + d.T) / 2
    d[~(near & near.T)] = np.nan
    adj = (contact & contact.T).astype(float) if contact_range is not None else np.ones((K, K))
    return d, adj


def min_group_distance(d):
    """Smallest distance between different cell groups (µm). None if no pair is near."""
    off = d[~np.eye(len(d), dtype=bool)]
    off = off[np.isfinite(off)]
    return float(off.min()) if len(off) else None


def suggest_scale_distance(d):
    """Suggested scale.distance: satisfies the R guidance (minimum scaled distance between 1 and 2),
    rounded up to 2 significant digits."""
    m = min_group_distance(d)
    if m is None or m <= 0:
        return None
    raw = 1.0 / m
    unit = 10.0 ** (math.floor(math.log10(raw)) - 1)
    v = round(math.ceil(raw / unit - 1e-9) * unit, 12)
    return v if v * m >= 1 else round(v + unit, 12)


def spatial_factor(d, distance_use=True, scale_distance=0.01):
    """Distance matrix -> factor P.spatial applied to the probability (as in computeCommunProb)."""
    if not distance_use:
        return np.isfinite(d).astype(float)
    m = min_group_distance(d)
    if m is None:
        raise ValueError("No pair of cell groups is within interaction.range. "
                         "Check the coordinate unit, interaction.range and k.min.")
    if m * scale_distance < 1:
        raise ValueError(
            f"scale.distance is too small (minimum scaled distance {m * scale_distance:.3g} < 1). "
            f"Use {suggest_scale_distance(d):g} or larger.")
    P = np.zeros_like(d)
    ok = np.isfinite(d) & ~np.eye(len(d), dtype=bool)
    P[ok] = 1.0 / (d[ok] * scale_distance)
    np.fill_diagonal(P, P.max())
    return P


# ---- Communication probability -----------------------------------------------------------------
def apply_spatial(prob, pval, annotation, P_spatial, adj_contact):
    """Apply the factor to the probability (K x K x LR). The contact constraint applies only to Cell-Cell Contact pairs."""
    is_contact = np.asarray(annotation) == CONTACT
    w = np.where(is_contact[None, None, :], (P_spatial * adj_contact)[:, :, None],
                 P_spatial[:, :, None])
    prob = prob * w
    return prob, np.where(prob == 0, 1.0, pval)


def spatial_cellchat(adata, groupby, coords_um, samples, resource, spatial, trim_threshold=0.05,
                     apply_pval_filter=True, **kwargs):
    """Spatial CellChat. Returns the same structure as cellchat_analysis plus 'spatial'.

    spatial: interaction_range, contact_range (None = no constraint), tol, k_min,
             distance_use, scale_distance (None = automatic)
    kwargs are passed to cellchat_analysis unchanged."""
    import pages.cellchat_rust as cc

    labels = adata.obs[groupby].to_numpy()
    cell_types = np.array(sorted(pd.unique(labels)))
    # Report wrong settings before the time-consuming test
    d, adj = region_distance(coords_um, labels, cell_types, samples, spatial["interaction_range"],
                             spatial["contact_range"], spatial["tol"], spatial["k_min"])
    scale = spatial.get("scale_distance") or suggest_scale_distance(d)
    P = spatial_factor(d, spatial["distance_use"], scale)

    res = cc.cellchat_analysis(adata, groupby=groupby, resource=resource,
                               trim_threshold=trim_threshold, apply_pval_filter=False, **kwargs)
    if "error" in res:
        return res
    types, _, pairs = res["net"]["dimnames"]
    if list(types) != list(cell_types):
        raise RuntimeError("The order of cell groups does not match the distance matrix.")
    lr = resource.loc[pairs]
    prob, pval = apply_spatial(res["net"]["prob"], res["net"]["pval"], lr["annotation"], P, adj)
    if apply_pval_filter:
        prob[pval > trim_threshold] = 0

    net = {"prob": prob, "pval": pval}
    netP = cc.computeCommunProbPathway(net, lr, thresh=trim_threshold,
                                       apply_pval_filter=apply_pval_filter, r_patcher=False)
    if netP["pathways"] is not None and len(netP["pathways"]) > 0:
        centr = cc.netAnalysis_computeCentrality(netP["prob"])
        netP["centr"] = {i: centr[i] for i in range(len(netP["pathways"]))}
    i, j, k = np.nonzero(prob > 0)
    res["results"] = pd.DataFrame({
        "source": cell_types[i], "target": cell_types[j],
        "interaction_name": np.asarray(pairs)[k],
        "ligand": lr["ligand"].to_numpy()[k], "receptor": lr["receptor"].to_numpy()[k],
        "prob": prob[i, j, k], "pval": pval[i, j, k],
        "annotation": lr["annotation"].to_numpy()[k], "distance_um": d[i, j]})
    res["net"] = {**net, "dimnames": res["net"]["dimnames"],
                  "centr": cc.netAnalysis_computeCentrality(prob.sum(2)[:, :, None])[0]}
    res["netP"] = netP
    res["network"] = cc.aggregateCell_Cell_Communication(
        net, cell_types, pval_threshold=trim_threshold, apply_pval_filter=apply_pval_filter,
        r_patcher=False)
    frame = lambda m: pd.DataFrame(m, index=cell_types, columns=cell_types)
    res["spatial"] = {**spatial, "scale_distance": scale if spatial["distance_use"] else None,
                      "distance": frame(d), "contact": frame(adj), "P_spatial": frame(P),
                      "coords_um": np.asarray(coords_um), "samples": np.asarray(samples)}
    return res
