"""
chipatlas.py — ChIP-Atlas peak overlap enrichment (runs locally)

Overlaps a foreground BED vs a background BED with every TF ChIP-seq
experiment in ChIP-Atlas (per-SRX peaks), runs a Fisher exact test per SRX
(one-sided, greater; scipy.stats.fisher_exact) + BH correction
(statsmodels), and aggregates the results per TF.

The DB preprocessing step (preprocess_allpeaks) builds a sorted BED
containing only "TFs and others" SRX entries from
allPeaks_light.<genome>.05.bed.gz. Run it once.

Background design:
    The background should be a biologically appropriate peak set, e.g.
    all peaks that entered the differential analysis (a random genome
    background is not appropriate). Background peaks overlapping the
    foreground are removed before building the 2x2 contingency table.
"""

import os
import shutil
import subprocess

import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(_STREAMLIT_DIR, "db", "ChIP-Atlas")
PEAKS_DIR = os.path.join(DB_DIR, "peaks")
EXPERIMENT_LIST = os.path.join(DB_DIR, "experimentList.tab")
_HOME = os.path.expanduser("~")
BEDTOOLS = shutil.which("bedtools") or os.path.join(
    _HOME, "anaconda3", "envs", "shiny", "bin", "bedtools")

QVAL_SIG = 0.05  # BH-q threshold used to count an SRX as "significant" in the TF summary

# Antigen categories that are not TF names (tags, modifications, etc.).
# Kept in the SRX results but separated with is_tf=False in the TF summary.
NON_TF_ANTIGENS = {"Biotin", "Epitope tags", "GFP", "FLAG", "HA",
                   "Myc-tag", "V5", "His-tag", "5-hmC", "5-mC", "RNA"}


def db_paths(genome):
    return {
        "peaks": os.path.join(PEAKS_DIR, f"{genome}.tf_peaks.sorted.bed.gz"),
        "meta": os.path.join(PEAKS_DIR, f"{genome}.srx_meta.tsv"),
        "chroms": os.path.join(PEAKS_DIR, f"{genome}.chroms.txt"),
    }


def db_available(genome):
    return all(os.path.isfile(p) for p in db_paths(genome).values())


# =============================================================================
#  DB preprocessing (run once)
# =============================================================================

def preprocess_allpeaks(genome, allpeaks_gz=None, logger=None):
    """Build a sorted BED of TF experiments only + metadata from allPeaks_light."""
    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg, flush=True)

    if allpeaks_gz is None:
        local = os.path.join(PEAKS_DIR, f"allPeaks_light.{genome}.05.bed.gz")
        if os.path.isfile(local):
            allpeaks_gz = local
        else:
            # If the raw file is not present locally, stream it directly
            # from ChIP-Atlas (avoids keeping the ~22GB raw file on disk)
            allpeaks_gz = (f"https://chip-atlas.dbcls.jp/data/{genome}"
                           f"/allPeaks_light/allPeaks_light.{genome}.05.bed.gz")
    paths = db_paths(genome)
    if allpeaks_gz.startswith("http"):
        reader = f"curl -sL '{allpeaks_gz}' | zcat"
    else:
        reader = f"zcat '{allpeaks_gz}'"

    # 1) Extract SRX ids and metadata of TF experiments from experimentList
    log(f"Extracting TF experiments for {genome} from experimentList...")
    srx_meta = {}
    with open(EXPERIMENT_LIST, encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                continue
            if fields[1] == genome and fields[2] == "TFs and others":
                srx_meta[fields[0]] = (fields[3], fields[4], fields[5])
    log(f"TF experiments: {len(srx_meta)}")
    if not srx_meta:
        raise RuntimeError(f"No TF experiments found for {genome}")

    srx_file = paths["peaks"] + ".srxlist"
    with open(srx_file, "w") as f:
        for srx in srx_meta:
            f.write(srx + "\n")

    # 2) Filter allPeaks by SRX (sort order is preserved)
    log(f"Filtering {allpeaks_gz} (this takes a while)...")
    tmp_out = paths["peaks"] + ".tmp.gz"
    chroms_tmp = paths["chroms"] + ".tmp"
    gzip_bin = shutil.which("pigz") or "gzip"
    cmd = (
        f"{reader} | "
        f"awk -F'\\t' 'NR==FNR{{s[$1]=1; next}} "
        f"$4 in s {{ if ($1 != prev) {{ print $1 >> \"{chroms_tmp}\"; prev=$1 }} "
        f"print }}' '{srx_file}' - | "
        f"{gzip_bin} -c > '{tmp_out}'"
    )
    subprocess.run(["bash", "-c", cmd], check=True)

    # 3) Keep only SRX that actually have peaks in the metadata
    log("Collecting SRX with peaks...")
    res = subprocess.run(
        ["bash", "-c", f"zcat '{tmp_out}' | cut -f4 | sort -u"],
        capture_output=True, text=True, check=True)
    srx_with_peaks = [s for s in res.stdout.split("\n") if s]
    with open(paths["meta"], "w") as f:
        f.write("srx\tantigen\tcell_class\tcell_type\n")
        for srx in srx_with_peaks:
            if srx in srx_meta:
                ag, cc, ct = srx_meta[srx]
                f.write(f"{srx}\t{ag}\t{cc}\t{ct}\n")

    # chroms.txt: order of appearance (dummy lengths added for bedtools -g)
    seen = []
    with open(chroms_tmp) as f:
        for line in f:
            c = line.strip()
            if c and c not in seen:
                seen.append(c)
    with open(paths["chroms"], "w") as f:
        for c in seen:
            f.write(f"{c}\t999999999\n")
    os.remove(chroms_tmp)
    os.remove(srx_file)
    os.rename(tmp_out, paths["peaks"])
    log(f"Done: {paths['peaks']} "
        f"({len(srx_with_peaks)} SRX, {len(seen)} chroms)")
    return paths


# =============================================================================
#  Enrichment
# =============================================================================

def _prep_bed(bed_in, bed_out, chrom_order):
    """Reduce to 3 columns, keep only chroms present in the DB, sort in the
    same chrom order as the DB, and deduplicate.

    Returns: number of peaks
    """
    rank = {c: i for i, c in enumerate(chrom_order)}
    peaks = set()
    with open(bed_in) as f:
        for line in f:
            if line.startswith(("#", "track", "browser")) or not line.strip():
                continue
            fs = line.rstrip("\n").split("\t")
            if len(fs) < 3:
                continue
            try:
                start, end = int(fs[1]), int(fs[2])
            except ValueError:
                continue
            if fs[0] in rank and end > start:
                peaks.add((fs[0], start, end))
    ordered = sorted(peaks, key=lambda x: (rank[x[0]], x[1], x[2]))
    with open(bed_out, "w") as f:
        for c, s, e in ordered:
            f.write(f"{c}\t{s}\t{e}\n")
    return len(ordered)


def _count_overlaps_per_srx(bed_path, genome_paths):
    """Count input peaks overlapping each SRX's peaks.

    Returns: dict {srx: n_peaks_overlapping}
    """
    # -a is sorted, so the output is grouped by a-record.
    # Reset seen[] per a-record to keep memory proportional to the number of SRX.
    cmd = (
        f"'{BEDTOOLS}' intersect -sorted -g '{genome_paths['chroms']}' "
        f"-a '{bed_path}' -b <(zcat '{genome_paths['peaks']}') -wa -wb | "
        "awk -F'\\t' '{rec=$1\"\\t\"$2\"\\t\"$3} "
        "rec != prev {split(\"\", seen); prev=rec} "
        "!seen[$7]++ {c[$7]++} "
        "END {for (s in c) print s\"\\t\"c[s]}'"
    )
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"bedtools intersect failed: {res.stderr[-1000:]}")
    counts = {}
    for line in res.stdout.split("\n"):
        if line:
            srx, n = line.split("\t")
            counts[srx] = int(n)
    return counts


def enrich(fg_bed, bg_bed, genome, work_dir, logger=None,
           exclude_fg_from_bg=True):
    """ChIP-Atlas overlap enrichment core.

    Args:
        fg_bed: foreground peaks (e.g. differentially opened peaks)
        bg_bed: background peaks (e.g. all peaks in the differential analysis)
        genome: mm10 / hg38
    Returns:
        (srx_df, tf_df, stats: dict)
    """
    def log(msg):
        if logger:
            logger.info(msg)

    paths = db_paths(genome)
    if not db_available(genome):
        raise RuntimeError(
            f"ChIP-Atlas peak DB for {genome} not found. "
            f"Run motif_lib.chipatlas.preprocess_allpeaks('{genome}') first.")

    os.makedirs(work_dir, exist_ok=True)
    chrom_order = [line.split("\t")[0]
                   for line in open(paths["chroms"]).read().splitlines()
                   if line.strip()]

    fg_sorted = os.path.join(work_dir, "fg.sorted.bed")
    bg_sorted = os.path.join(work_dir, "bg.sorted.bed")
    n_fg = _prep_bed(fg_bed, fg_sorted, chrom_order)
    n_bg_raw = _prep_bed(bg_bed, bg_sorted, chrom_order)
    if n_fg == 0:
        raise RuntimeError("No usable foreground peaks (chrom mismatch?)")
    if n_bg_raw == 0:
        raise RuntimeError("No usable background peaks (chrom mismatch?)")

    # control = background minus peaks overlapping the foreground
    ctrl_bed = os.path.join(work_dir, "ctrl.sorted.bed")
    if exclude_fg_from_bg:
        cmd = (f"'{BEDTOOLS}' intersect -sorted -g '{paths['chroms']}' "
               f"-v -a '{bg_sorted}' -b '{fg_sorted}' > '{ctrl_bed}'")
        subprocess.run(["bash", "-c", cmd], check=True)
    else:
        shutil.copy(bg_sorted, ctrl_bed)
    n_ctrl = sum(1 for _ in open(ctrl_bed))
    if n_ctrl == 0:
        raise RuntimeError(
            "No control peaks remain after removing foreground overlaps. "
            "Background must contain peaks beyond the foreground set.")
    log(f"fg={n_fg} peaks, bg={n_bg_raw} → control={n_ctrl} peaks")

    log("Counting overlaps: foreground vs ChIP-Atlas...")
    fg_counts = _count_overlaps_per_srx(fg_sorted, paths)
    log("Counting overlaps: control vs ChIP-Atlas...")
    ctrl_counts = _count_overlaps_per_srx(ctrl_bed, paths)

    meta = pd.read_csv(paths["meta"], sep="\t")

    # Per-SRX Fisher exact (one-sided greater) + BH
    log(f"Fisher exact test for {len(meta)} SRX experiments...")
    rows = []
    for srx in meta["srx"]:
        a = fg_counts.get(srx, 0)
        b = ctrl_counts.get(srx, 0)
        if a == 0 and b == 0:
            continue
        _, p = fisher_exact([[a, n_fg - a], [b, n_ctrl - b]],
                            alternative="greater")
        fg_frac = a / n_fg
        ctrl_frac = b / n_ctrl
        fe = (fg_frac / ctrl_frac) if b > 0 else float("inf")
        rows.append((srx, a, b, fg_frac, ctrl_frac, fe, p))
    srx_df = pd.DataFrame(rows, columns=[
        "srx", "fg_overlap", "ctrl_overlap", "fg_fraction", "ctrl_fraction",
        "fold_enrichment", "p"])
    if srx_df.empty:
        return srx_df, pd.DataFrame(), {"n_fg": n_fg, "n_ctrl": n_ctrl}
    srx_df["q"] = multipletests(srx_df["p"], method="fdr_bh")[1]
    srx_df = srx_df.merge(meta, on="srx", how="left")
    srx_df = srx_df.sort_values(["q", "p"]).reset_index(drop=True)

    # Aggregate per TF (antigen)
    tf_rows = []
    for tf, g in srx_df.groupby("antigen"):
        sig = g[g["q"] < QVAL_SIG]
        best = g.iloc[0]
        finite_fe = g.loc[g["fold_enrichment"] != float("inf"),
                          "fold_enrichment"]
        cell_counts = sig["cell_type"].value_counts()
        tf_rows.append((
            tf, len(g), len(sig), best["srx"], best["q"],
            best["fold_enrichment"],
            finite_fe.median() if len(finite_fe) else float("inf"),
            ";".join(cell_counts.index[:3]),
        ))
    tf_df = pd.DataFrame(tf_rows, columns=[
        "tf", "n_srx", "n_srx_sig", "best_srx", "best_q",
        "best_fold_enrichment", "median_fold_enrichment", "top_cell_types"])
    tf_df["is_tf"] = ~tf_df["tf"].isin(NON_TF_ANTIGENS)
    tf_df = tf_df.sort_values(["is_tf", "best_q", "best_fold_enrichment"],
                              ascending=[False, True, False]
                              ).reset_index(drop=True)

    srx_df.to_csv(os.path.join(work_dir, "chipatlas_srx_results.tsv"),
                  sep="\t", index=False)
    tf_df.to_csv(os.path.join(work_dir, "chipatlas_tf_results.tsv"),
                 sep="\t", index=False)
    stats = {"n_fg": n_fg, "n_bg": n_bg_raw, "n_ctrl": n_ctrl,
             "n_srx_tested": len(srx_df)}
    log(f"Done: {len(srx_df)} SRX tested, "
        f"{int((srx_df['q'] < QVAL_SIG).sum())} significant (q<{QVAL_SIG})")
    return srx_df, tf_df, stats
