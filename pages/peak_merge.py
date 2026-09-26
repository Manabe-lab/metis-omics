"""
Peak File Merge --
Merge BED/narrowPeak/broadPeak files from multiple samples
to create consensus/union/intersection peak sets.

Coverage Cutoff method (Rymuza et al., NAR 2024):
Implemented with bedtools multiinter + bedtools merge.
geniml (Rymuza et al., NAR 2024) CCF/HMM universe also available.
"""

import streamlit as st
import pandas as pd
import subprocess
import os
import io
import time
import shutil
import plotly.express as px
from helper_func import server_file_browser

st.set_page_config(page_title="Peak Merge", page_icon="", layout="wide")

# --- /dev/shm temp directory ---
shm_dir = '/dev/shm'
streamlit_temp_dir = os.path.join(shm_dir, 'streamlit_temp_peakmerge')
if not os.path.exists(streamlit_temp_dir):
    try:
        os.makedirs(streamlit_temp_dir)
    except OSError:
        pass
TMPFS_MOUNT = streamlit_temp_dir


def clean_old_files(directory: str, days: int = 2):
    current_time = time.time()
    if not os.path.isdir(directory):
        return
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        if os.path.isfile(file_path):
            file_age = current_time - os.path.getmtime(file_path)
            if file_age > (days * 24 * 60 * 60):
                try:
                    os.remove(file_path)
                except Exception:
                    pass


clean_old_files(TMPFS_MOUNT)


# --- Helper functions ---

def run_command(command: str) -> subprocess.CompletedProcess:
    """Run shell commands such as bedtools."""
    try:
        result = subprocess.run(command, shell=True, check=True,
                                capture_output=True, text=True)
        if result.stderr:
            st.warning(f"stderr: {result.stderr[:4000]}")
        return result
    except subprocess.CalledProcessError as e:
        st.error(f"Command failed: {e.stderr[:1000]}")
        raise


def determine_file_type(filename: str) -> str:
    fname = filename.lower()
    if 'narrowpeak' in fname:
        return 'narrowPeak'
    elif 'broadpeak' in fname:
        return 'broadPeak'
    elif fname.endswith('.bed'):
        return 'bed'
    return 'unknown'


def extract_and_sort_bed3(file_path: str, out_path: str) -> int:
    """Extract chr,start,end (3 columns) from BED/narrowPeak/broadPeak + sort.
    Excludes header lines (# or track or browser).
    Returns peak count.
    """
    cmd = (f"grep -v '^#' {file_path} | grep -v '^track' | grep -v '^browser' | "
           f"cut -f1-3 | sort -k1,1 -k2,2n > {out_path}")
    run_command(cmd)
    # count lines
    result = subprocess.run(f"wc -l < {out_path}", shell=True,
                            capture_output=True, text=True)
    return int(result.stdout.strip()) if result.stdout.strip() else 0


def save_uploaded_to_temp(uploaded_file, temp_dir: str) -> str:
    """Save uploaded file to temp directory."""
    out_path = os.path.join(temp_dir, uploaded_file.name)
    with open(out_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    return out_path


def run_multiinter(sorted_beds: list, names: list,
                   temp_dir: str) -> pd.DataFrame:
    """Run bedtools multiinter and return DataFrame."""
    beds_str = " ".join(sorted_beds)
    names_str = " ".join(names)
    out_file = os.path.join(temp_dir, "multiinter_result.tsv")
    cmd = (f"bedtools multiinter -i {beds_str} "
           f"-names {names_str} -header > {out_file}")
    run_command(cmd)
    df = pd.read_csv(out_file, sep='\t')
    return df


def merge_bed_file(bed_file: str, distance: int, out_file: str) -> int:
    """Run bedtools merge. Returns peak count after merge."""
    cmd = f"bedtools merge -d {distance} -i {bed_file} > {out_file}"
    run_command(cmd)
    result = subprocess.run(f"wc -l < {out_file}", shell=True,
                            capture_output=True, text=True)
    return int(result.stdout.strip()) if result.stdout.strip() else 0


def compute_stats(bed_file: str) -> dict:
    """Compute peak statistics from a BED file."""
    df = pd.read_csv(bed_file, sep='\t', header=None,
                     usecols=[0, 1, 2], names=['chrom', 'start', 'end'])
    if df.empty:
        return {'count': 0, 'mean_size': 0, 'median_size': 0, 'total_bp': 0}
    sizes = df['end'] - df['start']
    return {
        'count': len(df),
        'mean_size': int(sizes.mean()),
        'median_size': int(sizes.median()),
        'total_bp': int(sizes.sum()),
    }


def common_prefix_from_names(names: list) -> str:
    """Extract common tokens from a list of file names.
    Split by '_', find tokens common to all files, join in original order.
    e.g.: 1_BMDM_H3K27ac + 2_BMDM_H3K27ac -> BMDM_H3K27ac
          BMDM_H3K27ac_rep1 + BMDM_H3K27ac_rep2 -> BMDM_H3K27ac
          H3K27ac_BMDM + H3K4me3_BMDM -> BMDM
    """
    if not names:
        return "merged"
    # Remove all extensions (.sorted.relaxed.bed -> stem)
    stems = []
    for n in names:
        stem = n
        while '.' in stem:
            stem, _ = os.path.splitext(stem)
        stems.append(stem)
    # Split by '_' into tokens
    token_lists = [s.split('_') for s in stems]
    # Set of tokens common to all files
    common = set(token_lists[0])
    for tl in token_lists[1:]:
        common &= set(tl)
    if not common:
        return "merged"
    # Preserve order from first file
    ordered = [t for t in token_lists[0] if t in common]
    result = '_'.join(ordered)
    if len(result) < 2:
        return "merged"
    return result


def _find_bedgraph_to_bigwig() -> str:
    """Find bigtools bedgraphtobigwig or UCSC bedGraphToBigWig."""
    from pathlib import Path
    candidates = [
        Path.home() / 'anaconda3' / 'envs' / 'shiny' / 'bin' / 'bedgraphtobigwig',
        Path.home() / 'Programs' / 'NGStools' / 'bedGraphToBigWig',
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    # shutil.which fallback
    import shutil
    for name in ['bedgraphtobigwig', 'bedGraphToBigWig']:
        found = shutil.which(name)
        if found:
            return found
    return 'bedGraphToBigWig'  # fallback, will fail with clear error


BEDGRAPH_TO_BIGWIG = _find_bedgraph_to_bigwig()


def beds_to_coverage_bigwigs(sorted_beds: list, chrom_sizes_file: str,
                              out_folder: str, prefix: str = 'all') -> None:
    """Generate _start.bw, _core.bw, _end.bw from BED files.
    Uses bedtools genomecov -bg + bedGraphToBigWig for fast processing."""
    # Concatenate all BEDs
    combined = os.path.join(out_folder, '_combined.bed')
    beds_str = " ".join(sorted_beds)
    run_command(f"cat {beds_str} | sort -k1,1 -k2,2n > {combined}")

    # --- core.bw: standard coverage ---
    core_bg = os.path.join(out_folder, '_core.bedgraph')
    run_command(f"bedtools genomecov -bg -i {combined} -g {chrom_sizes_file} "
                f"> {core_bg}")
    core_bw = os.path.join(out_folder, f'{prefix}_core.bw')
    run_command(f"{BEDGRAPH_TO_BIGWIG} {core_bg} {chrom_sizes_file} {core_bw}")

    # --- start.bw: start coordinate counts ---
    start_bed = os.path.join(out_folder, '_starts.bed')
    # Each peak start -> (chrom, start, start+1) as 1bp BED
    run_command(
        f"awk -v OFS='\\t' '{{print $1, $2, $2+1}}' {combined} "
        f"| sort -k1,1 -k2,2n > {start_bed}"
    )
    start_bg = os.path.join(out_folder, '_start.bedgraph')
    run_command(f"bedtools genomecov -bg -i {start_bed} -g {chrom_sizes_file} "
                f"> {start_bg}")
    start_bw = os.path.join(out_folder, f'{prefix}_start.bw')
    run_command(f"{BEDGRAPH_TO_BIGWIG} {start_bg} {chrom_sizes_file} {start_bw}")

    # --- end.bw: end coordinate counts ---
    end_bed = os.path.join(out_folder, '_ends.bed')
    # Each peak end -> (chrom, end-1, end) as 1bp BED
    run_command(
        f"awk -v OFS='\\t' '$3>0 {{print $1, $3-1, $3}}' {combined} "
        f"| sort -k1,1 -k2,2n > {end_bed}"
    )
    end_bg = os.path.join(out_folder, '_end.bedgraph')
    run_command(f"bedtools genomecov -bg -i {end_bed} -g {chrom_sizes_file} "
                f"> {end_bg}")
    end_bw = os.path.join(out_folder, f'{prefix}_end.bw')
    run_command(f"{BEDGRAPH_TO_BIGWIG} {end_bg} {chrom_sizes_file} {end_bw}")

    # Remove intermediate files
    for f in [combined, core_bg, start_bed, start_bg, end_bed, end_bg]:
        try:
            os.remove(f)
        except OSError:
            pass


def run_geniml_universe(method: str, coverage_folder: str, out_file: str,
                         merge: int = 0, filter_size: int = 0,
                         cutoff: int = None) -> None:
    """Run geniml universe construction method."""
    if method == 'cc':
        from geniml.universe.cc_universe import cc_universe
        cc_universe(coverage_folder, out_file, merge=merge,
                    filter_size=filter_size, cutoff=cutoff)
    elif method == 'ccf':
        from geniml.universe.ccf_universe import ccf_universe
        ccf_universe(coverage_folder, out_file)
    elif method == 'hmm':
        from geniml.universe.hmm_universe import hmm_universe
        hmm_universe(coverage_folder, out_file)


# ===== Main UI =====

st.title("Peak File Merge")
st.caption("Merge multiple BED/narrowPeak/broadPeak files to create consensus/union peak sets")

# --- 1. File Input ---
st.header("1. File Input")

col_upload, col_server = st.columns(2)

with col_upload:
    uploaded_files = st.file_uploader(
        "Upload BED / narrowPeak / broadPeak",
        accept_multiple_files=True,
        type=['bed', 'narrowPeak', 'broadPeak'],
        key="pm_upload",
    )

with col_server:
    server_files = server_file_browser(
        label="Select files from server",
        file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
        key_prefix="pm",
        multiple=True,
    )

# Build file list
file_entries = []  # list of (name, path_or_uploaded, source)

if uploaded_files:
    for uf in uploaded_files:
        file_entries.append((uf.name, uf, 'upload'))

if server_files:
    for sf in server_files:
        file_entries.append((os.path.basename(sf), sf, 'server'))

if file_entries:
    st.subheader("Input File List")
    info_rows = []
    for name, src, source_type in file_entries:
        info_rows.append({
            'File Name': name,
            'Source': 'Upload' if source_type == 'upload' else 'Server',
            'Format': determine_file_type(name),
        })
    st.dataframe(pd.DataFrame(info_rows), use_container_width=True,
                 hide_index=True)
else:
    st.info("Please provide at least 2 BED/narrowPeak/broadPeak files.")
    st.stop()

if len(file_entries) < 2:
    st.warning("At least 2 files are required.")
    st.stop()

# --- 2. Merge Method ---
st.header("2. Merge Method")

with st.expander("Description of each method"):
    st.markdown("""
**bedtools-based:**

| Method | Coverage cutoff | Description |
|--------|----------------|-------------|
| **Consensus (>=N samples)** | Any intermediate value (default 2) | Extract regions present in N or more samples |
| **Union (any sample)** | 1 | Include if present in any sample (union of all peaks) |
| **Intersection (all samples)** | Same as sample count | Only peaks common to all samples |
| **Simple merge** | None | Concatenate all files then merge overlapping intervals |

Consensus / Union / Intersection use the same algorithm (`bedtools multiinter` -> cutoff filter -> `bedtools merge`), differing only in the cutoff value.
Simple merge uses `cat | sort | bedtools merge` to simply merge overlapping intervals.

**geniml-based** ([Rymuza et al., NAR 2024](https://doi.org/10.1093/nar/gkae685)):

| Method | Description |
|--------|-------------|
| **CCF (Flexible Coverage Cutoff)** | Sets confidence intervals on coverage cutoffs, building a universe with flexible boundaries |
| **HMM** | Uses Hidden Markov Model on start/core/end signals to estimate optimal boundaries. Highest boundary precision |

geniml methods analyze coverage signals at base-pair resolution, so distance parameters like `bedtools merge -d` are not needed.

---

**geniml universe conceptual diagram** (Rymuza et al., NAR 2024, Figure 2):
""")
    _img_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "universe.png")
    if os.path.exists(_img_path):
        st.image(_img_path, use_container_width=True)
    st.markdown("""
**(A) Basic concept of coverage-based universe:**
Measures overlap of input peak sets (each row = one sample) as coverage,
and defines the universe using a cutoff value. cutoff=1 -> Union, cutoff=N -> Intersection,
intermediate values -> Consensus.

**(B) Concept of flexible regions:**
Compared to fixed boundaries (left), flexible regions (right) add
confidence intervals to boundaries, distinguishing core (certain regions) from
flexible boundaries (extendable regions).

**(C) CCF (Flexible Coverage Cutoff) Universe:**
Introduces flexible boundaries to coverage cutoff. Core regions (dark color) have
high coverage, flexible boundaries (light color) are regions where coverage
fluctuates near the cutoff. Can express boundary uncertainty.

**(D) Start / End / Coverage signal tracks:**
Records each peak's start coordinate, end coordinate, and core coverage
as signal tracks on the genome at base-pair resolution.
HMM and LH use these signals as input.

**(E) LH (Likelihood) Universe:**
Determines optimal boundary positions using maximum likelihood estimation
of start/end signals.

**(F) HMM Universe:**
Uses Hidden Markov Model to estimate hidden states (inside/outside region)
from start/core/end signals as emissions. Method with highest boundary precision.

---

**Recommendation from the paper (Rymuza et al., NAR 2024):**

In comprehensive benchmarks, **HMM universe** showed the highest performance in boundary precision,
making it optimal when precise peak boundaries are needed.
Meanwhile, **CCF universe** has flexible boundaries, allowing users to adjust stringency in downstream analysis.
Traditional **CC (coverage cutoff)** (equivalent to Consensus/Union/Intersection in this tool) is simplest but has lower boundary precision.

**If choosing one, HMM is recommended, but CCF is also useful when flexibility is needed.**
""")

merge_method = st.radio(
    "Select method",
    ["Consensus (>=N samples)", "Union (any sample)",
     "Intersection (all samples)", "Simple merge",
     "CCF (geniml)", "HMM (geniml)"],
    key="pm_method",
    horizontal=True,
)

# --- 3. Parameters ---
st.header("3. Parameters")

_is_geniml = merge_method in ("CCF (geniml)", "HMM (geniml)")

if _is_geniml:
    geniml_genome = st.selectbox(
        "Genome (required for coverage bigWig generation)",
        ["mm10", "mm39", "hg38"],
        key="pm_geniml_genome",
    )
    st.info(f"{merge_method}: Automatically estimates optimal boundaries from coverage signals. "
            "No additional parameters needed.")
    cutoff_n = None
    merge_distance = 0
else:
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        if merge_method == "Simple merge":
            cutoff_n = None
            st.info("Concatenate all files then merge overlapping intervals")
        else:
            # Determine default value based on method
            if merge_method == "Union (any sample)":
                default_cutoff = 1
            elif merge_method == "Intersection (all samples)":
                default_cutoff = len(file_entries)
            else:  # Consensus
                default_cutoff = min(2, len(file_entries))

            cutoff_n = st.number_input(
                "Coverage cutoff (extract peaks present in >=N samples)",
                min_value=1, max_value=len(file_entries),
                value=default_cutoff,
                step=1, key="pm_cutoff_n",
                help=(f"1 = Union (any sample), "
                      f"{len(file_entries)} = Intersection (all samples), "
                      f"intermediate = Consensus"),
            )

    with col_p2:
        merge_distance = st.number_input(
            "bedtools merge -d: adjacent peak merge distance (bp)",
            min_value=0, max_value=100000, value=0, step=1,
            key="pm_merge_d",
            help=("0 = merge only overlapping intervals. Larger values also merge nearby peaks.\n\n"
                  "Guide: TF 0-100, H3K27ac/H3K4me3 0-250, H3K4me1 250-500, "
                  "H3K36me3 500-1000, H3K27me3 500-2500"),
        )

# --- Advanced options ---
with st.expander("Advanced Options"):
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        remove_chrM = st.checkbox("Remove chrM", value=False, key="pm_rm_chrm")
        remove_nonstandard = st.checkbox(
            "Remove non-standard chromosomes (chrUn_, _random, etc.)",
            value=False, key="pm_rm_nonstandard",
        )
    with col_a2:
        min_peak_size = st.number_input(
            "Min peak size (bp) (0 = no filter)",
            min_value=0, max_value=100000, value=0, step=10,
            key="pm_min_peak_size",
        )
        max_peak_size = st.number_input(
            "Max peak size (bp) (0 = no filter)",
            min_value=0, max_value=10000000, value=0, step=100,
            key="pm_max_peak_size",
        )

# --- 4. Execute ---
st.header("4. Execute")

if st.button("Run Merge", type="primary", key="pm_run"):
    with st.spinner("Processing..."):
        # Session-specific temp directory
        session_temp = os.path.join(TMPFS_MOUNT, f"session_{int(time.time())}")
        os.makedirs(session_temp, exist_ok=True)

        try:
            # --- Step 1: Convert files to BED3 + sort ---
            sorted_beds = []
            names = []
            peak_counts_input = {}

            for i, (name, src, source_type) in enumerate(file_entries):
                # Save file to temp
                if source_type == 'upload':
                    raw_path = save_uploaded_to_temp(src, session_temp)
                else:
                    raw_path = src  # Server files used directly

                # BED3 conversion + sort
                safe_name = f"sorted_{i}_{name}".replace(' ', '_')
                sorted_path = os.path.join(session_temp, safe_name)
                n_peaks = extract_and_sort_bed3(raw_path, sorted_path)

                # Option: remove chrM
                if remove_chrM:
                    filtered = sorted_path + ".nochrM"
                    run_command(f"grep -v '^chrM' {sorted_path} > {filtered}")
                    os.rename(filtered, sorted_path)
                    result = subprocess.run(f"wc -l < {sorted_path}",
                                            shell=True, capture_output=True,
                                            text=True)
                    n_peaks = int(result.stdout.strip()) if result.stdout.strip() else 0

                # Option: remove non-standard chromosomes
                if remove_nonstandard:
                    filtered = sorted_path + ".standard"
                    run_command(
                        f"grep -v '_random' {sorted_path} | "
                        f"grep -v 'chrUn_' | grep -v '_alt' > {filtered}"
                    )
                    os.rename(filtered, sorted_path)
                    result = subprocess.run(f"wc -l < {sorted_path}",
                                            shell=True, capture_output=True,
                                            text=True)
                    n_peaks = int(result.stdout.strip()) if result.stdout.strip() else 0

                sorted_beds.append(sorted_path)
                # For multiinter -names: no spaces
                clean_name = os.path.splitext(name)[0].replace(' ', '_')
                names.append(clean_name)
                peak_counts_input[name] = n_peaks

            st.success(f"BED3 conversion complete: {len(sorted_beds)} files")

            # --- Step 2: Run merge ---
            merged_output = os.path.join(session_temp, "merged_peaks.bed")

            if _is_geniml:
                # geniml: BED -> coverage bigWig -> universe
                st.info("Generating coverage bigWig...")
                cov_folder = os.path.join(session_temp, "coverage")
                os.makedirs(cov_folder, exist_ok=True)
                genome_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                          'db', 'genome_size')
                chrom_sizes_file = os.path.join(genome_dir,
                                                 f"{geniml_genome}.chrom.sizes")
                beds_to_coverage_bigwigs(sorted_beds, chrom_sizes_file, cov_folder)

                geniml_method = 'ccf' if 'CCF' in merge_method else 'hmm'
                st.info(f"Building geniml {geniml_method.upper()} universe...")
                run_geniml_universe(geniml_method, cov_folder, merged_output)

                # Convert geniml output to BED3 if needed
                if os.path.exists(merged_output):
                    df_out = pd.read_csv(merged_output, sep='\t', header=None)
                    if df_out.shape[1] > 3:
                        df_out.iloc[:, :3].to_csv(merged_output, sep='\t',
                                                   header=False, index=False)
                multiinter_df = None

            elif merge_method == "Simple merge":
                # cat | sort | bedtools merge
                combined = os.path.join(session_temp, "combined.bed")
                beds_str = " ".join(sorted_beds)
                run_command(
                    f"cat {beds_str} | sort -k1,1 -k2,2n > {combined}"
                )
                merge_bed_file(combined, merge_distance, merged_output)
                multiinter_df = None
            else:
                # bedtools multiinter -> cutoff filter -> bedtools merge
                multiinter_df = run_multiinter(sorted_beds, names,
                                               session_temp)

                # Cutoff filter
                filtered_df = multiinter_df[multiinter_df['num'] >= cutoff_n]

                if filtered_df.empty:
                    st.error(f"No peaks satisfy cutoff >= {cutoff_n}. "
                             f"Please lower the cutoff value.")
                    st.stop()

                # Write filtered BED3
                filtered_bed = os.path.join(session_temp, "filtered.bed")
                filtered_df[['chrom', 'start', 'end']].to_csv(
                    filtered_bed, sep='\t', header=False, index=False)

                # Sort and merge
                sorted_filtered = os.path.join(session_temp,
                                               "filtered_sorted.bed")
                run_command(
                    f"sort -k1,1 -k2,2n {filtered_bed} > {sorted_filtered}"
                )
                merge_bed_file(sorted_filtered, merge_distance, merged_output)

            # --- Step 3: Size filter (optional) ---
            if min_peak_size > 0 or max_peak_size > 0:
                df_merged = pd.read_csv(merged_output, sep='\t', header=None,
                                        names=['chrom', 'start', 'end'])
                sizes = df_merged['end'] - df_merged['start']
                mask = pd.Series([True] * len(df_merged))
                if min_peak_size > 0:
                    mask = mask & (sizes >= min_peak_size)
                if max_peak_size > 0:
                    mask = mask & (sizes <= max_peak_size)
                df_merged = df_merged[mask]
                df_merged.to_csv(merged_output, sep='\t', header=False,
                                 index=False)

            # --- Step 4: Save results to session_state ---
            stats = compute_stats(merged_output)
            with open(merged_output, 'r') as f:
                merged_content = f.read()

            original_names = [name for name, _, _ in file_entries]
            st.session_state['pm_result'] = {
                'merged_content': merged_content,
                'stats': stats,
                'input_counts': peak_counts_input,
                'multiinter_df': multiinter_df,
                'merge_method': merge_method,
                'cutoff_n': cutoff_n,
                'merge_distance': merge_distance,
                'names': names,
                'original_names': original_names,
            }
            st.success("Merge complete!")

        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            # Cleanup temp directory
            try:
                shutil.rmtree(session_temp)
            except Exception:
                pass

# --- 5. Results ---
if 'pm_result' in st.session_state:
    res = st.session_state['pm_result']
    st.header("5. Results")

    # --- Statistics table ---
    st.subheader("Statistics")

    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.markdown("**Input Files**")
        input_df = pd.DataFrame([
            {'File': name, 'Peak Count': count}
            for name, count in res['input_counts'].items()
        ])
        st.dataframe(input_df, use_container_width=True, hide_index=True)

    with col_s2:
        st.markdown("**Merge Result**")
        stats = res['stats']
        stats_df = pd.DataFrame([{
            'Method': res['merge_method'],
            'Cutoff N': res['cutoff_n'] if res['cutoff_n'] else '-',
            'Merge -d': res['merge_distance'],
            'Merged Peak Count': stats['count'],
            'Mean Size (bp)': stats['mean_size'],
            'Median Size (bp)': stats['median_size'],
            'Total (bp)': f"{stats['total_bp']:,}",
        }])
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

    # --- Multiinter heatmap ---
    if res['multiinter_df'] is not None and not res['multiinter_df'].empty:
        st.subheader("Multiinter Summary")

        mi_df = res['multiinter_df']
        names = res['names']

        # Coverage distribution per sample (num value distribution)
        num_counts = mi_df['num'].value_counts().sort_index()
        cov_df = pd.DataFrame({
            'Overlapping Samples': num_counts.index,
            'Interval Count': num_counts.values,
        })
        st.dataframe(cov_df, use_container_width=True, hide_index=True)

        # Sample participation heatmap
        if len(names) <= 50:
            sample_cols = [c for c in mi_df.columns if c in names]
            if sample_cols:
                # Participation interval count per sample
                participation = mi_df[sample_cols].sum()
                part_df = pd.DataFrame({
                    'Sample': participation.index,
                    'Interval Count': participation.values,
                })
                fig = px.bar(part_df, x='Sample', y='Interval Count',
                             title="Coverage Intervals per Sample")
                st.plotly_chart(fig, use_container_width=True)

    # --- Preview ---
    st.subheader("Preview (first 20 rows)")
    lines = res['merged_content'].strip().split('\n')
    preview_lines = lines[:20]
    preview_data = []
    for line in preview_lines:
        fields = line.split('\t')
        if len(fields) >= 3:
            preview_data.append({
                'chrom': fields[0],
                'start': fields[1],
                'end': fields[2],
            })
    if preview_data:
        preview_df = pd.DataFrame(preview_data)
        preview_df['size'] = preview_df['end'].astype(int) - preview_df['start'].astype(int)
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

    # --- Download ---
    st.subheader("Download")

    method_short = res['merge_method'].split('(')[0].strip().lower().replace(' ', '_')
    base_name = common_prefix_from_names(res.get('original_names', []))
    out_filename = f"{base_name}.merged_{method_short}.bed"

    st.download_button(
        label=f"Download {out_filename}",
        data=res['merged_content'],
        file_name=out_filename,
        mime="text/plain",
        key="pm_download",
    )

    # --- Sample-specific peaks ---
    if res['multiinter_df'] is not None and not res['multiinter_df'].empty:
        st.subheader("Sample-Specific / Unique Peaks")
        with st.expander("Extract sample-specific peaks", expanded=False):
            st.markdown("From the multiinter results, you can extract peaks present only in a specific sample "
                        "(unique peaks) or peaks absent from a specific sample.")

            mi_df = res['multiinter_df']
            names = res['names']
            sample_cols = [c for c in mi_df.columns if c in names]

            if sample_cols:
                sp_mode = st.radio(
                    "Extraction mode",
                    ["Unique peaks (only in that sample)", "Absent peaks (not in that sample)"],
                    key="pm_specific_mode", horizontal=True,
                )
                sp_target = st.selectbox("Target sample", sample_cols, key="pm_specific_target")
                merge_d_specific = st.number_input(
                    "bedtools merge -d (merge distance for extracted results)",
                    min_value=0, max_value=100000, value=res['merge_distance'], step=1,
                    key="pm_specific_merge_d",
                )

                if st.button("Extract", key="pm_specific_run"):
                    if sp_mode.startswith("Unique"):
                        # num==1 and target sample column is 1
                        filtered = mi_df[(mi_df['num'] == 1) & (mi_df[sp_target] == 1)]
                        label = f"unique_in_{sp_target}"
                    else:
                        # Target sample column is 0
                        filtered = mi_df[mi_df[sp_target] == 0]
                        label = f"absent_in_{sp_target}"

                    if filtered.empty:
                        st.warning("No matching peaks found.")
                    else:
                        bed3 = filtered[['chrom', 'start', 'end']].copy()
                        bed3 = bed3.sort_values(['chrom', 'start']).reset_index(drop=True)

                        # Apply bedtools merge
                        if merge_d_specific >= 0:
                            bed_str = bed3.to_csv(sep='\t', header=False, index=False)
                            import tempfile
                            with tempfile.NamedTemporaryFile(mode='w', suffix='.bed',
                                                             dir=TMPFS_MOUNT, delete=False) as tmp_in:
                                tmp_in.write(bed_str)
                                tmp_in_path = tmp_in.name
                            tmp_out_path = tmp_in_path + ".merged"
                            try:
                                merge_bed_file(tmp_in_path, merge_d_specific, tmp_out_path)
                                bed3 = pd.read_csv(tmp_out_path, sep='\t', header=None,
                                                   names=['chrom', 'start', 'end'])
                            finally:
                                for p in [tmp_in_path, tmp_out_path]:
                                    if os.path.exists(p):
                                        os.remove(p)

                        bed3['size'] = bed3['end'] - bed3['start']
                        st.write(f"**{label}**: {len(bed3)} peaks")
                        st.dataframe(bed3.head(20), use_container_width=True, hide_index=True)

                        # Download
                        bed_content = bed3[['chrom', 'start', 'end']].to_csv(
                            sep='\t', header=False, index=False)
                        st.download_button(
                            label=f"Download {label}.bed",
                            data=bed_content,
                            file_name=f"{label}.bed",
                            mime="text/plain",
                            key="pm_specific_download",
                        )
