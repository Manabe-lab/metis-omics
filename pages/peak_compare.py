"""
Peak Compare --
Compare two BED/narrowPeak/broadPeak files with
Jaccard index, Fisher exact test, overlap/distance analysis.
"""

import streamlit as st
import pandas as pd
import subprocess
import os
import time
import shutil
import plotly.express as px
import plotly.graph_objects as go
from helper_func import server_file_browser

st.set_page_config(page_title="Peak Compare", page_icon="", layout="wide")

# --- /dev/shm temp directory ---
shm_dir = '/dev/shm'
streamlit_temp_dir = os.path.join(shm_dir, 'streamlit_temp_peakcompare')
if not os.path.exists(streamlit_temp_dir):
    try:
        os.makedirs(streamlit_temp_dir)
    except OSError:
        pass
TMPFS_MOUNT = streamlit_temp_dir

GENOME_SIZE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                'db', 'genome_size')


def clean_old_files(directory: str, days: int = 2):
    current_time = time.time()
    if not os.path.isdir(directory):
        return
    for entry in os.listdir(directory):
        path = os.path.join(directory, entry)
        try:
            age = current_time - os.path.getmtime(path)
            if age > days * 86400:
                if os.path.isfile(path):
                    os.remove(path)
                elif os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


clean_old_files(TMPFS_MOUNT)


# --- Helper functions ---

def run_command(command: str) -> subprocess.CompletedProcess:
    """Run shell commands such as bedtools."""
    try:
        result = subprocess.run(command, shell=True, check=True,
                                capture_output=True, text=True)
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


def extract_and_sort_bed3(file_path: str, out_path: str,
                          genome_file: str = None) -> int:
    """Extract chr,start,end (3 columns) from BED/narrowPeak/broadPeak + sort.
    When genome_file is specified, sorts by genome order using bedtools sort -g."""
    tmp_unsorted = out_path + ".unsorted"
    cmd = (f"grep -v '^#' {file_path} | grep -v '^track' | grep -v '^browser' | "
           f"awk -F'\\t' '$2 ~ /^[0-9]+$/' | cut -f1-3 > {tmp_unsorted}")
    run_command(cmd)
    if genome_file:
        run_command(f"bedtools sort -g {genome_file} -i {tmp_unsorted} > {out_path}")
    else:
        run_command(f"sort -k1,1 -k2,2n {tmp_unsorted} > {out_path}")
    os.remove(tmp_unsorted)
    result = subprocess.run(f"wc -l < {out_path}", shell=True,
                            capture_output=True, text=True)
    return int(result.stdout.strip()) if result.stdout.strip() else 0


def save_uploaded_to_temp(uploaded_file, temp_dir: str) -> str:
    out_path = os.path.join(temp_dir, uploaded_file.name)
    with open(out_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    return out_path


def get_genome_file(genome: str) -> str:
    return os.path.join(GENOME_SIZE_DIR, f"{genome}.chrom.sizes")


def _overlap_flags(overlap_f: float, overlap_F: float, reciprocal: bool) -> str:
    flags = ""
    if overlap_f > 0:
        flags += f" -f {overlap_f}"
    if overlap_F > 0:
        flags += f" -F {overlap_F}"
    if reciprocal:
        flags += " -r"
    return flags


def run_jaccard(bed_a: str, bed_b: str,
                overlap_f: float, overlap_F: float,
                reciprocal: bool, genome_file: str = None) -> dict:
    """Run bedtools jaccard and return results as dict."""
    flags = _overlap_flags(overlap_f, overlap_F, reciprocal)
    g_flag = f" -g {genome_file}" if genome_file else ""
    cmd = f"bedtools jaccard -a {bed_a} -b {bed_b}{flags}{g_flag}"
    result = run_command(cmd)
    lines = result.stdout.strip().split('\n')
    if len(lines) >= 2:
        header = lines[0].split('\t')
        values = lines[1].split('\t')
        return dict(zip(header, values))
    return {}


def run_fisher(bed_a: str, bed_b: str, genome_file: str,
               overlap_f: float, overlap_F: float,
               reciprocal: bool) -> dict:
    """Run bedtools fisher and return results as dict."""
    flags = _overlap_flags(overlap_f, overlap_F, reciprocal)
    cmd = f"bedtools fisher -a {bed_a} -b {bed_b} -g {genome_file}{flags}"
    result = run_command(cmd)
    lines = result.stdout.strip().split('\n')
    info = {'raw_output': result.stdout}
    for line in lines:
        if line.startswith('# Number of'):
            parts = line.split(':')
            if len(parts) == 2:
                info[parts[0].replace('# ', '').strip()] = parts[1].strip()
        elif not line.startswith('#') and not line.startswith('left') and '\t' in line:
            vals = line.split('\t')
            if len(vals) >= 4:
                info['left'] = vals[0]
                info['right'] = vals[1]
                info['two-tail'] = vals[2]
                info['ratio'] = vals[3]
    return info


def run_intersect_wo(bed_a: str, bed_b: str,
                     overlap_f: float, overlap_F: float,
                     reciprocal: bool) -> pd.DataFrame:
    """bedtools intersect -wo -> overlap detail DataFrame."""
    flags = _overlap_flags(overlap_f, overlap_F, reciprocal)
    cmd = f"bedtools intersect -a {bed_a} -b {bed_b} -wo{flags}"
    result = run_command(cmd)
    if not result.stdout.strip():
        return pd.DataFrame(columns=['chrom_a', 'start_a', 'end_a',
                                      'chrom_b', 'start_b', 'end_b',
                                      'overlap_bp'])
    rows = []
    for line in result.stdout.strip().split('\n'):
        fields = line.split('\t')
        if len(fields) >= 7:
            rows.append({
                'chrom_a': fields[0],
                'start_a': int(fields[1]),
                'end_a': int(fields[2]),
                'chrom_b': fields[3],
                'start_b': int(fields[4]),
                'end_b': int(fields[5]),
                'overlap_bp': int(fields[6]),
            })
    return pd.DataFrame(rows)


def run_intersect_unique(bed_a: str, bed_b: str,
                         overlap_f: float, overlap_F: float,
                         reciprocal: bool) -> pd.DataFrame:
    """bedtools intersect -v -> return peaks only in A."""
    flags = _overlap_flags(overlap_f, overlap_F, reciprocal)
    cmd = f"bedtools intersect -a {bed_a} -b {bed_b} -v{flags}"
    result = run_command(cmd)
    if not result.stdout.strip():
        return pd.DataFrame(columns=['chrom', 'start', 'end'])
    rows = []
    for line in result.stdout.strip().split('\n'):
        fields = line.split('\t')
        if len(fields) >= 3:
            rows.append({
                'chrom': fields[0],
                'start': int(fields[1]),
                'end': int(fields[2]),
            })
    return pd.DataFrame(rows)


def run_closest(bed_a: str, bed_b: str, genome_file: str = None) -> pd.DataFrame:
    """bedtools closest -d -io -> non-overlapping nearest neighbor distance."""
    g_flag = f" -g {genome_file}" if genome_file else ""
    cmd = f"bedtools closest -a {bed_a} -b {bed_b} -d -io{g_flag}"
    result = run_command(cmd)
    if not result.stdout.strip():
        return pd.DataFrame(columns=['chrom_a', 'start_a', 'end_a',
                                      'chrom_b', 'start_b', 'end_b',
                                      'distance'])
    rows = []
    for line in result.stdout.strip().split('\n'):
        fields = line.split('\t')
        if len(fields) >= 7:
            dist = int(fields[6])
            if dist >= 0:  # -1 = no feature on that chrom
                rows.append({
                    'chrom_a': fields[0],
                    'start_a': int(fields[1]),
                    'end_a': int(fields[2]),
                    'chrom_b': fields[3],
                    'start_b': int(fields[4]),
                    'end_b': int(fields[5]),
                    'distance': dist,
                })
    return pd.DataFrame(rows)


def compute_bed_stats(bed_file: str) -> dict:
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


# ===== Main UI =====

st.title("Peak Compare")
st.caption("Compare two BED/narrowPeak/broadPeak files -- "
           "Jaccard, Fisher, overlap, distance analysis")

# --- 1. File Input ---
st.header("1. File Input")

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("File A")
    upload_a = st.file_uploader(
        "BED / narrowPeak / broadPeak",
        type=['bed', 'narrowpeak', 'broadpeak', 'txt'],
        key="pc_upload_a",
    )
    server_a = None
    if not upload_a:
        server_a = server_file_browser(
            label="Select file from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
            key_prefix="pc_a",
            multiple=False,
        )

with col_b:
    st.subheader("File B")
    upload_b = st.file_uploader(
        "BED / narrowPeak / broadPeak",
        type=['bed', 'narrowpeak', 'broadpeak', 'txt'],
        key="pc_upload_b",
    )
    server_b = None
    if not upload_b:
        server_b = server_file_browser(
            label="Select file from server",
            file_extensions=('.bed', '.narrowPeak', '.broadPeak'),
            key_prefix="pc_b",
            multiple=False,
        )

# Resolve sources
file_a = None
file_b = None
name_a = name_b = ""

if upload_a:
    file_a = (upload_a, 'upload')
    name_a = upload_a.name
elif server_a:
    file_a = (server_a, 'server')
    name_a = os.path.basename(server_a)

if upload_b:
    file_b = (upload_b, 'upload')
    name_b = upload_b.name
elif server_b:
    file_b = (server_b, 'server')
    name_b = os.path.basename(server_b)

if not file_a or not file_b:
    st.info("Please specify both File A and File B.")
    st.stop()

st.markdown(f"**File A**: {name_a}    **File B**: {name_b}")

# --- 2. Genome ---
st.header("2. Genome")
genome = st.selectbox(
    "Genome (required for Fisher test)",
    ["mm10", "mm39", "hg38"],
    key="pc_genome",
)
genome_file = get_genome_file(genome)

# --- 3. Parameters ---
st.header("3. Parameters")

col_p1, col_p2, col_p3 = st.columns(3)

with col_p1:
    overlap_f = st.number_input(
        "-f: Min overlap fraction of A",
        min_value=0.0, max_value=1.0, value=0.0, step=0.05,
        key="pc_f",
        help="0 = any overlap (1bp+). 0.5 = at least 50% of A must overlap",
    )

with col_p2:
    overlap_F = st.number_input(
        "-F: Min overlap fraction of B",
        min_value=0.0, max_value=1.0, value=0.0, step=0.05,
        key="pc_F",
        help="0 = any overlap (1bp+). 0.5 = at least 50% of B must overlap",
    )

with col_p3:
    reciprocal = st.checkbox(
        "-r: Reciprocal overlap",
        value=False, key="pc_r",
        help="Apply -f/-F criteria to both A and B",
    )

with st.expander("Advanced Options"):
    col_adv1, col_adv2 = st.columns(2)
    with col_adv1:
        pre_merge = st.checkbox(
            "Pre-apply bedtools merge",
            value=False, key="pc_pre_merge",
            help="Merge overlapping peaks before comparison",
        )
    with col_adv2:
        merge_distance = st.number_input(
            "bedtools merge -d (bp)",
            min_value=0, max_value=100000, value=0, step=1,
            key="pc_merge_d",
            disabled=not pre_merge,
        )

# --- 4. Execute ---
st.header("4. Execute")

if st.button("Run Comparison", type="primary", key="pc_run"):
    with st.spinner("Analyzing..."):
        session_temp = os.path.join(TMPFS_MOUNT, f"session_{int(time.time())}")
        os.makedirs(session_temp, exist_ok=True)

        try:
            # --- Step 1: Prepare BED3 sorted files ---
            paths = {}
            stats = {}
            for label, (src, source_type), fname in [
                ('A', file_a, name_a), ('B', file_b, name_b)
            ]:
                if source_type == 'upload':
                    raw_path = save_uploaded_to_temp(src, session_temp)
                else:
                    raw_path = src

                sorted_path = os.path.join(session_temp, f"sorted_{label}.bed")
                n = extract_and_sort_bed3(raw_path, sorted_path, genome_file)

                if pre_merge:
                    merged_path = os.path.join(session_temp, f"merged_{label}.bed")
                    cmd = f"bedtools merge -d {merge_distance} -i {sorted_path} > {merged_path}"
                    run_command(cmd)
                    sorted_path = merged_path

                paths[label] = sorted_path
                stats[label] = compute_bed_stats(sorted_path)

            path_a = paths['A']
            path_b = paths['B']

            # --- Step 2: Run analyses ---

            # 2a. Overlap counts
            n_a = stats['A']['count']
            n_b = stats['B']['count']

            res_a_in_b = run_command(
                f"bedtools intersect -a {path_a} -b {path_b} -u"
                f"{_overlap_flags(overlap_f, overlap_F, reciprocal)}"
                f" | wc -l"
            )
            n_a_in_b = int(res_a_in_b.stdout.strip())

            res_b_in_a = run_command(
                f"bedtools intersect -a {path_b} -b {path_a} -u"
                f"{_overlap_flags(overlap_f, overlap_F, reciprocal)}"
                f" | wc -l"
            )
            n_b_in_a = int(res_b_in_a.stdout.strip())

            df_a_only = run_intersect_unique(path_a, path_b,
                                              overlap_f, overlap_F, reciprocal)
            df_b_only = run_intersect_unique(path_b, path_a,
                                              overlap_f, overlap_F, reciprocal)

            # 2b. Jaccard
            jaccard = run_jaccard(path_a, path_b,
                                  overlap_f, overlap_F, reciprocal,
                                  genome_file)

            # 2c. Fisher
            fisher = run_fisher(path_a, path_b, genome_file,
                                overlap_f, overlap_F, reciprocal)

            # 2d. Intersect details
            intersect_df = run_intersect_wo(path_a, path_b,
                                            overlap_f, overlap_F, reciprocal)

            # 2e. Closest distance
            closest_df = run_closest(path_a, path_b, genome_file)

            # --- Store results ---
            st.session_state['pc_result'] = {
                'name_a': name_a,
                'name_b': name_b,
                'stats_a': stats['A'],
                'stats_b': stats['B'],
                'n_a_in_b': n_a_in_b,
                'n_b_in_a': n_b_in_a,
                'df_a_only': df_a_only,
                'df_b_only': df_b_only,
                'jaccard': jaccard,
                'fisher': fisher,
                'intersect_df': intersect_df,
                'closest_df': closest_df,
            }
            st.success("Analysis complete!")

        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            shutil.rmtree(session_temp, ignore_errors=True)

# --- 5. Results ---
if 'pc_result' in st.session_state and st.session_state['pc_result']:
    res = st.session_state['pc_result']
    na = res['name_a']
    nb = res['name_b']
    n_a = res['stats_a']['count']
    n_b = res['stats_b']['count']
    n_a_in_b = res['n_a_in_b']
    n_b_in_a = res['n_b_in_a']
    n_a_only = len(res['df_a_only'])
    n_b_only = len(res['df_b_only'])

    st.header("5. Results")

    # --- 5a. Overlap summary ---
    st.subheader("Overlap Summary")

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        jac_val = res['jaccard'].get('jaccard', 'N/A')
        st.metric("Jaccard Index", jac_val)
    with col_m2:
        fisher_p = res['fisher'].get('two-tail', 'N/A')
        st.metric("Fisher p-value (two-tail)", fisher_p)
    with col_m3:
        fisher_ratio = res['fisher'].get('ratio', 'N/A')
        st.metric("Fisher ratio", fisher_ratio)

    # Summary table
    summary_data = [
        {'': f'File A: {na}', 'Peak Count': n_a,
         'Overlap': n_a_in_b,
         'Overlap %': f"{n_a_in_b / n_a * 100:.1f}%" if n_a > 0 else "0%",
         'Unique': n_a_only,
         'Mean size (bp)': res['stats_a']['mean_size'],
         'Median size (bp)': res['stats_a']['median_size']},
        {'': f'File B: {nb}', 'Peak Count': n_b,
         'Overlap': n_b_in_a,
         'Overlap %': f"{n_b_in_a / n_b * 100:.1f}%" if n_b > 0 else "0%",
         'Unique': n_b_only,
         'Mean size (bp)': res['stats_b']['mean_size'],
         'Median size (bp)': res['stats_b']['median_size']},
    ]
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True,
                 hide_index=True)

    # Jaccard details
    jac = res['jaccard']
    if jac:
        st.markdown(
            f"**Jaccard details**: intersection = {jac.get('intersection', 'N/A')} bp, "
            f"union = {jac.get('union', 'N/A')} bp, "
            f"n_intersections = {jac.get('n_intersections', 'N/A')}"
        )

    # Fisher raw output
    with st.expander("Fisher exact test detailed output"):
        st.code(res['fisher'].get('raw_output', ''), language=None)

    # --- 5b. Stacked bar chart ---
    st.subheader("Overlap Visualization")

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        y=['A -> B'], x=[n_a_only], name='A-only',
        orientation='h', marker_color='#636EFA',
        text=[n_a_only], textposition='inside',
    ))
    fig_bar.add_trace(go.Bar(
        y=['A -> B'], x=[n_a_in_b], name='Overlap (from A)',
        orientation='h', marker_color='#AB63FA',
        text=[n_a_in_b], textposition='inside',
    ))
    fig_bar.add_trace(go.Bar(
        y=['B -> A'], x=[n_b_only], name='B-only',
        orientation='h', marker_color='#EF553B',
        text=[n_b_only], textposition='inside',
    ))
    fig_bar.add_trace(go.Bar(
        y=['B -> A'], x=[n_b_in_a], name='Overlap (from B)',
        orientation='h', marker_color='#AB63FA',
        text=[n_b_in_a], textposition='inside',
        showlegend=False,
    ))
    fig_bar.update_layout(
        barmode='stack', height=200,
        xaxis_title='Number of peaks',
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- 5c. Overlap size histogram ---
    intersect_df = res['intersect_df']
    if not intersect_df.empty:
        st.subheader("Overlap Size Distribution")
        fig_ov = px.histogram(
            intersect_df, x='overlap_bp', nbins=50,
            labels={'overlap_bp': 'Overlap (bp)', 'count': 'Count'},
        )
        fig_ov.update_layout(xaxis_title='Overlap size (bp)',
                              yaxis_title='Count')
        st.plotly_chart(fig_ov, use_container_width=True)

        with st.expander("Overlap peak details (first 50 rows)"):
            st.dataframe(intersect_df.head(50), use_container_width=True,
                         hide_index=True)
    else:
        st.info("No overlapping peaks found.")

    # --- 5d. Closest distance ---
    closest_df = res['closest_df']
    if not closest_df.empty:
        st.subheader("Nearest Neighbor Distance Distribution (non-overlapping peaks)")

        col_dist1, col_dist2 = st.columns([3, 1])
        with col_dist2:
            max_dist = st.number_input(
                "Maximum display distance (bp)",
                min_value=1000, max_value=10000000, value=100000,
                step=1000, key="pc_max_dist",
            )
            log_scale = st.checkbox("Log scale (x-axis)", key="pc_dist_log")

        with col_dist1:
            plot_df = closest_df[closest_df['distance'] <= max_dist].copy()
            if log_scale:
                plot_df = plot_df[plot_df['distance'] > 0]

            if not plot_df.empty:
                fig_dist = px.histogram(
                    plot_df, x='distance', nbins=50,
                    log_x=log_scale,
                    labels={'distance': 'Distance (bp)', 'count': 'Count'},
                )
                fig_dist.update_layout(xaxis_title='Distance (bp)',
                                        yaxis_title='Count')
                st.plotly_chart(fig_dist, use_container_width=True)
            else:
                st.info("No data within the display range.")

        with st.expander("Nearest neighbor peak details (first 50 rows)"):
            st.dataframe(closest_df.head(50), use_container_width=True,
                         hide_index=True)
    else:
        st.info("No nearest neighbor distance data available.")

    # --- 5e. Downloads ---
    st.subheader("Download")

    col_d1, col_d2, col_d3, col_d4 = st.columns(4)

    with col_d1:
        if not intersect_df.empty:
            st.download_button(
                "Overlap Peaks",
                data=intersect_df.to_csv(sep='\t', index=False),
                file_name="overlap_peaks.tsv",
                mime="text/tab-separated-values",
                key="pc_dl_overlap",
            )

    with col_d2:
        if not res['df_a_only'].empty:
            st.download_button(
                f"A-unique Peaks",
                data=res['df_a_only'].to_csv(sep='\t', header=False,
                                              index=False),
                file_name="A_unique_peaks.bed",
                mime="text/plain",
                key="pc_dl_a_only",
            )

    with col_d3:
        if not res['df_b_only'].empty:
            st.download_button(
                f"B-unique Peaks",
                data=res['df_b_only'].to_csv(sep='\t', header=False,
                                              index=False),
                file_name="B_unique_peaks.bed",
                mime="text/plain",
                key="pc_dl_b_only",
            )

    with col_d4:
        # Summary text
        lines = [
            f"Peak Compare Summary",
            f"File A\t{na}",
            f"File B\t{nb}",
            f"",
            f"Metric\tValue",
            f"A peaks\t{n_a}",
            f"B peaks\t{n_b}",
            f"A overlap B\t{n_a_in_b}",
            f"B overlap A\t{n_b_in_a}",
            f"A-only\t{n_a_only}",
            f"B-only\t{n_b_only}",
            f"A overlap %\t{n_a_in_b / n_a * 100:.1f}%" if n_a > 0 else "A overlap %\t0%",
            f"B overlap %\t{n_b_in_a / n_b * 100:.1f}%" if n_b > 0 else "B overlap %\t0%",
            f"Jaccard index\t{jac.get('jaccard', 'N/A')}",
            f"Jaccard intersection (bp)\t{jac.get('intersection', 'N/A')}",
            f"Jaccard union (bp)\t{jac.get('union', 'N/A')}",
            f"Fisher two-tail p\t{res['fisher'].get('two-tail', 'N/A')}",
            f"Fisher ratio\t{res['fisher'].get('ratio', 'N/A')}",
            f"A mean size (bp)\t{res['stats_a']['mean_size']}",
            f"A median size (bp)\t{res['stats_a']['median_size']}",
            f"B mean size (bp)\t{res['stats_b']['mean_size']}",
            f"B median size (bp)\t{res['stats_b']['median_size']}",
        ]
        st.download_button(
            "Statistics Summary",
            data='\n'.join(lines),
            file_name="comparison_summary.tsv",
            mime="text/tab-separated-values",
            key="pc_dl_summary",
        )
