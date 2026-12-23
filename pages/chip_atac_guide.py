"""ChIP-seq / CUT&RUN / CUT&Tag / ATAC-seq Workflow Guide.

Overview of which METIS peak-based analysis apps to use when, and typical workflows.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="ChIP/CUT&RUN/ATAC Guide", page_icon="🗺️", layout="wide")
st.title("🗺️ ChIP-seq / CUT&RUN / CUT&Tag / ATAC-seq Workflow Guide")
st.caption(
    "An overview of which METIS peak-based analysis apps to use when, and typical workflows. "
    "From FASTQ to peak calling, differential binding, and motif analysis."
)

tab_pipeline, tab_byquestion, tab_scenarios, tab_full = st.tabs([
    "📊 Pipeline overview",
    "❓ Quick reference by question",
    "📋 Example scenarios",
    "🔍 Full app list",
])


# ============================================================
# Tab 1: Pipeline overview
# ============================================================
with tab_pipeline:
    st.markdown("### Overall analysis pipeline")

    _dot = r"""
    digraph G {
        rankdir=TB;
        node [shape=box, style="rounded,filled", fillcolor="#f5f5f5",
              fontname="sans-serif", fontsize=11, margin="0.15,0.08"];
        edge [fontname="sans-serif", fontsize=9, color="#777"];

        // ── Input ──
        raw [label="FASTQ files\n(your own FASTQ / public GEO/SRA data)", fillcolor="#fff4e0"];

        // ── Preprocessing → BAM ──
        raw -> bam [label="FASTQ → ChIP/CUT&RUN/ATAC BAM\n(fastp → STAR EndToEnd + dedup + bigWig)"];
        bam [label="BAM + bigWig + bedGraph", fillcolor="#e8f4ff", style="rounded,filled,bold"];

        // ── BAM operations ──
        bam -> bamops [label="as needed"];
        bamops [label="Sort BAM / Merge BAM /\nBAM to bigWig/bedgraph", fillcolor="#e8f4ff"];

        // ── BAM QC ──
        bam -> bamqc [label="QC"];
        bamqc [label="BAM QC Dashboard\n(FRiP, NSC, RSC, library complexity)", fillcolor="#e8f4ff"];

        // ── Peak Calling ──
        bam -> peak [label="Peak Calling"];
        peak [label="Peak Caller Suite\n(MACS3 / SEACR / GoPeaks /\nLanceOtron / Homer / Omnipeak)", fillcolor="#e0f7fa", style="rounded,filled,bold"];

        peak -> peakfile [label="output"];
        peakfile [label="Peak BED files", fillcolor="#e8f4ff", style="rounded,filled,bold"];

        // ── Peak QC / Filtering ──
        peakfile -> idr [label="reproducibility (replicates)"];
        idr [label="IDR Analysis\n(Irreproducible Discovery Rate)", fillcolor="#fce4ec"];

        peakfile -> blacklist [label="remove blacklist regions"];
        blacklist [label="Blacklist filter", fillcolor="#fce4ec"];

        peakfile -> bedfilter [label="annotation / length / score"];
        bedfilter [label="Annotate/Filter peaks /\nBed length/score filter /\nBed peak merger /\nPeak comparison", fillcolor="#fce4ec"];

        peakfile -> dtools [label="signal visualization"];
        dtools [label="deepTools Heatmap/Profile\n(computeMatrix → plotHeatmap)", fillcolor="#f3e5f5"];

        // ── Downstream: Differential binding ──
        peakfile -> diffpeak [label="differential binding"];
        diffpeak [label="🔬 Differential binding\n(no replicate) MACS3 bdgdiff /\nHomer getDifferentialPeaks /\nMAnorm / Union-peak log2FC\n(with replicates) csaw / MAnorm2", fillcolor="#fff3e0"];

        // ── Downstream: Quantification ──
        peakfile -> quant [label="quantification"];
        quant [label="Peak counter\nfor histogram / heatmap /\nfor differential analysis /\nHeatmap for genome occupancy", fillcolor="#fff3e0"];

        // ── Motif analysis ──
        peakfile -> motif [label="motif"];
        motif [label="🔠 Motif analysis\nHomer / STREME", fillcolor="#e8f5e9"];

        // ── Chromatin state / TF footprint ──
        bam -> chromhmm [label="chromatin states\n(multi-mark)"];
        chromhmm [label="ChromHMM Chromatin State", fillcolor="#e8f5e9"];

        bam -> tobias [label="ATAC TF footprint"];
        tobias [label="TOBIAS Footprinting", fillcolor="#e8f5e9"];

        // ── Super-enhancer ──
        peakfile -> rose [label="super-enhancer\n(H3K27ac / BRD4 etc.)"];
        bam -> rose;
        rose [label="Super-Enhancer (ROSE2)", fillcolor="#e8f5e9"];

        // ── Genome browser ──
        bam -> igv [label="visual check"];
        igv [label="Genome Browser (IGV)\n(BAM / bigWig / BED)", fillcolor="#f3e5f5"];

        // ── Bed utility ──
        peakfile -> bed2fa [label="get sequence"];
        bed2fa [label="Bed to fasta", fillcolor="#e8f4ff"];
    }
    """
    st.graphviz_chart(_dot, use_container_width=True)
    st.caption(
        "The flow from BAM → Peak BED → various downstream analyses. Peak Caller Suite can run "
        "MACS3/SEACR/GoPeaks/Homer/Omnipeak together and compare their results."
    )


# ============================================================
# Tab 2: Quick reference by question
# ============================================================
with tab_byquestion:
    st.markdown("### Pick an app based on what you want to do")

    rows = [
        ("Align FASTQ to BAM",
         "FASTQ → ChIP/CUT&RUN/ATAC BAM (STAR EndToEnd)",
         ["pages/fastq2chip.py"]),
        ("I want to reanalyze public GEO/SRA data",
         "The GEO/SRA tab of FASTQ → ChIP/CUT&RUN/ATAC BAM (fetch FASTQ from an accession → same pipeline)",
         ["pages/fastq2chip.py"]),
        ("Sort / merge / convert BAM to bigWig",
         "Sort BAM file / Merge BAM files / BAM to bigWig/bedgraph",
         ["pages/bam-sorter.py", "pages/bam-merge.py", "pages/bam2bedgraph.py"]),
        ("Check BAM quality",
         "BAM QC Dashboard (FRiP, NSC, RSC, complexity)",
         ["pages/bam-qc-dashboard.py"]),
        ("Peak calling (not sure which caller to use)",
         "Peak Caller Suite (runs and compares MACS3/SEACR/GoPeaks/Homer/Omnipeak together)",
         ["pages/peak-caller-suite.py"]),
        ("Just MACS3 on its own",
         "Macs3 peak caller",
         ["pages/macs3-peak-calling-app.py"]),
        ("SEACR (for CUT&RUN)",
         "SEACR peak caller",
         ["pages/seacr-streamlit-app.py"]),
        ("GoPeaks / Summit (CUT&TAG / ATAC)",
         "GoPeaks / Summit peak caller",
         ["pages/gopeaks-peak-calling-app.py"]),
        ("Deep-learning peak caller (bigWig input)",
         "LanceOtron peak caller",
         ["pages/lanceotron.py"]),
        ("Homer peak caller",
         "Homer peak caller",
         ["pages/homer-peaks.py"]),
        ("Omnipeak (latest generalized caller)",
         "Omnipeak peak caller",
         ["pages/omnipeak.py"]),
        ("Peak reproducibility across replicates",
         "IDR Analysis (Irreproducible Discovery Rate)",
         ["pages/idr-analysis.py"]),
        ("Remove peaks overlapping the ENCODE blacklist",
         "Blacklist filter",
         ["pages/filter_blacklist.py"]),
        ("Annotate peaks / filter by annotation",
         "Annotate/Filter peaks",
         ["pages/bed-peak-filter.py"]),
        ("Filter peaks by length / score",
         "Bed length/score filter",
         ["pages/peak-filter.py"]),
        ("Merge multiple peak files",
         "Bed peak merger",
         ["pages/peak_merge.py"]),
        ("Compare peak files against each other (overlap / Jaccard)",
         "Peak comparison",
         ["pages/peak_compare.py"]),
        ("Extract fasta sequence from a peak BED",
         "Bed to fasta",
         ["pages/bed2fa.py"]),
        ("Turn signal around peaks into a heatmap / profile",
         "deepTools Heatmap/Profile (computeMatrix → plotHeatmap)",
         ["pages/deeptools-heatmap.py"]),
        ("Peak counts for a histogram / heatmap",
         "Peak counter for histogram/heatmap (Homer annotatePeaks)",
         ["pages/homer-quantification.py"]),
        ("Genome occupancy heatmap",
         "Heatmap for genome occupancy",
         ["pages/genome_occupancy_heatmap.py"]),
        ("Peak count matrix for differential analysis",
         "Peak counter for differential analysis",
         ["pages/peak-counts.py"]),
        ("Differential binding (no replicates)",
         "Differential binding (no replicate): MACS3 bdgdiff / Homer getDifferentialPeaks / MAnorm / Union+log2FC",
         ["pages/diff_peaks.py"]),
        ("Differential binding (with replicates)",
         "Differential binding (with replicates): csaw (sliding window + edgeR QL) / MAnorm2",
         ["pages/diff_peaks_replicated.py"]),
        ("Motif analysis (de novo + known)",
         "Homer Motif Analysis / STREME Motif Analysis",
         ["pages/homer-motif.py", "pages/streme.py"]),
        ("Re-identify which TF a de novo motif corresponds to",
         "Motif Re-annotation (Tomtom vs JASPAR 2026 / HOCOMOCO v14 / CisBP 3.1 [Codebook 2026])",
         ["pages/motif-reannotation.py"]),
        ("Find which TFs actually bind a peak, using public ChIP-seq data",
         "ChIP-Atlas Enrichment (occupancy evidence, Fisher + BH)",
         ["pages/chipatlas-enrichment.py"]),
        ("Run HOMER → re-annotation → occupancy → integrated table in one go",
         "Motif → TF Inference Pipeline (integrates motif/occupancy/footprint/expression evidence)",
         ["pages/motif-tf-pipeline.py"]),
        ("Chromatin state (combining multiple histone marks)",
         "ChromHMM Chromatin State",
         ["pages/chromhmm.py"]),
        ("TF footprinting from ATAC data",
         "TOBIAS Footprinting",
         ["pages/tobias-footprinting.py"]),
        ("TF motif accessibility from ATAC data (per-sample z-score)",
         "chromVAR (peak count matrix → JASPAR motif deviation)",
         ["pages/chromvar_analysis.py"]),
        ("cis-regulatory enrichment of peaks (GO / MSigDB)",
         "GREAT (rGREAT: BED → nearby genes → enrichment)",
         ["pages/great_enrichment.py"]),
        ("View BAM / bigWig / peaks in a genome browser",
         "Genome Browser (IGV) (shows BAM / bigWig / BED on the server directly)",
         ["pages/genome_browser.py"]),
        ("Identify super-enhancers (H3K27ac / BRD4 etc.)",
         "Super-Enhancer (ROSE2) (peaks + BAM → ranked enhancer plot)",
         ["pages/super_enhancer.py"]),
    ]

    for q, ans, paths in rows:
        with st.container(border=True):
            st.markdown(f"**Q: {q}**")
            st.markdown(f"→ {ans}")
            cols = st.columns(len(paths)) if len(paths) <= 4 else st.columns(4)
            for i, p in enumerate(paths):
                with cols[i % 4]:
                    try:
                        st.page_link(p, icon=":material/chevron_right:")
                    except Exception:
                        st.caption(f"`{p}`")


# ============================================================
# Tab 3: Example scenarios
# ============================================================
with tab_scenarios:
    st.markdown("### Standard flows for common research scenarios")

    scenarios = [
        {
            "title": "🩺 A. Standard ChIP-seq analysis (TF / histone mark, 2-group comparison)",
            "desc": "Comparing binding profiles between treated vs. control",
            "steps": [
                ("FASTQ → BAM", "FASTQ → ChIP/CUT&RUN/ATAC BAM (STAR EndToEnd + dedup + bigWig)", ["pages/fastq2chip.py"]),
                ("BAM QC", "BAM QC Dashboard (FRiP / NSC / complexity)", ["pages/bam-qc-dashboard.py"]),
                ("Peak calling", "Run MACS3/Homer etc. together with Peak Caller Suite → compare results", ["pages/peak-caller-suite.py"]),
                ("Check reproducibility", "IDR Analysis to check reproducibility across replicates", ["pages/idr-analysis.py"]),
                ("Blacklist filter", "Remove peaks overlapping the ENCODE blacklist", ["pages/filter_blacklist.py"]),
                ("Visualization", "Check signal around the TSS etc. with deepTools Heatmap/Profile", ["pages/deeptools-heatmap.py"]),
                ("Differential binding", "With replicates: Diff binding (with replicates); without: (no replicate)", ["pages/diff_peaks_replicated.py", "pages/diff_peaks.py"]),
                ("Motif", "Identify the bound motif with Homer Motif / STREME", ["pages/homer-motif.py", "pages/streme.py"]),
                ("cis-regulatory enrichment", "GREAT: peak → nearby gene → GO/MSigDB", ["pages/great_enrichment.py"]),
            ],
        },
        {
            "title": "🧬 B. CUT&RUN / CUT&Tag analysis",
            "desc": "A low-background enrichment method; SEACR / GoPeaks recommended",
            "steps": [
                ("FASTQ → BAM", "FASTQ → ChIP/CUT&RUN/ATAC BAM", ["pages/fastq2chip.py"]),
                ("Peak calling", "SEACR (sparse mode → an IgG control is recommended) or GoPeaks (for CUT&TAG)", ["pages/seacr-streamlit-app.py", "pages/gopeaks-peak-calling-app.py"]),
                ("Visualization", "Check profiles with deepTools", ["pages/deeptools-heatmap.py"]),
                ("Annotation", "Gene annotation with Annotate/Filter peaks", ["pages/bed-peak-filter.py"]),
                ("Motif", "Motif analysis of the bound sequence with Homer Motif", ["pages/homer-motif.py"]),
            ],
        },
        {
            "title": "🔓 C. ATAC-seq + TF footprinting",
            "desc": "Infer TF binding activity from open chromatin regions",
            "steps": [
                ("FASTQ → BAM", "FASTQ → ChIP/CUT&RUN/ATAC BAM (ATAC mode)", ["pages/fastq2chip.py"]),
                ("Peak calling", "Macs3 (BAMPE) or GoPeaks/Summit (lower memory use)", ["pages/macs3-peak-calling-app.py", "pages/gopeaks-peak-calling-app.py"]),
                ("Filter & QC", "Blacklist filter → IDR Analysis", ["pages/filter_blacklist.py", "pages/idr-analysis.py"]),
                ("Differential accessibility", "Compare conditions with Diff binding (with replicates)", ["pages/diff_peaks_replicated.py"]),
                ("Motif enrichment", "TF motifs with Homer / STREME", ["pages/homer-motif.py", "pages/streme.py"]),
                ("TF identification (integrated)", "Motif→TF Pipeline: HOMER → Tomtom re-annotation → ChIP-Atlas occupancy → integrated table, all in one run", ["pages/motif-tf-pipeline.py"]),
                ("TF footprinting", "TOBIAS for TF binding activity via BINDetect + footprint score", ["pages/tobias-footprinting.py"]),
                ("TF motif accessibility", "chromVAR for per-sample TF deviation z-scores", ["pages/chromvar_analysis.py"]),
            ],
        },
        {
            "title": "🧱 D. ChromHMM (multi-mark chromatin state)",
            "desc": "Learn chromatin states from a combination of histone marks",
            "steps": [
                ("Prepare BAM for multiple marks", "FASTQ → BAM for each mark", ["pages/fastq2chip.py"]),
                ("BinarizeBam", "Binarize each mark for ChromHMM input", ["pages/chromhmm.py"]),
                ("LearnModel", "Train the multi-state HMM → assign states", ["pages/chromhmm.py"]),
                ("Visualization", "Check profiles of the output BED with a deepTools heatmap", ["pages/deeptools-heatmap.py"]),
            ],
        },
    ]

    for sc in scenarios:
        with st.container(border=True):
            st.markdown(f"### {sc['title']}")
            st.caption(sc["desc"])
            for i, (label, desc, paths) in enumerate(sc["steps"], 1):
                cols = st.columns([2, 5, 5])
                with cols[0]:
                    st.markdown(f"**{i}. {label}**")
                with cols[1]:
                    st.markdown(desc)
                with cols[2]:
                    for p in paths[:3]:
                        try:
                            st.page_link(p, icon=":material/chevron_right:")
                        except Exception:
                            st.caption(f"`{p}`")


# ============================================================
# Tab 4: Full app list
# ============================================================
with tab_full:
    st.markdown("### All ChIP/CUT&RUN/ATAC apps")

    chip_categories = {
        "NGS Pipeline": [
            ("pages/fastq2chip.py", "FASTQ → ChIP/CUT&RUN/ATAC BAM"),
        ],
        "BAM operations": [
            ("pages/bam-sorter.py", "Sort BAM file"),
            ("pages/bam-merge.py", "Merge BAM files"),
            ("pages/bam2bedgraph.py", "BAM to bigWig/bedgraph"),
            ("pages/bed2fa.py", "Bed to fasta"),
        ],
        "Peak calling": [
            ("pages/peak-caller-suite.py", "Peak Caller Suite (integrated)"),
            ("pages/macs3-peak-calling-app.py", "Macs3 peak caller"),
            ("pages/seacr-streamlit-app.py", "SEACR peak caller"),
            ("pages/gopeaks-peak-calling-app.py", "GoPeaks / Summit"),
            ("pages/lanceotron.py", "LanceOtron (Deep learning)"),
            ("pages/homer-peaks.py", "Homer peak caller"),
            ("pages/omnipeak.py", "Omnipeak peak caller"),
        ],
        "Peak QC / Filtering": [
            ("pages/bam-qc-dashboard.py", "BAM QC Dashboard"),
            ("pages/idr-analysis.py", "IDR Analysis"),
            ("pages/filter_blacklist.py", "Blacklist filter"),
            ("pages/bed-peak-filter.py", "Annotate/Filter peaks"),
            ("pages/peak-filter.py", "Bed length/score filter"),
            ("pages/peak_merge.py", "Bed peak merger"),
            ("pages/peak_compare.py", "Peak comparison"),
            ("pages/deeptools-heatmap.py", "deepTools Heatmap/Profile"),
        ],
        "Quantification / Visualization": [
            ("pages/homer-quantification.py", "Peak counter for histogram/heatmap"),
            ("pages/genome_occupancy_heatmap.py", "Heatmap for genome occupancy"),
            ("pages/peak-counts.py", "Peak counter for differential analysis"),
        ],
        "Differential binding": [
            ("pages/diff_peaks.py", "Differential binding (no replicate)"),
            ("pages/diff_peaks_replicated.py", "Differential binding (with replicates)"),
        ],
        "Motif / Footprint / Chromatin state": [
            ("pages/homer-motif.py", "Homer Motif Analysis"),
            ("pages/streme.py", "STREME Motif Analysis"),
            ("pages/motif-reannotation.py", "Motif Re-annotation (Tomtom)"),
            ("pages/chipatlas-enrichment.py", "ChIP-Atlas Enrichment (TF occupancy)"),
            ("pages/motif-tf-pipeline.py", "Motif → TF Inference Pipeline (runs the full chain)"),
            ("pages/chromhmm.py", "ChromHMM Chromatin State"),
            ("pages/tobias-footprinting.py", "TOBIAS Footprinting"),
            ("pages/chromvar_analysis.py", "chromVAR (TF motif accessibility z-score)"),
            ("pages/super_enhancer.py", "Super-Enhancer (ROSE2)"),
            ("pages/genome_browser.py", "Genome Browser (IGV)"),
        ],
        "Cis-regulatory enrichment": [
            ("pages/great_enrichment.py", "GREAT (BED → GO / MSigDB)"),
        ],
    }

    flt = st.text_input("🔍 keyword filter", placeholder="e.g. peak, MACS, motif, ATAC")
    flt_lower = flt.lower().strip() if flt else ""

    for cat, items in chip_categories.items():
        if flt_lower:
            items_f = [(p, t) for p, t in items if flt_lower in t.lower() or flt_lower in p.lower()]
            if not items_f:
                continue
            items_use = items_f
        else:
            items_use = items
        with st.expander(f"**{cat}** ({len(items_use)})", expanded=bool(flt_lower)):
            for p, t in items_use:
                try:
                    st.page_link(p, label=t, icon=":material/chevron_right:")
                except Exception:
                    st.caption(f"`{p}` — {t}")


st.markdown("---")
st.caption(
    "💡 For detailed usage or individual app parameters, ask the "
    "**🤖 Ask AI Assistant** in the sidebar for specifics."
)
