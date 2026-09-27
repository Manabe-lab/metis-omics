"""Regenerate the home() markdown in metis.py so it exactly matches
_ALL_PAGES (the sidebar)."""
import importlib.util
import re
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "regen", os.path.join(os.path.dirname(os.path.abspath(__file__)), "regen_app_catalog.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

METIS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "metis.py")
text = open(METIS).read()
pages = mod.parse_all_pages(text)
descs = mod.parse_home_descriptions(text)

# Descriptions for the 20 pages an agent audit found without one
EXTRA = {
    "bulk rna-seq workflow guide": "A guide with an overall workflow diagram, a question-based quick reference, and example scenarios for bulk RNA-seq analysis, letting you jump straight to the right app",
    "scrna-seq workflow guide": "A guide that navigates which of the many scRNA-seq-related apps to use, via a pipeline diagram, a question-based quick reference, and example scenarios",
    "chip/cut&run/atac workflow guide": "A guide showing which peak-related app to use at each stage, from FASTQ to peak calling to differential binding to motif analysis",
    "bulk rna-seq qc (star/featurecounts/fastp, gene-category, outlier)": "Aggregates STAR/featureCounts/fastp QC logs, runs gene-category QC and PCA-Mahalanobis outlier detection, and outputs a covariate TSV for differential expression",
    "mouse human symbol conversion": "Converts mouse <-> human gene symbols using the MGI ortholog table (supports both gene lists and expression matrices)",
    "volcano plot": "Creates a volcano plot from DEG results (gene labels, point styling, and legend are customizable)",
    "heatmap": "Creates a heatmap with hierarchical clustering from an expression matrix (supports z-score transformation and P-value overlay)",
    "box_violin plot": "Draws per-gene expression as box/violin plots and runs between-group statistical tests (including multiple-comparison correction)",
    "singler annotation": "Automatically annotates cell types by correlation with celldex reference profiles (SingleR, with UMAP display and CellTypist comparison)",
    "celloracle perturbation": "Builds cluster-specific GRNs and predicts the effect of TF knockout/overexpression in silico as a vector field",
    "regvelo analysis": "Estimates RNA velocity constrained by a prior GRN using RegVelo (input: an h5ad already processed with scVelo, plus a GRN)",
    "regvelo perturbation": "Runs in silico TF knockouts on a trained RegVelo model and screens their effect on cell fate",
    "genome browser (igv)": "Browse BAM/bigWig/BED files on the server with a self-hosted IGV Web App genome browser",
    "seacr peak caller": "Runs SEACR v1.4 peak calling for CUT&RUN in the background",
    "macs3 peak caller": "Runs MACS3 callpeak / HMMRATAC (ATAC-seq) peak calling in the background",
    "homer peak caller": "Runs Homer findPeaks peak detection from a tag directory in the background",
    "omnipeak peak caller": "Omnipeak, a general-purpose HMM-based peak caller (supports narrow/mixed/broad marks)",
    "merge excel files": "Merges multiple personal-evaluation Excel files (a specific in-house report form) into a single table",
    "remove duplicates": "Removes duplicates from a pasted list and shows the unique list plus duplicate items and their counts",
    "split data file on key in another file": "Splits a data file by a key from another file (e.g. cluster assignments) and downloads the result as a ZIP",
    "venn_upset plot": "Venn diagrams and UpSet plots",
    "annotate_filter peaks": "Annotates peak/BED files and filters them based on that annotation",
}


def desc_for(title):
    d = mod.match_description(title, descs)
    if d:
        return d
    return EXTRA.get(title.lower().strip(), "")


# --- Build the markdown (matching the sidebar's sections and order) ---
lines = [
    "",
    "    #### ***M***olecular ***E***xploration and ***T***ranscriptomic ***I***nvestigation ***S***uite",
    "",
]
current_section = None
missing = []
for p in pages:
    if p["path"] == "home" or p["title"].lower() == "home":
        continue
    if p["section"] != current_section:
        current_section = p["section"]
        sec_label = "Workflow Guides" if p["section_clean"] == "Home" else current_section
        lines.append("")
        lines.append(f"    #### {sec_label}")
    d = desc_for(p["title"])
    if not d:
        missing.append(p["title"])
    lines.append(f"    - __{p['title']}:__")
    if d:
        lines.append(f"    {d}")
lines.append("    ")

new_md = "\n".join(lines)

if missing:
    print("Pages with no description found:", missing)
    sys.exit(1)

# --- Replace the home() st.markdown block in metis.py ---
pat = re.compile(r'(def home\(\):.*?st\.markdown\(\s*\n?\s*""")(.*?)(""")', re.DOTALL)
m = pat.search(text)
assert m, "home() markdown block not found"
new_text = text[:m.start(2)] + new_md + text[m.end(2):]
open(METIS, "w").write(new_text)
n_pages = sum(1 for p in pages if p["path"] != "home")
print(f"OK: {n_pages} pages / sections regenerated")
