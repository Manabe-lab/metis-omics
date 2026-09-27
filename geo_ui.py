"""
Shared Streamlit UI for the GEO / SRA data source (used by fastq2rna / fastq2chip)

Accession search -> run list -> GSM selection -> sample name editing -> disk
estimate; returns the geo_runs config passed to the worker.

Unlike the scRNA version (inside fastq2scrna.py), bulk samples are selected
by default.
"""

import os
import re
import shutil

import pandas as pd
import streamlit as st

from geo_sra_utils import fetch_geo_metadata, sanitize_sample_name


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_geo_meta_cached(accession):
    return fetch_geo_metadata(accession)


def _format_size(size_bytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def geo_source_ui(key_prefix, default_dir, assay_label="bulk RNA-seq"):
    """Render the GEO / SRA search & selection UI and return the selection

    Returns: (geo_runs_config | None, accession, taxon)
      geo_runs_config uses the same schema as fastq2scrna (samples[].runs[])
    """
    st.caption(
        "Download raw FASTQ from a GEO / SRA accession (GSE / GSM / SRP / "
        "PRJNA / SRR) and analyze it. Uses NCBI E-utilities + the ENA API."
    )

    acc_input = st.text_input("Accession", key=f"{key_prefix}_accession",
                              placeholder="GSE123456")
    if st.button("Search", type="primary", key=f"{key_prefix}_search") and acc_input.strip():
        with st.spinner("Fetching GEO / SRA metadata..."):
            try:
                st.session_state[f"{key_prefix}_meta"] = _fetch_geo_meta_cached(acc_input.strip())
            except Exception as e:
                st.session_state.pop(f"{key_prefix}_meta", None)
                st.error(f"Failed to fetch metadata: {e}")

    meta = st.session_state.get(f"{key_prefix}_meta")
    if not meta:
        return None, "", ""

    n_sc = sum(1 for r in meta["runs"] if r["single_cell"])
    st.markdown(
        f"**{meta['accession']}**: {meta['title']}  \n"
        f"Organism: **{meta['taxon']}** | Runs: {len(meta['runs'])} "
        f"(single cell: {n_sc} / bulk etc.: {len(meta['runs']) - n_sc})"
    )

    samples = {}
    for r in meta["runs"]:
        samples.setdefault(r["gsm"], []).append(r)
    chars = meta.get("characteristics", {})

    def _char_summary(gsm):
        c = chars.get(gsm, {})
        return "; ".join(f"{k}: {v}" for k, v in c.get("characteristics", {}).items())

    st.dataframe(
        pd.DataFrame([
            {
                "GSM": r["gsm"],
                "Title": r["gsm_title"],
                "SRR": r["srr"],
                "Size": _format_size(r["size_mb"] * 1e6),
                "Type": "single cell" if r["single_cell"] else "bulk",
                "Layout": r["layout"],
                "Strategy": r["library_strategy"],
                "Source": chars.get(r["gsm"], {}).get("source_name", ""),
                "Characteristics": _char_summary(r["gsm"]),
            }
            for r in meta["runs"]
        ]),
        height=280, use_container_width=True,
    )

    def _label(gsm):
        t = samples[gsm][0]["gsm_title"]
        return f"{gsm} ({t})" if t else gsm

    # This page is for bulk data: select non-single-cell GSMs by default
    bulk_gsms = [g for g, rr in samples.items()
                 if not any(r["single_cell"] for r in rr)]
    default_gsms = bulk_gsms if bulk_gsms else list(samples)
    if f"{key_prefix}_selected" not in st.session_state:
        st.session_state[f"{key_prefix}_selected"] = [_label(g) for g in default_gsms]
    selected_labels = st.multiselect(
        f"Samples (GSM) to analyze — for {assay_label}",
        options=[_label(g) for g in samples],
        key=f"{key_prefix}_selected",
    )
    selected = [l.split(" ")[0] for l in selected_labels]

    sc_selected = [g for g in selected if any(r["single_cell"] for r in samples[g])]
    if sc_selected:
        st.warning(
            f"Single-cell samples are selected: {', '.join(sc_selected[:5])}"
            f"{' ...' if len(sc_selected) > 5 else ''} — "
            "please use the fastq2scrna page for scRNA-seq."
        )

    if not selected:
        return None, meta["accession"], meta["taxon"]

    # Sample name editing
    name_df = st.data_editor(
        pd.DataFrame([
            {
                "GSM": g,
                "Title": samples[g][0]["gsm_title"],
                "sample_name": sanitize_sample_name(
                    samples[g][0]["gsm_title"] or g, fallback=g),
            }
            for g in selected
        ]),
        key=f"{key_prefix}_names",
        disabled=["GSM", "Title"],
        hide_index=True,
        use_container_width=True,
    )
    name_map = dict(zip(name_df["GSM"], name_df["sample_name"]))
    names = list(name_map.values())
    names_valid = (
        len(set(names)) == len(names)
        and all(re.fullmatch(r"[A-Za-z0-9_\-]+", n or "") for n in names)
    )
    if not names_valid:
        st.error("sample_name values are duplicated or contain invalid characters "
                 "(alphanumeric, _ and - only).")

    # Disk estimate (bulk downloads everything at once)
    sel_runs = [r for g in selected for r in samples[g]]
    dl_bytes = sum(r["size_mb"] for r in sel_runs) * 1e6
    need_bytes = sum(
        (sum(r.get("ena_bytes") or [0]) * 1.2) if r["ena_paired"]
        else r["size_mb"] * 1e6 * 12
        for r in sel_runs
    )
    try:
        free_bytes = shutil.disk_usage(
            default_dir if os.path.isdir(default_dir) else "/"
        ).free
    except OSError:
        free_bytes = 0
    st.info(
        f"Selected: {len(selected)} samples / {len(sel_runs)} runs | "
        f"Total download **{_format_size(dl_bytes)}** | "
        f"Estimated disk needed **{_format_size(need_bytes)}** | "
        f"Free {_format_size(free_bytes)}"
    )
    if need_bytes > free_bytes:
        st.error("Not enough free disk space. Reduce the number of samples or "
                 "change the destination folder.")
        return None, meta["accession"], meta["taxon"]
    if not names_valid:
        return None, meta["accession"], meta["taxon"]

    geo_runs = {
        "accession": meta["accession"],
        "taxon": meta["taxon"],
        "total_size_mb": int(sum(r["size_mb"] for r in sel_runs)),
        "samples": [
            {
                "gsm": g,
                "title": samples[g][0]["gsm_title"],
                "sample_name": name_map[g],
                "runs": [
                    {
                        "srr": r["srr"],
                        "size_mb": r["size_mb"],
                        "layout": r["layout"],
                        "library_source": r["library_source"],
                        "ena_urls": r["ena_urls"],
                        "ena_bytes": r["ena_bytes"],
                    }
                    for r in sorted(samples[g], key=lambda x: x["srr"])
                ],
            }
            for g in selected
        ],
    }
    return geo_runs, meta["accession"], meta["taxon"]
