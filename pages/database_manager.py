"""Gene set database manager.

Diff display and bulk update for mSigDB / Enrichr (with Hu+Mm auto-conversion) / OmniPath.
"""
import os
import sys
import time
from datetime import datetime

import streamlit as st
import pandas as pd

# Add db/lib to path
HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(HERE, "..", "db", "lib")
sys.path.insert(0, os.path.abspath(LIB_DIR))
import genesets_update as gsu  # noqa: E402

st.title("Gene set Database Manager")
st.caption("Check and bulk-update differences between the local DB and remote sources for mSigDB / Enrichr / OmniPath")

# Overall summary
with st.spinner("Checking the latest remote versions..."):
    summary = gsu.overall_summary()

s1, s2, s3 = st.columns(3)
s1.metric("mSigDB pending updates",  summary.get("msigdb", "?"))
s2.metric("Enrichr pending updates", summary.get("enrichr", "?"))
s3.metric("OmniPath pending updates", summary.get("omnipath", "?"))

st.divider()

tab1, tab2, tab3 = st.tabs(["MSigDB", "Enrichr (Hu+Mm auto-conversion)", "OmniPath"])


# =================================================================
# Tab 1: mSigDB
# =================================================================
with tab1:
    st.subheader("MSigDB (Human + Mouse)")
    st.caption(f"Saved to: `db/mSigDB/` (Hs) and `db/mSigDB_mouse/` (Mm)")

    diff_msd = gsu.list_msigdb_diff()
    out_count = int((diff_msd["Status"] == "Update available").sum())
    st.write(f"Categories checked: **{len(diff_msd)}**, **{out_count}** with updates available")
    display_cols = ["Hs cat", "Mm source", "Local Hs", "Local Mm", "Latest Hs", "Latest Mm", "Status"]
    st.dataframe(diff_msd[display_cols], use_container_width=True, hide_index=True)
    st.caption("Mm source suffixed `(orth)`: no official Mouse release, so it is auto-converted from Hs via MGI 1:1 same-name matching")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if out_count == 0:
            st.success("Everything is up to date")
        else:
            if st.button("Update all (mSigDB)", type="primary", key="btn_msd"):
                log_box = st.container()
                prog = st.progress(0.0)
                n_total = sum(1 for _, r in diff_msd.iterrows()
                              if r["Status"] == "Update available") * 2
                done = 0
                for cat, msg in gsu.update_msigdb():
                    done += 1
                    log_box.text(f"[{cat}] {msg}")
                    prog.progress(min(done / max(n_total, 1), 1.0))
                prog.progress(1.0)
                st.success(f"Done ({done} files processed). Old versions are automatically removed during updates.")
    with col_b:
        if st.button("Clean up old versions (deduplicate)", key="btn_msd_clean"):
            actions = gsu.cleanup_msigdb_old_versions(dry_run=False)
            removed = [a for a in actions if a[0] == "removed"]
            kept = [a for a in actions if a[0] == "kept"]
            st.info(f"Removed: {len(removed)} / Kept: {len(kept)}")
            if removed:
                with st.expander("Removed files"):
                    for _, p in removed:
                        st.text(p)


# =================================================================
# Tab 2: Enrichr (Hu+Mm auto-conversion)
# =================================================================
with tab2:
    st.subheader("Enrichr (Human → Mouse auto-conversion)")
    st.caption(
        "Human is fetched directly from the Enrichr API. "
        "Mouse is auto-converted via **MGI 1:1 same-name priority** matching (`db/HOM_MouseHumanSequence.rpt`)."
    )
    st.caption(f"Saved to: `db/enrichr_gmt/` (Hu) / `db/enrichr_gmt_mouse/` (Mm converted)")

    with st.spinner("Fetching the library list from the Enrichr API..."):
        diff_enr = gsu.list_enrichr_diff()
    out_count = int((diff_enr["Status"] == "Update available").sum())
    st.write(f"Libraries checked: **{len(diff_enr)}**, **{out_count}** with updates available")

    # Filter: checkbox to show updates-only vs. all
    show_all = st.checkbox("Show all, including up-to-date", value=False, key="enr_showall")
    view = diff_enr if show_all else diff_enr[diff_enr["_outdated"]]
    display_cols = ["Library", "Local Hu (terms)", "Local Mm (terms)", "Remote (terms)", "Status"]
    st.dataframe(view[display_cols], use_container_width=True, hide_index=True, height=400)

    if out_count == 0:
        st.success("Everything is up to date")
    else:
        if st.button("Update all (Enrichr Hu+Mm)", type="primary", key="btn_enr"):
            log_box = st.container()
            prog = st.progress(0.0)
            done = 0
            for name, msg in gsu.update_enrichr():
                done += 1
                log_box.text(f"[{name}] {msg}")
                prog.progress(min(done / max(out_count, 1), 1.0))
            prog.progress(1.0)
            st.success(f"Done ({done} libraries processed). Mouse was auto-converted via MGI orthologs.")


# =================================================================
# Tab 3: OmniPath
# =================================================================
with tab3:
    st.subheader("OmniPath (Human signaling resources)")
    st.caption(
        "Unlike WebGestalt, OmniPath is operated via a live API + local cache. "
        "Storage format: parquet (`db/OmniPath_cache/<dataset>__YYYYMMDD.parquet`)"
    )
    st.caption(f"Saved to: `db/OmniPath_cache/` / metadata: `_metadata.json`")

    with st.spinner("Checking the latest snapshot date from the OmniPath archive..."):
        diff_op = gsu.list_omnipath_diff()
    out_count = int((diff_op["Status"] == "Update available").sum())
    st.write(f"Datasets checked: **{len(diff_op)}**, **{out_count}** with updates available")
    display_cols = ["Dataset", "Local snapshot", "Rows", "Latest archive", "Status"]
    st.dataframe(diff_op[display_cols], use_container_width=True, hide_index=True)

    st.markdown("**Datasets**:")
    st.caption(
        "- **omnipath**: core signaling network (curated, directional)\n"
        "- **collectri**: TF-target (newer, recommended by decoupler)\n"
        "- **dorothea**: TF-target legacy (decoupler-compatible)\n"
        "- **pathwayextra / kinaseextra / ligrecextra / tf_target**: supplementary data\n"
        "- **annotations**: gene-level annotations\n"
        "- **complexes**: protein complex composition"
    )

    if out_count == 0:
        st.success("Everything is up to date")
    else:
        if st.button("Update all (OmniPath)", type="primary", key="btn_op"):
            log_box = st.container()
            prog = st.progress(0.0)
            done = 0
            for ds, msg in gsu.update_omnipath():
                done += 1
                log_box.text(f"[{ds}] {msg}")
                prog.progress(min(done / max(out_count, 1), 1.0))
            prog.progress(1.0)
            st.success(f"Done ({done} datasets processed).")


# =================================================================
# Footer: disk usage
# =================================================================
st.divider()
st.subheader("Disk usage")


def _du(path):
    if not os.path.isdir(path):
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


sizes = {
    "mSigDB (Hs)":     _du(gsu.MSIGDB_DIR),
    "mSigDB (Mm)":     _du(gsu.MSIGDB_MOUSE_DIR),
    "Enrichr (Hu)":    _du(gsu.ENRICHR_DIR),
    "Enrichr (Mm)":    _du(gsu.ENRICHR_MOUSE_DIR),
    "OmniPath cache":  _du(gsu.OMNIPATH_DIR),
}
size_df = pd.DataFrame(
    [{"Source": k, "Size (MB)": f"{v/1e6:.1f}"} for k, v in sizes.items()]
)
st.dataframe(size_df, use_container_width=True, hide_index=True)
