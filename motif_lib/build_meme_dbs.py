#!/usr/bin/env python3
"""
build_meme_dbs.py — batch-build the Tomtom target DBs (MEME format)

Outputs (db/meme_motifs/):
    jaspar2026_vertebrates.meme
    hocomoco14_mouse.meme / hocomoco14_human.meme
    cisbp31_mouse.meme    / cisbp31_human.meme
    cisbp31_{species}_annotation.tsv  (Motif_ID → TF list / provenance)

Usage: python3 -m motif_lib.build_meme_dbs
"""

import os
import glob
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from motif_lib.motif_convert import (parse_homer_motif_file,
                                     parse_cisbp_pwm_file, write_meme)
from motif_lib.tf_names import load_cisbp_annotation

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(_STREAMLIT_DIR, "db")
OUT_DIR = os.path.join(DB_DIR, "meme_motifs")
_HOME = os.path.expanduser("~")
JASPAR2MEME = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin",
                           "jaspar2meme")


def build_jaspar():
    src_dir = os.path.join(DB_DIR, "jaspar2026", "pfms_jaspar")
    out = os.path.join(OUT_DIR, "jaspar2026_vertebrates.meme")
    bundle = os.path.join(OUT_DIR, "_jaspar_bundle.txt")
    with open(bundle, "w") as bf:
        for fp in sorted(glob.glob(os.path.join(src_dir, "*.jaspar"))):
            with open(fp) as f:
                bf.write(f.read().rstrip("\n") + "\n")
    with open(out, "w") as f:
        subprocess.run([JASPAR2MEME, "-bundle", bundle],
                       stdout=f, check=True)
    os.remove(bundle)
    print(f"jaspar2026: {out}")


def build_hocomoco():
    for species, fname in [("mouse", "H14CORE_MOUSE_homer_0.0001.motif"),
                           ("human", "H14CORE_HUMAN_homer_0.0001.motif")]:
        src = os.path.join(DB_DIR, "hocomoco14", fname)
        motifs = parse_homer_motif_file(src)
        for m in motifs:
            m["query_id"] = m["name"]        # AHR.H14CORE.0.P.B
        out = os.path.join(OUT_DIR, f"hocomoco14_{species}.meme")
        write_meme(motifs, out)
        print(f"hocomoco14_{species}: {len(motifs)} motifs → {out}")


def build_cisbp():
    for species, sp_dir in [("mouse", "Mus_musculus"),
                            ("human", "Homo_sapiens")]:
        ann = load_cisbp_annotation(species)
        pwm_dir = os.path.join(DB_DIR, "cisbp3.1", sp_dir, "pwms_all_motifs")
        motifs = []
        ann_rows = []
        for mid in sorted(ann.keys()):
            fp = os.path.join(pwm_dir, mid + ".txt")
            if not os.path.isfile(fp):
                continue
            matrix = parse_cisbp_pwm_file(fp)
            if not matrix:
                continue
            info = ann[mid]
            tfs = info["tfs"]
            alt = ",".join(tfs[:3]) + (f"+{len(tfs)-3}" if len(tfs) > 3 else "")
            motifs.append({"query_id": mid, "matrix": matrix, "alt": alt})
            ann_rows.append([mid, ";".join(tfs),
                             "D" if info["direct"] else "I",
                             ";".join(sorted(info["families"])),
                             ";".join(sorted(info["sources"]))])
        out = os.path.join(OUT_DIR, f"cisbp31_{species}.meme")
        write_meme(motifs, out)
        ann_out = os.path.join(OUT_DIR, f"cisbp31_{species}_annotation.tsv")
        with open(ann_out, "w") as f:
            f.write("Motif_ID\tTFs\tStatus\tFamilies\tSources\n")
            for r in ann_rows:
                f.write("\t".join(r) + "\n")
        print(f"cisbp31_{species}: {len(motifs)} motifs → {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    build_jaspar()
    build_hocomoco()
    build_cisbp()


if __name__ == "__main__":
    main()
