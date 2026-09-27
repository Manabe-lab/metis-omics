#!/usr/bin/env python3
"""
download_worker.py — background worker for public data (GEO / E-MTAB / URL) downloads

Usage: python3 download_worker.py /path/to/job_dir

config.json:
    source: "geo" | "emtab" | "url"
    accession: e.g. "GSE123456" ("" for url mode)
    save_dir: destination directory (absolute path; created if missing)
    files: [{"name": ..., "url": ...}, ...]   # HTTPS URLs to download
    rawtar_name: "GSE123456_RAW.tar" | null    # in RAW.tar mode, files holds only the RAW.tar
    expand: bool          # expand archives (tar.gz/tar/gz)?
    organize_10x: bool    # organize 10x triplets into per-sample folders?
    use_llm: bool         # use an LLM to classify files for organizing (falls back automatically without an API key)
    llm_plan: {plan, warnings, files} | null   # analysis plan generated in the UI (recorded in ANALYSIS_PLAN.md)

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import re
import json
import shutil
import logging
import tarfile
import traceback
import subprocess
from datetime import datetime

_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))

# Keep 10x barcodes/features/matrix files compressed
_KEEP_GZ = ("barcodes.tsv.gz", "features.tsv.gz", "genes.tsv.gz", "matrix.mtx.gz")


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
    status_path = os.path.join(job_dir, "status.json")
    try:
        with open(status_path) as f:
            status = json.load(f)
    except Exception:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


def _is_10x_gz(name):
    return any(name.endswith(k) for k in _KEEP_GZ)


# =============================================================================
#  Download
# =============================================================================

def download_with_wget(url, save_dir, logger):
    """Download with wget -c (resume, 3 retries). Returns the saved path."""
    cmd = ["wget", "-c", "-t", "3", "--timeout=60", "-q",
           "--content-disposition", "-P", save_dir, url]
    logger.info("wget: %s", url)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"wget failed (exit {result.returncode}) for {url}: "
            f"{result.stderr.strip()[-500:]}")
    basename = os.path.basename(url).split("?")[0]
    p = os.path.join(save_dir, basename)
    if basename and os.path.exists(p):
        return p
    # Saved under a Content-Disposition name: pick the newest file
    candidates = [os.path.join(save_dir, f) for f in os.listdir(save_dir)
                  if os.path.isfile(os.path.join(save_dir, f))]
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return p


def classify_archive(file_path, targz_files, tar_files, gz_files):
    name = os.path.basename(file_path)
    if name.endswith('.tar.gz'):
        targz_files.append(file_path)
    elif name.endswith('.gz') and not _is_10x_gz(name):
        gz_files.append(file_path)
    if name.endswith('.tar') and not name.endswith('.tar.gz'):
        tar_files.append(file_path)


# =============================================================================
#  Archive expansion
# =============================================================================

def expand_rawtar(rawtar_path, save_dir, targz_files, tar_files, gz_files, logger):
    logger.info("Expanding RAW tar: %s", rawtar_path)
    with tarfile.open(name=rawtar_path, mode="r") as mytar:
        members = [x.name for x in mytar.getmembers()]
    for down_file in members:
        p = os.path.join(save_dir, down_file)
        if down_file.endswith('.tar.gz'):
            targz_files.append(p)
        elif down_file.endswith('.gz') and not _is_10x_gz(down_file):
            gz_files.append(p)
        if down_file.endswith('.tar') and not down_file.endswith('.tar.gz'):
            tar_files.append(p)
    subprocess.run(["tar", "-xf", rawtar_path, "-C", save_dir], check=True)
    os.remove(rawtar_path)


def expand_archives(save_dir, targz_files, tar_files, gz_files, logger):
    for p in targz_files:
        logger.info("Expanding tar.gz: %s", os.path.basename(p))
        with tarfile.open(name=p, mode="r:gz") as mytar:
            for x in mytar.getmembers():
                if x.name.endswith('.gz') and not _is_10x_gz(x.name):
                    gz_files.append(os.path.join(save_dir, x.name))
        subprocess.run(["tar", "-xzf", p, "-C", save_dir], check=True)
        os.remove(p)
    for p in tar_files:
        logger.info("Expanding tar: %s", os.path.basename(p))
        with tarfile.open(name=p, mode="r") as mytar:
            for x in mytar.getmembers():
                if x.name.endswith('.gz') and not _is_10x_gz(x.name):
                    gz_files.append(os.path.join(save_dir, x.name))
        subprocess.run(["tar", "-xf", p, "-C", save_dir], check=True)
        os.remove(p)
    for p in gz_files:
        if os.path.isfile(p):
            logger.info("Decompressing: %s", os.path.basename(p))
            subprocess.run(["pigz", "-d", "-f", p], check=True)


# =============================================================================
#  File organization (10x triplets -> per-sample folders)
# =============================================================================

_10X_RE = re.compile(
    r"^(?P<prefix>.+?)[._-]?(?P<kind>barcodes\.tsv|features\.tsv|genes\.tsv|matrix\.mtx)\.gz$")


def heuristic_10x_moves(filenames):
    """Plan moves of files like GSMxxx_sample_barcodes.tsv.gz into per-sample folders.

    Returns: {filename: "sample_dir/canonical_name.gz"}
    """
    groups = {}
    for fn in filenames:
        m = _10X_RE.match(fn)
        if m:
            groups.setdefault(m.group("prefix").rstrip("._-"), []).append(
                (fn, m.group("kind") + ".gz"))
    moves = {}
    for prefix, members in groups.items():
        kinds = {k for _, k in members}
        # Only groups that have barcodes + matrix + (features|genes)
        if not ({"barcodes.tsv.gz", "matrix.mtx.gz"} <= kinds
                and ({"features.tsv.gz", "genes.tsv.gz"} & kinds)):
            continue
        safe = re.sub(r"[^\w.\-]+", "_", prefix).strip("_") or "sample"
        for fn, canonical in members:
            moves[fn] = f"{safe}/{canonical}"
    return moves


def llm_10x_moves(filenames, accession, llm_plan, logger):
    """Classify files per sample with an LLM and return the move plan. None on failure."""
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_STREAMLIT_DIR, ".env"))
    except ImportError:
        pass
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        logger.info("ANTHROPIC_API_KEY not set; falling back to heuristic organize")
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        plan_context = ""
        if llm_plan and llm_plan.get("plan"):
            plan_context = f"\nPre-generated analysis plan:\n{llm_plan['plan']}\n"
        prompt = f"""Below is a list of files downloaded and expanded from GEO/ArrayExpress (accession: {accession or 'unknown'}).
For single-cell analysis tools (loading into cellxgene / Seurat / Scanpy), output a JSON move plan that
organizes the 10x-format triplets (barcodes.tsv.gz, features.tsv.gz or genes.tsv.gz, matrix.mtx.gz)
into per-sample folders.
{plan_context}
File list:
{json.dumps(filenames, ensure_ascii=False, indent=1)}

Rules:
- Include in moves only files that form a 10x triplet (do not touch h5ad, h5, tar, txt etc.)
- Destinations are relative paths like "sample_name/barcodes.tsv.gz". Derive concise sample names from the GSM ID and sample name
- The 3 files of a sample must go to the same folder, with names normalized to barcodes.tsv.gz / features.tsv.gz / matrix.mtx.gz
  (genes.tsv.gz may stay genes.tsv.gz)
- Leave incomplete sets and ambiguous files out of moves and mention them in notes"""
        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=8000,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "moves": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "src": {"type": "string",
                                                "description": "source file name"},
                                        "dst": {"type": "string",
                                                "description": "destination relative path"},
                                    },
                                    "required": ["src", "dst"],
                                    "additionalProperties": False,
                                },
                            },
                            "notes": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["moves", "notes"],
                        "additionalProperties": False,
                    },
                }
            },
        )
        if response.stop_reason == "refusal":
            logger.warning("LLM refused organize request; falling back")
            return None
        text = next((b.text for b in response.content if b.type == "text"), "")
        data = json.loads(text)
        for note in data.get("notes", []):
            logger.info("LLM organize note: %s", note)
        moves = {m["src"]: m["dst"] for m in data.get("moves", [])
                 if isinstance(m, dict) and m.get("src") and m.get("dst")}
        # Validate: source file exists and destination is a relative path inside save_dir
        valid = {}
        for src, dst in moves.items():
            if src not in filenames:
                logger.warning("LLM move skipped (unknown src): %s", src)
                continue
            dst = dst.strip().lstrip("/")
            if ".." in dst.split("/") or dst == "":
                logger.warning("LLM move skipped (bad dst): %s -> %s", src, dst)
                continue
            valid[src] = dst
        return valid
    except Exception as e:
        logger.warning("LLM organize failed (%s); falling back to heuristic", e)
        return None


def apply_moves(save_dir, moves, logger):
    moved = 0
    for src, dst in moves.items():
        src_path = os.path.join(save_dir, src)
        dst_path = os.path.join(save_dir, dst)
        if not os.path.isfile(src_path):
            continue
        if os.path.exists(dst_path):
            logger.warning("Skip move (exists): %s -> %s", src, dst)
            continue
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        shutil.move(src_path, dst_path)
        moved += 1
        logger.info("Moved: %s -> %s", src, dst)
    return moved


# =============================================================================
#  ANALYSIS_PLAN.md
# =============================================================================

def write_plan_md(save_dir, config, organize_summary, logger):
    llm_plan = config.get("llm_plan") or {}
    accession = config.get("accession") or ""
    if not (llm_plan or organize_summary):
        return
    try:
        path = os.path.join(save_dir, f"{accession or 'DOWNLOAD'}_ANALYSIS_PLAN.md")
        with open(path, "w") as f:
            f.write(f"# {accession} download notes\n\n")
            f.write(f"Downloaded: {now_iso()}\n\n")
            if llm_plan.get("plan"):
                f.write("## Analysis plan (LLM)\n" + llm_plan["plan"] + "\n\n")
            if llm_plan.get("warnings"):
                f.write("## Warnings (LLM)\n")
                for w in llm_plan["warnings"]:
                    f.write(f"- {w}\n")
                f.write("\n")
            files_info = llm_plan.get("files") or []
            if files_info:
                f.write("## File classification (LLM)\n\n")
                f.write("| File | Recommended | Category | Sample | Note |\n")
                f.write("|---|---|---|---|---|\n")
                for fi in files_info:
                    f.write(f"| {fi.get('name','')} "
                            f"| {'DL' if fi.get('download') else 'skip'} "
                            f"| {fi.get('category','')} "
                            f"| {fi.get('sample','')} "
                            f"| {fi.get('note','')} |\n")
                f.write("\n")
            if organize_summary:
                f.write("## File organization\n" + organize_summary + "\n")
        logger.info("Wrote %s", path)
    except Exception as e:
        logger.warning("Failed to write ANALYSIS_PLAN.md: %s", e)


# =============================================================================
#  Main
# =============================================================================

def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("download")
    logger.info("Worker started: %s", job_dir)

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        files = config.get("files", [])
        rawtar_name = config.get("rawtar_name")
        expand = config.get("expand", True)
        organize_10x = config.get("organize_10x", False)
        use_llm = config.get("use_llm", False)

        update_status(job_dir, status="processing", step="Preparing...",
                      started_at=now_iso(), progress_pct=2)
        os.makedirs(save_dir, exist_ok=True)

        # --- Download ---
        targz_files, tar_files, gz_files = [], [], []
        n = len(files)
        downloaded = []
        for i, item in enumerate(files):
            pct = 5 + int(60 * i / max(n, 1))
            update_status(job_dir, progress_pct=pct,
                          step=f"Downloading {i + 1}/{n}: {item['name']}")
            path = download_with_wget(item["url"], save_dir, logger)
            # RAW.tar downloaded via a query URL may be saved under a different
            # name; correct it
            if rawtar_name and n == 1:
                expected = os.path.join(save_dir, rawtar_name)
                if path != expected and os.path.exists(path):
                    os.rename(path, expected)
                    path = expected
            downloaded.append(path)
            classify_archive(path, targz_files, tar_files, gz_files)

        # --- Expand ---
        if expand:
            update_status(job_dir, progress_pct=70, step="Expanding archives...")
            if rawtar_name and downloaded and downloaded[0].endswith(".tar"):
                targz_files, tar_files, gz_files = [], [], []
                expand_rawtar(downloaded[0], save_dir,
                              targz_files, tar_files, gz_files, logger)
            expand_archives(save_dir, targz_files, tar_files, gz_files, logger)

        # --- 10x organization ---
        organize_summary = ""
        if organize_10x:
            update_status(job_dir, progress_pct=85, step="Organizing 10x files...")
            top_files = sorted(
                f for f in os.listdir(save_dir)
                if os.path.isfile(os.path.join(save_dir, f)))
            moves = None
            method = "heuristic"
            if use_llm:
                update_status(job_dir, progress_pct=86,
                              step="LLM classifying files...")
                moves = llm_10x_moves(top_files, config.get("accession"),
                                      config.get("llm_plan"), logger)
                if moves is not None:
                    method = "LLM"
            if moves is None:
                moves = heuristic_10x_moves(top_files)
            moved = apply_moves(save_dir, moves, logger) if moves else 0
            organize_summary = (f"Moved {moved} files into per-sample folders "
                                f"(classification: {method})")
            logger.info("Organize: %s", organize_summary)

        # --- Record the plan ---
        write_plan_md(save_dir, config, organize_summary, logger)

        # --- Done ---
        all_files = []
        total = 0
        for root, _, fns in os.walk(save_dir):
            for fn in fns:
                p = os.path.join(root, fn)
                all_files.append(p)
                try:
                    total += os.path.getsize(p)
                except OSError:
                    pass
        update_status(job_dir, status="done", progress_pct=100,
                      finished_at=now_iso(),
                      step=f"Complete: {len(all_files)} files "
                           f"({total / 1024**3:.1f} GB)",
                      output_files=all_files[:200])
        logger.info("Done: %d files in %s", len(all_files), save_dir)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 download_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
