"""
Bulk fastq download from GEO / SRA (shared by fastq2rna / fastq2chip)

Output naming matches what find_paired_files() (Fastq2RNA.py / Fastq2ChIP.py)
recognizes:
  paired-end: {sample}_1.fastq.gz / {sample}_2.fastq.gz
  single-end: {sample}.fastq.gz
When a GSM has multiple SRA runs they are concatenated (concatenated gzip is
valid gzip).

Unlike scRNA (fastq2scrna_worker.download_geo_runs), bulk data has no barcode
reads, so --include-technical and read-length classification are unnecessary.

Test hook: if the environment variable METIS_GEO_SPOT_LIMIT is set, only the
first N spots are fetched via fastq-dump -X.
"""

import glob
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

_HOME = str(Path.home())


def _find_tool(name):
    return shutil.which(name) or os.path.join(_HOME, "Programs", "NGStools", name)


def _wget(url, dest, status_cb, label):
    proc = subprocess.Popen(
        ["wget", "-c", "-q", "--tries=3", "--retry-connrefused",
         "--timeout=60", "-O", dest, url],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    while proc.poll() is None:
        time.sleep(5)
        try:
            gb = os.path.getsize(dest) / 1e9
        except OSError:
            gb = 0.0
        status_cb(step=f"GEO: {label} {gb:.1f} GB")
    if proc.returncode != 0:
        stderr = (proc.stderr.read() or "")[-500:]
        raise RuntimeError(f"wget failed for {url}: {stderr}")


def _gzip_all(paths, threads=8):
    out = []
    for p in paths:
        if p.endswith(".gz"):
            out.append(p)
            continue
        pigz = shutil.which("pigz")
        cmd = [pigz, "-p", str(threads), p] if pigz else ["gzip", p]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=4 * 3600)
        if result.returncode != 0:
            raise RuntimeError(f"gzip failed for {p}: {result.stderr[-300:]}")
        out.append(p + ".gz")
    return out


def _dump_run(srr, sra_dir, dump_dir, threads, status_cb, label, logger):
    """prefetch + fasterq-dump --split-files (for bulk; no technical reads needed)"""
    os.makedirs(dump_dir, exist_ok=True)
    spot_limit = os.getenv("METIS_GEO_SPOT_LIMIT")
    if spot_limit:
        status_cb(step=f"GEO: {label} fastq-dump (first {spot_limit} spots)...")
        result = subprocess.run(
            [_find_tool("fastq-dump"), "-X", str(spot_limit), "--split-files",
             "--skip-technical", "--gzip", "-O", dump_dir, srr],
            capture_output=True, text=True, timeout=7200,
        )
        if result.returncode != 0:
            raise RuntimeError(f"fastq-dump failed for {srr}: {result.stderr[-500:]}")
    else:
        os.makedirs(sra_dir, exist_ok=True)
        status_cb(step=f"GEO: {label} prefetch (fetching SRA)...")
        for attempt in (1, 2):
            result = subprocess.run(
                [_find_tool("prefetch"), srr, "--max-size", "u", "-O", sra_dir],
                capture_output=True, text=True, timeout=4 * 3600,
            )
            if result.returncode == 0:
                break
            logger.warning(f"  prefetch attempt {attempt} failed for {srr}: {result.stderr[-300:]}")
            time.sleep(10)
        else:
            raise RuntimeError(f"prefetch failed for {srr}: {result.stderr[-500:]}")

        status_cb(step=f"GEO: {label} fasterq-dump (extracting fastq)...")
        result = subprocess.run(
            [_find_tool("fasterq-dump"), "--split-files", "-e", str(threads),
             "-t", dump_dir, "-O", dump_dir, os.path.join(sra_dir, srr)],
            capture_output=True, text=True, timeout=8 * 3600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"fasterq-dump failed for {srr}: {result.stderr[-500:]}")

    files = sorted(glob.glob(os.path.join(dump_dir, "*.fastq*")))
    if not files:
        raise RuntimeError(f"{srr}: no fastq files were dumped")
    return _gzip_all(files, threads)


def _run_read_files(files, srr):
    """Split one run's files into (R1, R2|None) (bulk: trust the _1/_2 names)"""
    r1 = [f for f in files if re.search(r"_1\.fastq\.gz$", f)]
    r2 = [f for f in files if re.search(r"_2\.fastq\.gz$", f)]
    if r1 and r2:
        return r1[0], r2[0]
    if len(files) == 1:
        return files[0], None
    # If a _3 file (index etc.) is mixed in, use only _1/_2
    if r1:
        return r1[0], r2[0] if r2 else None
    raise RuntimeError(f"{srr}: cannot determine R1/R2: {[os.path.basename(f) for f in files]}")


def download_geo_runs_bulk(geo, local_dir, status_cb, logger):
    """Download GEO/SRA bulk runs and produce {sample}_1/_2.fastq.gz

    geo: config["geo_runs"] (same schema as fastq2scrna)
    status_cb: callback accepting kwargs (step=..., progress_pct=...)
    Returns: local_dir
    """
    os.makedirs(local_dir, exist_ok=True)
    sra_dir = os.path.join(local_dir, "sra_cache")
    tmp_root = os.path.join(local_dir, "geo_tmp")

    samples = geo["samples"]
    total = len(samples)
    logger.info(f"GEO/SRA bulk download: {geo.get('accession')} — {total} samples")

    for i, sample in enumerate(samples):
        name = sample["sample_name"]
        runs = sorted(sample["runs"], key=lambda r: r["srr"])
        pe_target = [os.path.join(local_dir, f"{name}_1.fastq.gz"),
                     os.path.join(local_dir, f"{name}_2.fastq.gz")]
        se_target = os.path.join(local_dir, f"{name}.fastq.gz")

        # Resume: skip if the outputs already exist
        if (all(os.path.exists(t) and os.path.getsize(t) > 0 for t in pe_target)
                or (os.path.exists(se_target) and os.path.getsize(se_target) > 0)):
            logger.info(f"  Skip (exists): {name}")
            continue

        pct = int(5 + 15 * i / max(total, 1))
        status_cb(status="downloading", step=f"GEO: {name} ({i+1}/{total})", progress_pct=pct)

        run_r1, run_r2 = [], []
        for run in runs:
            srr = run["srr"]
            label = f"{name} {srr}"
            run_tmp = os.path.join(tmp_root, srr)
            shutil.rmtree(run_tmp, ignore_errors=True)
            os.makedirs(run_tmp, exist_ok=True)

            ena_split = [u for u in run.get("ena_urls", [])
                         if re.search(r"_[12]\.fastq\.gz$", u)]
            ena_single = [u for u in run.get("ena_urls", [])
                          if re.search(rf"{srr}\.fastq\.gz$", u)]
            spot_limit = os.getenv("METIS_GEO_SPOT_LIMIT")
            if (ena_split or ena_single) and not spot_limit:
                files = []
                for url in (ena_split or ena_single):
                    dest = os.path.join(run_tmp, os.path.basename(url))
                    logger.info(f"  ENA download: {url}")
                    _wget(url, dest, status_cb, f"{label} {os.path.basename(url)}")
                    files.append(dest)
            else:
                files = _dump_run(srr, sra_dir, run_tmp, 8, status_cb, label, logger)

            r1, r2 = _run_read_files(files, srr)
            run_r1.append(r1)
            run_r2.append(r2)
            logger.info(f"  {srr}: R1={os.path.basename(r1)}"
                        + (f", R2={os.path.basename(r2)}" if r2 else " (single-end)"))

        # Layout consistency check
        has_r2 = [r is not None for r in run_r2]
        if any(has_r2) and not all(has_r2):
            raise RuntimeError(f"{name}: paired/single layouts are mixed across runs")

        # Concatenate multiple runs into the final file names (gzip concatenation is valid)
        status_cb(step=f"GEO: {name} concatenating runs...")
        if all(has_r2):
            targets = pe_target
            sources = [run_r1, [r for r in run_r2]]
        else:
            targets = [se_target]
            sources = [run_r1]
        for target, srcs in zip(targets, sources):
            if len(srcs) == 1:
                os.replace(srcs[0], target)
            else:
                with open(target + ".part", "wb") as out:
                    for s in srcs:
                        with open(s, "rb") as f:
                            shutil.copyfileobj(f, out, length=16 * 1024 * 1024)
                os.replace(target + ".part", target)
                for s in srcs:
                    os.remove(s)
        logger.info(f"  {name} → {', '.join(os.path.basename(t) for t in targets)}")

        # Remove this sample's temporary files
        for run in runs:
            shutil.rmtree(os.path.join(tmp_root, run["srr"]), ignore_errors=True)
            shutil.rmtree(os.path.join(sra_dir, run["srr"]), ignore_errors=True)

    shutil.rmtree(tmp_root, ignore_errors=True)
    shutil.rmtree(sra_dir, ignore_errors=True)
    status_cb(step="GEO/SRA download complete", progress_pct=20)
    logger.info(f"GEO/SRA bulk download complete: {local_dir}")
    return local_dir
