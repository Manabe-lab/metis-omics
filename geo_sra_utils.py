"""
GEO / SRA metadata retrieval and fastq classification utilities

Imported by both fastq2scrna.py (UI) and fastq2scrna_worker.py (background),
so this module must not depend on streamlit.

Pipeline:
  GSE/GSM/SRP/PRJNA/SRR
    -> NCBI E-utilities (esearch/esummary/elink/efetch runinfo)
    -> ENA filereport API (direct fastq download URLs)

Note: the GEO web pages (acc.cgi) are protected by CAPTCHA, so never
scrape them — always use the APIs.
"""

import csv
import gzip
import io
import os
import re
import statistics
import time

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ENA_FILEREPORT = "https://www.ebi.ac.uk/ena/portal/api/filereport"

# NCBI guideline: up to 3 req/s without an API key. Keep a safety margin.
_last_call_time = [0.0]


def _throttle():
    min_interval = 0.12 if os.getenv("NCBI_API_KEY") else 0.35
    wait = _last_call_time[0] + min_interval - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_call_time[0] = time.time()


def _eutils_get(endpoint, params, retries=3):
    p = dict(params)
    p.setdefault("tool", "metis")
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        p["api_key"] = api_key
    email = os.getenv("NCBI_EMAIL")
    if email:
        p.setdefault("email", email)

    last_err = None
    for attempt in range(retries):
        _throttle()
        try:
            r = requests.get(f"{EUTILS}/{endpoint}", params=p, timeout=60)
            if r.status_code in (429, 500, 502, 503):
                last_err = RuntimeError(f"NCBI {endpoint} HTTP {r.status_code}")
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to connect to NCBI E-utilities: {last_err}")


def sanitize_sample_name(name, fallback="sample"):
    """Convert a string into a name that is safe as a Cell Ranger sample name."""
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name or "")).strip("_")[:40]
    return s or fallback


def parse_runinfo_csv(text):
    """Parse the CSV from efetch rettype=runinfo (drop repeated header/blank lines)."""
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        run = (row.get("Run") or "").strip()
        if run.startswith(("SRR", "ERR", "DRR")):
            rows.append(row)
    return rows


def fetch_ena_filereport(project_acc):
    """SRP/PRJNA -> {run_acc: {"fastq_urls": [...], "fastq_bytes": [...]}}

    ENA is optional (all runs can still be fetched via sra-tools when it is
    down), so an empty dict is returned on failure.
    """
    try:
        r = requests.get(
            ENA_FILEREPORT,
            params={
                "accession": project_acc,
                "result": "read_run",
                "fields": "run_accession,fastq_ftp,fastq_bytes",
                "format": "tsv",
            },
            timeout=60,
        )
        r.raise_for_status()
    except requests.RequestException:
        return {}

    out = {}
    for row in csv.DictReader(io.StringIO(r.text), delimiter="\t"):
        acc = (row.get("run_accession") or "").strip()
        if not acc:
            continue
        urls = [
            "https://" + u if not u.startswith(("http://", "https://", "ftp://")) else u
            for u in (row.get("fastq_ftp") or "").split(";")
            if u
        ]
        try:
            sizes = [int(b) for b in (row.get("fastq_bytes") or "").split(";") if b]
        except ValueError:
            sizes = []
        out[acc] = {"fastq_urls": urls, "fastq_bytes": sizes}
    return out


def fetch_geo_family_soft(gse_accession):
    """Fetch family.soft from the GEO FTP and parse series info and GSM metadata.

    Unlike the web pages (acc.cgi), the FTP site is accessible without CAPTCHA.

    Returns:
      {"series": {"summary": str, "overall_design": str},
       "samples": {GSM: {"source_name": str, "characteristics": {key: value},
                          "supplementary": [file names]}}}
    """
    num = re.sub(r"\D", "", gse_accession)
    stub = f"GSE{num[:-3]}nnn" if len(num) > 3 else "GSEnnn"
    url = (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}/GSE{num}/soft/"
        f"GSE{num}_family.soft.gz"
    )
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    text = gzip.decompress(r.content).decode("utf-8", errors="replace")

    def _to_https(u):
        return re.sub(r"^ftp://", "https://", u)

    series = {"summary": "", "overall_design": "", "supplementary": []}
    samples = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("^SAMPLE = "):
            cur = line.split(" = ", 1)[1].strip()
            samples[cur] = {"title": "", "source_name": "", "characteristics": {},
                            "supplementary": [], "supplementary_urls": []}
        elif cur and line.startswith("!Sample_title = "):
            samples[cur]["title"] = line.split(" = ", 1)[1].strip()
        elif cur is None and line.startswith("!Series_summary = "):
            series["summary"] += line.split(" = ", 1)[1].strip() + "\n"
        elif cur is None and line.startswith("!Series_overall_design = "):
            series["overall_design"] += line.split(" = ", 1)[1].strip() + "\n"
        elif cur is None and line.startswith("!Series_supplementary_file"):
            v = line.split(" = ", 1)[1].strip()
            if v and v.upper() != "NONE":
                series["supplementary"].append({
                    "name": v.rstrip("/").rsplit("/", 1)[-1],
                    "url": _to_https(v),
                })
        elif cur and line.startswith("!Sample_source_name_ch1 = "):
            samples[cur]["source_name"] = line.split(" = ", 1)[1].strip()
        elif cur and line.startswith("!Sample_characteristics_ch1 = "):
            v = line.split(" = ", 1)[1].strip()
            if ": " in v:
                k, val = v.split(": ", 1)
                samples[cur]["characteristics"][k.strip()] = val.strip()
            elif v:
                samples[cur]["characteristics"].setdefault("characteristics", v)
        elif cur and line.startswith("!Sample_supplementary_file"):
            v = line.split(" = ", 1)[1].strip()
            if v and v.upper() != "NONE":
                samples[cur]["supplementary"].append(v.rstrip("/").rsplit("/", 1)[-1])
                samples[cur]["supplementary_urls"].append(_to_https(v))
    series["summary"] = series["summary"].strip()
    series["overall_design"] = series["overall_design"].strip()
    return {"series": series, "samples": samples}


def _gds_uid(accession):
    """GSE/GSM -> GDS uid (convention: GSE -> 2e8+number, GSM -> 3e8+number)."""
    num = int(re.sub(r"\D", "", accession))
    if accession.startswith("GSE"):
        return str(200000000 + num)
    if accession.startswith("GSM"):
        return str(300000000 + num)
    return None


def _fetch_gds_summary(accession):
    """esummary for a GSE/GSM -> (title, taxon, {GSM: title})."""
    uid = _gds_uid(accession)
    r = _eutils_get("esummary.fcgi", {"db": "gds", "id": uid, "retmode": "json"})
    doc = r.json().get("result", {}).get(uid)
    if not doc or doc.get("accession") != accession:
        # Fallback when the uid convention does not hold
        r = _eutils_get(
            "esearch.fcgi",
            {"db": "gds", "term": f"{accession}[Accession]", "retmode": "json"},
        )
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        doc = None
        if ids:
            r = _eutils_get(
                "esummary.fcgi",
                {"db": "gds", "id": ",".join(ids[:50]), "retmode": "json"},
            )
            res = r.json().get("result", {})
            for i in ids:
                if res.get(i, {}).get("accession") == accession:
                    doc = res[i]
                    uid = i
                    break
    if not doc:
        raise ValueError(f"{accession} was not found in GEO.")
    gsm_titles = {s["accession"]: s.get("title", "") for s in doc.get("samples", [])}
    # Series number the sample belongs to (used to fetch family.soft).
    # For a GSM, doc also carries the gse field.
    gse_num = re.split(r"[;,]", str(doc.get("gse", "")))[0].strip()
    return uid, doc.get("title", ""), doc.get("taxon", ""), gsm_titles, gse_num, doc.get("summary", "")


def _sra_uids_for_gds(gds_uid):
    r = _eutils_get(
        "elink.fcgi",
        {"dbfrom": "gds", "db": "sra", "id": gds_uid, "retmode": "json"},
    )
    uids = []
    for ls in r.json().get("linksets", []):
        for db in ls.get("linksetdbs", []):
            uids.extend(db.get("links", []))
    return sorted(set(uids))


def _sra_uids_for_term(term):
    r = _eutils_get(
        "esearch.fcgi",
        {"db": "sra", "term": term, "retmode": "json", "retmax": 100000},
    )
    return r.json().get("esearchresult", {}).get("idlist", [])


def _fetch_runinfo(sra_uids, chunk=200):
    rows = []
    for i in range(0, len(sra_uids), chunk):
        r = _eutils_get(
            "efetch.fcgi",
            {
                "db": "sra",
                "id": ",".join(str(u) for u in sra_uids[i : i + chunk]),
                "rettype": "runinfo",
                "retmode": "text",
            },
        )
        rows.extend(parse_runinfo_csv(r.text))
    return rows


def fetch_geo_metadata(accession):
    """GEO/SRA accession -> sample and run information

    Supported: GSE / GSM / SRP,ERP,DRP / PRJNA,PRJEB,PRJDB / SRR,ERR,DRR / SRX

    Returns:
      {"accession", "title", "taxon",
       "runs": [{"gsm", "gsm_title", "srr", "size_mb", "spots", "layout",
                 "library_strategy", "library_source", "single_cell",
                 "ena_urls", "ena_bytes", "ena_paired"}]}
    """
    acc = (accession or "").strip().upper()
    if not re.fullmatch(r"(GSE|GSM|SRP|ERP|DRP|PRJNA|PRJEB|PRJDB|SRR|ERR|DRR|SRX|ERX|DRX)\d+", acc):
        raise ValueError(
            "Invalid accession format. Please enter a GSE / GSM / SRP / PRJNA / SRR etc."
        )

    title, taxon, gsm_titles, gse_num, summary = "", "", {}, "", ""
    if acc.startswith(("GSE", "GSM")):
        gds_uid, title, taxon, gsm_titles, gse_num, summary = _fetch_gds_summary(acc)
        sra_uids = _sra_uids_for_gds(gds_uid)
        if not sra_uids:
            # Fallback when elink returns nothing (per-GSM search)
            sra_uids = _sra_uids_for_term(acc)
    else:
        sra_uids = _sra_uids_for_term(acc)

    if not sra_uids:
        if acc.startswith(("GSE", "GSM")):
            # No raw fastq (processed-only submission).
            # We can still return supplementary file info, so continue with empty runs.
            runinfo = []
        else:
            raise ValueError(f"No SRA runs (raw fastq) found for {acc}.")
    else:
        runinfo = _fetch_runinfo(sra_uids)
        if acc.startswith(("SRR", "ERR", "DRR")):
            # esearch returns the whole experiment the run belongs to;
            # keep only the requested run
            runinfo = [r for r in runinfo if r["Run"] == acc]
        if not runinfo:
            raise ValueError(f"{acc}: could not retrieve SRA runinfo.")

    if not title:
        title = acc
    if not taxon:
        taxon = runinfo[0].get("ScientificName", "") if runinfo else ""

    # Direct fastq URLs from ENA (fetched per SRP)
    ena = {}
    for srp in sorted({r.get("SRAStudy", "") for r in runinfo if r.get("SRAStudy")}):
        ena.update(fetch_ena_filereport(srp))

    runs = []
    for row in runinfo:
        srr = row["Run"]
        ena_entry = ena.get(srr, {})
        urls = ena_entry.get("fastq_urls", [])
        # Does ENA carry fastqs split into _1/_2 (and optional _3)?
        split_urls = [u for u in urls if re.search(r"_\d\.fastq\.gz$", u)]
        gsm = row.get("SampleName", "")
        if not gsm.startswith("GSM"):
            gsm = row.get("BioSample", "") or srr
        try:
            size_mb = int(float(row.get("size_MB") or 0))
        except ValueError:
            size_mb = 0
        runs.append(
            {
                "gsm": gsm,
                "gsm_title": gsm_titles.get(gsm, ""),
                "srr": srr,
                "size_mb": size_mb,
                "spots": row.get("spots", ""),
                "layout": row.get("LibraryLayout", ""),
                "library_strategy": row.get("LibraryStrategy", ""),
                "library_source": row.get("LibrarySource", ""),
                "single_cell": row.get("LibrarySource", "") == "TRANSCRIPTOMIC SINGLE CELL",
                "ena_urls": urls,
                "ena_bytes": ena_entry.get("fastq_bytes", []),
                "ena_paired": len(split_urls) >= 2,
            }
        )

    runs.sort(key=lambda r: (r["gsm"], r["srr"]))

    # Series info and per-GSM characteristics (family.soft, best-effort)
    characteristics = {}
    series_info = {"summary": "", "overall_design": ""}
    if gse_num:
        try:
            soft = fetch_geo_family_soft(f"GSE{gse_num}")
            characteristics = soft["samples"]
            series_info = soft["series"]
        except Exception:
            pass
    if not series_info["summary"]:
        series_info["summary"] = summary

    return {
        "accession": acc,
        "title": title,
        "taxon": taxon,
        "runs": runs,
        "characteristics": characteristics,
        "series_info": series_info,
    }


# =============================================================================
#  fastq read type classification (R1=barcode / R2=cDNA / I1,I2=index)
# =============================================================================

def _median_read_length(path, n_peek=400):
    opener = gzip.open if path.endswith(".gz") else open
    lengths = []
    with opener(path, "rt", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i >= n_peek * 4:
                break
            if i % 4 == 1:  # sequence line
                lengths.append(len(line.strip()))
    if not lengths:
        raise RuntimeError(f"Cannot read any reads (empty file?): {path}")
    return int(statistics.median(lengths))


def classify_read_files(paths, n_peek=400):
    """Classify files into R1/R2/I1/I2 by read length.

    10x Genomics conventions:
      - Index (I1/I2): 8-10bp -> <=12bp
      - Cell barcode + UMI (R1): 16bp (v1) / 26bp (v2) / 28bp (v3) -> 13-32bp
      - cDNA (R2): >32bp
    In SRA, barcode reads are treated as technical, so file order is unreliable.
    Do not trust names (_1/_2); classify by length instead.

    Returns {"R1": path, "R2": path, "I1": path|None, "I2": path|None,
             "lengths": {path: median_len}}
    """
    lengths = {p: _median_read_length(p, n_peek) for p in paths}
    index_files = sorted([p for p, l in lengths.items() if l <= 12], key=lambda p: lengths[p])
    barcode_files = sorted([p for p, l in lengths.items() if 12 < l <= 32], key=lambda p: lengths[p])
    cdna_files = sorted([p for p, l in lengths.items() if l > 32], key=lambda p: lengths[p])

    obs = ", ".join(f"{os.path.basename(p)}={l}bp" for p, l in sorted(lengths.items()))

    if len(barcode_files) == 1 and len(cdna_files) >= 1:
        # 10x style: one barcode read + cDNA (normally one file)
        if len(cdna_files) > 1:
            raise RuntimeError(f"Multiple cDNA read candidates; cannot classify: {obs}")
        r1, r2 = barcode_files[0], cdna_files[0]
    elif not barcode_files and len(cdna_files) == 2:
        # bulk paired-end: assign by _1/_2 file name order
        r1, r2 = sorted(cdna_files)
    else:
        raise RuntimeError(
            f"Cannot determine R1/R2 (observed read lengths: {obs}). "
            "The data may not be 10x."
        )

    return {
        "R1": r1,
        "R2": r2,
        "I1": index_files[0] if index_files else None,
        "I2": index_files[1] if len(index_files) > 1 else None,
        "lengths": lengths,
    }
