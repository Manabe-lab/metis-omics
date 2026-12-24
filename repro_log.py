"""Reproducibility records for metis apps.

Two outputs are built from one recording of a run:

* a run record (``run_record.json`` + ``sessionInfo.txt``): inputs with
  SHA-256, every parameter, software versions, and the metis source revision.
* a Jupyter notebook (R kernel) and a plain ``.R`` script holding the R code
  that was actually sent to R, in order, so the analysis can be rerun without
  metis.

The notebook is not written from a template. ``ReproRecorder.r()`` runs the
code and stores the same string, so the notebook cannot drift from the app.

Usage in an app::

    rec = ReproRecorder("DE_rpy2", app_file=__file__, path_roots=[temp_dir],
                        r_packages=["DESeq2", "edgeR", "limma"])
    rec.set_params(threshold=0.05, ...)
    rec.add_input("count matrix", count_matrix_path, bundle=True)
    rec.r('dds <- DESeq(dds)', title="DESeq2: fit")
    rec.write_bundle(zipf, prefix="reproducibility/")
"""
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import textwrap
import time
from importlib import metadata

import nbformat
from nbformat import v4 as nbf


class _LazyRO:
    """rpy2.robjects, imported on first use (importing it starts R, which
    Python-only apps that only write a run record should not do)."""
    def __getattr__(self, name):
        import rpy2.robjects as _ro
        return getattr(_ro, name)


ro = _LazyRO()


def _r_started():
    return "rpy2.robjects" in sys.modules

SCHEMA = "metis-run-record/0.1"
_METIS_ROOT = os.path.dirname(os.path.abspath(__file__))


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _git(*args):
    try:
        out = subprocess.run(["git", "-C", _METIS_ROOT, *args], capture_output=True,
                             text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _r_scalar(code):
    if not _r_started():
        return None
    try:
        return str(ro.r(code)[0])
    except Exception:
        return None


class ReproRecorder:
    def __init__(self, app_name, app_file=None, path_roots=(), r_packages=(),
                 python_packages=("rpy2", "pandas", "numpy", "streamlit"), title=None):
        self.app_name = app_name
        self.title = title or app_name
        self.app_file = os.path.abspath(app_file) if app_file else None
        # Run-specific directories; removed from paths in the recorded code so
        # that the notebook runs in the folder the bundle was extracted to.
        self.path_roots = [str(p).rstrip("/") + "/" for p in path_roots]
        self.r_packages = list(r_packages)          # attached at app start
        self.r_packages_versions_only = []          # loaded inside recorded code
        self.python_packages = list(python_packages)
        self.started_at = _now()
        self.finished_at = None
        self.params = {}
        self.inputs = []
        self.outputs = []
        self.steps = []
        self.notes = []
        self._bundle_files = []   # (arcname, path)
        self._setup_extra = []    # generated setup lines (e.g. source("functions.R"))
        self._assigned = set()    # R variable names recorded by assign()/snapshot()

    # ---- recording -------------------------------------------------------
    def set_params(self, **params):
        self.params.update(params)

    def note(self, text):
        """Free text shown in the notebook header (things done outside R)."""
        self.notes.append(text)

    def use_r_package(self, name):
        """Record the version of a package that the recorded code loads itself."""
        if name not in self.r_packages + self.r_packages_versions_only:
            self.r_packages_versions_only.append(name)

    def add_input(self, name, path=None, data=None, file_name=None, bundle=False, **extra):
        """Register an input. Give ``path`` for a file on disk, or ``data``
        (bytes) + ``file_name`` for an upload. ``bundle=True`` copies the file
        into the bundle so that the notebook can read it."""
        if path is not None:
            entry = {"name": name, "file": os.path.basename(path),
                     "sha256": _sha256_file(path), "bytes": os.path.getsize(path)}
            if bundle:
                self._bundle_files.append((os.path.basename(path), path))
        else:
            entry = {"name": name, "file": file_name,
                     "sha256": _sha256_bytes(data), "bytes": len(data)}
        entry["bundled"] = bool(bundle and path is not None)
        entry.update(extra)
        self.inputs.append(entry)

    def add_output(self, name, path):
        self.outputs.append({"name": name, "file": os.path.basename(path),
                             "sha256": _sha256_file(path), "bytes": os.path.getsize(path)})

    def add_file(self, arcname, path):
        """Copy a file into the bundle without listing it as an input (e.g. an R
        function file that the notebook sources)."""
        self._bundle_files.append((arcname, path))

    def add_setup(self, code):
        """Add a line to the generated setup cell of the notebook / script."""
        self._setup_extra.append(code)

    # ---- values passed from Python to R ----------------------------------
    def _deparse(self, name):
        """R code for the current value of a global variable. Uses the short
        form (15 significant digits) when it parses back to the identical
        value, otherwise 17 digits."""
        return str(ro.r("""function(n) {
            x <- get(n, envir = globalenv())
            ctl <- c("keepNA", "keepInteger", "niceNames")
            d <- paste(deparse(x, control = ctl), collapse = "\n")
            same <- tryCatch(identical(eval(parse(text = d)), x), error = function(e) FALSE)
            if (!same) d <- paste(deparse(x, control = c(ctl, "digits17")), collapse = "\n")
            d
        }""")(name)[0])

    @staticmethod
    def _lhs(name):
        import re
        return name if re.fullmatch(r"[A-Za-z.][A-Za-z0-9._]*", name) else f"`{name}`"

    def _add_assign_code(self, code, title):
        """Consecutive assignments are kept in one step (one notebook cell)."""
        if self.steps and self.steps[-1].get("kind") == "assign" and self.steps[-1]["title"] == title:
            self.steps[-1]["code"] += "\n" + code
        else:
            self.steps.append({"n": len(self.steps) + 1, "title": title, "language": "R",
                               "kind": "assign", "code": code, "status": "ok",
                               "seconds": 0, "stdout": "", "stderr": ""})

    def assign(self, name, value, record_code=None, title="Settings passed to R"):
        """ro.r.assign(name, value), recorded as R code ``name <- <value>``.
        The recorded value is deparsed from R after the assignment, so it is
        what R actually received. ``record_code`` replaces the recorded line
        (used for run-specific paths)."""
        ro.r.assign(name, value)
        code = record_code or f"{self._lhs(name)} <- {self._deparse(name)}"
        self._add_assign_code(self._portable(code), title)
        self._assigned.add(name)

    def snapshot(self, names, title="Other R settings in effect"):
        """Record the current value of R global variables that the analysis
        functions read but that this run did not assign (set earlier in the
        session). Only existing, non-function, short atomic values or NULL are
        recorded; nothing is executed."""
        check = ro.r('function(n) { if (!exists(n, envir = globalenv(), inherits = FALSE)) return(FALSE); '
                     'x <- get(n, envir = globalenv()); '
                     'is.null(x) || (is.atomic(x) && length(x) <= 200) }')
        for name in names:
            if name in self._assigned:
                continue
            try:
                if bool(check(name)[0]):
                    self._add_assign_code(self._portable(f"{self._lhs(name)} <- {self._deparse(name)}"), title)
                    self._assigned.add(name)
            except Exception:
                pass

    def assign_df(self, df, name, file_name, input_name=None, title=None):
        """Send a DataFrame to R through a TSV file (same reading code as
        pages/_r_bridge.RBridge.assign_df). The TSV is bundled and the
        read.table() call is recorded, so the notebook reads the same table."""
        path = os.path.join(self.path_roots[0], file_name)
        df.to_csv(path, sep="\t", na_rep="NA")
        self.add_input(input_name or name, path, bundle=True,
                       rows=int(df.shape[0]), columns=int(df.shape[1]))
        return self.r(f"{name} <- read.table('{path}', sep='\\t', header=TRUE, "
                      f"row.names=1, check.names=FALSE, na.strings='NA', "
                      f"stringsAsFactors=FALSE, comment.char='', quote='')",
                      title=title or f"Read {file_name}")

    def _portable(self, code):
        code = textwrap.dedent(code).strip("\n")
        for root in self.path_roots:
            code = code.replace(root, "")
            bare = root.rstrip("/")   # the directory itself, as a quoted string
            code = code.replace(f'"{bare}"', '"."').replace(f"'{bare}'", "'.'")
        return "\n".join(line.rstrip() for line in code.split("\n"))

    def r(self, code, title=None):
        """Run R code through rpy2 and record it. Returns what ro.r returns."""
        from rpy2.rinterface_lib import callbacks as _r_callbacks
        captured = []
        orig_print = _r_callbacks.consolewrite_print
        orig_warn = _r_callbacks.consolewrite_warnerror

        def _print(s):
            captured.append(("stdout", s))
            orig_print(s)

        def _warn(s):
            captured.append(("stderr", s))
            orig_warn(s)

        if title is None:
            first = textwrap.dedent(code).strip().split("\n")[0]
            title = first if len(first) <= 70 else f"Step {len(self.steps) + 1}"
        step = {"n": len(self.steps) + 1, "title": title,
                "language": "R", "code": self._portable(code), "status": "error"}
        self.steps.append(step)
        t0 = time.time()
        _r_callbacks.consolewrite_print = _print
        _r_callbacks.consolewrite_warnerror = _warn
        try:
            res = ro.r(code)
            step["status"] = "ok"
            return res
        finally:
            _r_callbacks.consolewrite_print = orig_print
            _r_callbacks.consolewrite_warnerror = orig_warn
            step["seconds"] = round(time.time() - t0, 2)
            step["stdout"] = "".join(s for k, s in captured if k == "stdout")
            step["stderr"] = "".join(s for k, s in captured if k == "stderr")

    # ---- environment -----------------------------------------------------
    def _source_info(self):
        files = [os.path.abspath(__file__)]
        if self.app_file:
            files.insert(0, self.app_file)
        rel = [os.path.relpath(f, _METIS_ROOT) for f in files]
        info = {"git_commit": _git("rev-parse", "HEAD"),
                "source_sha256": {r: _sha256_file(f) for r, f in zip(rel, files)}}
        if info["git_commit"]:
            dirty = _git("status", "--porcelain", "--", *rel)
            info["uncommitted_changes_in_source"] = bool(dirty)
        return info

    def _environment(self):
        py_pkgs = {}
        for p in self.python_packages:
            try:
                py_pkgs[p] = metadata.version(p)
            except Exception:
                py_pkgs[p] = None
        r_pkgs = {p: _r_scalar(f'as.character(packageVersion("{p}"))')
                  for p in self.r_packages + self.r_packages_versions_only} if _r_started() else {}
        return {"platform": platform.platform(),
                "python": sys.version.split()[0],
                "python_packages": py_pkgs,
                "R": _r_scalar("R.version.string"),
                "r_packages": r_pkgs}

    def session_info(self):
        return _r_scalar('paste(capture.output(print(sessionInfo())), collapse="\\n")') or ""

    # ---- outputs ---------------------------------------------------------
    def run_record(self):
        self.finished_at = self.finished_at or _now()
        return {"schema": SCHEMA,
                "app": self.app_name,
                "title": self.title,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "metis": self._source_info(),
                "environment": self._environment(),
                "parameters": self.params,
                "inputs": self.inputs,
                "outputs": self.outputs,
                "notes": self.notes,
                "steps": self.steps}

    def _setup_code(self):
        return "\n".join([f"library({p})" for p in self.r_packages] + self._setup_extra)

    def to_notebook(self, record=None, session_info=None):
        record = record or self.run_record()
        session_info = self.session_info() if session_info is None else session_info
        env, src = record["environment"], record["metis"]
        cells = []

        head = [f"# {self.title}", "",
                f"Analysis run with metis (`{self.app_name}`) on {record['started_at']}.", "",
                "The code cells below are the R code that metis sent to R during that run, "
                "in the order it was executed. Cell outputs are the R console output of "
                "that run. To rerun, open this notebook with an R kernel in the folder "
                "that contains the bundled input files and run all cells.", "",
                f"- metis revision: `{src.get('git_commit') or 'not a git checkout'}`"
                + (" (with uncommitted changes in the app source)"
                   if src.get("uncommitted_changes_in_source") else ""),
                f"- {env['R']}; "
                + ", ".join(f"{k} {v}" for k, v in env["r_packages"].items()),
                "- Full details: `run_record.json`, `sessionInfo.txt`"]
        cells.append(nbf.new_markdown_cell("\n".join(head)))

        if record["inputs"]:
            rows = ["## Inputs", "", "| Input | File | Bundled | SHA-256 |", "|---|---|---|---|"]
            for i in record["inputs"]:
                rows.append(f"| {i['name']} | `{i['file']}` | {'yes' if i['bundled'] else 'no'} "
                            f"| `{i['sha256']}` |")
            cells.append(nbf.new_markdown_cell("\n".join(rows)))

        if record["parameters"]:
            rows = ["## Parameters", "", "| Parameter | Value |", "|---|---|"]
            for k, v in record["parameters"].items():
                val = json.dumps(v, ensure_ascii=False).replace("|", "\\|")
                rows.append(f"| {k} | `{val}` |")
            cells.append(nbf.new_markdown_cell("\n".join(rows)))

        if record["notes"]:
            cells.append(nbf.new_markdown_cell(
                "## Notes\n\n" + "\n".join(f"- {n}" for n in record["notes"])))

        count = 0
        if self._setup_code():
            count += 1
            cells.append(nbf.new_markdown_cell(
                "## Setup\n\nWhat metis does when the app starts: attach packages, "
                "load its R functions (this cell is generated, not recorded)."))
            cells.append(nbf.new_code_cell(self._setup_code(), execution_count=count))

        cells.append(nbf.new_markdown_cell("## Analysis"))
        for s in record["steps"]:
            count += 1
            label = f"### {s['n']}. {s['title']}"
            if s["status"] != "ok":
                label += "\n\n**This step failed in the recorded run.**"
            cells.append(nbf.new_markdown_cell(label))
            outs = []
            for stream, key in (("stdout", "stdout"), ("stderr", "stderr")):
                if s.get(key):
                    outs.append(nbf.new_output("stream", name=stream, text=s[key]))
            cells.append(nbf.new_code_cell(s["code"], execution_count=count, outputs=outs))

        count += 1
        cells.append(nbf.new_markdown_cell("## Session information"))
        cells.append(nbf.new_code_cell(
            "sessionInfo()", execution_count=count,
            outputs=[nbf.new_output("stream", name="stdout", text=session_info + "\n")]))

        nb = nbf.new_notebook(cells=cells, metadata={
            "kernelspec": {"name": "ir", "display_name": "R", "language": "R"},
            "language_info": {"name": "R", "file_extension": ".r", "mimetype": "text/x-r-source"}})
        nbformat.validate(nb)
        return nb

    def to_r_script(self, record=None):
        record = record or self.run_record()
        lines = [f"# {self.title}",
                 f"# R code recorded from a metis ({self.app_name}) run on {record['started_at']}",
                 f"# metis revision: {record['metis'].get('git_commit') or 'not a git checkout'}",
                 "# Run in the folder that contains the bundled input files.", ""]
        if self._setup_code():
            lines += [self._setup_code(), ""]
        for s in record["steps"]:
            lines += [f"# ---- {s['n']}. {s['title']} ----", s["code"], ""]
        lines += ["sessionInfo()", ""]
        return "\n".join(lines)

    def write_bundle(self, zipf, prefix="reproducibility/"):
        """Write record, notebook, script and bundled inputs into an open ZipFile."""
        record = self.run_record()
        session_info = self.session_info()
        base = f"{self.app_name}_analysis"
        zipf.writestr(prefix + "run_record.json",
                      json.dumps(record, indent=2, ensure_ascii=False, default=str))
        zipf.writestr(prefix + "sessionInfo.txt", session_info + "\n")
        if self.steps:
            zipf.writestr(prefix + base + ".ipynb",
                          nbformat.writes(self.to_notebook(record, session_info)))
            zipf.writestr(prefix + base + ".R", self.to_r_script(record))
        for arcname, path in self._bundle_files:
            zipf.write(path, prefix + arcname)
        return record

    def write_dir(self, out_dir):
        """Same content as write_bundle, written as files into a directory
        (for apps that zip a result directory)."""
        import shutil
        os.makedirs(out_dir, exist_ok=True)
        record = self.run_record()
        session_info = self.session_info()
        base = f"{self.app_name}_analysis"
        with open(os.path.join(out_dir, "run_record.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, default=str)
        with open(os.path.join(out_dir, "sessionInfo.txt"), "w", encoding="utf-8") as f:
            f.write(session_info + "\n")
        if self.steps:
            with open(os.path.join(out_dir, base + ".ipynb"), "w", encoding="utf-8") as f:
                f.write(nbformat.writes(self.to_notebook(record, session_info)))
            with open(os.path.join(out_dir, base + ".R"), "w", encoding="utf-8") as f:
                f.write(self.to_r_script(record))
        for arcname, path in self._bundle_files:
            dst = os.path.join(out_dir, arcname)
            if os.path.abspath(path) != os.path.abspath(dst):
                shutil.copyfile(path, dst)
        return record

    def bundle_dir_files(self, directory, extensions=(".tsv", ".csv", ".txt"), max_bytes=500 * 1024 ** 2):
        """Bundle the files directly in ``directory`` (not its subfolders) that
        the recorded R code may read (tables written by the app before R runs).
        Files already bundled and RBridge transfer files are skipped."""
        have = {a for a, _ in self._bundle_files}
        for fn in sorted(os.listdir(directory)):
            p = os.path.join(directory, fn)
            if (os.path.isfile(p) and fn.lower().endswith(extensions) and fn not in have
                    and not fn.endswith(("__in.tsv", "__out.tsv")) and os.path.getsize(p) <= max_bytes):
                self.add_input(f"file read by the R code ({fn})", p, bundle=True)

    def add_outputs_in(self, directory, exclude=("reproducibility",)):
        """Register every file under ``directory`` as an output (name = relative path)."""
        for root, dirs, files in os.walk(directory):
            dirs[:] = sorted(d for d in dirs if d not in exclude)
            for fn in sorted(files):
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, directory)
                self.outputs.append({"name": rel, "file": rel, "sha256": _sha256_file(p),
                                     "bytes": os.path.getsize(p)})


def collect_params(g, exclude=(), max_str=300, max_list=500):
    """All simple-valued variables of an app script at run time (bool, number,
    short string, short list of those), for apps with too many settings to
    list by hand. ``g`` is the script's globals(). Private names (leading
    underscore), one-letter names, ALL-CAPS constants, modules, functions and
    data objects are skipped. This is complete rather than tidy: it also contains helper
    variables of the script."""
    def simple(v):
        if isinstance(v, (bool, int, float)) or v is None:
            return True
        if isinstance(v, str):
            return len(v) <= max_str
        return type(v).__module__ == "numpy" and getattr(v, "shape", None) == ()

    def plain(v):
        return v.item() if type(v).__module__ == "numpy" else v

    out = {}
    for k, v in g.items():
        if k.startswith("_") or len(k) < 2 or k in exclude or v is None or k.isupper():
            continue
        if simple(v):
            out[k] = plain(v)
        elif isinstance(v, (list, tuple)) and len(v) <= max_list and all(simple(x) for x in v):
            out[k] = [plain(x) for x in v]
    return dict(sorted(out.items()))


def run_record_button(rec, label="Download run record (parameters)", key=None, help=None):
    """Download button for the run record of an app that does not zip its results.

    The record (JSON) holds the parameters, input/output SHA-256, software
    versions and the metis revision, so a separately downloaded result file
    can be matched to it by its hash. The button does not rerun the page
    (on_click="ignore"); give the result download buttons of the same app
    on_click="ignore" as well so that both can be used in any order.
    """
    import streamlit as st
    record = rec.run_record()
    stamp = record["started_at"][:19].replace(":", "").replace("-", "")
    return st.download_button(
        label, data=json.dumps(record, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
        file_name=f"{rec.app_name}_{stamp}_run_record.json", mime="application/json",
        on_click="ignore", key=key,
        help=help or "A record of this analysis: settings, hashes of input/output files, and versions (JSON). "
                     "Clicking does not rerun the page.")


def start_record(app_name, app_file, g=None, params=None, inputs=(), python_packages=(),
                 r_packages=(), title=None, note=None, exclude=()):
    """Recorder for an app that is recorded by settings and file hashes only
    (no R code is captured). Call it when the analysis starts and keep the
    result in st.session_state.

    g: the script's globals() -> every simple-valued variable is recorded
       (see collect_params); params: explicit settings, which take precedence.
    inputs: [(name, source), ...] or [(name, source, extra_dict), ...] where
       source is a path, bytes, or an uploaded file (has getvalue() and name).
    """
    rec = ReproRecorder(app_name, app_file=app_file, title=title,
                        python_packages=tuple(python_packages) + ("pandas", "numpy", "streamlit"))
    for p in r_packages:
        rec.use_r_package(p)
    if g is not None:
        rec.set_params(**collect_params(g, exclude=exclude))
    if params:
        rec.set_params(**params)
    for item in inputs:
        name, src = item[0], item[1]
        extra = dict(item[2]) if len(item) > 2 and item[2] else {}
        try:
            if isinstance(src, (bytes, bytearray)):
                rec.add_input(name, data=bytes(src), file_name=extra.pop("file_name", None), **extra)
            elif hasattr(src, "getvalue"):
                rec.add_input(name, data=src.getvalue(), file_name=getattr(src, "name", None), **extra)
            elif src is not None and os.path.isfile(str(src)):
                rec.add_input(name, path=str(src), **extra)
            else:
                rec.inputs.append({"name": name, "file": None if src is None else str(src),
                                   "sha256": None, **extra})
        except Exception as e:   # a record must never stop the analysis
            rec.inputs.append({"name": name, "file": str(getattr(src, "name", src))[:300],
                               "sha256": None, "error": str(e)[:200], **extra})
    if g is not None:
        rec.note("Parameters lists every simple-valued variable of the app script at run time "
                 "(UI settings and helper variables).")
    if note:
        rec.note(note)
    return rec


def adata_summary(adata):
    """Small description of an AnnData for the 'inputs' part of a record."""
    try:
        return {"n_obs": int(adata.n_obs), "n_vars": int(adata.n_vars),
                "layers": sorted(map(str, adata.layers.keys())),
                "obsm": sorted(map(str, adata.obsm.keys()))}
    except Exception:
        return {}
