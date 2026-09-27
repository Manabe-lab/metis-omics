"""Stable DataFrame bridge over rpy2 using TSV files (a replacement for PypeR 1.1.2).

rpy2's pandas2ri frequently fails on dtype / NaN / Categorical / rownames, so this
takes the naive but reliable route of going through TSV. rpy2 is still used for the
in-process R session; only DataFrame transfer goes via TSV, which avoids pandas2ri's
instability.

PypeR-compatible API:
    PypeR                       RBridge
    --------------------------  ------------------------------
    r.assign('df', df)          rb.assign_df(df, 'df')
    r.assign('grp', list_)      rb.assign_vector(list_, 'grp')
    r('library(edgeR); ...')    rb.run('library(edgeR); ...')
    df = r.get('df_out')        df = rb.get_df('df_out')
"""
from __future__ import annotations
import os
import tempfile
from typing import List, Union
import pandas as pd
import rpy2.robjects as ro


class RBridge:
    """File-mediated bridge between pandas and the rpy2 in-process R session.

    Parameters
    ----------
    temp_dir : str | None
        Directory for intermediate TSV files. If None, a system temp dir is
        created and reused for the lifetime of this RBridge instance.
    """

    def __init__(self, temp_dir: Union[str, None] = None):
        self.temp_dir = (
            temp_dir if temp_dir is not None
            else tempfile.mkdtemp(prefix="rbridge_")
        )
        os.makedirs(self.temp_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # DataFrame in
    # ------------------------------------------------------------------
    def assign_df(self, df: pd.DataFrame, r_varname: str) -> None:
        """Send a pandas DataFrame to R as a data.frame (row.names preserved).

        - na_rep='NA' so NaN round-trips as R NA
        - check.names=FALSE so R does not mangle column names (e.g. '1.5'→'X1.5')
        - stringsAsFactors=FALSE for predictable typing (R 4.x default already)
        """
        p = os.path.join(self.temp_dir, f"_{r_varname}__in.tsv")
        df.to_csv(p, sep="\t", na_rep="NA")
        ro.r(
            f"{r_varname} <- read.table('{p}', sep='\\t', header=TRUE, "
            f"row.names=1, check.names=FALSE, na.strings='NA', "
            f"stringsAsFactors=FALSE, comment.char='', quote='')"
        )

    # ------------------------------------------------------------------
    # Vector in
    # ------------------------------------------------------------------
    def assign_vector(self, lst: List, r_varname: str) -> None:
        """Send a Python list/tuple to R as a vector (rpy2 native; no TSV).

        Type is picked from the elements: str -> StrVector, int -> IntVector,
        otherwise -> FloatVector. Mixed-type lists get coerced via FloatVector
        (NaN-friendly).
        """
        if all(isinstance(x, str) for x in lst):
            ro.r.assign(r_varname, ro.StrVector(lst))
        elif all(isinstance(x, (int, bool)) and not isinstance(x, bool)
                 for x in lst):
            ro.r.assign(r_varname, ro.IntVector(lst))
        else:
            ro.r.assign(r_varname, ro.FloatVector(lst))

    # ------------------------------------------------------------------
    # DataFrame out
    # ------------------------------------------------------------------
    def get_df(self, r_varname: str) -> pd.DataFrame:
        """Read an R data.frame back as pandas DataFrame (row.names preserved)."""
        p = os.path.join(self.temp_dir, f"_{r_varname}__out.tsv")
        ro.r(
            f"write.table({r_varname}, '{p}', sep='\\t', quote=FALSE, "
            f"col.names=NA, na='NA')"
        )
        return pd.read_csv(p, sep="\t", index_col=0)

    # ------------------------------------------------------------------
    # Raw R command pass-through (= PypeR's r(...))
    # ------------------------------------------------------------------
    def run(self, r_code: str):
        return ro.r(r_code)

    __call__ = run   # so rb('library(edgeR)') works like PypeR's r('...')
