"""Light clean-up for user-supplied experiment files.

Real exports rarely arrive as tidy 0/1 columns. These helpers handle the most
common variations so the analysis can run without hand-editing the file.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

GROUP_NAME = re.compile(r"group|variant|version|arm|bucket|segment|treatment|experiment|cohort|test", re.I)
YES = {"yes", "y", "true", "t", "1", "1.0"}
NO = {"no", "n", "false", "f", "0", "0.0"}


def tidy_upload(df: pd.DataFrame) -> pd.DataFrame:
    """Make common yes/no encodings numeric: True/False, "yes"/"no", "Y"/"N" become 1/0."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(int)
        elif df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            vals = df[c].dropna().astype(str).str.strip().str.lower()
            if len(vals) and vals.isin(YES | NO).all() and vals.nunique() <= 2:
                df[c] = (df[c].astype(str).str.strip().str.lower()
                         .map(lambda v: 1.0 if v in YES else 0.0 if v in NO else np.nan))
    return df


def is_id_like(df: pd.DataFrame, c: str) -> bool:
    """A column that is (almost) unique per row and named like an identifier."""
    return df[c].nunique() >= 0.9 * len(df) and bool(re.search(r"id$|^id|_id|uuid|key", c, re.I))


def guess_group_col(df: pd.DataFrame) -> str:
    """A column with a handful of distinct values, preferably named like a group column."""
    cands = [c for c in df.columns if 2 <= df[c].nunique() <= 10 and not is_id_like(df, c)]
    named = [c for c in cands if GROUP_NAME.search(str(c))]
    non_binary = [c for c in cands if set(pd.unique(df[c].dropna())) - {0, 1, True, False}]
    return (named or non_binary or cands or list(df.columns))[0]
