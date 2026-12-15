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


COUNT_NAME = re.compile(r"user|visitor|session|people|participant|sample|exposure|traffic|^n$|count|impression", re.I)


def looks_aggregated(df: pd.DataFrame, group_col: str) -> bool:
    """Guess whether rows are totals (e.g. one row per day per version) rather than users.

    Signs: few rows per group, and a whole-number column named like a head count
    whose values are mostly above 1.
    """
    if df[group_col].value_counts().max() > 1_000:
        return False
    for c in df.columns:
        if c == group_col or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if COUNT_NAME.search(str(c)) and (df[c] > 1).mean() > 0.8:
            return True
    return False


def guess_count_col(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> str | None:
    """The column most likely to hold the number of people in each row."""
    num = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    named = [c for c in num if COUNT_NAME.search(str(c))]
    if named:
        return named[0]
    return max(num, key=lambda c: df[c].sum(), default=None)


def sum_totals(df: pd.DataFrame, group_col: str, count_col: str, conversion_cols: list[str]) -> pd.DataFrame:
    """Add up rows of totals per group: one row per group with people and conversions."""
    out = df.groupby(df[group_col].astype(str))[[count_col, *conversion_cols]].sum()
    bad = [c for c in conversion_cols if (out[c] > out[count_col]).any()]
    if bad:
        raise ValueError(f"{', '.join(bad)} is larger than {count_col} for some version; "
                         "conversions can't exceed the number of people.")
    return out


def expand_totals(totals: pd.DataFrame, count_col: str, conversion_cols: list[str],
                  group_col: str = "version") -> pd.DataFrame:
    """Turn per-group totals into one 0/1 row per person.

    For yes/no outcomes this loses nothing: the z-test, the SRM check and the
    Beta posterior depend only on the totals. Each outcome column is expanded
    independently, so don't use the result to study how outcomes relate to
    each other.
    """
    frames = []
    for g, row in totals.iterrows():
        n = int(row[count_col])
        cols = {group_col: np.repeat(str(g), n)}
        for c in conversion_cols:
            k = int(row[c])
            cols[c] = np.r_[np.ones(k), np.zeros(n - k)]
        frames.append(pd.DataFrame(cols))
    return pd.concat(frames, ignore_index=True)
