"""Demo datasets: two public experiments and one simulation.

Public datasets are downloaded on first use and cached under ``./data`` (or
``$ABKIT_DATA_DIR``, or a directory you pass), so the repository itself stays free of third-party data.
"""

from __future__ import annotations

import gzip
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd


def _default_dir() -> Path:
    return Path(os.environ.get("ABKIT_DATA_DIR", Path.cwd() / "data"))


COOKIE_CATS_URL = (
    "https://raw.githubusercontent.com/ryanschaub/"
    "Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv"
)
HILLSTROM_URL = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"


def _fetch(url: str, dest: Path, gzipped: bool = False) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as resp:
            raw = resp.read()
        dest.write_bytes(gzip.decompress(raw) if gzipped else raw)
    return dest


def load_cookie_cats(data_dir: Path | str | None = None) -> pd.DataFrame:
    """Cookie Cats mobile game: first gate at level 30 (control) vs level 40.

    90,189 players. Columns: userid, version, sum_gamerounds, retention_1, retention_7.
    """
    return pd.read_csv(_fetch(COOKIE_CATS_URL, Path(data_dir or _default_dir()) / "cookie_cats.csv"))


def load_hillstrom(data_dir: Path | str | None = None) -> pd.DataFrame:
    """Hillstrom / MineThatData email campaign: men's email, women's email, or none.

    64,000 customers. Outcomes: visit, conversion, spend. Pre-campaign columns:
    recency, history, mens, womens, newbie, channel, zip_code.
    """
    return pd.read_csv(_fetch(HILLSTROM_URL, Path(data_dir or _default_dir()) / "hillstrom.csv", gzipped=True))


def simulate_shop(
    n_per_group: int = 10_000,
    true_lift: float = 0.02,
    seed: int | None = 2026,
) -> pd.DataFrame:
    """Simulated online shop where pre-experiment spend predicts in-experiment spend.

    Each customer has a stable spending habit; ``pre_spend`` (the month before
    the test) and ``spend`` (during it) are both noisy views of that habit. The
    treatment multiplies spend by ``1 + true_lift``. This is synthetic data,
    built to show what CUPED does when the covariate is informative.
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    group = np.repeat(["control", "treatment"], n_per_group)
    habit = rng.lognormal(mean=3.0, sigma=0.6, size=n)
    pre_spend = habit * rng.lognormal(0, 0.3, n)
    spend = habit * rng.lognormal(0, 0.3, n)
    spend = spend * np.where(group == "treatment", 1 + true_lift, 1.0)
    return pd.DataFrame({"group": group, "pre_spend": pre_spend, "spend": spend})


def simulate_pricing(n_per_group: int = 8_000, seed: int | None = 2249) -> pd.DataFrame:
    """Simulated A/B/n test of a pricing page: one control and two new versions.

    True subscription rates: control 5.0%, "annual_first" 6.0% (a real +20%
    lift), "social_proof" 5.2% (a small lift the test isn't sized to detect).
    About 90% of subscribers are still subscribed after 30 days in every
    version (``kept_30d``, a guardrail). Synthetic data, built to show
    how comparing several versions changes the bar for calling a winner.
    """
    rng = np.random.default_rng(seed)
    arms = {"current": 0.050, "annual_first": 0.060, "social_proof": 0.052}
    frames = []
    for name, rate in arms.items():
        frames.append(pd.DataFrame({
            "version": name,
            "subscribed": (rng.random(n_per_group) < rate).astype(int),
            "kept_30d": (rng.random(n_per_group) < 0.90).astype(int),
            "pages_viewed": rng.poisson(4.0, n_per_group),
        }))
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
