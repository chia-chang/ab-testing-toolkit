"""Download the Hillstrom (MineThatData) email campaign dataset into data/hillstrom.csv.

64,000 customers of an online retailer were randomly sent a men's email, a
women's email, or no email, and their visits, conversions and spend were
tracked for two weeks. Mirror used by the scikit-uplift project.
"""

import gzip
from pathlib import Path
from urllib.request import urlopen

URL = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
DEST = Path(__file__).resolve().parents[1] / "data" / "hillstrom.csv"


def main() -> None:
    if DEST.exists():
        print(f"Already downloaded: {DEST}")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as resp:
        DEST.write_bytes(gzip.decompress(resp.read()))
    print(f"Saved {DEST}")


if __name__ == "__main__":
    main()
