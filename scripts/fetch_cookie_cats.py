"""Download the Cookie Cats A/B test dataset into data/cookie_cats.csv.

The dataset (90,189 players of the mobile game Cookie Cats) was published by
Tactile Entertainment / DataCamp and is widely mirrored. We fetch it rather
than committing it to the repo.
"""

from pathlib import Path
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/ryanschaub/"
    "Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv"
)
DEST = Path(__file__).resolve().parents[1] / "data" / "cookie_cats.csv"


def main() -> None:
    if DEST.exists():
        print(f"Already downloaded: {DEST}")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as resp:
        DEST.write_bytes(resp.read())
    print(f"Saved {DEST}")


if __name__ == "__main__":
    main()
