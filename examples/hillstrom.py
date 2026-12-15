"""Demo: did sending an email work? (Hillstrom email campaign)

Compares customers who got the men's merchandise email against customers who
got no email, using what we knew about each customer *before* the campaign
(recency, past spend, channel, ...) as CUPED covariates.

    python scripts/fetch_hillstrom.py
    python examples/hillstrom.py
"""

from pathlib import Path

import pandas as pd

from abkit import analyze

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "hillstrom.csv")
    df = df[df["segment"].isin(["No E-Mail", "Mens E-Mail"])]

    result = analyze(
        df,
        group_col="segment",
        control="No E-Mail",
        treatment="Mens E-Mail",
        metrics={"visit": "binary", "conversion": "binary", "spend": "continuous"},
        primary="conversion",
        covariates=["recency", "history", "mens", "womens", "newbie", "channel", "zip_code"],
    )

    report = result.to_markdown()
    out = ROOT / "docs" / "hillstrom_report.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
