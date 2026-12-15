"""Demo: analyse the Cookie Cats A/B test with abkit.

Cookie Cats is a puzzle game. Players hit a "gate" where they must wait or pay
to keep playing. The experiment moved the first gate from level 30 (control,
``gate_30``) to level 40 (treatment, ``gate_40``) and asked: does that change
whether players come back?

Run from the repo root:

    python examples/cookie_cats.py   # downloads the data on first run
"""

from pathlib import Path

from abkit import analyze
from abkit.datasets import load_cookie_cats

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = load_cookie_cats(ROOT / "data")

    result = analyze(
        df,
        group_col="version",
        control="gate_30",
        treatment="gate_40",
        metrics={
            "retention_7": "binary",      # came back 7 days after install
            "retention_1": "binary",      # came back 1 day after install
            "sum_gamerounds": "continuous",  # rounds played in first 14 days
        },
        primary="retention_7",
        guardrails=["retention_1"],
    )

    report = result.to_markdown()
    out = ROOT / "docs" / "cookie_cats_report.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
