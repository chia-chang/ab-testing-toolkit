"""Turn an :class:`ExperimentResult` into a plain-language Markdown report.

The audience is a product manager, not a statistician: lead with the decision,
say what the numbers mean in everyday words, and keep the statistical detail
in a table underneath for anyone who wants to check it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .inference import MetricResult

if TYPE_CHECKING:
    from .experiment import ExperimentResult

_HEADLINES = {
    "ship": "✅ Ship it: the treatment wins on the primary metric.",
    "dont_ship": "❌ Don't ship: the treatment makes things worse.",
    "no_clear_winner": "➖ No clear winner: the data can't tell the two versions apart yet.",
    "investigate": "⚠️ Investigate first: the traffic split is broken, so the results can't be trusted.",
}


def _is_rate(r: MetricResult) -> bool:
    return r.method.startswith("Two-proportion")


def _fmt_value(r: MetricResult, x: float) -> str:
    return f"{x:.2%}" if _is_rate(r) else f"{x:,.3g}"


def _fmt_diff(r: MetricResult, x: float) -> str:
    if _is_rate(r):
        return f"{x * 100:+.2f} pp"
    return f"{x:+,.3g}"


def _fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def _explain_metric(r: MetricResult) -> str:
    """One or two sentences a non-statistician can act on."""
    direction = "higher" if r.diff > 0 else "lower"
    lift = abs(r.relative_lift)
    lo, hi = r.relative_ci
    ci_text = f"between {lo:+.1%} and {hi:+.1%}"

    if r.is_significant:
        return (
            f"**{r.metric}** is {lift:.1%} {direction} in the treatment "
            f"({_fmt_value(r, r.control_mean)} → {_fmt_value(r, r.treatment_mean)}). "
            f"A gap this large would rarely happen by chance (p = {_fmt_p(r.p_value)}); "
            f"the true effect is plausibly {ci_text}."
        )
    return (
        f"**{r.metric}** moved {lift:.1%} {direction} "
        f"({_fmt_value(r, r.control_mean)} → {_fmt_value(r, r.treatment_mean)}), "
        f"but that is within normal noise (p = {_fmt_p(r.p_value)}). "
        f"The true effect could be anywhere {ci_text}, including zero."
    )


def _srm_section(res: "ExperimentResult") -> list[str]:
    s = res.srm
    lines = ["## 1. Is the traffic split healthy? (SRM check)", ""]
    split = ", ".join(
        f"{g}: {n:,} users ({r:.2%}, expected {e:.0%})"
        for g, n, r, e in zip(s.groups, s.observed, s.observed_ratios, s.expected_ratios)
    )
    lines.append(f"Observed split: {split}.")
    lines.append("")
    if s.status == "mismatch":
        lines.append(
            f"**Sample ratio mismatch detected** (p = {_fmt_p(s.p_value)}). "
            "A split this lopsided almost never happens by chance, which usually means "
            "users were assigned or logged incorrectly (e.g. a bug that drops some users "
            "from one group). Fix the cause before reading any metric below."
        )
    elif s.status == "warning":
        lines.append(
            f"**Borderline.** The split is a little more uneven than chance usually produces "
            f"(p = {_fmt_p(s.p_value)}), but not past the strict alarm threshold "
            f"(p < {s.alpha}). Results below are reported as normal, but it is worth "
            "checking how users were assigned and logged."
        )
    else:
        lines.append(
            f"Healthy (p = {_fmt_p(s.p_value)}). The split is consistent with the design, "
            "so the comparison below is fair."
        )
    return lines


def _table(results: list[MetricResult]) -> list[str]:
    lines = [
        "| Metric | Method | Control | Treatment | Difference | Relative lift | 95% CI (diff) | p-value |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.metric} | {r.method} | {_fmt_value(r, r.control_mean)} | "
            f"{_fmt_value(r, r.treatment_mean)} | {_fmt_diff(r, r.diff)} | "
            f"{r.relative_lift:+.2%} | [{_fmt_diff(r, r.ci_low)}, {_fmt_diff(r, r.ci_high)}] | "
            f"{_fmt_p(r.p_value)} |"
        )
    return lines


def render_markdown(res: "ExperimentResult", title: str | None = None) -> str:
    lines: list[str] = [
        f"# {title or 'Experiment report'}: {res.treatment} vs {res.control}",
        "",
        f"> **Decision: {_HEADLINES[res.decision]}**",
        "",
    ]

    lines += _srm_section(res)
    lines += ["", "## 2. What happened to each metric?", ""]

    ordered = list(res.metrics)
    if res.primary:
        ordered.remove(res.primary)
        ordered.insert(0, res.primary)
    for name in ordered:
        r = res.metrics[name]
        tag = ""
        if name == res.primary:
            tag = " *(primary metric)*"
        elif name in res.guardrails:
            tag = " *(guardrail)*"
        lines.append(f"- {_explain_metric(r)}{tag}")

    if res.robustness:
        lines += ["", "## 3. Robustness check", ""]
        for name, b in res.robustness.items():
            t = res.metrics[name]
            agree = b.is_significant == t.is_significant
            lines.append(
                f"- **{name}**: a bootstrap (no distribution assumptions) gives a 95% CI of "
                f"[{_fmt_diff(b, b.ci_low)}, {_fmt_diff(b, b.ci_high)}] vs the t-test's "
                f"[{_fmt_diff(t, t.ci_low)}, {_fmt_diff(t, t.ci_high)}]. "
                + (
                    "Both methods agree."
                    if agree
                    else "The two methods disagree, so treat this metric's result with caution "
                    "(heavy-tailed data or outliers are the usual cause)."
                )
            )

    lines += ["", "## Details", ""]
    lines += _table(list(res.metrics.values()) + list(res.robustness.values()))
    lines += [
        "",
        f"*Significance level α = {res.alpha}. Relative-lift intervals treat the control "
        "mean as fixed, which is accurate for large samples. Testing several metrics "
        "raises the odds that one looks significant by chance, so base the decision on "
        "the pre-registered primary metric.*",
        "",
    ]
    return "\n".join(lines)
