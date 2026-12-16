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


def _headline(res: "ExperimentResult") -> str:
    if res.too_small_to_matter:
        return (f"➖ Not worth shipping: the improvement is real but smaller than the "
                f"{res.min_relative_lift:.1%} minimum set before the test.")
    return _HEADLINES[res.decision]


def _is_rate(r: MetricResult) -> bool:
    return r.is_rate


def _fmt_value(r: MetricResult, x: float) -> str:
    return f"{x:.2%}" if _is_rate(r) else f"{x:,.3g}"


def _fmt_diff(r: MetricResult, x: float) -> str:
    if _is_rate(r):
        return f"{x * 100:+.2f} pp"
    return f"{x:+,.3g}"


def _fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def _p_eq(p: float) -> str:
    """'p = 0.0123' or 'p < 0.0001', for use inside sentences."""
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def _explain_metric(r: MetricResult) -> str:
    """One or two sentences a non-statistician can act on."""
    if r.p_adjusted is not None:
        return _explain_metric_core(r) + (
            f" After correcting for the other secondary metrics, {_p_eq(r.p_adjusted).replace('p', 'adjusted p', 1)}."
        )
    return _explain_metric_core(r)


def _explain_metric_core(r: MetricResult) -> str:
    direction = "higher" if r.diff > 0 else "lower"
    lift = abs(r.relative_lift)
    lo, hi = r.relative_ci
    ci_text = f"between {lo:+.1%} and {hi:+.1%}"

    if r.is_significant:
        return (
            f"**{r.metric}** is {lift:.1%} {direction} in the treatment "
            f"({_fmt_value(r, r.control_mean)} → {_fmt_value(r, r.treatment_mean)}). "
            f"A gap this large would rarely happen by chance ({_p_eq(r.p_value)}); "
            f"the true effect is plausibly {ci_text}."
        )
    return (
        f"**{r.metric}** moved {lift:.1%} {direction} "
        f"({_fmt_value(r, r.control_mean)} → {_fmt_value(r, r.treatment_mean)}), "
        f"but that is within normal noise ({_p_eq(r.p_value)}). "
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
            f"**Sample ratio mismatch detected** ({_p_eq(s.p_value)}). "
            "A split this lopsided almost never happens by chance, which usually means "
            "users were assigned or logged incorrectly (e.g. a bug that drops some users "
            "from one group). Fix the cause before reading any metric below."
        )
    elif s.status == "warning":
        lines.append(
            f"**Borderline.** The split is a little more uneven than chance usually produces "
            f"({_p_eq(s.p_value)}), but not past the strict alarm threshold "
            f"(p < {s.alpha}). Results below are reported as normal, but it is worth "
            "checking how users were assigned and logged."
        )
    else:
        lines.append(
            f"Healthy ({_p_eq(s.p_value)}). The split is consistent with the design, "
            "so the comparison below is fair."
        )
    return lines


def _ci(alpha: float) -> str:
    return f"{1 - alpha:.0%} CI"


def _table(results: list[MetricResult]) -> list[str]:
    ci = _ci(results[0].alpha) if results else "CI"
    lines = [
        f"| Metric | Method | Control | Treatment | Difference | Relative lift | {ci} (diff) | p-value |",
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
        f"> **Decision: {_headline(res)}**",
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
    if res.corrected:
        lines += ["", f"*Secondary metrics ({', '.join(res.corrected)}) are Holm-corrected as one family: "
                  "checking several metrics makes a chance \"win\" likely, so each needs stronger evidence.*"]

    section = 3
    if res.cuped:
        lines += ["", f"## {section}. Noise reduction with pre-experiment data (CUPED)", ""]
        section += 1
        covs = ", ".join(next(iter(res.cuped.values())).covariates)
        lines.append(
            f"Pre-experiment columns used: {covs}. They describe users *before* the test, "
            "so they can't be influenced by it; subtracting the part of each metric they "
            "predict removes noise without biasing the result."
        )
        lines.append("")
        for name, cr in res.cuped.items():
            a, u = cr.adjusted, cr.unadjusted
            width_u, width_a = u.ci_high - u.ci_low, a.ci_high - a.ci_low
            lines.append(
                f"- **{name}**: noise reduced by {cr.variance_reduction:.1%}, which is worth "
                f"about {cr.sample_size_multiplier:.2f}x the users. The confidence interval "
                f"narrows from [{_fmt_diff(u, u.ci_low)}, {_fmt_diff(u, u.ci_high)}] to "
                f"[{_fmt_diff(a, a.ci_low)}, {_fmt_diff(a, a.ci_high)}] "
                f"({1 - width_a / width_u:.0%} narrower); p-value {_fmt_p(u.p_value)} → {_fmt_p(a.p_value)}."
            )
        weak = [n for n, cr in res.cuped.items() if cr.variance_reduction < 0.05]
        if weak:
            lines += [
                "",
                f"*For {', '.join(weak)}, the pre-experiment data barely predicts the metric, "
                "so CUPED can't help much. CUPED is only as good as the covariates you feed it.*",
            ]

    if res.robustness:
        lines += ["", f"## {section}. Robustness check", ""]
        section += 1
        for name, b in res.robustness.items():
            t = res.metrics[name]
            agree = b.is_significant == t.is_significant
            lines.append(
                f"- **{name}**: a bootstrap (no distribution assumptions) gives a {_ci(b.alpha)} of "
                f"[{_fmt_diff(b, b.ci_low)}, {_fmt_diff(b, b.ci_high)}] vs the t-test's "
                f"[{_fmt_diff(t, t.ci_low)}, {_fmt_diff(t, t.ci_high)}]. "
                + (
                    "Both methods agree."
                    if agree
                    else "The two methods disagree, so treat this metric's result with caution "
                    "(heavy-tailed data or outliers are the usual cause)."
                )
            )

    if res.bayes:
        lines += ["", f"## {section}. Bayesian view: how likely is the treatment to be better?", ""]
        section += 1
        for name, b in res.bayes.items():
            r = res.metrics[name]
            lines.append(
                f"- **{name}**: {b.prob_treatment_better:.1%} chance the treatment is better. "
                f"Expected loss if we ship it: {_fmt_diff(r, b.expected_loss_ship).lstrip('+')}; "
                f"if we keep the control: {_fmt_diff(r, b.expected_loss_keep).lstrip('+')}."
            )
        lines += [
            "",
            "*Expected loss is the average amount we'd give up across all plausible "
            "outcomes, counting zero whenever the choice turns out right. A choice with a "
            "tiny expected loss is a safe bet even if the result isn't significant.*",
            "",
            "*This view is reported for intuition and is not used for the decision, so the "
            "decision rule stays the one fixed before the experiment."
            + (" It is computed on the unadjusted data." if res.cuped else "")
            + "*",
        ]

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
