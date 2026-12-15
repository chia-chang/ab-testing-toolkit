"""The "Plan a test" page: how many people, and how many days, before launch."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abkit.planning import detectable_lift, sample_size_proportion

import app_ui
from app_ui import GOOD, NEUTRAL, WARN

ALPHAS = {0.01: "Strict · 0.01", 0.05: "Standard · 0.05", 0.10: "Lenient · 0.10"}


def _days(n_c: int, n_t: int, daily: float, share: float) -> int:
    """Days until the slower of the two groups reaches its target."""
    return max(math.ceil(n_c / (daily * (1 - share))), math.ceil(n_t / (daily * share)))


def _recommended(stat_days: int, min_days: int, full_weeks: bool) -> int:
    days = max(stat_days, min_days)
    return math.ceil(days / 7) * 7 if full_weeks else days


def render_plan() -> None:
    st.html('<div class="plan-page"></div>')
    st.html(app_ui.header(
        "How long should this test run?",
        "Fill in the blanks and get the number of people and days you need. A test that's too "
        "small usually ends in “no clear winner”, even when the change works.",
    ))

    goal = st.segmented_control(
        "What do you want to know?", ["How many people and days do I need?", "I have a deadline"],
        default="How many people and days do I need?", key="plan_goal",
    ) or "How many people and days do I need?"
    deadline_mode = goal == "I have a deadline"

    with st.container(border=True, key="card_plan"):
        st.html('<div class="ab fill-title">Tell us about your test</div>')

        def words(col, text: str) -> None:
            col.html(f'<div class="ab fill">{text}</div>')

        # Line 1: today's rate.
        r1 = st.columns([1.25, 1, 2.6], vertical_alignment="center")
        words(r1[0], "Today, about")
        baseline_pct = r1[1].number_input("Conversion rate today (%)", min_value=0.01, max_value=99.99,
                                          value=10.0, step=0.5, key="plan_base", label_visibility="collapsed")
        words(r1[2], "% of people convert <span class='fill-hint'>(sign up, buy, click…)</span>")
        baseline = baseline_pct / 100

        # Line 2: the change worth catching, or the days available.
        if not deadline_mode:
            r2 = st.columns([1.25, 1, 1.25, 1.35], vertical_alignment="center")
            words(r2[0], "I want to catch")
            kind = r2[2].selectbox("Unit", ["% relative", "percentage points"], key="plan_kind",
                                   label_visibility="collapsed")
            if kind == "% relative":
                rel = r2[1].number_input("Relative change (%)", min_value=0.1, value=10.0, step=1.0,
                                         key="plan_rel", label_visibility="collapsed") / 100
                target = baseline * (1 + rel)
            else:
                pp = r2[1].number_input("Change in percentage points", min_value=0.01, value=1.0, step=0.1,
                                        key="plan_pp", label_visibility="collapsed") / 100
                target = baseline + pp
                rel = pp / baseline
            if target >= 1:
                st.error("That would push the rate past 100%. Pick a smaller change.")
                st.stop()
            words(r2[3], "or bigger.")
        else:
            r2 = st.columns([1.25, 1, 2.6], vertical_alignment="center")
            words(r2[0], "I can run it for")
            days_available = r2[1].number_input("Days you can run the test", min_value=1, value=14, step=1,
                                                key="plan_deadline", label_visibility="collapsed")
            words(r2[2], "days.")

        # Line 3: traffic.
        r3 = st.columns([1.25, 1, 2.6], vertical_alignment="center")
        words(r3[0], "Each day, about")
        daily = r3[1].number_input("People per day", min_value=1, value=5000, step=500, key="plan_daily",
                                   label_visibility="collapsed")
        words(r3[2], "new people could join the test.")

        if not deadline_mode:
            st.html(f'<div class="ab fill-note">That means going from <b>{baseline:.1%}</b> to '
                    f'<b>{target:.2%}</b>: {(target - baseline) * 100:+.2f} percentage points, or '
                    f'{rel:+.1%} relative.</div>')

        with st.expander("More options"):
            o1, o2, o3 = st.columns(3)
            traffic = o1.number_input("Share of daily people in the test (%)", min_value=1, max_value=100,
                                      value=100, step=5, key="plan_traffic") / 100
            share = o1.number_input("Share of test users on the new version (%)", min_value=1,
                                    max_value=99, value=50, step=5, key="plan_share") / 100
            alpha = o2.segmented_control("Significance level α (smaller = stricter)", list(ALPHAS),
                                         default=0.05, format_func=ALPHAS.get, key="plan_alpha") or 0.05
            power = o2.segmented_control("Power", [0.8, 0.9], default=0.8,
                                         format_func=lambda x: f"{x:.0%}", key="plan_power") or 0.8
            o2.caption(f"If the change really works, a {power:.0%} chance the test catches it.")
            min_days = o3.number_input("Minimum run (days)", min_value=1, value=7, key="plan_min_days")
            full_weeks = o3.checkbox("Round up to full weeks", value=True, key="plan_weeks",
                                     help="Behaviour differs by weekday; full weeks avoid a lopsided sample.")

    in_test_per_day = daily * traffic

    if deadline_mode:
        n_total = in_test_per_day * days_available
        n_c = int(n_total * (1 - share))
        mde = detectable_lift(baseline, max(n_c, 1), alpha, power, share)
        if math.isinf(mde):
            st.html(app_ui.plan_answer(
                "Not enough traffic for this deadline.",
                f"{n_total:,.0f} people in {days_available} days can't reliably detect any realistic "
                "change at this conversion rate. Run longer, include more traffic, or pick a metric "
                "that converts more often.", WARN))
            return
        target = baseline * (1 + mde)
        st.html(app_ui.plan_answer(
            f"You can detect a change of {mde:.1%} or bigger.",
            f"With {n_total:,.0f} people over {days_available} days, the test can reliably catch the "
            f"rate moving from {baseline:.1%} to {target:.2%} ({(target - baseline) * 100:+.2f} pp) or more. "
            "Smaller real improvements will probably show up as “no clear winner”.",
            GOOD if mde <= 0.1 else NEUTRAL if mde <= 0.25 else WARN,
            stats=[(f"{n_total:,.0f}", "people in the test"), (f"{mde:.1%}", "smallest detectable change"),
                   (f"{days_available}", "days")]))
        _notes(baseline)
        return

    try:
        plan = sample_size_proportion(baseline, min_relative_lift=rel, alpha=alpha, power=power,
                                      treatment_share=share)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    stat_days = _days(plan.n_control, plan.n_treatment, in_test_per_day, share)
    rec_days = _recommended(stat_days, min_days, full_weeks)
    why_rec = ("to cover full weeks" if full_weeks and rec_days > max(stat_days, min_days)
               else "to meet the minimum run" if rec_days > stat_days else "")
    tone = GOOD if rec_days <= 28 else NEUTRAL if rec_days <= 60 else WARN
    sentence = (f"At {daily:,} eligible people a day"
                + (f" with {traffic:.0%} in the test" if traffic < 1 else "")
                + f", that's {stat_days} day{'s' if stat_days != 1 else ''} of traffic"
                + (f"; run {rec_days} days {why_rec}." if why_rec else "."))
    st.html(app_ui.plan_answer(
        f"You need about {plan.n_control:,} people per version."
        if plan.n_control == plan.n_treatment else
        f"You need {plan.n_control:,} people on the old version and {plan.n_treatment:,} on the new one.",
        f"{plan.n_total:,} in total. {sentence}", tone,
        stats=[(f"{plan.n_control:,}", "old version"), (f"{plan.n_treatment:,}", "new version"),
               (f"{rec_days}", "days to run")]))

    if rec_days > 60:
        st.warning("This would take more than two months. Consider a bigger minimum change, more "
                   "traffic, or a metric that converts more often.")
    exp_conv = baseline * plan.n_control
    if exp_conv < 100:
        st.warning(f"Only about {exp_conv:.0f} conversions are expected on the old version. With so few, "
                   "results can swing a lot; treat them with care.")

    # Sensitivity: how the requirement moves with the minimum change.
    rows = []
    for r in sorted({0.05, 0.10, 0.15, 0.20, round(rel, 4)}):
        if baseline * (1 + r) >= 1:
            continue
        p = sample_size_proportion(baseline, r, alpha, power, share)
        d = _days(p.n_control, p.n_treatment, in_test_per_day, share)
        rows.append({"Smallest change": f"{r:.1%}" + (" (yours)" if abs(r - rel) < 1e-9 else ""),
                     "Target rate": f"{baseline * (1 + r):.2%}",
                     "People per version": f"{p.n_control:,}" if p.n_control == p.n_treatment
                     else f"{p.n_control:,} / {p.n_treatment:,}",
                     "Days of traffic": d,
                     "Recommended days": _recommended(d, min_days, full_weeks)})

    _notes(baseline)
    exp = st.expander("How the numbers change for smaller or bigger changes")
    exp.caption("Smaller changes need much bigger tests.")
    a, b = exp.columns([1.5, 1])
    a.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    xs = [x / 100 for x in range(3, 41)]
    ys = []
    for x in xs:
        if baseline * (1 + x) < 1:
            p = sample_size_proportion(baseline, x, alpha, power, share)
            ys.append(_days(p.n_control, p.n_treatment, in_test_per_day, share))
        else:
            ys.append(None)
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=NEUTRAL[0], width=2),
                               hovertemplate="%{x:.0%} change → %{y} days<extra></extra>"))
    fig.add_trace(go.Scatter(x=[rel], y=[stat_days], mode="markers+text", text=[f"yours: {stat_days} d"],
                             textposition="top right", marker=dict(size=11, color=GOOD[0],
                             line=dict(color="#faf8f5", width=2)), hoverinfo="skip"))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=40), showlegend=False,
                      plot_bgcolor="#faf8f5", paper_bgcolor="#faf8f5", font=dict(color="#1d1d1b"),
                      xaxis=dict(title="Smallest change worth detecting (relative)", tickformat=".0%",
                                 gridcolor="#ebe6de"),
                      yaxis=dict(title="Days of traffic", gridcolor="#ebe6de", rangemode="tozero"))
    b.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    md = f"""# Experiment plan

| | |
|---|---|
| Primary metric | Conversion rate (one yes/no outcome per person) |
| Current rate (baseline) | {baseline:.2%} |
| Smallest change worth detecting | {rel:+.1%} relative ({baseline:.2%} → {plan.target:.2%}, {(plan.target - baseline) * 100:+.2f} pp) |
| Significance level α | {alpha} (two-sided) |
| Power | {power:.0%} |
| Split | {1 - share:.0%} old / {share:.0%} new |
| People needed | {plan.n_control:,} old + {plan.n_treatment:,} new = {plan.n_total:,} |
| Eligible people per day | {daily:,} ({traffic:.0%} in the test) |
| Days of traffic needed | {stat_days} |
| Planned run | **{rec_days} days** |

## Stopping rule

Run for the planned {rec_days} days, then analyse once. Don't stop early because the result looks
significant on a given day: checking repeatedly and stopping at the first good-looking result
inflates the chance of a false win well beyond {alpha:.0%}.

## Hypothesis

_Fill in: what change are we making, and why do we expect it to move the metric?_

## Guardrail metrics

_Fill in: which metrics must not get worse? Note that this plan only guarantees enough power for
the primary metric._

*Planned with abkit. Estimates use the two-proportion normal approximation and are a planning
guide, not a guarantee.*
"""
    st.download_button("Download experiment plan (.md)", md, file_name="experiment_plan.md")


def _notes(baseline: float) -> None:
    text = (":material/schedule: **Decide once, at the planned end.** Stopping early because it looks good makes false "
            "wins far more likely. This plan covers the main goal only.")
    if baseline < 0.01 or baseline > 0.99:
        text += " Rates this extreme make the estimate rougher, so add a safety margin."
    st.markdown(text)
