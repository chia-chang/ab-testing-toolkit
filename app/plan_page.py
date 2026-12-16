"""The "Plan a test" page: how many people, and how many days, before launch."""

from __future__ import annotations

import math
from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abkit.planning import sample_size_mean, sample_size_proportion

import app_ui
from app_ui import GOOD, NEUTRAL, WARN
from widgets import field_error, fix_summary, highlight, pills

ALPHAS = {0.01: "Strict · 0.01", 0.05: "Standard · 0.05", 0.10: "Lenient · 0.10"}
RATE, AVERAGE = "rate", "average"
REL, PP = "% relative", "percentage points"
NEED, DEADLINE = "How many people and days do I need?", "I have a deadline"


def _days(n_c: int, n_t: int, daily: float, share: float) -> int:
    """Days until the slower of the two groups reaches its target."""
    return max(math.ceil(n_c / (daily * (1 - share))), math.ceil(n_t / (daily * share)))


def _recommended(stat_days: int, min_days: int, full_weeks: bool) -> int:
    days = max(stat_days, min_days)
    return math.ceil(days / 7) * 7 if full_weeks else days


def _convert_unit() -> None:
    """Keep the same change when switching between relative % and percentage points."""
    base = st.session_state.get("plan_base", 10.0)
    if not base:
        return
    if st.session_state.get("plan_kind") == PP:
        st.session_state["plan_pp"] = round(st.session_state.get("plan_rel", 10.0) * base / 100, 3)
    else:
        st.session_state["plan_rel"] = round(st.session_state.get("plan_pp", 1.0) / base * 100, 2)


def _words(col, text: str) -> None:
    col.html(f'<div class="ab fill">{text}</div>')


def render_plan() -> None:
    st.html(app_ui.header(
        "How long should this test run?",
        "Fill in the blanks and get the number of people and days you need. A test that's too "
        "small usually ends in “no clear winner”, even when the change works.",
    ))

    top = st.columns(2)
    goal = pills(top[0], "What do you want to know?", [NEED, DEADLINE], key="plan_goal", default=NEED)
    metric = pills(top[1], "What are you measuring?", [RATE, AVERAGE], key="plan_metric", default=RATE,
                   format_func={RATE: "A rate (e.g. sign-ups)", AVERAGE: "An average (e.g. spend)"}.get)
    deadline_mode = goal == DEADLINE
    problems: list[str] = []  # short summaries, shown in the card that replaces the answer
    bad_keys: list[str] = []

    def bad(key: str, short: str, where=None) -> None:
        bad_keys.append(key)
        problems.append(short)
        if where is not None:
            field_error(where, short)

    with st.container(border=True, key="card_plan"):
        st.html('<div class="ab fill-title">Tell us about your test</div>')

        # Line 1: today's value.
        if metric == RATE:
            r1 = st.columns([1.25, 1, 2.6], vertical_alignment="center")
            _words(r1[0], "Today, about")
            base_pct = r1[1].number_input("Conversion rate today (%)", min_value=0.0, max_value=100.0,
                                          value=10.0, step=0.5, key="plan_base", label_visibility="collapsed")
            _words(r1[2], "% of people convert <span class='fill-hint'>(sign up, buy, click…)</span>")
            baseline, std = base_pct / 100, None
            if not 0 < base_pct < 100:
                bad("plan_base", "Today's rate must be above 0% and below 100%.", st)
        else:
            r1 = st.columns([1.5, 1, 1.6, 1, 0.65], vertical_alignment="center")
            _words(r1[0], "Today, the average is")
            baseline = r1[1].number_input("Average today", min_value=0.0, value=50.0, step=5.0,
                                          key="plan_mean", label_visibility="collapsed")
            _words(r1[2], "with a typical spread of")
            std = r1[3].number_input("Standard deviation", min_value=0.0, value=80.0, step=5.0,
                                     key="plan_sd", label_visibility="collapsed")
            _words(r1[4], "<span class='fill-hint'>(std. dev.)</span>")
            if baseline <= 0:
                bad("plan_mean", "The average must be above 0.", st)
            if std <= 0:
                bad("plan_sd", "The spread must be above 0 (a spreadsheet's STDEV gives it).", st)

        # Line 2: the change worth catching, or the days available.
        rel = target = None
        if not deadline_mode:
            r2 = st.columns([1.25, 1, 1.25, 1.35], vertical_alignment="center")
            _words(r2[0], "I want to catch")
            kind = REL
            if metric == RATE:
                kind = r2[2].selectbox("Unit", [REL, PP], key="plan_kind", label_visibility="collapsed",
                                       on_change=_convert_unit)
            else:
                _words(r2[2], "% change or bigger.")
            if kind == REL:
                rel_pct = r2[1].number_input("Relative change (%)", min_value=0.0, value=10.0, step=1.0,
                                             key="plan_rel", label_visibility="collapsed")
                rel = rel_pct / 100
            else:
                pp = r2[1].number_input("Change in percentage points", min_value=0.0, value=1.0, step=0.1,
                                        key="plan_pp", label_visibility="collapsed")
                rel = (pp / 100) / baseline if baseline > 0 else 0
            if metric == RATE:
                _words(r2[3], "or bigger.")
            change_key = "plan_pp" if kind == PP else "plan_rel"
            if rel <= 0:
                bad(change_key, "The change to catch must be above 0.", st)
            elif metric == RATE and baseline > 0 and baseline * (1 + rel) >= 1:
                bad(change_key, "That change would push the rate past 100%.", st)
            else:
                target = baseline * (1 + rel)
        else:
            r2 = st.columns([1.25, 1, 2.6], vertical_alignment="center")
            _words(r2[0], "I can run it for")
            days_available = r2[1].number_input("Days you can run the test", min_value=0, value=14, step=1,
                                                key="plan_deadline", label_visibility="collapsed")
            _words(r2[2], "days.")
            if days_available < 1:
                bad("plan_deadline", "The test needs at least 1 day.", st)

        # Line 3: traffic.
        r3 = st.columns([1.25, 1, 2.6], vertical_alignment="center")
        _words(r3[0], "Each day, about")
        daily = r3[1].number_input("People per day", min_value=0, value=5000, step=500, key="plan_daily",
                                   label_visibility="collapsed")
        _words(r3[2], "new people could join the test.")
        if daily < 1:
            bad("plan_daily", "At least 1 person a day must be able to join.", st)

        if target is not None and not problems:
            if metric == RATE:
                st.html(f'<div class="ab fill-note">That means going from <b>{baseline:.1%}</b> to '
                        f'<b>{target:.2%}</b>: {(target - baseline) * 100:+.2f} percentage points, or '
                        f'{rel:+.1%} relative.</div>')
            else:
                st.html(f'<div class="ab fill-note">That means the average moving from <b>{baseline:,.4g}</b> '
                        f'to <b>{target:,.4g}</b> ({rel:+.1%}).</div>')

        with st.expander("More options"):
            o1, o2, o3 = st.columns(3)
            traffic = o1.number_input("Share of daily people in the test (%)", min_value=0, max_value=100,
                                      value=100, step=5, key="plan_traffic") / 100
            share = o1.number_input("Share of test users on the new version (%)", min_value=0,
                                    max_value=100, value=50, step=5, key="plan_share") / 100
            alpha = pills(o2, "Significance level α (smaller = stricter)", list(ALPHAS), key="plan_alpha",
                          default=0.05, format_func=ALPHAS.get)
            power = pills(o2, "Power", [0.8, 0.9], key="plan_power", default=0.8, format_func=lambda x: f"{x:.0%}")
            o2.caption(f"If the change really works, a {power:.0%} chance the test catches it.")
            min_days = o3.number_input("Minimum run (days)", min_value=1, value=7, key="plan_min_days")
            full_weeks = o3.checkbox("Round up to full weeks", value=True, key="plan_weeks",
                                     help="Behaviour differs by weekday; full weeks avoid a lopsided sample.")
            rho = o3.number_input(
                "Pre-test data correlation (CUPED)", min_value=0.0, max_value=0.95, value=0.0, step=0.1,
                key="plan_rho",
                help="How well each person's numbers from before the test predict this metric "
                     "(0 = not at all, 0.7 = strongly). CUPED then needs (1 − correlation²) as many people. "
                     "Leave at 0 if you won't use pre-test data.",
            )
            if not 0 < traffic:
                bad("plan_traffic", "More options: share in the test must be above 0%.", o1)
            if not 0 < share < 1:
                bad("plan_share", "More options: share on the new version must be between 0% and 100%.", o1)

    # Bad input: say exactly what's wrong instead of leaving an old answer on screen.
    if problems:
        highlight(bad_keys)
        title, body = fix_summary(problems)
        st.html(app_ui.plan_answer(title, body, WARN, chip="Needs a fix", compact=True))
        return

    vr = rho**2
    in_test_per_day = daily * traffic

    def need(r: float) -> tuple[int, int]:
        """People per version to detect a relative change r, with CUPED if given."""
        if metric == RATE:
            p = sample_size_proportion(baseline, r, alpha, power, share)
            return math.ceil(p.n_control * (1 - vr)), math.ceil(p.n_treatment * (1 - vr))
        p = sample_size_mean(baseline, std, r, alpha, power, share, variance_reduction=vr)
        return p.n_control, p.n_treatment

    def describe(r: float) -> str:
        t = baseline * (1 + r)
        if metric == RATE:
            return f"{baseline:.1%} to {t:.2%} ({(t - baseline) * 100:+.2f} pp)"
        return f"{baseline:,.4g} to {t:,.4g}"

    if deadline_mode:
        n_total = int(in_test_per_day * days_available)
        avail_c = int(n_total * (1 - share))
        mde = _smallest_detectable(need, avail_c, baseline if metric == RATE else None)
        if mde is None:
            st.html(app_ui.plan_answer(
                "Not enough traffic for this deadline.",
                f"{n_total:,} people in {days_available} days can't reliably detect any realistic change "
                "here. Run longer, include more traffic, or pick a metric that changes more easily.", WARN))
            return
        st.html(app_ui.plan_answer(
            f"You can detect a change of {mde:.1%} or bigger.",
            f"With {n_total:,} people over {days_available} days, the test can reliably catch the "
            f"{'rate' if metric == RATE else 'average'} moving from {describe(mde)} or more. Smaller real "
            "improvements will probably show up as “no clear winner”.",
            GOOD if mde <= 0.1 else NEUTRAL if mde <= 0.25 else WARN,
            stats=[(f"{n_total:,}", "people in the test"), (f"{mde:.1%}", "smallest detectable change"),
                   (f"{days_available}", "days")]))
        if mde > 0.25:
            st.warning("Only big changes (over 25%) are detectable in this time. Most real improvements are "
                       "smaller, so consider running longer.")
        _notes(baseline, metric)
        return

    n_c, n_t = need(rel)
    stat_days = _days(n_c, n_t, in_test_per_day, share)
    rec_days = _recommended(stat_days, min_days, full_weeks)
    why_rec = ("to cover full weeks" if full_weeks and rec_days > max(stat_days, min_days)
               else "to meet the minimum run" if rec_days > stat_days else "")
    tone = GOOD if rec_days <= 28 else NEUTRAL if rec_days <= 60 else WARN
    sentence = (f"At {daily:,} new people a day"
                + (f" with {traffic:.0%} in the test" if traffic < 1 else "")
                + f", that's {stat_days} day{'s' if stat_days != 1 else ''} of traffic"
                + (f"; run {rec_days} days {why_rec}." if why_rec else "."))
    if vr:
        sentence += f" CUPED cuts the people needed by {vr:.0%}."
    st.html(app_ui.plan_answer(
        f"You need about {n_c:,} people per version." if n_c == n_t else
        f"You need {n_c:,} people on the old version and {n_t:,} on the new one.",
        f"{n_c + n_t:,} in total. {sentence}", tone,
        stats=[(f"{n_c:,}", "old version"), (f"{n_t:,}", "new version"), (f"{rec_days}", "days to run")]))

    if rec_days > 60:
        st.warning(f"{rec_days} days is more than two months. Over that long, seasons change and people "
                   "switch devices or clear cookies, which blurs the result. Consider a bigger minimum "
                   "change, more traffic, or a metric that changes more easily.")
    elif rec_days > 28:
        st.info(f"{rec_days} days is over four weeks. That's workable, but long tests pick up holidays, "
                "campaigns and people switching devices. Check nothing big is planned in that window.")
    if metric == RATE and baseline * n_c < 100:
        st.warning(f"Only about {baseline * n_c:.0f} conversions are expected on the old version. With so few, "
                   "results can swing a lot; treat them with care.")

    _notes(baseline, metric)

    # Sensitivity: computed with exactly the same settings as the answer above.
    rows = []
    for r in sorted({0.05, 0.10, 0.15, 0.20, round(rel, 4)}):
        if metric == RATE and baseline * (1 + r) >= 1:
            continue
        c, t = need(r)
        d = _days(c, t, in_test_per_day, share)
        rows.append({"Smallest change": f"{r:.1%}" + ("  ← yours" if abs(r - round(rel, 4)) < 1e-9 else ""),
                     "Target": describe(r).split(" to ")[1],
                     "Old version": f"{c:,}", "New version": f"{t:,}",
                     "Days to run": _recommended(d, min_days, full_weeks)})
    with st.expander("How the numbers change for smaller or bigger changes"):
        st.caption("Smaller changes need much bigger tests. Same settings as your plan above.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        xs = [x / 100 for x in range(3, 41)]
        ys = []
        for x in xs:
            if metric == RATE and baseline * (1 + x) >= 1:
                ys.append(None)
                continue
            c, t = need(x)
            ys.append(_days(c, t, in_test_per_day, share))
        fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=NEUTRAL[0], width=2),
                                   hovertemplate="%{x:.0%} change → %{y} days of traffic<extra></extra>"))
        fig.add_trace(go.Scatter(x=[rel], y=[stat_days], mode="markers+text", text=[f"yours: {stat_days} d"],
                                 textposition="top right", marker=dict(size=11, color=GOOD[0],
                                 line=dict(color="#faf8f5", width=2)), hoverinfo="skip"))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=40), showlegend=False,
                          plot_bgcolor="#faf8f5", paper_bgcolor="#faf8f5", font=dict(color="#1d1d1b"),
                          xaxis=dict(title="Smallest change worth detecting (relative)", tickformat=".0%",
                                     gridcolor="#ebe6de"),
                          yaxis=dict(title="Days of traffic", gridcolor="#ebe6de", rangemode="tozero"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    metric_row = ("Conversion rate (one yes/no outcome per person)" if metric == RATE
                  else f"Average per person (spread / std. dev. {std:,.4g})")
    method = ("the two-proportion normal approximation" if metric == RATE
              else "the normal approximation for a difference in means")
    md = f"""# Experiment plan

| | |
|---|---|
| Primary metric | {metric_row} |
| Today (baseline) | {f"{baseline:.2%}" if metric == RATE else f"{baseline:,.4g}"} |
| Smallest change worth detecting | {rel:+.1%} relative ({describe(rel)}) |
| Significance level α | {alpha} (two-sided) |
| Power | {power:.0%} |
| Split | {1 - share:.0%} old / {share:.0%} new |
| CUPED (pre-test correlation) | {f"{rho:.2f}, {vr:.0%} fewer people" if vr else "not used"} |
| People needed | {n_c:,} old + {n_t:,} new = {n_c + n_t:,} |
| New people per day | {daily:,} ({traffic:.0%} in the test) |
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

*Planned with abkit. Estimates use {method} and are a planning guide, not a guarantee.*
"""
    st.download_button("Download experiment plan (.md)", md, file_name="experiment_plan.md")


def _smallest_detectable(need: Callable[[float], tuple[int, int]], avail_c: int,
                         rate: float | None) -> float | None:
    """Smallest relative change whose required old-version sample fits in ``avail_c``."""
    if avail_c < 1:
        return None
    hi = (1 / rate - 1) - 1e-9 if rate is not None else 10.0
    if need(hi)[0] > avail_c:
        return None
    lo = 1e-6
    for _ in range(80):  # bisection on the monotone sample-size curve
        mid = (lo + hi) / 2
        if need(mid)[0] > avail_c:
            lo = mid
        else:
            hi = mid
    return hi


def _notes(baseline: float, metric: str) -> None:
    text = (":material/schedule: **Decide once, at the planned end.** Stopping early because it looks good "
            "makes false wins far more likely. This plan covers the main goal only.")
    if metric == RATE and (baseline < 0.01 or baseline > 0.99):
        text += " Rates this extreme make the estimate rougher, so add a safety margin."
    st.markdown(text)
