"""abkit web app: upload an experiment, get a plain answer.

The page is built for someone who has never run an A/B test: a one-sentence
answer first, then three questions anyone can follow, and the statistics
tucked away for analysts who want to check the work.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abkit import analyze
from abkit.datasets import load_cookie_cats, load_hillstrom, simulate_shop
from abkit.experiment import Decision, ExperimentResult

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

st.set_page_config(page_title="abkit · A/B test analyzer", page_icon="🧪", layout="wide")

# --------------------------------------------------------------------------- data

PRESETS = {
    "cookie": dict(
        title="Mobile game: move the first gate later?",
        loader=load_cookie_cats,
        group_col="version", control="gate_30", treatment="gate_40",
        metrics={"retention_7": "binary", "retention_1": "binary", "sum_gamerounds": "continuous"},
        primary="retention_7", guardrails=["retention_1"], covariates=[],
        labels={
            "retention_7": "Came back after 7 days",
            "retention_1": "Came back the next day",
            "sum_gamerounds": "Rounds played (first 2 weeks)",
        },
        versions=("Gate at level 30 (old)", "Gate at level 40 (new)"),
        blurb=("**Real data, 90,189 players of the game Cookie Cats.** At some point players hit a "
            "gate and must wait or pay to continue. Half the players had the gate at level 30 "
            "(as before), half at level 40. **Question: does a later gate keep more players coming back?**"),
    ),
    "hillstrom": dict(
        title="Online store: does a marketing email work?",
        loader=load_hillstrom,
        group_col="segment", control="No E-Mail", treatment="Mens E-Mail",
        metrics={"conversion": "binary", "visit": "binary", "spend": "continuous"},
        primary="conversion", guardrails=[],
        covariates=["recency", "history", "mens", "womens", "newbie", "channel"],
        labels={
            "conversion": "Bought something",
            "visit": "Visited the website",
            "spend": "Money spent ($)",
        },
        versions=("No email (old)", "Got the email (new)"),
        blurb=("**Real data, 42,613 customers of an online store.** Half got an email about men's "
            "products, half got nothing. **Question: does sending the email make people buy more?**"),
    ),
    "shop": dict(
        title="Online shop: CUPED showcase (simulated)",
        loader=lambda: simulate_shop(),
        group_col="group", control="control", treatment="treatment",
        metrics={"spend": "continuous"},
        primary="spend", guardrails=[], covariates=["pre_spend"],
        labels={"spend": "Money spent ($)"},
        versions=("Old checkout", "New checkout"),
        blurb=("**Simulated data, 20,000 customers.** We built this data so the new checkout truly "
            "raises spending by 2%, and each customer's spending last month is known. "
            "Open *Technical details → CUPED* to see how last month's data makes the answer sharper."),
    ),
}
UPLOAD = "upload"


@st.cache_data(show_spinner="Loading data…")
def load_preset(key: str) -> pd.DataFrame:
    return PRESETS[key]["loader"]()


def guess_kind(s: pd.Series) -> str:
    vals = pd.unique(s.dropna())
    return "binary" if len(vals) <= 2 and set(map(float, vals)) <= {0.0, 1.0} else "continuous"


# ---------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("1 · Pick an experiment")
    options = [*PRESETS, UPLOAD]
    source = st.radio(
        "experiment", options, label_visibility="collapsed",
        format_func=lambda k: "Upload my own CSV" if k == UPLOAD
        else PRESETS[k]["title"],
    )

    if source == UPLOAD:
        file = st.file_uploader("CSV with one row per user", type="csv")
        st.caption(("Needs a column saying which version each user saw, plus one column per thing you "
            "measured (0/1 for yes/no, numbers otherwise)."))
        if file is None:
            st.info("👈 Upload a CSV to start, or pick a demo above.")
            st.stop()
        df = pd.read_csv(file)
        preset: dict = {}
    else:
        preset = PRESETS[source]
        df = load_preset(source)

    cols = list(df.columns)
    with st.expander("2 · Settings", expanded=(source == UPLOAD)):
        group_col = st.selectbox(
            "Which column says the version?", cols,
            index=cols.index(preset["group_col"]) if preset else 0,
        )
        groups = sorted(df[group_col].astype(str).unique())
        if len(groups) < 2:
            st.error("That column needs at least two versions.")
            st.stop()
        control = st.selectbox(
            "Old version (control)", groups,
            index=groups.index(preset["control"]) if preset else 0,
        )
        others = [g for g in groups if g != control]
        treatment = st.selectbox(
            "New version (treatment)", others,
            index=others.index(preset["treatment"]) if preset and preset["treatment"] in others else 0,
        )
        numeric = [c for c in cols if c != group_col
                   and (pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool)]
        metric_names = st.multiselect(
            "What did you measure?", numeric,
            default=list(preset["metrics"]) if preset else numeric[:1],
        )
        if not metric_names:
            st.info("Pick at least one measurement.")
            st.stop()
        metrics = {m: (preset.get("metrics", {}).get(m) or guess_kind(df[m].astype(float)))
                   for m in metric_names}
        primary = st.selectbox(
            "Main goal (decide on this one)", metric_names,
            index=metric_names.index(preset["primary"]) if preset and preset["primary"] in metric_names else 0,
            help="Pick it before looking at results, so you can't cherry-pick.",
        )
        guardrails = st.multiselect(
            "Must not get worse", [m for m in metric_names if m != primary],
            default=[g for g in preset.get("guardrails", []) if g in metric_names and g != primary],
        )
        covariates = st.multiselect(
            "Data from before the test (optional, for CUPED)",
            [c for c in cols if c not in (group_col, *metric_names)],
            default=preset.get("covariates", []),
            help="E.g. each user's spending last month. Never use anything measured during the test.",
        )
        alpha = st.select_slider(
            "How strict? (significance level)", [0.01, 0.05, 0.10], value=0.05,
            help="0.05 is the usual choice. Smaller = stricter.",
        )

labels = {m: (preset["labels"][m] if preset and m in preset.get("labels", {}) else m) for m in metric_names}
old_name, new_name = (preset["versions"][0], preset["versions"][1]) if preset else (control, treatment)


# --------------------------------------------------------------------- analysis

data = df[df[group_col].astype(str).isin([control, treatment])].copy()
data[group_col] = data[group_col].astype(str)


@st.cache_data(show_spinner="Running the analysis…")
def run(data, group_col, control, treatment, metrics, primary, guardrails, covariates, alpha):
    return analyze(
        data, group_col, control, treatment, metrics,
        primary=primary, guardrails=guardrails, covariates=covariates or None, alpha=alpha,
    )


try:
    res: ExperimentResult = run(
        data, group_col, control, treatment, metrics, primary, tuple(guardrails), tuple(covariates), alpha
    )
except (ValueError, KeyError) as e:
    st.error(f"Can't analyse this setup: {e}")
    st.stop()


def fmt(r, x: float) -> str:
    if r.is_rate:
        return f"{x:.2%}" if x < 0.1 else f"{x:.1%}"
    return f"{x:,.3g}"


def pct(x: float) -> str:
    """Probability for display; never claims 100% or 0% certainty."""
    return ">99.9%" if x > 0.999 else "<0.1%" if x < 0.001 else f"{x:.1%}"


# ------------------------------------------------------------------------ simple view

st.title("🧪 Did the change work?")
st.caption(("An A/B test splits users into two groups: one sees the old version, one sees the new. "
    "This tool compares them and tells you, in plain words, whether the new version is better."))

if preset:
    st.info(preset["blurb"])

p = res.metrics[primary]
b = res.bayes.get(primary)
pl = labels[primary]

answer = {
    Decision.SHIP: (st.success, "✅", "Ship the new version."),
    Decision.DONT_SHIP: (st.error, "❌", "Don't ship the new version."),
    Decision.NO_CLEAR_WINNER: (st.info, "➖", "No clear winner yet."),
    Decision.INVESTIGATE: (st.warning, "⚠️", "Fix the test first."),
}
box, icon, headline = answer[res.decision]
harmed = [g for g in res.guardrails if res.metrics[g].is_significant and res.metrics[g].diff < 0]
if res.decision == Decision.INVESTIGATE:
    why = ("The two groups ended up with very different numbers of users, which usually means "
            "something broke. The results below can't be trusted until that's fixed.")
elif harmed:
    why = f"It made **{labels[harmed[0]]}** worse, and that must not get worse."
else:
    why = (f"**{pl}**: {fmt(p, p.control_mean)} with the old version vs "
            f"**{fmt(p, p.treatment_mean)}** with the new one.")
box(f"### {icon} {headline}\n{why}")

st.subheader("How we got there, in 3 questions")
q1, q2, q3 = st.columns(3)

s = res.srm
share_c, share_t = s.observed_ratios
with q1.container(border=True):
    st.markdown("**1. Was the test fair?**")
    mark = {"ok": "✅", "warning": "🟡", "mismatch": "❌"}[s.status]
    msg = {
        "ok": "Yes. Users were split evenly between the two versions, as planned.",
        "warning": ("Mostly. The split is a bit uneven, worth a quick check, but not enough to "
                     "throw the results out."),
        "mismatch": "No. One group got far more users than planned, so something likely broke.",
    }[s.status]
    st.markdown(f"## {mark}")
    st.markdown(msg)
    st.caption(f"Split: {share_c:.1%} old / {share_t:.1%} new")

with q2.container(border=True):
    st.markdown("**2. Did it make a real difference?**")
    if p.is_significant:
        st.markdown(f"## {'📈' if p.diff > 0 else '📉'} {p.relative_lift:+.1%}")
        st.markdown((f"Yes. {pl} {'went up' if p.diff > 0 else 'dropped'} by {abs(p.relative_lift):.1%}. A gap this big is very "
                      f"unlikely to be luck."))
    else:
        st.markdown(f"## 🤷 {p.relative_lift:+.1%}")
        st.markdown((f"Can't tell. {pl} moved a little, but random luck could easily cause a gap "
                      f"that size."))
    lo, hi = p.relative_ci
    st.caption(f"Likely true change: {lo:+.1%} to {hi:+.1%}")

with q3.container(border=True):
    st.markdown("**3. How sure are we?**")
    if b:
        better = b.prob_treatment_better
        if better >= 0.5:
            st.markdown(f"## 🎯 {pct(better)}")
            st.markdown(f"chance the new version is truly **better** on \"{pl}\".")
        else:
            st.markdown(f"## 🎯 {pct(1 - better)}")
            st.markdown(f"chance the new version is truly **worse** on \"{pl}\".")
        st.caption("Above 95% means we're quite sure.")


# ---------------------------------------------------------------- side-by-side bars

st.subheader("Old vs new, side by side")
order = [primary, *[m for m in metric_names if m != primary]]
bar_cols = st.columns(len(order))
for col, m in zip(bar_cols, order):
    r = res.metrics[m]
    vals = [r.control_mean, r.treatment_mean]
    texts = [fmt(r, v) for v in vals]
    fig = go.Figure(go.Bar(
        x=[old_name, new_name], y=vals, text=texts, textposition="outside",
        marker=dict(color=[GRAY, BLUE], cornerradius=4), width=0.55,
        textfont=dict(color=TEXT, size=15),
        hovertemplate="%{x}: %{text}<extra></extra>",
    ))
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False, font=dict(color=TEXT, size=13),
        yaxis=dict(visible=False, range=[0, max(vals) * 1.25]),
        xaxis=dict(tickfont=dict(color=TEXT_2)),
    )
    with col.container(border=True):
        tag = " · main goal" if m == primary else (" · must not drop" if m in res.guardrails else "")
        st.markdown(f"**{labels[m]}**{tag}")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        if r.is_significant:
            st.markdown("🔵 **Real difference**")
        else:
            st.markdown("⚪ **Could just be luck**")


# ------------------------------------------------------------------ technical details

# ------------------------------------------------------------------ effect chart

def base_layout(fig: go.Figure, height: int, xtitle: str) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=40),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=TEXT, size=13), showlegend=False,
        xaxis=dict(title=xtitle, gridcolor=GRID, zeroline=False, tickformat="+.1%",
                   title_font=dict(color=TEXT_2)),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", automargin=True),
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
    )
    return fig


def effect_chart(res: ExperimentResult) -> go.Figure:
    names = list(res.metrics)
    names.remove(res.primary)
    names = [res.primary, *names][::-1]  # primary on top
    fig = go.Figure()
    fig.add_vline(x=0, line_color=TEXT_2, line_width=1)
    for n in names:
        r = res.metrics[n]
        lo, hi = r.relative_ci
        color = BLUE if r.is_significant else GRAY
        label = n + (" (primary)" if n == res.primary else " (guardrail)" if n in res.guardrails else "")
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[label, label], mode="lines",
            line=dict(color=color, width=3), hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[r.relative_lift], y=[label], mode="markers+text",
            marker=dict(color=color, size=12, line=dict(color="white", width=2)),
            text=[f"{r.relative_lift:+.1%}"], textposition="top center",
            textfont=dict(color=TEXT),
            hovertemplate=(f"<b>{n}</b><br>Change: {r.relative_lift:+.2%}<br>"
                           f"95% CI: {lo:+.2%} to {hi:+.2%}<br>p = {r.p_value:.4f}<br>"
                           f"{'Significant' if r.is_significant else 'Within noise'}<extra></extra>"),
        ))
    base_layout(fig, 90 + 70 * len(names), "Relative change vs control (dot = estimate, bar = 95% confidence interval)")
    fig.update_yaxes(range=[-0.6, len(names) - 0.3])
    return fig



st.divider()
with st.expander("🔬 Technical details (for analysts)"):
    st.caption("Confidence intervals, p-values, the Bayesian posterior and CUPED.")

    st.markdown("**Relative change with 95% confidence intervals**")
    st.plotly_chart(effect_chart(res), width="stretch")
    st.caption("Blue = a real change (confidence interval doesn't cross zero). "
               "Gray = could be noise (interval crosses zero).")



    tabs = st.tabs(["📄 Plain-language report", "🎲 Bayesian view", "🔧 CUPED", "🗂 Data & numbers"])

    with tabs[0]:
        report = res.to_markdown()
        st.markdown(report.split("\n", 2)[2])  # drop the H1, the page already has a title
        st.download_button("Download report (.md)", report, file_name="experiment_report.md")

    with tabs[1]:
        st.markdown("Instead of *\"is it significant?\"*, this asks **\"how likely is the new "
                    "version to be better, and what do we risk if we're wrong?\"**")
        m = st.selectbox("Metric", list(res.bayes), key="bayes_metric")
        bb, rr = res.bayes[m], res.metrics[m]
        base = rr.control_mean or 1.0
        # Large-sample posteriors are close to normal; draw the curve from the summary.
        sd = (bb.cred_high - bb.cred_low) / (2 * 1.959964)
        xs = np.linspace(bb.diff_mean - 4 * sd, bb.diff_mean + 4 * sd, 400)
        ys = np.exp(-0.5 * ((xs - bb.diff_mean) / sd) ** 2)
        rel = xs / base
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rel, y=np.where(xs <= 0, ys, np.nan), fill="tozeroy",
                                 line=dict(color=ORANGE, width=2), fillcolor="rgba(244,114,48,0.25)",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=rel, y=np.where(xs >= 0, ys, np.nan), fill="tozeroy",
                                 line=dict(color=BLUE, width=2), fillcolor="rgba(37,125,224,0.25)",
                                 hoverinfo="skip"))
        fig.add_vline(x=0, line_color=TEXT_2, line_width=1)
        fig.add_annotation(x=rel[np.argmax(ys)], y=1.08, showarrow=False,
                           text=f"<b>{bb.prob_treatment_better:.1%}</b> chance treatment is better (blue area)",
                           font=dict(color=TEXT))
        base_layout(fig, 320, "Plausible true change vs control")
        fig.update_yaxes(visible=False, range=[0, 1.18])
        st.plotly_chart(fig, width="stretch")
        unit = (lambda x: f"{x * 100:.2f} pp") if rr.is_rate else (lambda x: f"{x:,.3g}")
        k1, k2, k3 = st.columns(3)
        k1.metric("Chance treatment is better", f"{bb.prob_treatment_better:.1%}")
        k2.metric("Expected loss if we ship", unit(bb.expected_loss_ship),
                  help="Average amount lost across all plausible outcomes, counting zero where shipping was right.")
        k3.metric("Expected loss if we don't", unit(bb.expected_loss_keep))
        st.caption("Shown for intuition only. The decision above uses the rule fixed before the test.")

    with tabs[2]:
        if not res.cuped:
            st.info("Add pre-experiment columns in the sidebar to use CUPED. "
                    "Try the *Online shop* demo to see it in action.")
        else:
            st.markdown("CUPED subtracts the part of each metric that was **predictable before "
                        "the test**, so the remaining comparison is less noisy.")
            rows = []
            for name, cr in res.cuped.items():
                u, a = cr.unadjusted, cr.adjusted
                rows.append(dict(metric=name, u=u, a=a, cr=cr))
            fig = go.Figure()
            for i, row in enumerate(rows[::-1]):
                for r, color, lab, off in [(row["u"], GRAY, "Without CUPED", 0.18), (row["a"], BLUE, "With CUPED", -0.18)]:
                    lo, hi = r.relative_ci
                    y = i + off
                    fig.add_trace(go.Scatter(x=[lo, hi], y=[y, y], mode="lines", line=dict(color=color, width=3),
                                             hoverinfo="skip"))
                    fig.add_trace(go.Scatter(
                        x=[r.relative_lift], y=[y], mode="markers",
                        marker=dict(color=color, size=11, line=dict(color="white", width=2)),
                        hovertemplate=f"<b>{row['metric']} · {lab}</b><br>95% CI {lo:+.2%} to {hi:+.2%}"
                                      f"<br>p = {r.p_value:.4f}<extra></extra>"))
                    fig.add_annotation(x=hi, y=y, text=lab, showarrow=False, xanchor="left", xshift=8,
                                       font=dict(color=TEXT_2, size=12))
            fig.add_vline(x=0, line_color=TEXT_2, line_width=1)
            base_layout(fig, 120 + 110 * len(rows), "Relative change vs control, 95% confidence interval")
            fig.update_yaxes(tickvals=list(range(len(rows))), ticktext=[r["metric"] for r in rows[::-1]])
            st.plotly_chart(fig, width="stretch")
            cols_ = st.columns(len(rows))
            for col, row in zip(cols_, rows):
                cr = row["cr"]
                col.metric(f"{row['metric']}: noise removed", f"{cr.variance_reduction:.0%}",
                           f"worth {cr.sample_size_multiplier:.2f}x the users", delta_color="off", delta_arrow="off")
            if any(r["cr"].variance_reduction < 0.05 for r in rows):
                st.caption("Under 5% means the pre-experiment data barely predicts the metric, "
                           "so CUPED can't help much here.")

    with tabs[3]:
        st.markdown("**Every test that was run**")
        st.dataframe(res.to_frame().round(5), width="stretch", hide_index=True)
        st.markdown(f"**Data preview** ({len(data):,} rows used)")
        st.dataframe(data.head(200), width="stretch", hide_index=True)
