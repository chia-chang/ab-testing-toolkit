"""abkit web app: upload an experiment, get a trustworthy read-out.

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
    "Cookie Cats: mobile game gate (real data)": dict(
        loader=load_cookie_cats,
        group_col="version", control="gate_30", treatment="gate_40",
        metrics={"retention_7": "binary", "retention_1": "binary", "sum_gamerounds": "continuous"},
        primary="retention_7", guardrails=["retention_1"], covariates=[],
        blurb="90,189 players. The first gate (wait or pay to continue) was moved from "
              "level 30 to level 40. Did more players come back?",
    ),
    "Hillstrom: marketing email (real data)": dict(
        loader=load_hillstrom,
        group_col="segment", control="No E-Mail", treatment="Mens E-Mail",
        metrics={"conversion": "binary", "visit": "binary", "spend": "continuous"},
        primary="conversion", guardrails=[],
        covariates=["recency", "history", "mens", "womens", "newbie", "channel"],
        blurb="Retail customers randomly got a men's merchandise email or nothing. "
              "Pre-campaign customer data is used for CUPED.",
    ),
    "Online shop: CUPED showcase (simulated)": dict(
        loader=lambda: simulate_shop(),
        group_col="group", control="control", treatment="treatment",
        metrics={"spend": "continuous"},
        primary="spend", guardrails=[], covariates=["pre_spend"],
        blurb="Synthetic data: the treatment truly lifts spend by 2%, and last month's "
              "spend strongly predicts this month's. Shows what CUPED buys you.",
    ),
}
UPLOAD = "Upload my own CSV"


@st.cache_data(show_spinner="Loading data…")
def load_preset(name: str) -> pd.DataFrame:
    return PRESETS[name]["loader"]()


def guess_kind(s: pd.Series) -> str:
    vals = pd.unique(s.dropna())
    return "binary" if len(vals) <= 2 and set(map(float, vals)) <= {0.0, 1.0} else "continuous"


# ---------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("1 · Data")
    source = st.radio("Experiment", [*PRESETS, UPLOAD], label_visibility="collapsed")

    if source == UPLOAD:
        file = st.file_uploader("CSV with one row per user", type="csv")
        st.caption("Needs a column naming each user's group, plus one column per metric "
                   "(0/1 for yes/no metrics, numbers otherwise).")
        if file is None:
            st.stop()
        df = pd.read_csv(file)
        preset = {}
    else:
        preset = PRESETS[source]
        df = load_preset(source)
        st.caption(preset["blurb"])

    st.header("2 · Setup")
    cols = list(df.columns)
    group_col = st.selectbox(
        "Group column", cols,
        index=cols.index(preset["group_col"]) if preset else 0,
        help="Which column says whether a user saw version A or B.",
    )
    groups = sorted(df[group_col].astype(str).unique())
    if len(groups) < 2:
        st.error("The group column needs at least two groups.")
        st.stop()
    control = st.selectbox(
        "Control (the current version)", groups,
        index=groups.index(preset["control"]) if preset else 0,
    )
    treatment = st.selectbox(
        "Treatment (the new version)", [g for g in groups if g != control],
        index=[g for g in groups if g != control].index(preset["treatment"])
        if preset and preset["treatment"] != control else 0,
    )

    numeric = [c for c in cols if c != group_col
               and (pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool)]
    metric_names = st.multiselect(
        "Metrics", numeric,
        default=list(preset["metrics"]) if preset else numeric[:1],
        help="What you measured for each user.",
    )
    if not metric_names:
        st.info("Pick at least one metric.")
        st.stop()
    metrics = {m: (preset.get("metrics", {}).get(m) or guess_kind(df[m].astype(float)))
               for m in metric_names}

    primary = st.selectbox(
        "Primary metric", metric_names,
        index=metric_names.index(preset["primary"]) if preset and preset["primary"] in metric_names else 0,
        help="The one metric the decision is based on. Choose it before looking at results.",
    )
    guardrails = st.multiselect(
        "Guardrails (must not get worse)", [m for m in metric_names if m != primary],
        default=[g for g in preset.get("guardrails", []) if g in metric_names and g != primary],
    )
    covariates = st.multiselect(
        "Pre-experiment columns for CUPED (optional)",
        [c for c in cols if c not in (group_col, *metric_names)],
        default=preset.get("covariates", []),
        help="Facts about users from before the test started, like last month's spend. "
             "Never use anything measured during the test.",
    )
    alpha = st.select_slider("Significance level α", [0.01, 0.05, 0.10], value=0.05)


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


# ------------------------------------------------------------------------ header

st.title("🧪 A/B test analyzer")
st.caption(f"**{treatment}** (treatment) vs **{control}** (control) · "
           f"{len(data):,} users · checks the split, measures every metric, then decides.")

banner = {
    Decision.SHIP: (st.success, "✅ **Ship it.** The new version wins on the primary metric."),
    Decision.DONT_SHIP: (st.error, "❌ **Don't ship.** The new version makes things worse."),
    Decision.NO_CLEAR_WINNER: (st.info, "➖ **No clear winner.** The data can't tell the versions apart yet."),
    Decision.INVESTIGATE: (st.warning, "⚠️ **Investigate first.** The traffic split is broken, so no result can be trusted."),
}
fn, text = banner[res.decision]
fn(text)

p = res.metrics[primary]
b = res.bayes.get(primary)
srm_label = {"ok": "Healthy", "warning": "Borderline", "mismatch": "Broken"}[res.srm.status]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Traffic split (SRM)", srm_label, f"p = {res.srm.p_value:.4f}", delta_color="off", delta_arrow="off",
          help="Is the A/B split what we designed? A broken split invalidates everything else.")
fmt = (lambda x: f"{x:.2%}") if p.is_rate else (lambda x: f"{x:,.3g}")
c2.metric(f"{primary} · treatment", fmt(p.treatment_mean), f"control: {fmt(p.control_mean)}",
          delta_color="off", delta_arrow="off")
c3.metric("Relative change", f"{p.relative_lift:+.1%}",
          "significant" if p.is_significant else "within noise", delta_color="off", delta_arrow="off",
          help=f"p = {p.p_value:.4f}. Significant means p < {alpha}.")
if b:
    c4.metric("Chance new version is better", f"{b.prob_treatment_better:.1%}",
              help="Bayesian view: how likely the treatment truly beats the control.")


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


st.subheader("How much did each metric move?")
st.plotly_chart(effect_chart(res), width="stretch")
st.caption("Blue = a real change (confidence interval doesn't cross zero). "
           "Gray = could be noise (interval crosses zero).")


# ------------------------------------------------------------------------- tabs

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
