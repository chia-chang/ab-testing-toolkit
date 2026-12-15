"""abkit web app: upload an experiment, get a plain answer.

The page is built for someone who has never run an A/B test: a one-sentence
answer first, then three questions anyone can follow (rendered as soft
HTML cards from app_ui.py), and the statistics
tucked away for analysts who want to check the work.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abkit import analyze
from abkit.datasets import load_cookie_cats, load_hillstrom, simulate_shop
from abkit.prep import guess_group_col, is_id_like, tidy_upload
from abkit.experiment import ExperimentResult

import app_ui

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
TOTALS = "totals"
MAX_TOTAL_USERS = 5_000_000


@st.cache_data(show_spinner="Loading data…")
def load_preset(key: str) -> pd.DataFrame:
    return PRESETS[key]["loader"]()


def guess_kind(s: pd.Series) -> str:
    vals = pd.unique(s.dropna())
    return "binary" if len(vals) <= 2 and set(map(float, vals)) <= {0.0, 1.0} else "continuous"


# ---------------------------------------------------------------------- sidebar

SAMPLE_CSV = (
    "user_id,version,signed_up,minutes_on_site\n"
    "1,old,0,3.2\n2,new,1,7.5\n3,old,1,5.0\n4,new,0,1.4\n5,old,0,2.8\n6,new,1,6.1\n"
)

st.html(app_ui.CSS)

with st.sidebar:
    st.header("Experiment")
    options = [*PRESETS, UPLOAD, TOTALS]
    source = st.radio(
        "experiment", options, label_visibility="collapsed",
        format_func=lambda k: {UPLOAD: "Upload my own CSV", TOTALS: "I only have totals"}.get(k)
        or PRESETS[k]["title"],
    )
    advanced = st.expander("Advanced settings")

preset: dict = PRESETS.get(source, {})

# ------------------------------------------------------------- totals: no file needed

if source == TOTALS:
    st.html(app_ui.header(
        "Analyse your A/B test from totals",
        "No file needed. If your tool only shows how many people were in each version and how "
        "many of them converted, type those numbers in.",
    ))
    with st.container(border=True):
        st.markdown("##### ① What did you measure?")
        metric_label = st.text_input("Name of the yes/no outcome", "Signed up",
                                     help="E.g. bought something, clicked, signed up.")
        st.markdown("##### ② Your numbers")
        c_old, c_new = st.columns(2)
        with c_old:
            old_name = st.text_input("Old version name", "Old")
            n_old = st.number_input("People who saw it", min_value=0, value=5000, step=100, key="n_old")
            k_old = st.number_input(f"…of whom: {metric_label.lower()}", min_value=0, value=450, step=10, key="k_old")
        with c_new:
            new_name = st.text_input("New version name", "New")
            n_new = st.number_input("People who saw it", min_value=0, value=5000, step=100, key="n_new")
            k_new = st.number_input(f"…of whom: {metric_label.lower()}", min_value=0, value=520, step=10, key="k_new")
        st.caption("With totals only, the fairness check, the significance test and the Bayesian view "
                   "all work. CUPED and the bootstrap need one row per user, so they're skipped.")
    if k_old > n_old or k_new > n_new:
        st.error("The number who converted can't be bigger than the number of people.")
        st.stop()
    if n_old + n_new > MAX_TOTAL_USERS:
        st.error(f"Totals mode supports up to {MAX_TOTAL_USERS:,} people in all.")
        st.stop()
    if old_name.strip() == new_name.strip():
        st.error("Give the two versions different names.")
        st.stop()
    # Expanding totals into 0/1 rows gives exactly the same z-test, SRM and Beta posterior
    # as working from the totals directly, and lets the rest of the app stay unchanged.
    df = pd.DataFrame({
        "version": [old_name] * int(n_old) + [new_name] * int(n_new),
        "outcome": np.r_[np.ones(int(k_old)), np.zeros(int(n_old - k_old)),
                          np.ones(int(k_new)), np.zeros(int(n_new - k_new))],
    })
    preset = dict(group_col="version", control=old_name, treatment=new_name,
                  metrics={"outcome": "binary"}, primary="outcome", guardrails=[], covariates=[],
                  labels={"outcome": metric_label}, versions=(old_name, new_name))

# ------------------------------------------------------------- upload: guided setup

if source == UPLOAD:
    st.html(app_ui.header(
        "Analyse your own A/B test",
        "Two quick steps. Your file stays in this session and isn't stored anywhere.",
    ))
    with st.container(border=True):
        st.markdown("##### ① Upload your data")
        st.caption("One row per user: a column saying which version they saw, plus one column "
                   "per thing you measured (0/1 for yes/no, numbers otherwise).")
        c1, c2 = st.columns([3, 1])
        file = c1.file_uploader("CSV file", type="csv", label_visibility="collapsed")
        c2.download_button("Download an example CSV", SAMPLE_CSV, file_name="example_ab_test.csv",
                           width="stretch")
    if file is None:
        st.stop()
    df = tidy_upload(pd.read_csv(file))
    core = st.container(border=True)
    core.markdown("##### ② Tell us about your data")
elif source in PRESETS:
    df = load_preset(source)
    core = advanced
else:
    core = advanced

cols = list(df.columns)
with core:
    if source == UPLOAD:
        left, right = st.columns(2)
    else:
        left = right = st.container()
    with left:
        group_col = st.selectbox(
            "Which column says the version?", cols,
            index=cols.index(preset["group_col"] if preset else guess_group_col(df)),
        )
        groups = sorted(df[group_col].dropna().astype(str).unique())
        if len(groups) < 2:
            st.error("That column needs at least two versions.")
            st.stop()
        control = st.selectbox(
            "Old version (control)", groups,
            index=groups.index(preset["control"]) if preset else next(
                (i for i, g in enumerate(groups) if re.search(r"old|control|^a$|base", g, re.I)), 0),
        )
        others = [g for g in groups if g != control]
        treatment = st.selectbox(
            "New version (treatment)", others,
            index=others.index(preset["treatment"]) if preset and preset["treatment"] in others else 0,
        )
    with right:
        numeric = [c for c in cols if c != group_col
                   and (pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool)]
        default_metrics = [c for c in numeric if not is_id_like(df, c)]
        metric_names = st.multiselect(
            "What did you measure?", numeric,
            default=list(preset["metrics"]) if preset else default_metrics[:4],
        )
        if not metric_names:
            st.info("Pick at least one measurement.")
            st.stop()
        primary = st.selectbox(
            "Main goal (the decision is based on this)", metric_names,
            index=metric_names.index(preset["primary"]) if preset and preset["primary"] in metric_names else 0,
            help="Pick it before looking at results, so you can't cherry-pick.",
        )
metrics = {m: (preset.get("metrics", {}).get(m) or guess_kind(df[m].astype(float))) for m in metric_names}

with advanced:
    guardrails = st.multiselect(
        "Must not get worse", [m for m in metric_names if m != primary],
        default=[g for g in preset.get("guardrails", []) if g in metric_names and g != primary],
        help="If one of these gets significantly worse, the answer is 'don't ship'.",
    )
    covariates = st.multiselect(
        "Data from before the test (for CUPED)",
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
smallest = data[group_col].value_counts().min()
if smallest < 30:
    st.warning(f"One of the versions has only {smallest} users. Check that the version column and the "
               "two versions are right; an A/B test needs at least a few dozen users per version.")
    st.stop()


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


# ------------------------------------------------------------------------ results

if source in PRESETS:
    st.html(app_ui.header("Did the change work?", preset["blurb"]))
else:
    st.markdown("##### ③ Your results")
st.html(app_ui.results(res, labels, old_name, new_name))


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
