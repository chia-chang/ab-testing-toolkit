"""The "Technical details" section: charts and tables for analysts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from abkit.experiment import ExperimentResult

from app_ui import BAD, GOOD, NEUTRAL

GOOD_C, BAD_C, GRAY = GOOD[0], BAD[0], NEUTRAL[0]
TEXT, TEXT_2, GRID = "#1d1d1b", "#6f685f", "#ebe6de"


def ci_label(res: ExperimentResult) -> str:
    return f"{1 - res.alpha:.0%} confidence interval"


def base_layout(fig: go.Figure, height: int, xtitle: str) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=40),
        plot_bgcolor="#faf8f5", paper_bgcolor="#faf8f5",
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
        color = (GOOD_C if r.diff > 0 else BAD_C) if r.is_significant else GRAY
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
                           f"{ci_label(res)}: {lo:+.2%} to {hi:+.2%}<br>p = {r.p_value:.4f}<br>"
                           f"{'Significant' if r.is_significant else 'Within noise'}<extra></extra>"),
        ))
    base_layout(fig, 90 + 70 * len(names), f"Relative change vs control (dot = estimate, bar = {ci_label(res)})")
    fig.update_yaxes(range=[-0.6, len(names) - 0.3])
    return fig



def render_technical(res: ExperimentResult, data: pd.DataFrame) -> None:
    with st.expander("Technical details (for analysts)"):
        st.caption("Confidence intervals, p-values, the Bayesian posterior and CUPED.")

        st.markdown(f"**Relative change with {ci_label(res)}s**")
        st.plotly_chart(effect_chart(res), width="stretch")
        st.caption("Green or red = a real change (confidence interval doesn't cross zero). "
                   "Gray = could be noise (interval crosses zero).")



        tabs = st.tabs([":material/article: Plain-language report", ":material/casino: Bayesian view",
                        ":material/tune: CUPED", ":material/table_chart: Data & numbers"])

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
            sd = (bb.cred_high - bb.cred_low) / (2 * 1.959964)  # credible intervals are 95%
            xs = np.linspace(bb.diff_mean - 4 * sd, bb.diff_mean + 4 * sd, 400)
            ys = np.exp(-0.5 * ((xs - bb.diff_mean) / sd) ** 2)
            rel = xs / base
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rel, y=np.where(xs <= 0, ys, np.nan), fill="tozeroy",
                                     line=dict(color=BAD_C, width=2), fillcolor="rgba(196,123,114,0.25)",
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=rel, y=np.where(xs >= 0, ys, np.nan), fill="tozeroy",
                                     line=dict(color=GOOD_C, width=2), fillcolor="rgba(127,156,114,0.25)",
                                     hoverinfo="skip"))
            fig.add_vline(x=0, line_color=TEXT_2, line_width=1)
            fig.add_annotation(x=rel[np.argmax(ys)], y=1.08, showarrow=False,
                               text=f"<b>{bb.prob_treatment_better:.1%}</b> chance treatment is better (green area)",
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
                st.info("CUPED needs one row per person plus data from before the test (e.g. last "
                        "month's spending). Pick those columns under *Decision rules*, or open the "
                        "*Checkout (simulated)* example to see it in action.")
            else:
                st.markdown("CUPED subtracts the part of each metric that was **predictable before "
                            "the test**, so the remaining comparison is less noisy.")
                rows = []
                for name, cr in res.cuped.items():
                    u, a = cr.unadjusted, cr.adjusted
                    rows.append(dict(metric=name, u=u, a=a, cr=cr))
                fig = go.Figure()
                for i, row in enumerate(rows[::-1]):
                    for r, color, lab, off in [(row["u"], GRAY, "Without CUPED", 0.18), (row["a"], GOOD_C, "With CUPED", -0.18)]:
                        lo, hi = r.relative_ci
                        y = i + off
                        fig.add_trace(go.Scatter(x=[lo, hi], y=[y, y], mode="lines", line=dict(color=color, width=3),
                                                 hoverinfo="skip"))
                        fig.add_trace(go.Scatter(
                            x=[r.relative_lift], y=[y], mode="markers",
                            marker=dict(color=color, size=11, line=dict(color="white", width=2)),
                            hovertemplate=f"<b>{row['metric']} · {lab}</b><br>{ci_label(res)} {lo:+.2%} to {hi:+.2%}"
                                          f"<br>p = {r.p_value:.4f}<extra></extra>"))
                        fig.add_annotation(x=hi, y=y, text=lab, showarrow=False, xanchor="left", xshift=8,
                                           font=dict(color=TEXT_2, size=12))
                fig.add_vline(x=0, line_color=TEXT_2, line_width=1)
                base_layout(fig, 120 + 110 * len(rows), f"Relative change vs control, {ci_label(res)}")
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
