"""abkit web app: plan an A/B test, then read its result in plain words.

The page is built for someone who has never run an A/B test.

A home page asks what you want to do; tabs at the top switch between:

* **Plan a test**: how many people and days a test needs (plan_page.py).
* **Analyze results**: upload a CSV or type in totals, get one answer and the
  three checks behind it (soft HTML cards from app_ui.py).
* **Examples**: the same analysis on real and simulated datasets.

The statistics stay tucked away in an expander for analysts (technical.py).

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st

from abkit import analyze, analyze_multi
from abkit.datasets import load_cookie_cats, load_hillstrom, simulate_pricing, simulate_shop
from abkit.experiment import ExperimentResult
from abkit.prep import (
    expand_totals, guess_count_col, guess_group_col, is_id_like, looks_aggregated, sum_totals, tidy_upload,
)

import app_ui
from plan_page import ALPHAS, render_plan
from technical import render_technical
from widgets import field_error, fix_summary, highlight, pills

st.set_page_config(page_title="abkit · A/B test planner & analyzer", page_icon=":material/science:", layout="wide")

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
        title="Online shop: sharper answers with CUPED",
        loader=lambda: simulate_shop(),
        group_col="group", control="control", treatment="treatment",
        metrics={"spend": "continuous"},
        primary="spend", guardrails=[], covariates=["pre_spend"],
        labels={"spend": "Money spent ($)"},
        versions=("Old checkout", "New checkout"),
        chip="Simulated data",
        blurb=("**Simulated data, 20,000 customers.** We built this data so the new checkout truly "
               "raises spending by 2%, and each customer's spending last month is known. The note "
               "under the metrics shows how much last month's data sharpens the answer."),
    ),
    "pricing": dict(
        title="Pricing page: three versions at once",
        loader=lambda: simulate_pricing(),
        group_col="version", control="current", treatments=["annual_first", "social_proof"],
        metrics={"subscribed": "binary", "kept_30d": "binary", "pages_viewed": "continuous"},
        primary="subscribed", guardrails=["kept_30d"], covariates=[],
        labels={
            "subscribed": "Subscribed",
            "kept_30d": "Still subscribed after 30 days",
            "pages_viewed": "Pages viewed",
        },
        names={"current": "Current page", "annual_first": "Annual plan first",
               "social_proof": "Customer reviews"},
        chip="Simulated data",
        blurb=("**Simulated data, 24,000 visitors.** The current pricing page was tested against two new "
               "versions at the same time: one shows the annual plan first, one adds customer reviews. "
               "We built the data so only “Annual plan first” truly helps. **Question: which version, "
               "if any, should we ship?**"),
    ),
}
PLAN, ANALYZE, EXAMPLES = "Plan", "Analyze", "Examples"
UPLOAD, TOTALS = "upload", "totals"
MAX_TOTAL_USERS = 5_000_000
MIN_PER_GROUP = 30


@st.cache_data(show_spinner="Loading data…")
def load_preset(key: str) -> pd.DataFrame:
    return PRESETS[key]["loader"]()


def guess_kind(s: pd.Series) -> str:
    vals = pd.unique(s.dropna())
    return "binary" if len(vals) <= 2 and set(map(float, vals)) <= {0.0, 1.0} else "continuous"


# ------------------------------------------------------------- sample files

@st.cache_data
def sample_per_person(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    """A realistic per-person export: yes/no outcome plus a continuous one."""
    rng = np.random.default_rng(seed)
    version = rng.choice(["old", "new"], n)
    new = version == "new"
    signed_up = rng.random(n) < np.where(new, 0.125, 0.10)
    minutes = rng.gamma(2.0, np.where(new, 2.6, 2.5)).round(1)
    return pd.DataFrame({"user_id": np.arange(1, n + 1), "version": version,
                         "signed_up": np.where(signed_up, "yes", "no"), "minutes_on_site": minutes})


@st.cache_data
def sample_daily(days: int = 14, seed: int = 7) -> pd.DataFrame:
    """A typical analytics export: one row per day per version, already totalled."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2026-12-01", periods=days):
        for v, rate in (("old", 0.09), ("new", 0.105)):
            visitors = int(rng.normal(700, 40))
            rows.append({"date": d.date().isoformat(), "version": v, "visitors": visitors,
                         "signups": int(rng.binomial(visitors, rate))})
    return pd.DataFrame(rows)


SAMPLES = {"per_person": ("one row per person", sample_per_person),
           "daily": ("one row per day", sample_daily)}

FORMAT_GUIDE = """
**Format A · one row per person** (best: every analysis works)

| user_id | version | signed_up | minutes_on_site |
|---|---|---|---|
| 1 | old | no | 3.2 |
| 2 | new | yes | 7.5 |

Yes/no columns can be written as `yes`/`no`, `TRUE`/`FALSE` or `1`/`0`.

**Format B · each row is a total**, e.g. one row per day per version (common in analytics exports)

| date | version | visitors | signups |
|---|---|---|---|
| 12-01 | old | 700 | 61 |
| 12-01 | new | 690 | 75 |

The app adds the rows up per version. Only yes/no outcomes (counts) can be analysed this way.

**Only have four numbers?** Pick *Just the totals* above.
"""

# Streamlit forgets a widget's value once the widget isn't drawn. Writing these keys back on
# every run keeps the typed-in totals when the user visits another mode and comes back.
TOTALS_DEFAULTS = {"t_metric": "Signed up", "t_old": "Old", "t_new": "New",
                   "t_n_old": 5000, "t_k_old": 450, "t_n_new": 5000, "t_k_new": 520}
for _k in TOTALS_DEFAULTS:
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]


def reset_totals() -> None:
    for k, v in TOTALS_DEFAULTS.items():
        st.session_state[k] = v


# ------------------------------------------------------------------ navigation

st.html(app_ui.CSS)

HOME = "Home"
NAV = {HOME: ":material/home: Home", PLAN: ":material/event_note: Plan a test",
       ANALYZE: ":material/insights: Analyze results", EXAMPLES: ":material/auto_awesome: Examples"}
EXAMPLE_TABS = {"cookie": ":material/sports_esports: Mobile game", "hillstrom": ":material/mail: Marketing email",
                "shop": ":material/shopping_bag: Checkout (simulated)",
                "pricing": ":material/sell: Pricing (3 versions)"}


def go(m: str) -> None:
    st.session_state["mode"] = m


brand, nav = st.columns([1, 2.4], vertical_alignment="center")
brand.html('<div class="brand"><span class="brand-mark ms" aria-hidden="true">science</span>abkit<span class="brand-sub">A/B tests, explained</span></div>')
# The home page's own cards are the navigation there, so the tabs only appear on other pages.
if st.session_state.get("mode", HOME) == HOME:
    mode = HOME
else:
    mode = pills(nav, "Go to", list(NAV), key="mode", default=HOME, format_func=NAV.get,
                 label_visibility="collapsed")

if mode == HOME:
    st.html(app_ui.header(
        "What do you want to do?",
        "An A/B test shows two versions of something to different people and checks which works "
        "better. Pick where you are:",
    ))
    cards = [
        (PLAN, "event_note", "Plan a test", "Find out how many people and how many days you need, before you launch.",
         "Before the test"),
        (ANALYZE, "insights", "Analyze my results", "Upload a file or type in four numbers. Get a plain answer: "
         "ship it or not, and why.", "After the test"),
        (EXAMPLES, "auto_awesome", "See an example", "Explore finished analyses of real tests, like a mobile game "
         "and a marketing email.", "Just curious"),
    ]
    for col, (m, icon, title, text, when) in zip(st.columns(3), cards):
        with col.container(border=True, key=f"card_land_{m}"):
            st.html(app_ui.landing_card(icon, title, text, when, app_ui.TONES[m]))
            st.button("Start →", key=f"go_{m}", on_click=go, args=(m,), width="stretch")
    st.stop()

if mode == PLAN:
    render_plan()
    st.stop()

if mode == ANALYZE:
    st.html(app_ui.header(
        "Analyze your results",
        "Your data stays in this session and isn't stored anywhere.",
    ))
    source = pills(
        st, "How do you have your results?", [UPLOAD, TOTALS], key="analyze_source", default=UPLOAD,
        format_func={UPLOAD: ":material/upload_file: A CSV file", TOTALS: ":material/calculate: Just the totals (4 numbers)"}.get,
    )
else:
    source = pills(st, "Pick an example", list(PRESETS), key="example", default="cookie",
                   format_func=EXAMPLE_TABS.get, label_visibility="collapsed")

preset: dict = dict(PRESETS.get(source, {}))
fixed_columns = source in PRESETS  # column choices hidden: they're part of the dataset

if source in PRESETS:
    df = load_preset(source)
    st.html(app_ui.header("Did the change work?", preset["blurb"], chip=preset.get("chip")))

# ------------------------------------------------------------- totals: no file needed

if source == TOTALS:
    for k, v in TOTALS_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    with st.container(border=True, key="card_1"):
        st.caption("If your tool only shows how many people saw each version and how many of them "
                   "converted, type those numbers in.")
        st.markdown("##### ① What did you measure?")
        metric_label = st.text_input("Name of the yes/no outcome", key="t_metric",
                                     help="E.g. bought something, clicked, signed up.") or "Converted"
        st.markdown("##### ② Your numbers")
        c_old, c_new = st.columns(2)
        problems, bad_keys = [], []

        def bad(where, key: str, short: str) -> None:
            bad_keys.append(key)
            problems.append(short)
            field_error(where, short)

        values = {}
        for col, side, label in ((c_old, "old", "Old"), (c_new, "new", "New")):
            with col:
                name = st.text_input(f"{label} version name", key=f"t_{side}")
                n = st.number_input("People who saw it", min_value=0, step=100, key=f"t_n_{side}")
                if n < MIN_PER_GROUP:
                    bad(st, f"t_n_{side}", f"{label}: at least {MIN_PER_GROUP} people needed.")
                k = st.number_input(f"…of whom: {metric_label.lower()}", min_value=0, step=10, key=f"t_k_{side}")
                if k > n:
                    bad(st, f"t_k_{side}", f"{label}: can't be more than the {n:,} who saw it.")
                values[side] = (name, n, k)
        (old_name, n_old, k_old), (new_name, n_new, k_new) = values["old"], values["new"]
        if old_name.strip() == new_name.strip():
            bad(st, "t_new", "Give the two versions different names.")
        if not problems and (k_old + k_new == 0 or (k_old == n_old and k_new == n_new)):
            bad(st, "t_k_old", "Everyone (or no one) converted in both versions: nothing to compare.")
            bad_keys.append("t_k_new")
        if n_old + n_new > MAX_TOTAL_USERS:
            bad(st, "t_n_old", f"Totals mode supports up to {MAX_TOTAL_USERS:,} people in all.")
        st.button("Reset to example numbers", on_click=reset_totals)
        st.caption("With totals only, the fairness check, the significance test and the Bayesian view "
                   "all work. CUPED and the bootstrap need one row per person, so they're skipped.")
    if problems:
        highlight(bad_keys)
        title, body = fix_summary(problems)
        st.html(app_ui.plan_answer(title, body, app_ui.WARN, chip="Needs a fix", compact=True))
        st.stop()
    # Expanding totals into 0/1 rows gives exactly the same z-test, SRM and Beta posterior
    # as working from the totals directly, and lets the rest of the app stay unchanged.
    df = expand_totals(
        pd.DataFrame({"n": [n_old, n_new], "outcome": [k_old, k_new]}, index=[old_name, new_name]),
        "n", ["outcome"],
    )
    preset = dict(group_col="version", control=old_name, treatment=new_name,
                  metrics={"outcome": "binary"}, primary="outcome", guardrails=[], covariates=[],
                  labels={"outcome": metric_label}, versions=(old_name, new_name))
    fixed_columns = True

# ------------------------------------------------------------- upload: guided setup

if source == UPLOAD:
    with st.container(border=True, key="card_2"):
        st.markdown("##### ① Upload your data")
        st.caption("A CSV where one column says which version each row belongs to. "
                   "No file at hand? Load an example to see how it works.")
        file = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
        e1, e2 = st.columns(2)
        for col, (key, (name, make)) in zip((e1, e2), SAMPLES.items()):
            if col.button(f"Load example: {name}", key=f"load_{key}", width="stretch"):
                st.session_state["sample"] = key
        with st.expander("Which file layouts work? (with examples)"):
            st.markdown(FORMAT_GUIDE)
            d1, d2 = st.columns(2)
            for col, (key, (name, make)) in zip((d1, d2), SAMPLES.items()):
                col.download_button(f"Download: {name}", make().to_csv(index=False),
                                    file_name=f"example_{key}.csv", width="stretch")
    if file is not None:
        st.session_state.pop("sample", None)
        raw = pd.read_csv(file)
    elif st.session_state.get("sample"):
        key = st.session_state["sample"]
        raw = SAMPLES[key][1]()
        st.info(f"Showing the example file ({SAMPLES[key][0]}, {len(raw):,} rows). Upload your own CSV "
                "above to replace it.")
    else:
        st.stop()
    df = tidy_upload(raw)
    core = st.container(border=True, key="card_3")
    core.markdown("##### ② Check what the app found")
    cols = list(df.columns)
    with core:
        left, right = st.columns(2)
        up_group = left.selectbox(
            "Which column says the version?", cols, index=cols.index(guess_group_col(df)), key="up_group",
        )
        layout = right.radio(
            "What does each row represent?", ["One person", "A total (e.g. one day)"],
            index=1 if looks_aggregated(df, up_group) else 0, horizontal=True,
            help="The app guesses this from your columns. Open the guide above for examples.",
        )
    if layout.startswith("A total"):
        with core:
            num = [c for c in cols if c != up_group and pd.api.types.is_numeric_dtype(df[c])]
            if len(num) < 2:
                st.error("A totals file needs a column with the number of people and at least one "
                         "column counting an outcome.")
                st.stop()
            count_col = left.selectbox(
                "How many people are in each row?", num,
                index=num.index(guess_count_col(df, exclude=(up_group,))), key="up_count",
            )
            outcome_opts = [c for c in num if c != count_col]
            outcomes = right.multiselect("Which columns count an outcome (e.g. signups)?", outcome_opts,
                                         default=outcome_opts[:3], key="up_outcomes")
            if not outcomes:
                st.info("Pick at least one outcome column.")
                st.stop()
            try:
                totals = sum_totals(df, up_group, count_col, outcomes)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            if totals[count_col].sum() > MAX_TOTAL_USERS:
                st.error(f"Totals files support up to {MAX_TOTAL_USERS:,} people in all.")
                st.stop()
            groups_ = list(totals.index)
            control_ = left.selectbox("Old version (control)", groups_, key="up_control", index=next(
                (i for i, g in enumerate(groups_) if re.search(r"old|control|^a$|base", g, re.I)), 0))
            others_ = [g for g in groups_ if g != control_]
            treatments_ = left.multiselect("New version(s) to compare", others_, default=others_,
                                           key="up_treatments") if len(others_) > 1 else others_
            if not treatments_:
                st.info("Pick at least one new version.")
                st.stop()
            primary_ = right.selectbox("Main goal (the decision is based on this)", outcomes, key="up_primary")
            st.caption(f"Added up {len(df):,} rows into {int(totals[count_col].sum()):,} people. "
                       "CUPED and the bootstrap need one row per person, so they're skipped.")
        df = expand_totals(totals, count_col, outcomes)
        preset = dict(group_col="version", control=control_, treatments=list(treatments_),
                      metrics={c: "binary" for c in outcomes}, primary=primary_, guardrails=[],
                      covariates=[], labels={c: c for c in outcomes})
        fixed_columns = True
    else:
        preset = dict(group_col=up_group)
        cols = list(df.columns)
        with core:
            left, right = st.columns(2)
            group_col = up_group
            groups = sorted(df[group_col].dropna().astype(str).unique())
            if len(groups) < 2:
                st.error("That column needs at least two versions.")
                st.stop()
            with left:
                control = st.selectbox("Old version (control)", groups, index=next(
                    (i for i, g in enumerate(groups) if re.search(r"old|control|^a$|base", g, re.I)), 0))
                others = [g for g in groups if g != control]
                treatments = st.multiselect(
                    "New version(s) to compare", others, default=others,
                    help="Pick several to compare them all with the old version at once.",
                ) if len(others) > 1 else others
                if not treatments:
                    st.info("Pick at least one new version.")
                    st.stop()
            with right:
                numeric = [c for c in cols if c != group_col
                           and (pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == bool)]
                default_metrics = [c for c in numeric if not is_id_like(df, c)]
                metric_names = st.multiselect("What did you measure?", numeric, default=default_metrics[:4])
                if not metric_names:
                    st.info("Pick at least one measurement.")
                    st.stop()
                primary = st.selectbox("Main goal (the decision is based on this)", metric_names,
                                       help="Pick it before looking at results, so you can't cherry-pick.")

if fixed_columns:
    group_col, control = preset["group_col"], preset["control"]
    treatments = preset.get("treatments") or [preset["treatment"]]
    metric_names, primary = list(preset["metrics"]), preset["primary"]

cols = list(df.columns)
metrics = {m: (preset.get("metrics", {}).get(m) or guess_kind(df[m].astype(float))) for m in metric_names}

with st.expander("Decision rules (optional, sensible defaults are already set)"):
    rl, rr = st.columns(2)
    min_lift = rl.number_input(
        "Smallest improvement worth shipping (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5,
        help="Relative change. A real but tiny win below this reads 'Not worth shipping'. 0 = any real win.",
        key="min_lift",
    ) / 100
    alpha = pills(rr, "Significance level α (smaller = stricter)", list(ALPHAS), key="alpha", default=0.05,
                  format_func=ALPHAS.get)
    guard_options = [m for m in metric_names if m != primary]
    guardrails = rr.multiselect(
        "Must not get worse", guard_options,
        default=[g for g in preset.get("guardrails", []) if g in guard_options],
        help="If one of these gets significantly worse, the answer is 'don't ship'.",
    ) if guard_options else []
    if len(treatments) == 1:
        planned_share = rl.number_input(
            "Planned share in the new version (%)", min_value=0, max_value=100, value=50, step=5,
            help="The fairness check compares the real split with this. Most tests use 50%.",
            key="planned_share",
        ) / 100
    else:
        planned_share = 0.5
        rl.caption(f"With {len(treatments) + 1} versions, the fairness check assumes each got an equal share.")
    cov_options = [c for c in cols if c not in (group_col, *metric_names)]
    # Options that can't apply (one metric, or totals with no per-person data) are hidden, not shown empty.
    covariates = rr.multiselect(
        "Data from before the test (for CUPED)", cov_options,
        default=[c for c in preset.get("covariates", []) if c in cov_options],
        help="E.g. each user's spending last month. Never use anything measured during the test.",
    ) if cov_options else []

if not 0 < planned_share < 1:
    st.error(f"The planned share in the new version must be between 0% and 100% (you entered "
             f"{planned_share:.0%}), so both versions get people. Change it under Decision rules.")
    st.stop()

labels = {m: preset.get("labels", {}).get(m, m) for m in metric_names}
multi = len(treatments) > 1
if multi:
    names = {g: preset.get("names", {}).get(g, g) for g in [control, *treatments]}
else:
    treatment = treatments[0]
    old_name, new_name = preset.get("versions", (control, treatment))


# --------------------------------------------------------------------- analysis

data = df[df[group_col].astype(str).isin([control, *treatments])].copy()
data[group_col] = data[group_col].astype(str)
smallest = data[group_col].value_counts().min()
if smallest < MIN_PER_GROUP:
    st.warning(f"Fewer than {MIN_PER_GROUP} people per version is too few (one version has only "
               f"{smallest}). Check that the version column and the versions are right.")
    st.stop()


@st.cache_data(show_spinner="Running the analysis…")
def run(data, group_col, control, treatment, metrics, primary, guardrails, covariates, alpha,
        planned_share, min_lift):
    return analyze(
        data, group_col, control, treatment, metrics,
        primary=primary, guardrails=guardrails, covariates=covariates or None, alpha=alpha,
        expected_ratios={control: 1 - planned_share, treatment: planned_share},
        min_relative_lift=min_lift,
    )


@st.cache_data(show_spinner="Running the analysis…")
def run_multi(data, group_col, control, treatments, metrics, primary, guardrails, covariates, alpha, min_lift):
    return analyze_multi(
        data, group_col, control, list(treatments), metrics,
        primary=primary, guardrails=guardrails, covariates=covariates or None, alpha=alpha,
        min_relative_lift=min_lift,
    )


try:
    if multi:
        mres = run_multi(data, group_col, control, tuple(treatments), metrics, primary, tuple(guardrails),
                         tuple(covariates), alpha, min_lift)
    else:
        res: ExperimentResult = run(
            data, group_col, control, treatment, metrics, primary, tuple(guardrails), tuple(covariates),
            alpha, planned_share, min_lift,
        )
except (ValueError, KeyError) as e:
    st.error(f"Can't analyse this setup: {e}")
    st.stop()


# ------------------------------------------------------------------------ results

if source not in PRESETS:
    st.markdown("##### ③ Your results")
if multi:
    st.html(app_ui.multi_overview(mres, labels, names))
    default_arm = mres.winner or treatments[0]
    arm = pills(st, "See the three checks for", list(treatments), key=f"arm_{source}_{abs(hash(tuple(treatments)))}",
                default=default_arm, format_func=names.get)
    res, old_name, new_name = mres.arms[arm], names[control], names[arm]
    data = data[data[group_col].isin([control, arm])]
    st.html(app_ui.results(res, labels, old_name, new_name, hero=False))
else:
    st.html(app_ui.results(res, labels, old_name, new_name))
with st.expander(f"Every metric, old vs new ({len(res.metrics)})"):
    st.html(app_ui.metric_details(res, labels, old_name, new_name))
render_technical(res, data)
