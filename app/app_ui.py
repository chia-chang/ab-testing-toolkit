"""HTML building blocks for the web app's results page.

Streamlit's native widgets can't do the soft, card-based layout the app uses,
so the results are rendered as plain HTML/CSS via ``st.html``. Every function
returns a string; nothing here touches Streamlit state.

The page reads top to bottom in the order an analyst would reason:

1. the answer,
2. why, as three checks in a fixed order (fair? real difference? how sure?),
3. every metric, old vs new,
4. technical details (rendered by the app itself).

Colour carries meaning only, and always alongside an icon or a word:
muted green = better, muted red = worse, warm gray = can't tell,
muted amber = check the test.
"""

from __future__ import annotations

import html
import re

from abkit.experiment import Decision, ExperimentResult
from abkit.inference import MetricResult

# Low-saturation status colours: (strong, soft background, text on soft background)
GOOD = ("#7f9c72", "#e4ebdd", "#4a6141")
BAD = ("#c47b72", "#f4e1dd", "#8a453d")
NEUTRAL = ("#aaa297", "#ece8e2", "#6f685f")
WARN = ("#c9a55e", "#f3e8cf", "#7f6326")
OLD_BAR = "#d9d4cc"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&display=swap');

html, body, [class*="st-"], .stApp, .stMarkdown, button, input, textarea, select {
  font-family: 'DM Sans', -apple-system, 'Segoe UI', sans-serif !important;
}
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.stApp { background: #ece8e1; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

section[data-testid="stSidebar"] { background: #ece8e1 !important; border-right: none !important; box-shadow: none !important; }
[data-testid="stSidebar"] > div:first-child {
  background: #faf8f5; margin: 14px; border-radius: 28px; height: calc(100% - 28px);
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
}
[data-testid="stSidebar"] h2 { font-size: .78rem; letter-spacing: .06em; text-transform: uppercase; color: #8b867f; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 8px; display: flex; flex-direction: column; align-items: stretch; width: 100%; }
[data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] .stRadio > div { width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  background: #f1eee8; border-radius: 16px; padding: 10px 14px; width: 100%; max-width: none; margin: 0;
  box-sizing: border-box; display: flex; transition: background .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #e9e5dd; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #1d1d1b; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #faf8f5; }
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child { display: none; }
[data-testid="stExpander"] details {
  background: #faf8f5; border: none; border-radius: 20px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
}
[data-testid="stSidebar"] [data-testid="stExpander"] details { background: #f1eee8; box-shadow: none; }
[data-testid="stExpander"] summary { padding: 14px 18px; font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { border-radius: 24px; }

/* ---------- results page ---------- */
.ab { color: #1d1d1b; }
.ab * { box-sizing: border-box; }
.ab-head h1 { font-size: 2.5rem; line-height: 1.1; font-weight: 600; margin: 0 0 .5rem; letter-spacing: -.02em; }
.ab-head p { color: #7d776f; margin: 0 0 1.6rem; font-size: 1rem; max-width: 48rem; line-height: 1.55; }
.ab-card {
  background: #faf8f5; border-radius: 26px; padding: 24px 26px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
  position: relative; overflow: hidden;
}
.ab-section { font-size: 1.15rem; font-weight: 600; margin: 34px 0 4px; }
.ab-section-sub { color: #8b867f; font-size: .92rem; margin: 0 0 14px; }
.ab-muted { color: #8b867f; font-size: .88rem; line-height: 1.45; }
.ab-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; white-space: nowrap; }

/* answer */
.hero { display: grid; grid-template-columns: 1.5fr 1fr; gap: 24px; align-items: end; color: #fff; padding: 32px 36px; min-height: 230px; }
.hero h2 { font-size: 2.6rem; line-height: 1.05; font-weight: 600; letter-spacing: -.02em; margin: 14px 0 10px; }
.hero .q { opacity: .92; font-size: 1rem; line-height: 1.5; max-width: 32rem; }
.hero .chip { background: rgba(255,255,255,.22); color: #fff; }
.hero .stats { display: grid; grid-template-columns: repeat(3, auto); gap: 10px 26px; justify-content: end; }
.hero .stats b { display: block; font-size: 1.7rem; font-weight: 600; }
.hero .stats span { opacity: .85; font-size: .82rem; }
.hero .blob { position: absolute; right: -70px; top: -80px; width: 280px; height: 280px; border-radius: 50%; background: rgba(255,255,255,.09); }
.hero > div { position: relative; }

/* three checks */
.steps { display: grid; grid-template-columns: 1fr 28px 1fr 28px 1fr; align-items: stretch; }
.arrow { display: grid; place-items: center; color: #b3ada4; font-size: 1.3rem; }
.step { display: flex; flex-direction: column; gap: 10px; }
.step.dim { opacity: .45; }
.step .top { display: flex; align-items: center; justify-content: space-between; }
.step .num { font-size: .72rem; letter-spacing: .08em; font-weight: 700; color: #8b867f; }
.step .badge { width: 34px; height: 34px; border-radius: 12px; display: grid; place-items: center; font-weight: 700; font-size: .95rem; }
.step h3 { font-size: 1rem; font-weight: 600; margin: 0; }
.step .ans { font-size: 1.6rem; font-weight: 600; letter-spacing: -.01em; line-height: 1.1; }
.step .txt { font-size: .9rem; line-height: 1.45; color: #3b3935; }
.step .foot { margin-top: auto; font-size: .78rem; color: #8b867f; }
.range { margin: 14px 0 0; position: relative; height: 34px; }
.range .track { position: absolute; top: 14px; left: 0; right: 0; height: 6px; border-radius: 99px; background: #eee9e2; }
.range .band { position: absolute; top: 10px; height: 14px; border-radius: 99px; }
.range .zero { position: absolute; top: 3px; width: 2px; height: 28px; background: #1d1d1b; border-radius: 2px; }
.range .zl { position: absolute; top: -14px; font-size: .7rem; color: #8b867f; transform: translateX(-50%); white-space: nowrap; }
.range .dot { position: absolute; top: 8px; width: 18px; height: 18px; border-radius: 50%; border: 3px solid #faf8f5; transform: translateX(-50%); box-shadow: 0 2px 6px rgba(0,0,0,.15); }
.ring { position: relative; width: 78px; height: 78px; flex: none; border-radius: 50%; }
.ring .v { position: absolute; inset: 9px; border-radius: 50%; background: #faf8f5; display: grid; place-items: center; font-weight: 600; font-size: .95rem; }

/* every metric */
.mlist { display: grid; gap: 10px; }
.mrow { display: grid; grid-template-columns: 1.3fr 2fr auto; gap: 24px; align-items: center; padding: 18px 24px; }
.mrow .role { font-size: .75rem; color: #8b867f; margin-bottom: 2px; }
.mrow .name { font-weight: 600; }
.hb { display: grid; grid-template-columns: 54px 1fr 64px; gap: 10px; align-items: center; font-size: .8rem; color: #8b867f; }
.hb + .hb { margin-top: 6px; }
.hb .tr { height: 12px; border-radius: 99px; background: #f0ece6; overflow: hidden; }
.hb .fl { height: 100%; border-radius: 99px; }
.hb .val { color: #1d1d1b; font-weight: 600; text-align: right; }
.mrow .res { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; min-width: 150px; }
.mrow .res b { font-size: 1.15rem; }

@media (max-width: 900px) {
  .hero { grid-template-columns: 1fr; }
  .hero .stats { justify-content: start; }
  .steps { grid-template-columns: 1fr; gap: 12px; }
  .arrow { transform: rotate(90deg); height: 18px; }
  .mrow { grid-template-columns: 1fr; gap: 12px; }
  .mrow .res { align-items: flex-start; }
}
</style>
"""

HEADLINES = {
    Decision.SHIP: ("Ship the new version.", "✓", GOOD),
    Decision.DONT_SHIP: ("Don't ship the new version.", "✕", BAD),
    Decision.NO_CLEAR_WINNER: ("No clear winner yet.", "–", NEUTRAL),
    Decision.INVESTIGATE: ("Fix the test first.", "!", WARN),
}


def md_bold(text: str) -> str:
    """Escape text and turn **bold** into <b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def fmt(r: MetricResult, x: float) -> str:
    if r.is_rate:
        return f"{x:.2%}" if x < 0.1 else f"{x:.1%}"
    return f"{x:,.3g}"


def pct(x: float) -> str:
    """Probability for display; never claims 100% or 0% certainty."""
    return ">99.9%" if x > 0.999 else "<0.1%" if x < 0.001 else f"{x:.1%}"


def lift(r: MetricResult) -> str:
    return "–" if r.relative_lift != r.relative_lift else f"{r.relative_lift:+.1%}"


def status_of(r: MetricResult) -> tuple[str, str, tuple[str, str, str]]:
    """(icon, word, colours) for one metric result."""
    if not r.is_significant:
        return "–", "Could be luck", NEUTRAL
    if r.diff > 0:
        return "▲", "Really better", GOOD
    return "▼", "Really worse", BAD


def header(title: str, subtitle: str) -> str:
    return f'<div class="ab ab-head"><h1>{html.escape(title)}</h1><p>{md_bold(subtitle)}</p></div>'


# ------------------------------------------------------------------- the answer

def _hero(res: ExperimentResult, labels: dict, old: str, new: str) -> str:
    p = res.metrics[res.primary]
    pl = html.escape(labels[res.primary])
    headline, icon, (strong, _, _) = HEADLINES[res.decision]
    harmed = [g for g in res.guardrails if res.metrics[g].is_significant and res.metrics[g].diff < 0]
    if res.decision == Decision.INVESTIGATE:
        why = ("The two groups got very different numbers of users, which usually means "
               "something broke. Don't trust the numbers below until that's fixed.")
    elif harmed:
        why = f"It hurt “{html.escape(labels[harmed[0]])}”, which must not get worse."
    elif not p.is_significant:
        why = f"The two versions look about the same on “{pl}”. The small gap could just be luck."
    elif p.diff > 0:
        why = f"The new version does better on “{pl}”, and the gap is too big to be luck."
    else:
        why = f"The new version does worse on “{pl}”, and the gap is too big to be luck."
    bg = f"linear-gradient(135deg, {strong}ee 0%, {strong} 100%)"
    return f"""
    <div class="ab-card hero" style="background:{bg}">
      <div class="blob"></div>
      <div>
        <span class="ab-pill chip">{icon}&nbsp; The answer · main goal: “{pl}”</span>
        <h2>{headline}</h2>
        <div class="q">{why}</div>
      </div>
      <div class="stats">
        <div><b>{fmt(p, p.control_mean)}</b><span>{html.escape(old)}</span></div>
        <div><b>{fmt(p, p.treatment_mean)}</b><span>{html.escape(new)}</span></div>
        <div><b>{lift(p)}</b><span>change</span></div>
      </div>
    </div>"""


# ------------------------------------------------------------- the three checks

def _badge(icon: str, colours: tuple[str, str, str]) -> str:
    _, soft, ink = colours
    return f'<div class="badge" style="background:{soft};color:{ink}">{icon}</div>'


def _step1(res: ExperimentResult) -> str:
    s = res.srm
    a, b = s.observed_ratios
    icon, colours, ans, txt = {
        "ok": ("✓", GOOD, "Yes", "Users were split evenly between the two versions, as planned."),
        "warning": ("!", WARN, "Mostly", "The split is a little uneven. Worth a quick check, but not "
                                         "enough to throw the results out."),
        "mismatch": ("✕", BAD, "No", "One group got far more users than planned, so something likely "
                                     "broke. Steps 2 and 3 can't be trusted."),
    }[s.status]
    return f"""
    <div class="ab-card step">
      <div class="top"><span class="num">STEP 1</span>{_badge(icon, colours)}</div>
      <h3>Was the test fair?</h3>
      <div class="ans">{ans}</div>
      <div class="txt">{txt}</div>
      <div class="foot">Split: {a:.1%} old / {b:.1%} new</div>
    </div>"""


def _step2(res: ExperimentResult, labels: dict, dim: bool) -> str:
    p = res.metrics[res.primary]
    pl = html.escape(labels[res.primary])
    icon, _, colours = status_of(p)
    strong, soft, _ = colours
    lo, hi = p.relative_ci
    span = max(abs(lo), abs(hi), abs(p.relative_lift)) * 1.25 or 0.01
    pos = lambda x: 50 + 48 * x / span  # noqa: E731
    if p.is_significant:
        ans = "Yes"
        txt = (f"“{pl}” {'went up' if p.diff > 0 else 'dropped'} by "
               f"{abs(p.relative_lift):.1%}. A gap this big is very unlikely to be luck.")
    else:
        ans = "Can't tell"
        txt = f"“{pl}” moved {abs(p.relative_lift):.1%}, but luck alone could cause a gap that size."
    return f"""
    <div class="ab-card step{' dim' if dim else ''}">
      <div class="top"><span class="num">STEP 2</span>{_badge(icon, colours)}</div>
      <h3>Did it make a real difference?</h3>
      <div class="ans">{ans} <span style="font-size:1rem;color:#8b867f;font-weight:500">({lift(p)})</span></div>
      <div class="txt">{txt}</div>
      <div class="range">
        <div class="track"></div>
        <div class="band" style="left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%;background:{soft}"></div>
        <div class="zero" style="left:calc({pos(0):.1f}% - 1px)"></div>
        <div class="zl" style="left:{pos(0):.1f}%">no change</div>
        <div class="dot" style="left:{pos(p.relative_lift):.1f}%;background:{strong}"></div>
      </div>
      <div class="foot">Likely true change: <b style="color:#1d1d1b">{lo:+.1%} to {hi:+.1%}</b>.
        If the shaded range doesn't touch “no change”, the difference is real.</div>
    </div>"""


def _step3(res: ExperimentResult, labels: dict, dim: bool) -> str:
    bayes = res.bayes.get(res.primary)
    if bayes is None:
        return '<div class="ab-card step dim"><span class="num">STEP 3</span><h3>How sure are we?</h3>' \
               '<div class="txt">Turn on the Bayesian view to see this.</div></div>'
    better = bayes.prob_treatment_better
    worse = 1 - better
    if better >= 0.5:
        val, word = better, "better"
        colours = GOOD if better >= 0.95 else NEUTRAL
    else:
        val, word = worse, "worse"
        colours = BAD if worse >= 0.95 else NEUTRAL
    strong, _, _ = colours
    icon = "✓" if colours is GOOD else "▼" if colours is BAD else "–"
    sure = "Very sure" if val >= 0.95 else "Fairly sure" if val >= 0.8 else "Not sure"
    ring = (f'<div class="ring" style="background:conic-gradient({strong} {360 * max(val, .02):.0f}deg, '
            f'#eee9e2 0)"><div class="v">{pct(val)}</div></div>')
    return f"""
    <div class="ab-card step{' dim' if dim else ''}">
      <div class="top"><span class="num">STEP 3</span>{_badge(icon, colours)}</div>
      <h3>How sure are we?</h3>
      <div class="ans">{sure}</div>
      <div style="display:flex;gap:16px;align-items:center">{ring}
        <div class="txt">chance the new version is truly <b>{word}</b> on
          “{html.escape(labels[res.primary])}”.</div></div>
      <div class="foot">95% or more counts as very sure.</div>
    </div>"""


# --------------------------------------------------------------- every metric

def _metric_rows(res: ExperimentResult, labels: dict, order: list[str], old: str, new: str) -> str:
    rows = []
    for m in order:
        r = res.metrics[m]
        icon, word, (strong, soft, ink) = status_of(r)
        top = max(r.control_mean, r.treatment_mean) or 1
        role = ("Main goal" if m == res.primary else "Must not get worse" if m in res.guardrails
                else "Also measured")
        rows.append(f"""
        <div class="ab-card mrow">
          <div><div class="role">{role}</div><div class="name">{html.escape(labels[m])}</div></div>
          <div>
            <div class="hb"><span>Old</span><div class="tr"><div class="fl" style="width:{100 * r.control_mean / top:.1f}%;background:{OLD_BAR}"></div></div><span class="val">{fmt(r, r.control_mean)}</span></div>
            <div class="hb"><span>New</span><div class="tr"><div class="fl" style="width:{100 * r.treatment_mean / top:.1f}%;background:{strong}"></div></div><span class="val">{fmt(r, r.treatment_mean)}</span></div>
          </div>
          <div class="res"><b>{lift(r)}</b>
            <span class="ab-pill" style="background:{soft};color:{ink}">{icon} {word}</span></div>
        </div>""")
    return f'<div class="mlist">{"".join(rows)}</div>'


def results(res: ExperimentResult, labels: dict, old: str, new: str) -> str:
    order = [res.primary, *[m for m in res.metrics if m != res.primary]]
    dim = res.srm.is_mismatch
    return f"""
    <div class="ab">
      {_hero(res, labels, old, new)}

      <div class="ab-section">Why? Three checks, in order</div>
      <div class="ab-section-sub">Each check only matters if the one before it passed.</div>
      <div class="steps">
        {_step1(res)}<div class="arrow">→</div>
        {_step2(res, labels, dim)}<div class="arrow">→</div>
        {_step3(res, labels, dim)}
      </div>

      <div class="ab-section">Every metric, old vs new</div>
      <div class="ab-section-sub">The new bar is green when it's really better, red when it's really
        worse, and gray when the gap could just be luck.</div>
      {_metric_rows(res, labels, order, old, new)}
      <div style="height:26px"></div>
    </div>"""
