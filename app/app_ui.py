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
# Darker versions of the same muted hues, used behind white text on the big answer cards.
# Each passes WCAG AA (4.5:1) for normal-size white text.
HERO = {GOOD[0]: "#637c57", BAD[0]: "#a3625b", NEUTRAL[0]: "#7d7366", WARN[0]: "#917030"}


def hero_bg(strong: str) -> str:
    c = HERO.get(strong, strong)
    return f"linear-gradient(135deg, {c} 0%, {c} 60%, {c}f2 100%)"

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
/* Streamlit's top bar (60px, above everything) holds Share/menu buttons on Streamlit Cloud.
   Start the page below it so it can't swallow clicks on our tabs, and let clicks
   through its empty parts. */
.block-container { padding-top: 4.6rem; max-width: 1180px; }
header[data-testid="stHeader"] { pointer-events: none; }
header[data-testid="stHeader"] button, header[data-testid="stHeader"] a, header[data-testid="stHeader"] [data-testid="stToolbar"] { pointer-events: auto; }

section[data-testid="stSidebar"] { background: #ece8e1 !important; border-right: none !important; box-shadow: none !important; }
[data-testid="stSidebar"] > div:first-child {
  background: #faf8f5; margin: 14px; border-radius: 28px; height: calc(100% - 28px);
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
}
[data-testid="stSidebar"] h2 { font-size: .78rem; letter-spacing: .06em; text-transform: uppercase; color: #6b6761; font-weight: 600; }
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
[data-testid="stSidebar"] [class*="st-key-"], [data-testid="stSidebar"] [class*="st-key-"] .stRadio { width: 100%; }
[data-testid="stButtonGroup"] > div, [data-testid="stButtonGroup"] [role="radiogroup"], [data-testid="stButtonGroup"] [data-baseweb="button-group"] { flex-wrap: wrap !important; row-gap: 6px; }
[data-testid="stButtonGroup"] button { border-radius: 999px !important; margin-right: 6px; border-color: #ddd7cd; background: #faf8f5; }
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {
  background: #1d1d1b !important; border-color: #1d1d1b !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] p, [data-testid="stButtonGroup"] button[kind*="Active"] p { color: #faf8f5 !important; }
/* No sidebar: navigation lives at the top of the page. */
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
.ms { font-family: 'Material Symbols Rounded' !important; font-weight: normal; font-style: normal; line-height: 1;
  letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr; -webkit-font-smoothing: antialiased;
  font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24; font-size: 1.25em; }
.brand { font-weight: 700; font-size: 1.1rem; letter-spacing: -.01em; color: #1d1d1b; display: flex; align-items: center; gap: 8px; }
.brand-mark { width: 32px; height: 32px; border-radius: 11px; background: #e4ebdd; color: #4a6141; display: inline-flex;
  align-items: center; justify-content: center; font-size: 1.15rem; }
.brand-sub { color: #6b6761; font-weight: 500; font-size: .85rem; }

/* One card style everywhere: white, rounded, soft shadow, no hairline border. */
[class*="st-key-card"] { background: #faf8f5; border: none !important; border-radius: 28px !important;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06); padding: 26px 28px !important; }
.block-container { max-width: 980px !important; }
.element-container:has(.plan-page) { display: none; }

.land { padding: 0 2px; }
.land-icon { width: 54px; height: 54px; border-radius: 18px; display: flex; align-items: center; justify-content: center; font-size: 1.5rem; }
.land-when { margin-top: 20px; font-size: .72rem; letter-spacing: .07em; text-transform: uppercase; color: #6b6761; font-weight: 600; }
.land h3 { font-size: 1.3rem; font-weight: 600; margin: 4px 0 6px; }
.land p { color: #6f6a62; font-size: .94rem; line-height: 1.5; min-height: 4.4em; margin: 0 0 6px; }
[class*="st-key-go_"] button { background: #1d1d1b; border-color: #1d1d1b; border-radius: 999px; }
[class*="st-key-go_"] button p { color: #faf8f5; font-weight: 600; }
[class*="st-key-go_"] button:hover { background: #3a3935; border-color: #3a3935; }
/* The whole home card is clickable, not just its button ("stretched link"). */
[class*="st-key-card_land_"] { position: relative; cursor: pointer; transition: transform .15s ease, box-shadow .15s ease; }
[class*="st-key-card_land_"]:hover { transform: translateY(-3px); box-shadow: 0 2px 4px rgba(40,30,10,.05), 0 16px 36px rgba(40,30,10,.10); }
[class*="st-key-card_land_"] [data-testid="stElementContainer"], [class*="st-key-go_"], [class*="st-key-go_"] div { position: static !important; }
[class*="st-key-go_"] button::after { content: ""; position: absolute; inset: 0; border-radius: 28px; }
/* Tabs and pills: obvious hover, bigger hit area. */
[data-testid="stButtonGroup"] button { cursor: pointer; min-height: 38px; padding-left: 16px !important; padding-right: 16px !important; }
[data-testid="stButtonGroup"] button:hover { background: #efebe4; border-color: #cfc8bc; }

/* Invalid input: a short note right under the box. */
.field-err { display: flex; gap: 6px; align-items: center; color: #8a453d; font-size: .86rem; font-weight: 600; margin: -4px 0 4px; }
.field-err .ms { font-size: 1.05rem; }

/* Plan page: the inputs read as one sentence. */
.fill-title { font-size: 1.1rem; font-weight: 600; margin-bottom: 4px; }
.fill { font-size: 1.12rem; color: #1d1d1b; line-height: 1.4; }
.fill-hint { color: #767067; font-size: .92rem; }
.fill-note { color: #6f6a62; font-size: .9rem; background: #f1eee8; border-radius: 14px; padding: 10px 14px; margin-top: 6px; }
.st-key-card_plan [data-testid="stNumberInputStepDown"], .st-key-card_plan [data-testid="stNumberInputStepUp"] { display: none; }
.st-key-card_plan input { font-size: 1.05rem; font-weight: 600; text-align: center; }

/* Second-level choices (which example, which kind of data): quieter than the main mode. */
.st-key-example [role="radiogroup"] label, .st-key-analyze_source [role="radiogroup"] label {
  background: transparent; border: 1px solid #e3ded5; padding: 8px 12px; }
.st-key-example [role="radiogroup"] label:has(input:checked),
.st-key-analyze_source [role="radiogroup"] label:has(input:checked) { background: #e4ebdd; border-color: #c9d6bf; }
.st-key-example [role="radiogroup"] label:has(input:checked) p,
.st-key-analyze_source [role="radiogroup"] label:has(input:checked) p { color: #2f3f29; font-weight: 600; }
.st-key-example p, .st-key-analyze_source p { font-size: .9rem; }
[data-testid="stExpander"] details {
  background: #faf8f5; border: none; border-radius: 20px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
}
[data-testid="stSidebar"] [data-testid="stExpander"] details { background: #f1eee8; box-shadow: none; }
[data-testid="stExpander"] summary { padding: 14px 18px; font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { border-radius: 24px; }

/* While Streamlit reruns, fade out-of-date results so nobody screenshots a stale answer. */
[data-stale="true"] { opacity: .45 !important; filter: grayscale(1); transition: opacity .1s; }

/* ---------- results page ---------- */
.ab { color: #1d1d1b; }
.ab * { box-sizing: border-box; }
.ab-head h1 { font-size: 2.5rem; line-height: 1.1; font-weight: 600; margin: 0 0 .5rem; letter-spacing: -.02em; }
.ab-head p { color: #6b665f; margin: 0 0 1.6rem; font-size: 1rem; max-width: 48rem; line-height: 1.55; }
.ab-card {
  background: #faf8f5; border-radius: 26px; padding: 24px 26px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
  position: relative; overflow: hidden;
}
.ab-section { font-size: 1.15rem; font-weight: 600; margin: 34px 0 4px; }
.ab-section-sub { color: #6b6761; font-size: .92rem; margin: 0 0 14px; }
.ab-muted { color: #6b6761; font-size: .88rem; line-height: 1.45; }
.ab-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; white-space: nowrap; }

/* answer */
.hero { display: grid; grid-template-columns: 1.2fr 1fr; gap: 24px; align-items: end; color: #fff; padding: 32px 36px; min-height: 230px; }
.hero h2 { font-size: 2.6rem; line-height: 1.05; font-weight: 600; letter-spacing: -.02em; margin: 14px 0 10px; }
.hero .q { opacity: 1; font-size: 1rem; line-height: 1.5; max-width: 32rem; }
.hero .chip { background: rgba(255,255,255,.22); color: #fff; }
.hero .stats { display: grid; grid-template-columns: repeat(3, auto); gap: 10px 20px; justify-content: end; }
.hero .stats b { display: block; font-size: 1.7rem; font-weight: 600; }
.hero .stats span { opacity: .95; font-size: .82rem; }
.hero .stats small { display: block; opacity: .95; font-size: .78rem; margin-top: 2px; }
.hero .blob { position: absolute; right: -70px; top: -80px; width: 280px; height: 280px; border-radius: 50%; background: rgba(255,255,255,.09); }
.hero > div { position: relative; }
.hero.compact { min-height: 0; padding: 20px 28px; grid-template-columns: 1fr; }
.hero.compact h2 { font-size: 1.4rem !important; margin: 8px 0 4px; }

/* three checks */
.steps { display: grid; grid-template-columns: 1fr 28px 1fr 28px 1fr; align-items: stretch; }
.arrow { display: grid; place-items: center; color: #b3ada4; font-size: 1.3rem; }
.arms { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; }
.step { display: flex; flex-direction: column; gap: 10px; }
.step.dim { opacity: .5; filter: grayscale(.8); }
.step .unreliable { font-size: .75rem; font-weight: 700; color: #7f6326; background: #f3e8cf; border-radius: 8px; padding: 4px 8px; align-self: flex-start; }
.note { display: flex; gap: 10px; align-items: flex-start; padding: 14px 4px 0; font-size: .88rem; color: #5d5952; line-height: 1.45; }
.note .ms { color: #6b6761; margin-top: 1px; }
.chip-sim { background: #f3e8cf; color: #7f6326; }
.step .top { display: flex; align-items: center; justify-content: space-between; }
.step .num { font-size: .72rem; letter-spacing: .08em; font-weight: 700; color: #6b6761; }
.step .badge { width: 34px; height: 34px; border-radius: 12px; display: grid; place-items: center; font-weight: 700; font-size: .95rem; }
.step h3 { font-size: 1rem; font-weight: 600; margin: 0; }
.step .ans { font-size: 1.6rem; font-weight: 600; letter-spacing: -.01em; line-height: 1.1; }
.step .txt { font-size: .9rem; line-height: 1.45; color: #3b3935; }
.step .foot { margin-top: auto; font-size: .78rem; color: #6b6761; }
.range { margin: 14px 0 0; position: relative; height: 34px; }
.range .track { position: absolute; top: 14px; left: 0; right: 0; height: 6px; border-radius: 99px; background: #eee9e2; }
.range .band { position: absolute; top: 10px; height: 14px; border-radius: 99px; }
.range .zero { position: absolute; top: 3px; width: 2px; height: 28px; background: #1d1d1b; border-radius: 2px; }
.range .zl { position: absolute; top: -14px; font-size: .7rem; color: #6b6761; transform: translateX(-50%); white-space: nowrap; }
.range .dot { position: absolute; top: 8px; width: 18px; height: 18px; border-radius: 50%; border: 3px solid #faf8f5; transform: translateX(-50%); box-shadow: 0 2px 6px rgba(0,0,0,.15); }
.ring { position: relative; width: 78px; height: 78px; flex: none; border-radius: 50%; }
.ring .v { position: absolute; inset: 9px; border-radius: 50%; background: #faf8f5; display: grid; place-items: center; font-weight: 600; font-size: .95rem; }

/* every metric */
.mlist { display: grid; gap: 10px; }
.mrow { display: grid; grid-template-columns: 1.3fr 2fr auto; gap: 24px; align-items: center; padding: 18px 24px; }
.mrow .role { font-size: .75rem; color: #6b6761; margin-bottom: 2px; }
.mrow .name { font-weight: 600; }
.hb { display: grid; grid-template-columns: 54px 1fr 64px; gap: 10px; align-items: center; font-size: .8rem; color: #6b6761; }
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
@media (max-width: 640px) {
  /* Keep the plan sentence flowing like text instead of one blank per line. */
  .st-key-card_plan [data-testid="stHorizontalBlock"] { flex-direction: row !important; flex-wrap: wrap !important; gap: 6px 8px !important; align-items: center; }
  .st-key-card_plan [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { width: auto !important; flex: 0 1 auto !important; min-width: 0 !important; }
  .st-key-card_plan [data-testid="stNumberInput"] { width: 96px; }
  .st-key-card_plan [data-testid="stSelectbox"] { width: 170px; }
  .st-key-card_plan { padding: 22px 20px !important; }
}
@media (max-width: 560px) {
  .hero { padding: 24px 20px; min-height: 0; }
  .hero h2 { font-size: 1.9rem; }
  .hero .chip { white-space: normal; display: inline-block; line-height: 1.35; }
  .hero .stats { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px 12px; }
  .hero .stats b { font-size: 1.3rem; }
  .hero .stats span, .hero .stats small { overflow-wrap: anywhere; }
}
</style>
"""

UNRELIABLE = '<div class="unreliable">For reference only · fix the split first</div>'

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


def abs_change(r: MetricResult) -> str:
    """Absolute change, so a relative lift isn't misread as percentage points."""
    d = r.treatment_mean - r.control_mean
    text = f"{d * 100:+.2f} pp" if r.is_rate else f"{d:+,.3g}"
    return f"<small>{text} absolute</small>"


def status_of(r: MetricResult) -> tuple[str, str, tuple[str, str, str]]:
    """(icon, word, colours) for one metric result."""
    if not r.is_significant:
        return "–", "Could be luck", NEUTRAL
    if r.diff > 0:
        return "▲", "Really better", GOOD
    return "▼", "Really worse", BAD


def header(title: str, subtitle: str, chip: str | None = None) -> str:
    tag = f'<span class="ab-pill chip-sim" style="margin-bottom:10px">{html.escape(chip)}</span>' if chip else ""
    return f'<div class="ab ab-head">{tag}<h1>{html.escape(title)}</h1><p>{md_bold(subtitle)}</p></div>'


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
    elif res.too_small_to_matter:
        headline, icon, strong = "Not worth shipping.", "➖", NEUTRAL[0]
        why = (f"The new version really is better on “{pl}”, but only by {lift(p)}, "
               f"less than the {res.min_relative_lift:.1%} you said is worth the effort.")
    elif not p.is_significant:
        why = f"The two versions look about the same on “{pl}”. The small gap could just be luck."
    elif p.diff > 0:
        why = f"The new version does better on “{pl}”, and the gap is too big to be luck."
    else:
        why = f"The new version does worse on “{pl}”, and the gap is too big to be luck."
    bg = hero_bg(strong)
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
        <div><b>{lift(p)}</b><span>relative change</span>{abs_change(p)}</div>
      </div>
    </div>
    <div class="note"><span class="ms" aria-hidden="true">schedule</span><div><b>Decide once, at the planned end date.</b> Checking every day and
      stopping as soon as it looks significant makes false wins far more likely.</div></div>"""


# ------------------------------------------------------------- the three checks

def _badge(icon: str, colours: tuple[str, str, str]) -> str:
    _, soft, ink = colours
    return f'<div class="badge" aria-hidden="true" style="background:{soft};color:{ink}">{icon}</div>'


def _step1(res: ExperimentResult) -> str:
    s = res.srm
    observed = " / ".join(f"{x:.1%}" for x in s.observed_ratios)
    planned = " / ".join(f"{x:.0%}" for x in s.expected_ratios)
    split = " / ".join(f"{x:.0%}" for x in s.observed_ratios)
    labels = "old / new" if len(s.observed_ratios) == 2 else "across versions"
    icon, colours, ans, txt = {
        "ok": ("✓", GOOD, "Yes", f"Users were split {split}, matching the plan."),
        "warning": ("!", WARN, "Mostly", "The split is a little uneven. Worth a quick check, but not "
                                         "enough to throw the results out."),
        "mismatch": ("✕", BAD, "No", "One group got far more users than planned, so something likely "
                                     "broke. Steps 2 and 3 can't be trusted."),
    }[s.status]
    return f"""
    <div class="ab-card step">
      <div class="top"><span class="num">STEP 1</span>{_badge(icon, colours)}</div>
      <h3>Was the test fair? <span style="color:#6b6761;font-weight:500;font-size:.85rem">(SRM check)</span></h3>
      <div class="ans">{ans}</div>
      <div class="txt">{txt}</div>
      <div class="foot">Split: {observed} {labels} (planned {planned})</div>
    </div>"""


def _step2(res: ExperimentResult, labels: dict, dim: bool) -> str:
    p = res.metrics[res.primary]
    pl = html.escape(labels[res.primary])
    icon, _, colours = status_of(p)
    strong, soft, _ = colours
    lo, hi = p.relative_ci
    span = max(abs(lo), abs(hi), abs(p.relative_lift)) * 1.25 or 0.01
    pos = lambda x: 50 + 48 * x / span  # noqa: E731
    if dim:
        ans = "Can't say"
        txt = "The split is broken, so this comparison may be biased."
    elif p.is_significant:
        ans = "Yes"
        txt = (f"“{pl}” {'went up' if p.diff > 0 else 'dropped'} by "
               f"{abs(p.relative_lift):.1%}. A gap this big is very unlikely to be luck.")
    else:
        ans = "Can't tell"
        txt = f"“{pl}” moved {abs(p.relative_lift):.1%}, but luck alone could cause a gap that size."
    return f"""
    <div class="ab-card step{' dim' if dim else ''}">
      <div class="top"><span class="num">STEP 2</span>{_badge(icon, colours)}</div>
      {UNRELIABLE if dim else ""}
      <h3>Did it make a real difference?</h3>
      <div class="ans">{ans} <span style="font-size:1rem;color:#6b6761;font-weight:500">({lift(p)})</span></div>
      <div class="txt">{txt}</div>
      <div class="range" aria-hidden="true">
        <div class="track"></div>
        <div class="band" style="left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%;background:{soft}"></div>
        <div class="zero" style="left:calc({pos(0):.1f}% - 1px)"></div>
        <div class="zl" style="left:{pos(0):.1f}%">no change</div>
        <div class="dot" style="left:{pos(p.relative_lift):.1f}%;background:{strong}"></div>
      </div>
      <div class="foot">Likely true change ({1 - p.alpha:.0%} range): <b style="color:#1d1d1b">{lo:+.1%} to {hi:+.1%}</b>.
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
    if dim:
        # A broken split makes the probability meaningless; showing "96%" would invite
        # exactly the overconfidence the split check exists to prevent.
        return f"""
    <div class="ab-card step dim">
      <div class="top"><span class="num">STEP 3</span>{_badge("–", NEUTRAL)}</div>
      {UNRELIABLE}
      <h3>How sure are we?</h3>
      <div class="ans">Not interpretable</div>
      <div class="txt">Until the split is fixed, any “chance the new version is better” would be
        misleading, so it isn't shown.</div>
    </div>"""
    ring = (f'<div class="ring" role="img" aria-label="{pct(val)} chance" style="background:conic-gradient({strong} {360 * max(val, .02):.0f}deg, '
            f'#eee9e2 0)"><div class="v">{pct(val)}</div></div>')
    return f"""
    <div class="ab-card step{' dim' if dim else ''}">
      <div class="top"><span class="num">STEP 3</span>{_badge(icon, colours)}</div>
      {UNRELIABLE if dim else ""}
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


def _cuped_note(res: ExperimentResult, labels: dict) -> str:
    if not res.cuped or res.primary not in res.cuped:
        return ""
    cr = res.cuped[res.primary]
    return (f'<div class="note"><span class="ms" aria-hidden="true">tune</span><div><b>Sharpened with pre-test data (CUPED).</b> Part of the '
            f'difference between people was predictable before the test (e.g. heavy buyers stay heavy '
            f'buyers). Removing it cut the noise in \u201c{html.escape(labels[res.primary])}\u201d by '
            f'{cr.variance_reduction:.0%}, worth about {cr.sample_size_multiplier:.1f}x the people.</div></div>')


def plan_answer(title: str, text: str, tone: tuple[str, str, str],
                stats: list[tuple[str, str]] | None = None, chip: str = "The plan",
                compact: bool = False) -> str:
    strong = tone[0]
    stats_html = "".join(f"<div><b>{v}</b><span>{html.escape(k)}</span></div>" for v, k in (stats or []))
    return f"""
    <div class="ab"><div class="ab-card hero{' compact' if compact else ''}" style="background:{hero_bg(strong)}">
      <div class="blob"></div>
      <div><span class="ab-pill chip">{html.escape(chip)}</span><h2 style="font-size:2.1rem">{html.escape(title)}</h2>
        <div class="q">{html.escape(text)}</div></div>
      <div class="stats">{stats_html}</div>
    </div></div>"""


def results(res: ExperimentResult, labels: dict, old: str, new: str, hero: bool = True) -> str:
    """The answer and the three checks behind it: everything a first-time reader needs."""
    dim = res.srm.is_mismatch
    title = "Why? Three checks, in order" if hero else f"The three checks: {html.escape(new)} vs {html.escape(old)}"
    return f"""
    <div class="ab">
      {_hero(res, labels, old, new) if hero else ""}
      <div class="ab-section">{title}</div>
      <div class="steps">
        {_step1(res)}<div class="arrow">→</div>
        {_step2(res, labels, dim)}<div class="arrow">→</div>
        {_step3(res, labels, dim)}
      </div>
    </div>"""


def metric_details(res: ExperimentResult, labels: dict, old: str, new: str) -> str:
    """Every metric, old vs new (shown on request, below the answer)."""
    order = [res.primary, *[m for m in res.metrics if m != res.primary]]
    return f"""
    <div class="ab">
      <div class="ab-section-sub" style="margin-top:0">Green = really better, red = really worse,
        gray = could be luck. Only the main goal decides: with several metrics, one can look
        different by luck alone.</div>
      {_metric_rows(res, labels, order, old, new)}
      {_cuped_note(res, labels)}
    </div>"""


TONES = {  # soft background + ink for each part of the app
    "Plan": ("#e4ebdd", "#4a6141"),
    "Analyze": ("#efe4d4", "#7a5b3a"),
    "Examples": ("#f4e1dd", "#8a453d"),
}


def multi_overview(mres, labels: dict, names: dict) -> str:
    """Answer for a test with several new versions, plus one card per version."""
    primary = mres.primary
    pl = html.escape(labels[primary])
    m = mres.m
    per_test = mres.alpha / m
    winner = mres.winner
    headline, icon, (strong, _, _) = HEADLINES[mres.decision]
    if mres.decision == Decision.INVESTIGATE:
        why = ("The versions got very different numbers of users, which usually means something broke. "
               "Don't trust the numbers below until that's fixed.")
    elif winner:
        headline = f"Ship “{html.escape(names[winner])}”."
        why = (f"It beat “{html.escape(names[mres.control])}” on “{pl}”, and the gap is too big to be luck, "
               f"even after allowing for testing {m} new versions at once.")
    elif mres.decision == Decision.DONT_SHIP:
        headline = "Don't ship any of them."
        why = "Every new version did worse, or hurt a metric that must not get worse."
    else:
        why = (f"None of the new versions beat “{html.escape(names[mres.control])}” on “{pl}” by enough, "
               f"once you allow for testing {m} versions at once.")
    first = next(iter(mres.arms.values())).metrics[primary]
    stats = [f'<div><b>{fmt(first, first.control_mean)}</b><span>{html.escape(names[mres.control])}</span></div>']
    for arm, r in mres.arms.items():
        p = r.metrics[primary]
        stats.append(f'<div><b>{fmt(p, p.treatment_mean)}</b><span>{html.escape(names[arm])}</span></div>')
    cards = []
    for arm, r in mres.arms.items():
        p = r.metrics[primary]
        sicon, word, colours = status_of(p)
        if r.srm.is_mismatch:
            sicon, word, colours = "!", "Fix the split first", WARN
        extra = ""
        if not p.is_significant and p.p_value < mres.alpha and not r.srm.is_mismatch:
            extra = (f'<div class="txt" style="margin-top:6px">On its own this would look like a win '
                     f'(p = {p.p_value:.3f}), but with {m} versions each needs p &lt; {per_test:.3g}.</div>')
        crown = ' <span class="ab-pill" style="background:#e4ebdd;color:#4a6141">Best</span>' if arm == winner else ""
        cards.append(f"""
        <div class="ab-card step">
          <div class="top"><span class="num">{html.escape(names[arm]).upper()}</span>{_badge(sicon, colours)}</div>
          <div class="ans">{lift(p)}{crown}</div>
          <div class="txt">{fmt(p, p.control_mean)} → {fmt(p, p.treatment_mean)} on “{pl}”. <b>{word}.</b></div>
          {extra}
        </div>""")
    bg = hero_bg(strong)
    return f"""
    <div class="ab">
      <div class="ab-card hero" style="background:{bg}">
        <div class="blob"></div>
        <div>
          <span class="ab-pill chip">{icon}&nbsp; The answer · {m} new versions · main goal: “{pl}”</span>
          <h2>{headline}</h2>
          <div class="q">{why}</div>
        </div>
        <div class="stats" style="grid-template-columns: repeat({m + 1}, auto)">{"".join(stats)}</div>
      </div>
      <div class="note"><span class="ms" aria-hidden="true">rule</span><div><b>Testing several versions raises the bar.</b>
        With {m} new versions, the chance that one looks better by luck alone goes up, so each is tested at
        p &lt; {per_test:.3g} instead of {mres.alpha:g}. Decide once, at the planned end date.</div></div>
      <div class="ab-section">Each new version vs “{html.escape(names[mres.control])}”</div>
      <div class="arms">{"".join(cards)}</div>
    </div>"""


def landing_card(icon: str, title: str, text: str, when: str, tone: tuple[str, str]) -> str:
    bg, ink = tone
    return f"""
    <div class="ab land">
      <div class="land-icon" style="background:{bg};color:{ink}"><span class="ms" aria-hidden="true">{icon}</span></div>
      <div class="land-when">{html.escape(when)}</div>
      <h3>{html.escape(title)}</h3>
      <p>{html.escape(text)}</p>
    </div>"""
