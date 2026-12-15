"""HTML building blocks for the web app's results page.

Streamlit's native widgets can't do the soft, card-based ("bento") layout the
app uses, so the results are rendered as plain HTML/CSS via ``st.html``. Every
function returns a string; nothing here touches Streamlit state.
"""

from __future__ import annotations

import html
import re

from abkit.experiment import Decision, ExperimentResult
from abkit.inference import MetricResult

PALETTE = {
    "bg": "#ece8e1",
    "card": "#faf8f5",
    "ink": "#1d1d1b",
    "muted": "#8b867f",
    "line": "#e6e1d9",
    "lime": "#cfd66a",
    "olive": "#6f7440",
    "peach": "#f6d2b8",
    "orange": "#e48a55",
    "sage": "#dfe8d5",
    "bar_old": "#dcd7cf",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&display=swap');

html, body, [class*="st-"], .stApp, .stMarkdown, button, input, textarea, select {
  font-family: 'DM Sans', -apple-system, 'Segoe UI', sans-serif !important;
}
[data-testid="stIconMaterial"], .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}
.stApp { background: #ece8e1; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }

/* Sidebar: a floating rounded rail, like the reference dashboards */
section[data-testid="stSidebar"] { background: #ece8e1 !important; border-right: none !important; box-shadow: none !important; }
[data-testid="stSidebar"] > div:first-child {
  background: #faf8f5; margin: 14px; border-radius: 28px; height: calc(100% - 28px);
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
}
[data-testid="stSidebar"] h2 { font-size: .8rem; letter-spacing: .06em; text-transform: uppercase; color: #8b867f; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 8px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  background: #f1eee8; border-radius: 16px; padding: 10px 12px; width: 100%; margin: 0;
  border: 1.5px solid transparent; transition: all .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #ebe7df; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: #1d1d1b; color: #faf8f5;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #faf8f5; }
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child { display: none; }
[data-testid="stExpander"] details {
  background: #faf8f5; border: none; border-radius: 22px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
}
[data-testid="stExpander"] summary { padding: 14px 18px; font-weight: 600; }
hr { border-color: transparent !important; }

/* ---------- results page ---------- */
.ab { color: #1d1d1b; }
.ab * { box-sizing: border-box; }
.ab-head h1 { font-size: 2.6rem; line-height: 1.1; font-weight: 600; margin: 0 0 .4rem; letter-spacing: -.02em; }
.ab-head p { color: #8b867f; margin: 0 0 1.4rem; font-size: 1rem; max-width: 46rem; }
.ab-grid { display: grid; gap: 18px; grid-template-columns: repeat(12, 1fr); }
.ab-card {
  background: #faf8f5; border-radius: 28px; padding: 24px 26px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.06);
  position: relative; overflow: hidden;
}
.ab-label { font-size: .78rem; letter-spacing: .05em; text-transform: uppercase; color: #8b867f; font-weight: 600; margin-bottom: 10px; }
.ab-title { font-size: 1.05rem; font-weight: 600; margin: 0 0 4px; }
.ab-muted { color: #8b867f; font-size: .9rem; line-height: 1.45; }
.ab-big { font-size: 2.6rem; font-weight: 600; letter-spacing: -.02em; line-height: 1; }
.ab-pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; }

.ab-hero { grid-column: span 8; min-height: 280px; display: flex; flex-direction: column; justify-content: space-between; color: #fff; padding: 30px 34px; }
.ab-hero h2 { font-size: 2.7rem; line-height: 1.05; font-weight: 600; letter-spacing: -.02em; margin: 14px 0 12px; max-width: 30rem; }
.ab-hero .q { opacity: .9; font-size: 1rem; max-width: 34rem; line-height: 1.5; }
.ab-hero .chip { background: rgba(255,255,255,.22); color: inherit; backdrop-filter: blur(6px); }
.ab-hero .stat { display: flex; gap: 28px; margin-top: 22px; flex-wrap: wrap; }
.ab-hero .stat b { display: block; font-size: 1.6rem; font-weight: 600; }
.ab-hero .stat span { opacity: .85; font-size: .85rem; }
.ab-hero .blob { position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%; background: rgba(255,255,255,.10); }
.ab-hero .blob2 { position: absolute; right: 60px; bottom: -90px; width: 200px; height: 200px; border-radius: 50%; background: rgba(255,255,255,.08); }
.hero-ship { background: linear-gradient(135deg, #9aa155 0%, #5c6132 100%); }
.hero-dont_ship { background: linear-gradient(135deg, #eba57b 0%, #c4623a 100%); }
.hero-no_clear_winner { background: linear-gradient(135deg, #cfc8bd 0%, #a39b8f 100%); }
.hero-investigate { background: linear-gradient(135deg, #f0c766 0%, #cf8f22 100%); }

.ab-side { grid-column: span 4; display: grid; gap: 18px; grid-template-rows: 1fr 1fr; }
.ab-mini { display: flex; flex-direction: column; gap: 10px; }
.ab-mini .top { display: flex; justify-content: space-between; align-items: center; }
.ab-mini .body { display: flex; align-items: center; gap: 16px; }
.ab-icon { width: 40px; height: 40px; border-radius: 14px; display: grid; place-items: center; font-size: 1.5rem; flex: none; }
.ring { position: relative; width: 92px; height: 92px; flex: none; border-radius: 50%; }
.ring .v { position: absolute; inset: 10px; border-radius: 50%; background: #faf8f5; display: grid; place-items: center; font-weight: 600; font-size: 1.05rem; }

.ab-diff { grid-column: span 5; }
.ab-bars { grid-column: span 7; }
.range { margin: 22px 0 8px; position: relative; height: 44px; }
.range .track { position: absolute; top: 18px; left: 0; right: 0; height: 8px; border-radius: 99px; background: #eee9e2; }
.range .band { position: absolute; top: 14px; height: 16px; border-radius: 99px; }
.range .zero { position: absolute; top: 6px; width: 2px; height: 32px; background: #1d1d1b; border-radius: 2px; }
.range .zl { position: absolute; top: -12px; font-size: .72rem; color: #8b867f; transform: translateX(-50%); }
.range .dot { position: absolute; top: 12px; width: 20px; height: 20px; border-radius: 50%; border: 3px solid #faf8f5; transform: translateX(-50%); box-shadow: 0 2px 6px rgba(0,0,0,.15); }
.range-l { display: flex; justify-content: space-between; font-size: .8rem; color: #8b867f; }

.bars { display: flex; align-items: flex-end; gap: 26px; height: 190px; padding: 12px 4px 0; }
.bars .g { flex: 1; display: flex; flex-direction: column; align-items: center; height: 100%; }
.bars .pair { flex: 1; display: flex; align-items: flex-end; gap: 8px; width: 100%; justify-content: center; }
.bars .b { width: 30%; max-width: 46px; border-radius: 12px 12px 6px 6px; position: relative; min-height: 6px; }
.bars .b span { position: absolute; top: -22px; left: 50%; transform: translateX(-50%); font-size: .78rem; font-weight: 600; white-space: nowrap; }
.bars .n { margin-top: 10px; font-size: .8rem; color: #8b867f; text-align: center; line-height: 1.25; min-height: 2.5em; }
.legend { display: flex; gap: 16px; font-size: .8rem; color: #8b867f; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }

.ab-list { grid-column: span 12; display: grid; gap: 10px; grid-template-columns: 1fr; }
.row { display: flex; align-items: center; gap: 14px; background: #faf8f5; border-radius: 22px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(40,30,10,.04), 0 10px 30px rgba(40,30,10,.05); }
.row .ab-icon { width: 44px; height: 44px; border-radius: 15px; font-size: 1.2rem; }
.row .mid { flex: 1; min-width: 0; }
.row .mid .t { font-size: .8rem; color: #8b867f; }
.row .mid .v { font-weight: 600; }
.row .mid .v small { color: #8b867f; font-weight: 500; }
.row .r { display: flex; align-items: center; gap: 14px; flex: none; white-space: nowrap; }
.row .r b { font-size: 1.05rem; min-width: 64px; text-align: right; }
.row .mid { display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap; }
.row .mid .t { min-width: 110px; }

@media (max-width: 900px) {
  .ab-hero, .ab-side, .ab-diff, .ab-bars { grid-column: span 12; }
}
</style>
"""

ICONS = ["🎯", "🔁", "🎮", "🛍️", "💰", "📈"]
ICON_BG = ["#eef0c9", "#fbe3d3", "#e4ecf5", "#e9e3f3", "#dfe8d5", "#f3e7c9"]

HEADLINES = {
    Decision.SHIP: "Ship the new version.",
    Decision.DONT_SHIP: "Don't ship the new version.",
    Decision.NO_CLEAR_WINNER: "No clear winner yet.",
    Decision.INVESTIGATE: "Fix the test first.",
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


def header(title: str, subtitle: str) -> str:
    return f'<div class="ab ab-head"><h1>{html.escape(title)}</h1><p>{md_bold(subtitle)}</p></div>'


def _hero(res: ExperimentResult, labels: dict, old: str, new: str) -> str:
    p = res.metrics[res.primary]
    pl = labels[res.primary]
    harmed = [g for g in res.guardrails if res.metrics[g].is_significant and res.metrics[g].diff < 0]
    if res.decision == Decision.INVESTIGATE:
        why = ("The two groups got very different numbers of users, which usually means "
               "something broke. Don't trust the numbers below until that's fixed.")
    elif harmed:
        why = f"It hurt “{labels[harmed[0]]}”, which must not get worse."
    elif not p.is_significant:
        why = (f"The two versions look about the same on \u201c{pl}\u201d. "
               "The small difference could just be luck.")
    elif p.diff > 0:
        why = f"The new version does better on \u201c{pl}\u201d, and the gap is too big to be luck."
    else:
        why = f"The new version does worse on \u201c{pl}\u201d, and the gap is too big to be luck."
    return f"""
    <div class="ab-card ab-hero hero-{res.decision}">
      <div class="blob"></div><div class="blob2"></div>
      <div style="position:relative">
        <span class="ab-pill chip">Decision · based on “{html.escape(pl)}”</span>
        <h2>{HEADLINES[res.decision]}</h2>
        <div class="q">{md_bold(why)}</div>
      </div>
      <div class="stat" style="position:relative">
        <div><b>{fmt(p, p.control_mean)}</b><span>{html.escape(old)}</span></div>
        <div><b>{fmt(p, p.treatment_mean)}</b><span>{html.escape(new)}</span></div>
        <div><b>{p.relative_lift:+.1%}</b><span>change</span></div>
      </div>
    </div>"""


def _ring(value: float, color: str, track: str = "#eee9e2") -> str:
    # conic-gradient instead of SVG: st.html sanitises SVG away.
    deg = 360 * max(value, 0.02)
    return (f'<div class="ring" style="background:conic-gradient({color} {deg:.0f}deg, {track} 0)">'
            f'<div class="v">{pct(value)}</div></div>')


def _side(res: ExperimentResult) -> str:
    s = res.srm
    a, b = s.observed_ratios
    icon, bg, word, text = {
        "ok": ("✓", "#dfe8d5", "Fair split", "Users were split evenly, as planned."),
        "warning": ("!", "#f6e4b5", "Mostly fair", "A little uneven. Worth a quick check, not enough to discard."),
        "mismatch": ("✕", "#f6d2c4", "Broken split", "One group got far more users than planned."),
    }[s.status]
    fair = f"""
    <div class="ab-card ab-mini">
      <div class="top"><div class="ab-label" style="margin:0">1 · Was the test fair?</div>
        <div class="ab-icon" style="background:{bg};font-weight:700">{icon}</div></div>
      <div><div class="ab-title" style="font-size:1.35rem">{word}</div>
        <div class="ab-muted">{text}</div>
        <div class="ab-muted" style="font-size:.8rem;margin-top:6px">Split: {a:.1%} old / {b:.1%} new</div></div>
    </div>"""
    bayes = res.bayes.get(res.primary)
    if bayes is None:
        return f'<div class="ab-side">{fair}</div>'
    better = bayes.prob_treatment_better
    if better >= 0.5:
        val, color, txt = better, PALETTE["olive"], "chance the new version is truly <b>better</b>"
    else:
        val, color, txt = 1 - better, PALETTE["orange"], "chance the new version is truly <b>worse</b>"
    sure = f"""
    <div class="ab-card ab-mini">
      <div class="top"><div class="ab-label" style="margin:0">3 · How sure are we?</div></div>
      <div class="body">{_ring(val, color)}
        <div><div style="font-size:.95rem;line-height:1.4">{txt}</div>
        <div class="ab-muted" style="font-size:.8rem;margin-top:4px">Above 95% means quite sure.</div></div></div>
    </div>"""
    return f'<div class="ab-side">{fair}{sure}</div>'


def _diff(res: ExperimentResult, labels: dict) -> str:
    p = res.metrics[res.primary]
    pl = labels[res.primary]
    lo, hi = p.relative_ci
    span = max(abs(lo), abs(hi), abs(p.relative_lift)) * 1.25 or 0.01
    pos = lambda x: 50 + 50 * x / span  # noqa: E731
    color = PALETTE["olive"] if p.diff > 0 else PALETTE["orange"]
    band = PALETTE["lime"] if p.diff > 0 else PALETTE["peach"]
    if not p.is_significant:
        color, band = "#a39b8f", "#e2ddd5"
    if p.is_significant:
        verdict = (f"<b>Yes.</b> “{html.escape(pl)}” {'went up' if p.diff > 0 else 'dropped'} "
                   f"by {abs(p.relative_lift):.1%}. A gap this big is very unlikely to be luck.")
        icon = "📈" if p.diff > 0 else "📉"
    else:
        verdict = (f"<b>Can't tell.</b> “{html.escape(pl)}” moved a little, but luck alone "
                   f"could easily cause a gap that size.")
        icon = "🤷"
    return f"""
    <div class="ab-card ab-diff">
      <div class="ab-label">2 · Did it make a real difference?</div>
      <div style="display:flex;align-items:baseline;gap:12px">
        <span class="ab-big">{p.relative_lift:+.1%}</span><span style="font-size:1.6rem">{icon}</span>
      </div>
      <div class="ab-muted" style="margin-top:10px;color:#1d1d1b">{verdict}</div>
      <div class="range">
        <div class="track"></div>
        <div class="band" style="left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%;background:{band}"></div>
        <div class="zero" style="left:calc({pos(0):.1f}% - 1px)"></div>
        <div class="zl" style="left:{pos(0):.1f}%">no change</div>
        <div class="dot" style="left:{pos(p.relative_lift):.1f}%;background:{color}"></div>
      </div>
      <div class="range-l"><span>Likely true change</span><span><b style="color:#1d1d1b">{lo:+.1%} to {hi:+.1%}</b></span></div>
      <div class="ab-muted" style="font-size:.8rem;margin-top:6px">If the shaded range doesn't touch “no change”, the difference is real.</div>
    </div>"""


def _bars(res: ExperimentResult, labels: dict, order: list[str], old: str, new: str) -> str:
    groups = []
    for m in order:
        r = res.metrics[m]
        top = max(r.control_mean, r.treatment_mean) or 1
        new_color = PALETTE["lime"] if r.is_significant and r.diff > 0 else (
            PALETTE["peach"] if r.is_significant else "#cfc9bf")
        groups.append(f"""
        <div class="g"><div class="pair">
          <div class="b" style="height:{78 * r.control_mean / top:.0f}%;background:{PALETTE['bar_old']}"><span>{fmt(r, r.control_mean)}</span></div>
          <div class="b" style="height:{78 * r.treatment_mean / top:.0f}%;background:{new_color}"><span>{fmt(r, r.treatment_mean)}</span></div>
        </div><div class="n">{html.escape(labels[m])}</div></div>""")
    return f"""
    <div class="ab-card ab-bars">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <div class="ab-title">Old vs new, side by side</div>
        <div class="legend"><span><i style="background:{PALETTE['bar_old']}"></i>{html.escape(old)}</span>
          <span><i style="background:{PALETTE['lime']}"></i>{html.escape(new)}</span></div>
      </div>
      <div class="bars">{''.join(groups)}</div>
      <div class="ab-muted" style="font-size:.8rem">New-version bar is green when it's really better, peach when it's really worse, gray when it could be luck.</div>
    </div>"""


def _rows(res: ExperimentResult, labels: dict, order: list[str]) -> str:
    out = []
    for i, m in enumerate(order):
        r = res.metrics[m]
        role = "Main goal" if m == res.primary else "Must not drop" if m in res.guardrails else "Also measured"
        if r.is_significant:
            good = r.diff > 0
            chip = (f'<span class="ab-pill" style="background:{"#e7ecc4" if good else "#fbe0cf"};'
                    f'color:{"#4f5330" if good else "#9a4a22"}">{"▲" if good else "▼"} Real difference</span>')
        else:
            chip = '<span class="ab-pill" style="background:#efebe5;color:#8b867f">Could be luck</span>'
        out.append(f"""
        <div class="row">
          <div class="ab-icon" style="background:{ICON_BG[i % len(ICON_BG)]}">{ICONS[i % len(ICONS)]}</div>
          <div class="mid"><div class="t">{role}</div>
            <div class="v">{html.escape(labels[m])}</div>
            <div class="v" style="font-size:.95rem">{fmt(r, r.treatment_mean)} <small>new · {fmt(r, r.control_mean)} old</small></div></div>
          <div class="r"><b>{r.relative_lift:+.1%}</b>{chip}</div>
        </div>""")
    return f'<div class="ab-list">{"".join(out)}</div>'


def results(res: ExperimentResult, labels: dict, old: str, new: str) -> str:
    order = [res.primary, *[m for m in res.metrics if m != res.primary]]
    return f"""
    <div class="ab"><div class="ab-grid">
      {_hero(res, labels, old, new)}
      {_side(res)}
      {_diff(res, labels)}
      {_bars(res, labels, order, old, new)}
      {_rows(res, labels, order)}
    </div></div>"""
