"""Performance tab → Timeline: the text it shows (hover text, help tooltips, small formats),
shared by the graph, the profiler panel and the view."""

from __future__ import annotations

from html import escape

from PySide6.QtGui import QColor, QPalette

from .gpu_counters import MEASURES, PREFIX
from .timeline import (
    METRIC,
    METRICS,
    MODS,
    PHASE,
    Metric,
    Sample,
    format_value,
)

ALL_MEASURES = {**METRIC, **{m.key: m for m in MEASURES}}
BOTTLENECK_COLOR = "#e5484d"


def bottleneck_labels(keys) -> list[str]:
    """Vertical-axis labels for the bottlenecks in `keys`. GPU counters are left out: one only
    ever confirms a reading that is listed with it (GPU compute, memory bandwidth, PCIe); the
    vertical-axis list still shows it in red."""
    return [METRIC[k].label for k in keys if k in METRIC]


def hover_html(s: Sample, sids: list[str], names: dict[str, str], measure: Metric, ago: float, pal: QPalette,
               counters: list[tuple[str, str, str]] = (), limiting=()) -> str:
    """The hover text: one line per reading, extra detail indented and lighter beneath it."""
    fg, bg = pal.color(QPalette.ToolTipText), pal.color(QPalette.ToolTipBase)
    dim = QColor(
        (fg.red() + bg.red()) // 2, (fg.green() + bg.green()) // 2, (fg.blue() + bg.blue()) // 2
    ).name()
    rows: list[str] = []

    def heading(html: str, top_gap: bool = True) -> None:
        pad = "padding-top:6px;" if top_gap else ""
        rows.append(f"<tr><td colspan='2' style='{pad}'>{html}</td></tr>")

    def note(text: str) -> None:
        rows.append(
            f"<tr><td colspan='2' style='color:{dim}; font-size:small; padding-left:16px'>{escape(text)}</td></tr>"
        )

    def stat(m: Metric, value: float | None, extra: str = "") -> None:
        label, val = m.label.split(" (")[0], format_value(m, value)
        if m.key == measure.key:
            label, val = f"<b>{label}</b>", f"<b>{val}</b>"
        tail = f" <span style='color:{dim}'>{extra}</span>" if extra else ""
        rows.append(f"<tr><td style='padding-left:8px'>{label}</td><td align='right'>&nbsp;&nbsp;{val}{tail}</td></tr>")

    when = "now" if ago < 0.05 else f"{ago:.1f} s ago"
    heading(f"<b>{when}</b>", top_gap=False)
    ordered = [k for k in ALL_MEASURES if k in set(limiting)]
    if ordered:
        heading(f"<span style='color:{BOTTLENECK_COLOR}'>Bottleneck: {escape(', '.join(bottleneck_labels(ordered)))}"
                "</span>", top_gap=False)
    for sid in sids:
        ss = s.services.get(sid)
        if ss is None:
            continue
        name = escape(names.get(sid, sid))
        if not ss.phase:
            # Idle: one line, just what it holds on the GPU (services stay in their usual order).
            vram = format_value(METRIC["vram"], ss.values.get("vram"))
            rows.append(f"<tr><td style='padding-top:6px'><b>{name}</b> — idle</td>"
                        f"<td align='right' style='padding-top:6px'>&nbsp;&nbsp;VRAM {vram}</td></tr>")
            continue
        ph = PHASE[ss.phase]
        heading(f"<b>{name}</b> — <span style='color:{ph.color}'>■</span> {ph.label}")
        for line in ss.notes.get("phase", ()):
            note(line)
        for m in ss.mods:
            note(MODS[m])
        for m in METRICS:
            if m.key not in ss.values:
                continue
            stat(m, ss.values[m.key], "" if m.per_service else "(share of the whole GPU)")
            for line in ss.notes.get(m.key, ()):
                note(line)
    if counters:
        heading("<b>GPU counters</b> <span style='font-size:small'>(whole GPU, 1000 samples/s)</span>")
        for key, label, text in counters:
            if PREFIX + key == measure.key:
                label, text = f"<b>{label}</b>", f"<b>{text}</b>"
            rows.append(f"<tr><td style='padding-left:8px'>{label}</td><td align='right'>&nbsp;&nbsp;{text}</td></tr>")
    heading("<b>Whole system</b>")
    for m in METRICS:
        if m.key in s.system:
            stat(m, s.system[m.key])
    return "<table cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>"


def help_html(title: str, text: str, escaped: bool = False) -> str:
    """Rich text, so Qt wraps the tooltip instead of drawing one very long line."""
    body = text if escaped else escape(text)
    return f"<p style='white-space:normal'><b>{escape(title)}</b></p><p>{body}</p>"


def format_ms(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 0.001:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds * 1e6:.0f} µs"


def format_bytes(n: int) -> str:
    return f"{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{n / 1024**2:.1f} MB"
