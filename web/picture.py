"""Draws one recorded run as a static SVG (the picture in the README)."""

from __future__ import annotations

import math
from html import escape
from typing import Any

INK, SHEET, SOFT, RED, PLUM = "#14285c", "#edf5ef", "#c4d9cc", "#c22d08", "#7d1f63"


def timetable(run: dict[str, Any], title: str, subtitle: str) -> str:
    """Hosts as rows, time from left to right, messages as lines between rows."""
    events = [e for e in run["events"] if e[1] not in ("steps", "connect")]
    hosts = list(dict.fromkeys(e[2] for e in events if e[1] == "boot"))
    xs: list[float] = []
    x, last = 90.0, 0
    for t, *_ in events:
        x += 3 + (min(26.0, 6 * math.log2(1 + (t - last) / 1e6)) if t > last else 0)
        xs.append(x)
        last = t
    scale = 1070 / (xs[-1] - 90)
    xs = [90 + (v - 90) * scale for v in xs]
    y = {h: 110 + 78 * i for i, h in enumerate(hosts)}
    height = 110 + 78 * len(hosts)
    font = "font-family=\"'Avenir Next Condensed','Roboto Condensed','Arial Narrow',sans-serif\""
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" role="img" {font}>',
           f"<title>{escape(title)}</title>", f'<rect width="1200" height="{height}" fill="{SHEET}"/>',
           f'<text x="24" y="44" font-size="30" font-weight="700" fill="{INK}">{escape(title)}</text>',
           f'<text x="24" y="70" font-size="18" fill="{INK}">{escape(subtitle)}</text>']
    shown = -99.0
    for (t, *_), v in zip(events, xs, strict=True):
        if v - shown > 90:
            out.append(f'<path d="M{v:.1f} 88V{height - 34}" stroke="{SOFT}"/>')
            out.append(f'<text x="{v:.1f}" y="{height - 14}" font-size="15" fill="{INK}">{t / 1e6:.0f} ms</text>')
            shown = v
    for h in hosts:
        out.append(f'<text x="24" y="{y[h] + 6}" font-size="20" font-weight="600" fill="{INK}">{escape(h)}</text>')
        out.append(f'<path d="M90 {y[h]}H1180" stroke="{INK}" stroke-width="1.6"/>')
    sent = {e[3]["id"]: i for i, e in enumerate(events) if e[1] == "send"}
    for i, (_, kind, host, data) in enumerate(events):
        if kind in ("recv", "drop") and data["id"] in sent:
            s = sent[data["id"]]
            to = events[s][3]["to"]
            lost = kind == "drop"
            x1, y1, x2, y2 = xs[s], y[events[s][2]], xs[i], y[to]
            if lost:
                y2 = round(y1 + (y2 - y1) * 0.6)
            style = f'stroke="{RED}" stroke-dasharray="4 4"' if lost else f'stroke="{INK}" stroke-opacity=".75"'
            out.append(f'<path d="M{x1:.1f} {y1}L{x2:.1f} {y2}" {style} stroke-width="1.4"/>')
    for (_, kind, host, _data), v in zip(events, xs, strict=True):
        if host not in y:
            continue
        if kind == "state":
            out.append(f'<rect x="{v - 4:.1f}" y="{y[host] - 4}" width="8" height="8" fill="{SHEET}" stroke="{INK}"/>')
        elif kind in ("crash", "kill"):
            out.append(f'<rect x="{v - 4:.1f}" y="{y[host] - 26}" width="8" height="52" fill="{RED}"/>')
        elif kind == "restart":
            out.append(f'<circle cx="{v:.1f}" cy="{y[host]}" r="7" fill="{RED}"/>')
        elif kind == "pause":
            out.append(f'<circle cx="{v:.1f}" cy="{y[host]}" r="7" fill="{PLUM}"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
