"""Make the three figures embedded in v1.0project.md from exported CSVs."""

from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd


OUT = Path(__file__).resolve().parent / "stage2_results"
COLOR = {"C": "#475569", "MLP": "#2563eb", "EXTRA_TREES": "#d97706"}


def start(title, subtitle):
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" viewBox="0 0 1000 560">',
        '<rect width="1000" height="560" fill="white"/>',
        f'<text x="70" y="38" font-family="Arial" font-size="22" font-weight="bold">{escape(title)}</text>',
        f'<text x="70" y="63" font-family="Arial" font-size="13" fill="#475569">{escape(subtitle)}</text>',
    ]


def text(parts, x, y, value, anchor="start", size=13, color="#334155"):
    parts.append(
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="Arial" '
        f'font-size="{size}" fill="{color}">{escape(str(value))}</text>'
    )


def line(parts, x1, y1, x2, y2, color="#cbd5e1", width=1):
    parts.append(
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"/>'
    )


def save(parts, name):
    path = OUT / name
    path.write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")
    ET.parse(path)


def intervals():
    rows = pd.read_csv(OUT / "sharpe_comparisons.csv")
    parts = start(
        "Net Sharpe difference: learned overlay minus control",
        "Bonferroni-adjusted 95% paired intervals; 10,000 draws, 20-session blocks",
    )
    x = lambda v: 360 + (v + 0.8) / 2.3 * 570
    for tick in (-0.5, 0, 0.5, 1.0, 1.5):
        xx = x(tick)
        line(parts, xx, 105, xx, 455, "#64748b" if tick == 0 else "#e2e8f0", 2 if tick == 0 else 1)
        text(parts, xx, 482, f"{tick:+.1f}", "middle")
    for j, row in rows.iterrows():
        yy = 133 + j * 52
        color = COLOR[row.learned]
        text(parts, 70, yy + 5, f"{row.learned} vs {row.control}", size=14)
        lo, hi, point = x(row.bonferroni_95_low), x(row.bonferroni_95_high), x(row.net_sharpe_difference)
        line(parts, lo, yy, hi, yy, color, 4)
        line(parts, lo, yy - 7, lo, yy + 7, color, 2)
        line(parts, hi, yy - 7, hi, yy + 7, color, 2)
        parts.append(f'<circle cx="{point:.1f}" cy="{yy:.1f}" r="6" fill="{color}"/>')
    text(parts, 645, 522, "All six intervals include zero", "middle", 14)
    save(parts, "sharpe_intervals.svg")


def contributions():
    rows = pd.read_csv(OUT / "market_contributions.csv").set_index("strategy")
    parts = start("Net P&L by market", "2024–2026; after modeled transaction costs")
    x = lambda v: 270 + (v + 120000) / 470000 * 660
    for tick in (-100000, 0, 100000, 200000, 300000):
        xx = x(tick)
        line(parts, xx, 115, xx, 435, "#64748b" if tick == 0 else "#e2e8f0", 2 if tick == 0 else 1)
        text(parts, xx, 462, f"{tick/1000:,.0f}k", "middle")
    colors = {"NQ": "#2563eb", "GC": "#d97706", "CL": "#64748b"}
    for j, (strategy, title) in enumerate((("C", "Continuous trend"), ("MLP", "MLP overlay"), ("EXTRA_TREES", "Extra Trees overlay"))):
        base = 155 + 105 * j
        text(parts, 70, base + 25, title, size=14)
        for k, market in enumerate(("NQ", "GC", "CL")):
            value = rows.loc[strategy, f"net_pnl_{market}"]
            yy = base + 23 * k
            x0, x1 = x(0), x(value)
            parts.append(
                f'<rect x="{min(x0,x1):.1f}" y="{yy:.1f}" width="{max(abs(x1-x0),1):.1f}" '
                f'height="14" fill="{colors[market]}"/>'
            )
            text(parts, 245, yy + 12, market, "end", 11)
    text(parts, 500, 518, "Gold contributes most of the positive net P&L", "middle", 14)
    save(parts, "market_contributions.svg")


def costs():
    rows = pd.read_csv(OUT / "cost_sensitivity.csv")
    parts = start("Net Sharpe under modeled transaction costs", "Same positions revalued at 0, 5, and 10 bps per side")
    x = lambda v: 170 + v / 10 * 710
    y = lambda v: 430 - (v - 0.65) / 0.8 * 315
    for tick in (0.8, 1.0, 1.2, 1.4):
        yy = y(tick)
        line(parts, 170, yy, 880, yy, "#e2e8f0")
        text(parts, 150, yy + 5, f"{tick:.1f}", "end")
    for tick in (0, 5, 10):
        xx = x(tick)
        line(parts, xx, 115, xx, 430, "#e2e8f0")
        text(parts, xx, 458, str(tick), "middle")
    text(parts, 525, 493, "Transaction cost (bps per side)", "middle")
    for strategy in ("C", "MLP", "EXTRA_TREES"):
        subset = rows[rows.strategy == strategy].sort_values("cost_bps_per_side")
        points = [(x(row.cost_bps_per_side), y(row.net_sharpe)) for row in subset.itertuples()]
        parts.append(
            f'<polyline points="{" ".join(f"{xx:.1f},{yy:.1f}" for xx, yy in points)}" '
            f'fill="none" stroke="{COLOR[strategy]}" stroke-width="3"/>'
        )
        for xx, yy in points:
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="6" fill="{COLOR[strategy]}"/>')
        text(parts, 899, points[-1][1] + 5, strategy, color=COLOR[strategy])
    save(parts, "cost_sensitivity.svg")


if __name__ == "__main__":
    intervals()
    contributions()
    costs()
    print("Wrote sharpe_intervals.svg, market_contributions.svg, cost_sensitivity.svg")
