"""Draw docs/sim_vs_robot.svg from results/finale.csv. Standard library only: python docs/make_figure.py"""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((ROOT / 'results/finale.csv').open()))
rows.sort(key=lambda r: -float(r['robot_rate']))

INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
OURS, OTHER = '#257de0', '#c2c2c2'
W, TOP, STEP, BAR = 860, 104, 27, 15
PANELS = (('Public simulation board, Total', 'public_board_total', 170), ('Real robot, success rate', 'robot_rate', 520))
SPAN = 270  # pixels for 0..100 %
H = TOP + STEP * len(rows) + 46


def text(x, y, s, size=12, fill=INK, anchor='start', weight='400'):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def bar(x, y, w, fill):
    r = min(4, w)
    if w <= 0:
        return ''
    return (f'<path d="M{x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{BAR - 2 * r} a{r},{r} 0 0 1 -{r},{r} '
            f'h-{w - r:.1f} z" fill="{fill}"/>')


out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
       f'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
       f'aria-label="Simulation score and real-robot success of the 14 finalists">',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       text(20, 30, 'A high simulation score did not mean a high real-robot score', 17, weight='600'),
       text(20, 50, 'The 14 finalists, sorted by real-robot success. RoboPerst is highlighted.', 12.5, MUTED)]
bottom = TOP + STEP * len(rows) - 4
for title, key, x0 in PANELS:
    out.append(text(x0, 82, title, 12.5, INK, weight='600'))
    for t in (0, 25, 50, 75, 100):
        x = x0 + SPAN * t / 100
        out.append(f'<line x1="{x}" y1="{TOP - 8}" x2="{x}" y2="{bottom}" stroke="{AXIS if t == 0 else GRID}"/>')
        out.append(text(x, bottom + 16, f'{t}%', 11, MUTED, 'middle'))
    for i, r in enumerate(rows):
        y, v, ours = TOP + STEP * i, float(r[key]), r['team'] == 'RoboPerst'
        out.append(bar(x0, y, SPAN * v, OURS if ours else OTHER))
        label = f'{v * 100:.0f}%'
        if key == 'robot_rate':
            label += f'  ({r["robot_successes"]}/{r["robot_decided"]})'
        out.append(text(x0 + SPAN * v + 6, y + BAR - 3, label, 11.5, INK, weight='600' if ours else '400'))
for i, r in enumerate(rows):
    ours = r['team'] == 'RoboPerst'
    out.append(text(160, TOP + STEP * i + BAR - 3, r['team'], 12.5, INK, 'end', '600' if ours else '400'))
out.append(text(20, H - 8, 'Source: competition.phail.ai, final results read on 18 December 2026. Teams that left in an '
                           'earlier robot round ran fewer episodes.', 11, MUTED))
out.append('</svg>')
(ROOT / 'docs/sim_vs_robot.svg').write_text('\n'.join(out) + '\n')
