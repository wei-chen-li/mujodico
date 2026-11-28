"""Build the diagnosis report page (artifact/index.html)."""
import json, math, os
SP = os.path.dirname(os.path.abspath(__file__))
A = f'{SP}/artifact'
sk = json.load(open(f'{SP}/runs/sens_knob.json'))
sf = json.load(open(f'{SP}/runs/sens_fh.json'))

# ---------- sensitivity chart (log |d theta_N / d omega_k| vs time) ----------
W, H, L, R, T, B = 640, 300, 56, 16, 14, 40
x0, x1 = 0.0, 8.0
y0, y1 = -3.0, 2.0          # log10
def X(t): return L + (t - x0) / (x1 - x0) * (W - L - R)
def Y(g): return T + (y1 - math.log10(max(abs(g), 10 ** y0))) / (y1 - y0) * (H - T - B)
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Open-loop sensitivity of final object angle to an angular velocity error, knob versus fingers">']
for e in range(int(y0), int(y1) + 1):
  y = Y(10 ** e)
  svg.append(f'<line x1="{L}" x2="{W-R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
  lab = {-3: '0.001', -2: '0.01', -1: '0.1', 0: '1', 1: '10', 2: '100'}[e]
  svg.append(f'<text x="{L-8}" y="{y+4:.1f}" class="tick" text-anchor="end">{lab}</text>')
for t in range(0, 9, 2):
  svg.append(f'<text x="{X(t):.1f}" y="{H-B+18}" class="tick" text-anchor="middle">{t}</text>')
svg.append(f'<text x="{(L+W-R)/2}" y="{H-4}" class="axl" text-anchor="middle">time of the error along the plan (s)</text>')
yc = Y(0.22)
svg.append(f'<line x1="{L}" x2="{W-R}" y1="{yc:.1f}" y2="{yc:.1f}" class="ref"/>')
svg.append(f'<text x="{W-R-4}" y="{yc-6:.1f}" class="reflab" text-anchor="end">free-coasting knob, I/b = 0.22 s</text>')
def series(d, cls):
  for s, v in d.items():
    pts = ' '.join(f'{X(t):.1f},{Y(g):.1f}' for t, g in zip(v['t'], v['gain']))
    svg.append(f'<polyline points="{pts}" class="{cls}"/>')
    for t, g in zip(v['t'], v['gain']):
      svg.append(f'<circle cx="{X(t):.1f}" cy="{Y(g):.1f}" r="2.2" class="{cls}-pt"/>')
series(sk, 'sk'); series(sf, 'sf')
svg.append('</svg>')
SVG = '\n'.join(svg)

def vid(name, cap, tag, tagcls):
  return f'''<figure class="clip">
  <div class="cliphead"><span class="pill {tagcls}">{tag}</span><span class="cliptitle">{cap}</span></div>
  <video src="v/{name}.mp4" controls muted loop playsinline preload="metadata"></video>
  <figcaption><span class="lg plan">left: plan</span><span class="lg true">right: true-law open-loop replay</span>
  <a href="p/{name}.png" target="_blank" rel="noopener">diagnostic sheet</a></figcaption>
</figure>'''

html = open(f'{SP}/page_template.html').read()
html = html.replace('{{SENS_SVG}}', SVG)
for key, args in {
  'V_FH12': ('FingersSphere2dRandomizedHardLong_12', 'Seed 12, goal +75°: plan reaches the goal and the true replay follows it', 'consistent', 'ok'),
  'V_FH13': ('FingersSphere2dRandomizedHardLong_13', 'Seed 13, goal +112°: plan stalls at 45° and leans on forces across a 1 cm gap', 'unverified', 'bad'),
  'V_FH22': ('FingersSphere2dRandomizedHardLong_22', 'Seed 22, goal −82°: a plan-level near miss that is not a trajectory of the model', 'unverified', 'bad'),
  'V_K3': ('PushSquareKnobTable_3', 'Seed 3: planned forces at a 1–3 mm gap; the real pusher loses the knob at 4 s', 'unverified', 'bad'),
  'V_K1': ('PushSquareKnobTable_1', 'Seed 1: consistent plan, still 25° off after 400 open-loop steps', 'consistent', 'warn'),
  'V_K39': ('PushSquareKnobTable_39', 'Seed 39: consistent plan that also works open-loop', 'consistent', 'ok'),
  'V_SGR0': ('SGR_FH_0', 'Seed 0, goal −98°: failed by the H3 and M5 recipes; two strokes with a full release and posture reset at 2 s', 'consistent', 'ok'),
  'V_SGR16': ('SGR_FH_16', 'Seed 16, goal −94°: same structure, plan and true replay coincide', 'consistent', 'ok'),
  'V_V3FH0': ('V3_FH_0', 'Fingers-hard seed 0, goal −98°: turned in steps, with single-finger regrasps between them', 'stitched', 'ok'),
  'V_V3FH5': ('V3_FH_5', 'Fingers-hard seed 5: failed by both posture-reset stroke recipes (2 and 3 strokes)', 'stitched', 'ok'),
  'V_V3K3': ('V3_K_3', 'Knob seed 3: the H3 plan lost the knob at 4 s open-loop; WVCP is exact by construction', 'stitched', 'ok'),
  'V_V3PB': ('V3_PB_0', 'PushBox2d seed 0: idle for 1 s, travels to the far side of the box (1–2 s), then pushes it home in three strokes', 'stitched', 'ok'),
  'V_FR0': ('FingersSphere2dRandomized_0', 'Fingers randomized, seed 0', 'consistent', 'ok'),
  'V_AH0': ('AllegroBallTableHard_0', 'Allegro-hard, seed 0', 'consistent', 'ok'),
  'V_CH0': ('PushSphere2dHard_0', 'Circle-hard, seed 0', 'consistent', 'ok'),
}.items():
  html = html.replace('{{' + key + '}}', vid(*args))

# ---------- WVCP section ----------
import datetime
def rows(path):
  try: return [json.loads(l) for l in open(path)]
  except FileNotFoundError: return []
WV = rows(f'{SP}/runs/WV/WV.jsonl'); V3 = rows(f'{SP}/runs/V3/V2.jsonl') + rows(f'{SP}/runs/V3/PB.jsonl')
VH = rows(f'{SP}/runs/X/H.jsonl')
HN = {'PushSquareKnobTable': 10, 'FingersSphere2dRandomizedHardLong': 24, 'PushBox2d': 6, 'AllegroPen': 1, 'FingerCircularKnob': 1, 'FingersSphere2dRandomized': 10}
def tally(R, t, uniq=False):
  G = [r for r in R if r['task'] == t]
  if uniq: G = G[:1]
  if not G: return None
  ok = sum(r['true_ok'] for r in G); return ok, len(G), sorted(r['time'] for r in G)[len(G)//2]
def cell(tv, run_total=None):
  if tv is None: return '<span class="pill run">running</span>'
  ok, n, t = tv
  cls = 'ok' if ok == n else ('warn' if ok >= n / 2 else 'bad')
  extra = '' if run_total is None or n >= run_total else f' <span class="meta">({n}/{run_total} seeds done)</span>'
  return f'{ok}/{n} <span class="pill {cls}">{round(100*ok/n)}%</span> <span class="meta">{t:.0f} s</span>{extra}'
TASKS = [  # name, label, seeds, one-shot text, unique-instance
  ('PushSquareKnobTable', 'Knob, 400 steps', 40, '7/40 <span class="meta">(TVLQR 18–35)</span>', False),
  ('FingersSphere2dRandomizedHardLong', 'Fingers-hard ±60–120°, 200 steps', 24, '15/24 M5 · 20/24 posture-reset strokes', False),
  ('FingersSphere2dRandomized', 'Fingers randomized ±20–60° (regression)', 10, '24/24', False),
  ('PushSphere2dHard', 'Circle-hard (regression)', 10, '20/20', False),
  ('AllegroBallTableHard', 'Allegro-hard (regression)', 10, '20/20', False),
  ('PushBox2d', 'PushBox2d (held out)', 6, '1/6', False),
  ('PushCircularKnob', 'PushCircularKnob (held out)', 6, '0/6', False),
  ('FingerCircularKnob', 'FingerCircularKnob (held out, 1 instance)', 1, '0/1', True),
  ('PushMultiSphere2d', 'PushMultiSphere2d (held out)', 6, '6/6', False),
  ('AllegroCube', 'AllegroCube (held out)', 6, '1/6', False),
  ('AllegroPen', 'AllegroPen (held out, 1 instance)', 1, '0/1', True),
]
trs = []
for t, lab, n, one, u in TASKS:
  trs.append(f'      <tr><td>{lab}</td><td class="n">{one}</td><td class="n">{cell(tally(WV, t, u)) if tally(WV, t, u) else "–"}</td><td class="n">{cell(tally(V3, t, u), n)}</td><td class="n">{cell(tally(VH, t, u), HN[t]) if t in HN else "–"}</td></tr>')
html = html.replace('{{V3_ROWS}}', '\n'.join(trs))
pb = tally(V3, 'PushBox2d')
html = html.replace('{{PB_V3}}', f'{pb[0]}/{pb[1]} under the final recipe' if pb else '6/6 in a run that also had backtracking enabled (5 without it)')
html = html.replace('{{UPDATED}}', datetime.date.today().isoformat())
# window diagram
Wd, Hd = 760, 210; x0d, x1d = 70, 740; K = 4
def Xd(t): return x0d + t / K * (x1d - x0d)
g = [f'<div class="wvfig"><svg viewBox="0 0 {Wd} {Hd}" role="img" aria-label="Each window plans two windows ahead, commits one, and the next window starts from the true-law rollout of the committed controls">']
g.append(f'<line class="ax" x1="{x0d}" x2="{x1d}" y1="{Hd-30}" y2="{Hd-30}"/>')
for k in range(K + 1):
  g.append(f'<line class="ax" x1="{Xd(k):.0f}" x2="{Xd(k):.0f}" y1="{Hd-34}" y2="{Hd-26}"/><text class="tk" x="{Xd(k):.0f}" y="{Hd-10}" text-anchor="middle">{k} s</text>')
for j in range(K):
  y = 18 + j * 36; e = min(j + 2, K)
  g.append(f'<text class="lb" x="{x0d-8}" y="{y+15}" text-anchor="end">w{j+1}</text>')
  g.append(f'<rect class="plan" x="{Xd(j):.0f}" y="{y}" width="{Xd(e)-Xd(j):.0f}" height="20" rx="4"/>')
  g.append(f'<rect class="commit" x="{Xd(j):.0f}" y="{y+5}" width="{Xd(j+1)-Xd(j):.0f}" height="10" rx="3"/>')
  g.append(f'<circle class="dot" cx="{Xd(j):.0f}" cy="{y+10}" r="4"/>')
  if j < K - 1:
    g.append(f'<path class="roll" d="M{Xd(j+1):.0f},{y+15} L{Xd(j+1):.0f},{y+46}"/>')
g.append(f'<text class="tk" x="{Xd(2.05):.0f}" y="{18+10+4}">dashed: planned (lookahead to the next target or goal)</text>')
g.append(f'<text class="tk" x="{Xd(3.05):.0f}" y="{18+36+14}">solid: committed</text>')
g.append(f'<text class="tk" x="{Xd(1.05):.0f}" y="{18+3*36+14}">orange: true-law state each window starts from</text>')
g.append('</svg></div>')
html = html.replace('{{WV_SVG}}', '\n'.join(g))

open(f'{A}/index.html', 'w').write(html)
print('ok', len(html))
