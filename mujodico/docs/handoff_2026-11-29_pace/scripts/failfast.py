"""Fail-fast screen score (2026-11-30 pm): per label (3.75 cm block, short ITER_CAP runs), per seed: the row's cube-only key and, from a
true-law CPU replay of the stored plan, whether the cube was LIFTED above the block top (A bottom > top + 5 mm at any step) and
whether it ended over the block.  usage (repo root): failfast.py <Task> <label> [label ...]"""
import os, sys, json
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
import simtools
task = sys.argv[1]; R = 'mujodico/docs/handoff_2026-11-29_pace/results/robust'
rows = {}
for l in open(os.path.join(R, 'c.jsonl')):
  r = json.loads(l); rows[(r['label'], r['seed'])] = r
for lab in sys.argv[2:]:
  out = []; nl = no = nr = 0
  for (l_, s), r in sorted(rows.items(), key=lambda kv: kv[0][1]):
    if l_ != lab: continue
    f = os.path.join(R, 'plans', f'{lab}_{task}_{s}.npz')
    if not os.path.exists(f): continue
    t = T.TASKS[task](s); m = t.model; us = np.load(f)['us']; a = T._qpos_adr(m, 'cubeA'); b = T._qpos_adr(m, 'cubeB')
    gB = m.geom('cubeB').id; top = t.x_0[b + 2] + m.geom_size[gB][2]; half = m.geom_size[gB][0]
    X = np.asarray(simtools.sim_true(t, us)); ab = 1e3 * (X[:, a + 2].max() - 0.025 - top)
    over = 1e3 * (half - np.max(np.abs(X[-1, a:a + 2] - X[0, b:b + 2])))
    key = max(r.get('true_goal', 9) or 9, r.get('fine_goal') or 0)
    lifted = ab > 5; on = over > 0 and 1e3 * (X[-1, a + 2] - 0.025 - top) > -3
    nl += lifted; no += on; nr += (key < 0.01 and r.get('valid', True))
    out.append(f's{s}:{key:.3f}{"L" if lifted else ""}{"O" if on else ""}')
  print(f'{lab}: n {len(out)} robust {nr} lifted {nl} on-block {no} | ' + ' '.join(out), flush=True)
