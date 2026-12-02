"""Unattended phase-C finisher.  (1) When the H100 (7435439) is gone or within 15 min of its limit, kill nothing; launch the
missing seeds (of s0-19) of every phase-C arm on holder H200 7452005.  (2) When all arms have 20 rows, pick the best rho
(most solves; ties -> smaller rho; F0 and FB are controls) and launch its confirmation on s40-79 (label <best>C) on the holder.
(3) Release the holder when that finishes.  Log: logs/phaseC_watch.log"""
import json, os, subprocess, time
R = '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_liftstack/results/gpu'; HOLD = '7452005'; H100 = '7435439'
ARMS = {'FBS': 0, 'F0S': 1e-9, 'F25S': 0.25, 'F50S': 0.5, 'F1S': 1.0}
LAW = 'TGATE=0.5 TGATE_SCOPE=true TRUE_STEP=sap'
def log(s):
  open(R + '/logs/phaseC_watch.log', 'a').write(time.strftime('%H:%M ') + s + '\n')
GOAL = {}
def rows():
  out = {}
  try:
    for l in open(R + '/fric/full.jsonl'):
      if l.startswith('{'):
        r = json.loads(l); out.setdefault(r['label'], {})[r['seed']] = bool(r['true_ok']); GOAL.setdefault(r['label'], {})[r['seed']] = float(r['true_goal'])
  except FileNotFoundError: pass
  return out
def sq(j, f='%T'):
  return subprocess.run(['squeue', '-h', '-j', j, '-o', f], capture_output=True, text=True).stdout.strip()
def left_min(j):
  s = sq(j, '%L')
  if not s: return -1
  d = 0
  if '-' in s: d, s = s.split('-'); d = int(d)
  p = [int(x) for x in s.split(':')]
  while len(p) < 3: p.insert(0, 0)
  return d * 1440 + p[0] * 60 + p[1] + p[2] / 60
def launch(cmd, tag):
  sh = f'{R}/run_{tag}.sh'
  open(sh, 'w').write('#!/bin/bash\ncd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev; source .venv/bin/activate; source pace_env.sh >/dev/null\n' + cmd + '\nwait\n')
  os.chmod(sh, 0o755)
  pr = subprocess.Popen(['setsid', 'nohup', 'srun', f'--jobid={HOLD}', '--overlap', '-n1', '-N1', 'bash', sh],
                   stdout=open(f'{R}/logs/{tag}.step.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
  log(f'launched {tag} on {HOLD}')
  return pr
def arm_cmd(lab, rho, seeds, memfrac):
  x = 'LFV=dumpfric' + (f' FRIC_RHO={rho}' if rho else '')
  return (f'env TASK=GripperCubeLift JAX_PLATFORMS= MEMFRAC={memfrac} {LAW} RESDIR={R}/fric bash /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts/fast.sh quick '
          f'{",".join(map(str, seeds))} {lab} /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-30_speed/scripts/fpjmr.sh {x} > {R}/logs/{lab}_{seeds[0]}.out 2>&1 &')
state = os.environ.get('PC_STATE', 'wait_hold'); conf = None; rest = None
log('watcher started (v2: holder runs missing seeds in reverse while the H100 runs forward); holder ' + HOLD)
while True:
  time.sleep(120)
  rw = rows()
  complete = all(len(rw.get(a, {})) >= 20 for a in ARMS)
  if state == 'wait_hold':
    if complete:
      state = 'pick'
    elif sq(HOLD) == 'RUNNING':
      cmds = []
      for a, rho in ARMS.items():
        miss = [s for s in range(19, -1, -1) if s not in rw.get(a, {})]
        if miss: cmds.append(arm_cmd(a, rho, miss, 0.17))
      log('holder up; reverse-order seeds per arm: ' + str({a: 20 - len(rw.get(a, {})) for a in ARMS}))
      rest = launch(chr(10).join(cmds), 'phaseC_rest'); state = 'wait_all'
  if state == 'wait_all' and complete:
    steps = [x for x in subprocess.run(['squeue', '-h', '-s', '-j', HOLD, '-o', '%i'], capture_output=True, text=True).stdout.split() if x.split('.')[-1].isdigit()]
    for st in steps: subprocess.run(['scancel', st])
    log(f'all arms complete; cancelled holder steps {steps}')
    time.sleep(30); state = 'pick'
  if state == 'pick':
    import statistics
    score = {a: (sum(rw[a].values()), sum(GOAL[a][s] < 0.1 for s in GOAL[a]), round(statistics.median(GOAL[a].values()), 4)) for a in ARMS}
    log('s0-19 (solves, near<0.1, median goal): ' + str(score))
    cand = sorted(['F25S', 'F50S', 'F1S'], key=lambda a: (-score[a][0], -score[a][1], score[a][2], ARMS[a]))
    best = cand[0]
    if sq(HOLD) != 'RUNNING':
      continue
    conf = best[:-1] + 'C'
    launch(arm_cmd(conf, ARMS[best], list(range(40, 80)), 0.3), 'phaseC_conf')
    log(f'best rho {ARMS[best]} ({best}); confirmation {conf} on s40-79 vs LFJ 8/40'); state = 'wait_conf'
  if state == 'wait_conf' and len(rw.get(conf, {})) >= 40:
    log(f'{conf}: {sum(rw[conf].values())}/40 (LFJ 8/40). releasing {HOLD}')
    subprocess.run(['scancel', HOLD]); break
