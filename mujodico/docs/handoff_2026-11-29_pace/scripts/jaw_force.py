import os, sys
exec(open('mujodico/docs/handoff_2026-11-29_pace/scripts/carry_probe.py').read().split('D, lab, task, seeds')[0])
for spec in sys.argv[1:]:
  lab, task, s, kev = spec.split(':'); s, kev = int(s), int(kev)
  t = T.TASKS[task](s); m = t.model; us = np.load(f'mujodico/docs/handoff_2026-11-29_pace/results/cpu/plans/{lab}_{task}_{s}.npz')['us']
  X = np.asarray(sim_true(t, us)); off = np.asarray(getattr(t, 'u_offset', np.zeros(m.nu)), float)
  jl, jr = T._qpos_adr(m, 'jl'), T._qpos_adr(m, 'jr'); kp = m.actuator_gainprm[6, 0]; fr = m.actuator_forcerange[6]
  rows = []
  for k in range(kev - 3, kev + 1):
    fl = float(np.clip(kp * (us[k, 6] + off[6] - X[k, jl]), *fr)); frr = float(np.clip(kp * (us[k, 7] + off[7] - X[k, jr]), *fr))
    rows.append(f'k{k}: jaw targets {1e3*(us[k,6]+off[6]):4.0f}/{1e3*(us[k,7]+off[7]):4.0f} mm pos {1e3*X[k,jl]:4.0f}/{1e3*X[k,jr]:4.0f} -> force {fl:6.1f}/{frr:6.1f} N')
  print(f'{lab} s{s} (event k {kev}): ' + ' | '.join(rows), flush=True)
