"""E0: offline reach-value probe (HANDOFF_contact_location_lifting.md section 4, E0).  CPU, no solver change.

For a task and frozen controls U (zeros, a stored plan, or a dump's hand-off), the lifted robot geoms (loc_patch.lifted_pairs,
robot geom vs free-body geom) are displaced by delta (shift mode, world frame), constant per geom over three time blocks
(first / middle / last third of the horizon).  On the SMOOTHED planning model (true_step with smoothing = cs x MULT,
far_field_margin 0.01 = LMS_KW), measure
  g0          |dJ/d delta| at delta = 0 (max over geoms and blocks of the 3-vector norm)
  V_local(e)  fraction of the incumbent's STATE cost (stage + terminal, Q / Qf; U frozen so the control cost is constant)
              removed by a local quasi-Newton solve (L-BFGS on a smooth radial squash onto |delta_kb| <= e) from delta = 0
  V_best(e)   max of V_local and the best of NSTART random starts (batched Adam in the squash variable, then the best is
              polished by L-BFGS); e in {0.5, 1, 2, 4} h and 'unb' (= UNB m, scene scale), h = smallest half-size of the
              lifted objects
  mode        at the best delta for e = 2h and 'unb': opposition (min n_i.n_j over simultaneously loaded robot-object
              contacts of different robot bodies), the upward component of the force direction on the object, the faces
              (object frame) that carry load, the share of steps with an opposed pair (n_i.n_j < -0.7)
  exploit     peak free-body linear / angular speed under the best delta vs VG_V = 3 m/s, VG_W = 25 rad/s
usage: loc_probe.py OUT.jsonl SPEC ...   SPEC = task:seed[:file[:what]]
         file .npz: what = key (default us);  file .pkl: what = pb (default: hand-off W[:, :nu] of the 'pb' record) | last
         (last 'ip' record's W[:, :nu]);  no file: zero controls
env: MULTS (default 10,1)  NSTART (20)  ADAM_IT (60)  LBFGS_IT (40)  UNB (0.25)  CAND (regex on lifted robot geom names)  TOOLG (regex: tool geoms on a free body, lifted vs other free bodies, D6)
     PLAN (planning-model suffix to use if registered, e.g. Heavy100)"""
import os, sys, json, time, re, pickle
H_ = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H_, '..', '..')
sys.path.insert(0, H_)
for p in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-25_mech/scripts',
          'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-29_tools/scripts',
          'handoff_2026-11-30_allegro/scripts'):
  sys.path.insert(0, os.path.join(D, p))
import numpy as np
import jax, jax.numpy as jp
jax.config.update('jax_enable_x64', True)
import scipy.optimize as so
import bench_tasks as T
for _m in ('mech_tasks', 'diag_tasks', 'fix_tasks', 'tool_tasks', 'clean_tasks'):
  try:
    __import__(_m)
  except Exception as e:  # noqa
    print('import', _m, 'failed:', e)
from mujodico import mjx
from mujodico.trajopt._src import transcriptions as TR
from mujodico.examples.methods import IppasLiftedMultipleShooting, util
import loc_patch as L

OUT = sys.argv[1]
MULTS = [float(v) for v in os.environ.get('MULTS', '10,1').split(',')]
NSTART = int(os.environ.get('NSTART', '20')); ADAM_IT = int(os.environ.get('ADAM_IT', '60'))
LBFGS_IT = int(os.environ.get('LBFGS_IT', '40')); UNB = float(os.environ.get('UNB', '0.25'))
CAND = os.environ.get('CAND'); TOOLG = os.environ.get('TOOLG'); PLAN = os.environ.get('PLAN', '')
EPS_H = [0.5, 1.0, 2.0, 4.0]
VG_V, VG_W = 3.0, 25.0


def half_size(m, g):
  t, s = int(m.geom_type[g]), np.asarray(m.geom_size[g])
  return {2: s[0], 3: s[0], 5: s[0], 6: float(np.min(s))}.get(t, float(np.min(s[s > 0])) if np.any(s > 0) else 0.02)


def load_us(spec_file, what, N, nu):
  if spec_file is None:
    return np.zeros((N, nu)), 'zero'
  if spec_file.endswith('.npz'):
    return np.load(spec_file)[what or 'us'][:, :nu], os.path.basename(spec_file) + ':' + (what or 'us')
  recs = pickle.load(open(spec_file, 'rb'))
  if (what or 'pb') == 'pb':
    r = [r for r in recs if r.get('kind') == 'pb'][-1]
  else:
    r = [r for r in recs if r.get('kind') == 'ip'][-1]
  return np.asarray(r['W'])[:, :nu], os.path.basename(spec_file) + ':' + (what or 'pb')


_CACHE = {}


def build(pname):
  if pname in _CACHE:
    return _CACHE[pname]
  t = T.TASKS[pname](0)
  _CACHE[pname] = t
  return t


for spec in sys.argv[2:]:
  parts = spec.split(':'); task, seed = parts[0], int(parts[1])
  sfile = parts[2] if len(parts) > 2 else None; what = parts[3] if len(parts) > 3 else None
  pname = task + PLAN if PLAN and task + PLAN in T.TASKS else task
  t = T.TASKS[pname](seed); m = t.model; N, nu = t.horizon, t.nu
  U, ulab = load_us(sfile, what, N, nu)
  rg, og = L.lifted_pairs(m, tool_regex=TOOLG)
  if CAND:
    keep = [i for i, g in enumerate(rg) if re.search(CAND, m.geom(int(g)).name or '')]
    rg, og = rg[keep], og[keep]
  K = len(rg)
  h = min(half_size(m, int(g)) for g in set(og.tolist()))
  print(f'== {task} s{seed} {ulab}: {K} lifted robot geoms {[m.geom(int(g)).name for g in rg]} '
        f'objects {sorted({m.geom(int(g)).name for g in og})} h={h:.4f}', flush=True)
  tm = IppasLiftedMultipleShooting(t, far_field_margin=0.01); tr = tm.transcription; cs = tr.contact_smoothing
  Q, Qf, goal, qw = jp.asarray(t.Q), jp.asarray(t.Qf), jp.asarray(t.x_goal), t.quaternion_w_idxs
  x0 = jp.asarray(t.x_0); Uj = jp.asarray(U)
  blk = jp.asarray(np.minimum(np.arange(N) * 3 // N, 2))
  # mode read-out model: same law parameters as the transcription's planning model
  mm = mjx.put_model(m, impl='jax', contact_approximation=t.contact_approx, contact_smoothing=cs)
  mm = mm.replace(opt=mm.opt.replace(_impl=mm.opt._impl.replace(contact_far_field_margin=0.01)))
  dd = mjx.make_data(mm, impl='jax')
  _, contacts = TR._extract_contact_indices(mm)
  cg = np.asarray(jax.jit(mjx.fwd_position)(mm, dd)._impl.contact.geom)          # (ncon, 2) static pairs
  rset = set(rg.tolist()); oset = set(og.tolist())
  ro_idx, ro_obj_is2 = [], []
  for i, (g1, g2) in enumerate(cg):
    if g1 in rset and g2 in oset:
      ro_idx.append(i); ro_obj_is2.append(True)
    elif g2 in rset and g1 in oset:
      ro_idx.append(i); ro_obj_is2.append(False)
  ro_idx = np.array(ro_idx, int)
  if len(ro_idx) == 0:
    print('  no robot-object contact slots in the model: skipped', flush=True); continue
  ro_s = jp.asarray(np.where(ro_obj_is2, 1.0, -1.0))
  ro_cf = np.array([contacts[i].cf_index for i in ro_idx], int)
  ro_rbody = np.array([int(m.geom_bodyid[cg[i][0] if ro_obj_is2[j] else cg[i][1]]) for j, i in enumerate(ro_idx)], int)
  ro_ogeom = np.array([int(cg[i][1] if ro_obj_is2[j] else cg[i][0]) for j, i in enumerate(ro_idx)])
  diffbody = jp.asarray(ro_rbody[:, None] != ro_rbody[None, :])
  fjnt = [j for j in range(m.njnt) if int(m.jnt_type[j]) == 0]
  fv = np.array([m.nq + int(m.jnt_dofadr[j]) for j in fjnt], int)
  objmass = float(np.max([m.body_subtreemass[int(m.jnt_bodyid[j])] for j in fjnt])) if fjnt else 0.1
  fthr = 0.05 * objmass * 9.81

  def roll(delta, sig):          # delta (K, 3, 3): geom x block x xyz
    def step(x, inp):
      u, b = inp
      with L.offsets(rg, delta[:, b, :]):
        xn, cf = tr.true_step(x, u, sig)
      return xn, (xn, cf)
    _, (xs, cfs) = jax.lax.scan(step, x0, (Uj, blk))
    return jp.concatenate([x0[None], xs]), cfs

  def cost(xs):
    st = jp.sum(jax.vmap(lambda x: util.state_cost(Q, goal, x, qw))(xs[:-1]))
    return st + util.state_cost(Qf, goal, xs[-1], qw)

  def squash(z, e):
    n = jp.sqrt(jp.sum(z * z, -1, keepdims=True) + 1e-24)
    return e * z * (jp.tanh(n) / n)

  def mode(delta, sig):
    xs, cfs = roll(delta, sig)
    def frames(x, b):
      d = dd.replace(qpos=x[:m.nq], qvel=x[m.nq:m.nq + m.nv])
      with L.offsets(rg, delta[:, b, :]):
        d = mjx.fwd_position(mm, d)
      c = d._impl.contact
      n = c.frame[ro_idx, 0, :] * ro_s[:, None]                          # force direction on the object (world)
      R = d.geom_xmat[ro_ogeom]                                         # object frame
      nl = jp.einsum('kji,kj->ki', R, -n)                               # outward surface normal at the contact, object frame
      return n, nl
    n, nl = jax.vmap(frames)(xs[:-1], blk)
    fn = cfs[:, ro_cf]
    on = fn > fthr
    dots = jp.einsum('tki,tli->tkl', n, n)
    pair = on[:, :, None] & on[:, None, :] & diffbody[None]
    opp_t = jp.min(jp.where(pair, dots, 2.0), axis=(1, 2))
    up = jp.max(jp.where(on, n[:, :, 2], -2.0))
    ax = jp.argmax(jp.abs(nl), -1)
    face = ax * 2 + (jp.take_along_axis(nl, ax[..., None], -1)[..., 0] < 0)
    vlin = jp.max(jp.stack([jp.linalg.norm(xs[:, fv[i]:fv[i] + 3], axis=1) for i in range(len(fv))])) if len(fv) else 0.0
    vang = jp.max(jp.stack([jp.linalg.norm(xs[:, fv[i] + 3:fv[i] + 6], axis=1) for i in range(len(fv))])) if len(fv) else 0.0
    return dict(opp=opp_t, up=up, face=face, on=on, vlin=vlin, vang=vang, J=cost(xs))

  for mult in MULTS:
    sig = jp.asarray(cs * mult); t0 = time.time()
    Jfun = jax.jit(lambda dl: cost(roll(dl, sig)[0]))
    vg = jax.jit(jax.value_and_grad(lambda dl: cost(roll(dl, sig)[0])))
    J0, g0 = vg(jp.zeros((K, 3, 3))); J0 = float(J0); g0 = np.asarray(g0)
    tg = time.time() - t0
    g0n = float(np.max(np.linalg.norm(g0, axis=-1)))
    ctrl = float(np.sum([util.control_cost(jp.asarray(t.R), jp.asarray(t.u_ref), jp.asarray(u)) for u in U]))
    eps_list = [(f'{e:g}h', e * h) for e in EPS_H] + [('unb', UNB)]

    def zobj(e):
      f = jax.jit(jax.value_and_grad(lambda z: cost(roll(squash(z, e), sig)[0])))
      return f

    def lbfgs(f, z0):
      bst = [np.inf, np.asarray(z0, float).ravel()]
      def fg(zv):
        v, g = f(jp.asarray(zv.reshape(K, 3, 3)))
        v = float(v); g = np.nan_to_num(np.asarray(g, float).ravel())
        if np.isfinite(v) and v < bst[0]:
          bst[0], bst[1] = v, np.array(zv, float)
        return (v if np.isfinite(v) else 1e30), g
      so.minimize(fg, np.asarray(z0).ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=LBFGS_IT))
      return bst[0], bst[1].reshape(K, 3, 3)   # best iterate seen (L-BFGS-B may return a worse last point)

    res = {}
    t1 = time.time()
    rng = np.random.default_rng(seed)
    for lab, e in eps_list:
      f = zobj(e)
      Jl, zl = lbfgs(f, np.zeros((K, 3, 3)))
      # random starts: uniform direction, radius ~ U(0,1) of the ball -> z = atanh(r) * dir
      dirs = rng.normal(size=(NSTART, K, 3, 3)); dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
      rad = rng.uniform(0.05, 0.95, size=(NSTART, K, 3, 1))
      Z = jp.asarray(np.arctanh(rad) * dirs)
      fb = jax.jit(jax.vmap(lambda z: jax.value_and_grad(lambda zz: cost(roll(squash(zz, e), sig)[0]))(z)))
      mA = jp.zeros_like(Z); vA = jp.zeros_like(Z); best = np.full(NSTART, np.inf); bestZ = np.asarray(Z)
      for it in range(ADAM_IT):
        val, g = fb(Z); val = np.asarray(val); g = jp.nan_to_num(g)
        upd = val < best; best = np.where(upd, val, best); bestZ = np.where(upd[:, None, None, None], np.asarray(Z), bestZ)
        mA = 0.9 * mA + 0.1 * g; vA = 0.999 * vA + 0.001 * g * g
        Z = Z - 0.1 * (mA / (1 - 0.9 ** (it + 1))) / (jp.sqrt(vA / (1 - 0.999 ** (it + 1))) + 1e-12)
      ib = int(np.nanargmin(best))
      Jb, zb = lbfgs(f, bestZ[ib])
      if Jl <= Jb:
        Jb, zb = Jl, zl
      res[lab] = dict(e=e, J_local=Jl, J_best=Jb, V_local=(J0 - Jl) / J0, V_best=(J0 - Jb) / J0,
                      d_local=float(np.max(np.linalg.norm(np.asarray(squash(jp.asarray(zl), e)), axis=-1))),
                      d_best=float(np.max(np.linalg.norm(np.asarray(squash(jp.asarray(zb), e)), axis=-1))),
                      adam_spread=[float(np.nanmin(best)), float(np.nanmedian(best))], zb=zb)
      print(f'  x{mult:g} eps {lab:5s} ({e:.4f} m): V_local {res[lab]["V_local"]:+.3f}  V_best {res[lab]["V_best"]:+.3f} '
            f' |d| local {res[lab]["d_local"]:.4f} best {res[lab]["d_best"]:.4f}  ({time.time() - t1:.0f} s)', flush=True)
    mj = jax.jit(lambda dl: mode(dl, sig))
    modes = {}
    for lab in ('0', '2h', 'unb'):
      dl = jp.zeros((K, 3, 3)) if lab == '0' else squash(jp.asarray(res[lab]['zb']), res[lab]['e'])
      md = jax.device_get(mj(dl))
      on = np.asarray(md['on']); opp = np.asarray(md['opp']); face = np.asarray(md['face'])
      fl = sorted({('+x', '-x', '+y', '-y', '+z', '-z')[int(f)] for f in face[on]})
      modes[lab] = dict(J=float(md['J']), opp_min=float(np.min(opp)) if np.any(opp < 2) else None,
                        opp_share=float(np.mean(opp < -0.7)), up_max=float(md['up']) if np.any(on) else None,
                        loaded_steps=int(np.sum(np.any(on, 1))), faces=fl,
                        vlin=float(md['vlin']), vang=float(md['vang']),
                        exploit=bool(md['vlin'] > VG_V or md['vang'] > VG_W))
      print(f'  x{mult:g} mode@{lab:3s}: J {modes[lab]["J"]:.4g} opp_min {modes[lab]["opp_min"]} opp_share {modes[lab]["opp_share"]:.2f} '
            f'up {modes[lab]["up_max"]} loaded {modes[lab]["loaded_steps"]} faces {fl} v {modes[lab]["vlin"]:.2f} w {modes[lab]["vang"]:.1f}'
            f'{" EXPLOIT" if modes[lab]["exploit"] else ""}', flush=True)
    row = dict(task=task, plan_model=pname, seed=seed, U=ulab, mult=mult, h=h, K=K, J0=J0, ctrl=ctrl, g0=g0n,
               t_grad=tg, t_total=time.time() - t0,
               eps={k: {kk: vv for kk, vv in v.items() if kk != 'zb'} for k, v in res.items()}, mode=modes)
    with open(OUT, 'a') as fo:
      fo.write(json.dumps(row) + '\n')
    print(f'  x{mult:g} J0 {J0:.4g} (ctrl {ctrl:.3g}) |g0| {g0n:.3g}  first value+grad {tg:.0f} s, total {time.time() - t0:.0f} s', flush=True)
