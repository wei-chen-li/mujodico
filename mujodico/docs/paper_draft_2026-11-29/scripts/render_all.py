"""Filmstrips of TRUE-LAW open-loop rollouts of stored plans (rows = methods, columns = time steps).
usage: render_all.py <name> [<name> ...]   (names: keys of FIGS)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, mujoco
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import render_lib as RL
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
D = RL.D; OUT = os.path.join(HERE, '..', 'figs')
H22 = D + '/handoff_2026-11-22/results/'; MX = D + '/handoff_2026-11-25_mech/results/'; FX = D + '/handoff_2026-11-28_fixes/results/'

FIGS = {
  'cubelift': dict(task='GripperCubeLift', seed=42, ks=[0, 30, 38, 43, 47, 50],
                   rows=[('S2', MX + 'cx/plans/FS2_GripperCubeLift_42.npz'),
                         ('Ours', MX + 'nx/plans/FPJMR_GripperCubeLift_42.npz')],
                   cam=dict(lookat=[0.08, 0.07, 0.08], dist=0.36, az=150, el=-20), ghost='cubeA'),
  'tpush': dict(task='PushT2dHard', seed=0, ks=[0, 28, 56, 84, 112, 140],
                rows=[('PLF', H22 + 'hard/plans/PLF_PushT2dHard_0.npz'),
                      ('Ours', H22 + 'vcycle/plans/V14_PushT2dHard_0.npz')],
                cam=dict(lookat=[0.05, 0.05, 0.0], dist=0.95, az=90, el=-89.9), ghost='object'),
  'pen': dict(task='AllegroPen', seed=0, ks=[0, 50, 100, 150, 200],
              rows=[('PLF', H22 + 'hard/plans/PLF_AllegroPen_0.npz'),
                    ('Ours', H22 + 'vcycle/plans/V14p1_AllegroPen_0.npz')],
              cam=dict(lookat=[0.0, 0.0, 0.05], dist=0.45, az=150, el=-25), ghost='auto'),
  'gstack': dict(task='GripperCubeStackGraspedSymH', seed=0, ks=[0, 15, 30, 45, 55, 60],
                 rows=[('Ours', FX + 'cpu2/plans/G2SHR_GripperCubeStackGraspedSymH_0.npz')],
                 cam=dict(lookat=[-0.04, -0.02, 0.08], dist=0.36, az=130, el=-15), ghost='cubeA'),
  'allegrobar': dict(task='AllegroBarLiftH', seed=5, ks=[0, 20, 40, 55, 65, 75],
                     rows=[('Ours', FX + 'gpu2/plans/ABRR_AllegroBarLiftH_5.npz')],
                     cam=dict(lookat=[0.0, 0.0, 0.1], dist=0.5, az=90, el=-8), ghost='bar'),
}


def ghost_geoms(t, name):
  """Goal pose of body `name` (its joints set to x_goal), as a list of (type, size, pos, mat) for translucent overlay."""
  m = t.model; xg = np.asarray(t.x_goal)
  if name == 'auto':
    name = [m.body(i).name for i in range(m.nbody) if 'pen' in m.body(i).name.lower() or 'object' in m.body(i).name.lower()][0]
  b = m.body(name).id; d = mujoco.MjData(m); d.qpos[:] = xg[:m.nq]
  mujoco.mj_kinematics(m, d)
  return [(m.geom_type[g], m.geom_size[g].copy(), d.geom_xpos[g].copy(), d.geom_xmat[g].copy())
          for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_rgba[g][3] > 0 and m.geom_group[g] < 3]


def render(name):
  cfg = FIGS[name]; ks = cfg['ks']; rows = []
  for lab, npz in cfg['rows']:
    t, X = RL.rollout(cfg['task'], cfg['seed'], npz)
    m = t.model; m.vis.global_.offwidth = 640; m.vis.global_.offheight = 480
    d = mujoco.MjData(m); r = mujoco.Renderer(m, 330, 440)
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam = cfg['cam']; c.lookat[:] = cam['lookat']; c.distance = cam['dist']; c.azimuth = cam['az']; c.elevation = cam['el']
    G = ghost_geoms(t, cfg['ghost']) if cfg.get('ghost') else []
    ims = []
    for k in ks:
      d.qpos[:] = X[k, :m.nq]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
      r.update_scene(d, camera=c)
      for (gt, gs, gp, gm) in G:
        if r.scene.ngeom < r.scene.maxgeom:
          mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], int(gt), gs, gp, gm, np.array([0.1, 0.8, 0.2, 0.3], np.float32))
          r.scene.ngeom += 1
      im = r.render().copy(); im[im.sum(-1) < 4] = 255; ims.append(im)
    r.close()
    rows.append((lab, ims, X, t))
    np.save(os.path.join(OUT, f'{name}_{lab.split()[0].strip("(),")}_X.npy'), X)
  nr, nc = len(rows), len(ks)
  fig, axs = plt.subplots(nr, nc, figsize=(1.2 * nc, 0.92 * nr + 0.15), squeeze=False)
  dt = rows[0][3].model.opt.timestep
  for i, (lab, ims, X, t) in enumerate(rows):
    for j, im in enumerate(ims):
      ax = axs[i][j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
      for s in ax.spines.values(): s.set_linewidth(0.4)
      if i == 0: ax.set_title(f'$t={ks[j] * dt:.2f}$ s', fontsize=7, pad=2)
    axs[i][0].set_ylabel(lab, fontsize=7.5, rotation=90, labelpad=2)
  fig.subplots_adjust(left=0.04, right=0.995, top=0.9 if nr > 1 else 0.85, bottom=0.01, wspace=0.03, hspace=0.04)
  fig.savefig(os.path.join(OUT, f'strip_{name}.pdf'), dpi=300); fig.savefig(os.path.join(OUT, f'strip_{name}.png'), dpi=160)
  print('wrote', name, flush=True)


if __name__ == '__main__':
  for n in sys.argv[1:]:
    render(n)
