"""Side-by-side GIFs of stored controls rolled out under the judge's law (true law, smoothing 0).

  python render_r2p.py <law honest|base> <out.gif> <title> <panel> [<panel> ...]
  panel = task:seed:npz_path:label[:fine]   (fine = n: roll the same controls at dt/n, each held n steps)
Run from mujodico-main-dev/ on a GPU node (MUJOCO_GL=egl). Goal pose drawn as a translucent green ghost.
"""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ['IPPAS_EXPORT'] = ''
H = 'mujodico/docs'
for dd in ('handoff_2026-11-23_bench/scripts', 'handoff_2026-11-24_pace/scripts', 'handoff_2026-11-22/scripts', 'handoff_2026-11-14/followup/scripts',
           'handoff_2026-11-25_mech/scripts', 'handoff_2026-11-27_diag/scripts', 'handoff_2026-11-28_fixes/scripts', 'handoff_2026-11-28_r3/scripts',
           'handoff_2026-11-29_local/scripts', 'handoff_2026-11-29_pace/scripts', 'handoff_2026-11-29_tools/scripts', 'handoff_2026-11-30_liftstack/scripts',
           'handoff_2026-11-30_allegro/scripts'):
    sys.path.insert(0, os.path.join(H, dd))
import numpy as np
law = sys.argv[1]
if law == 'honest':
    import tgate_patch, truestep_patch
    tgate_patch.enable(0.5e-3, 'true'); truestep_patch.enable()
import mujoco
from PIL import Image, ImageDraw, ImageFont
import bench_tasks as T, pace_tasks, extra_tasks  # noqa
import mech_tasks, diag_tasks, fix_tasks, r3_tasks, loc_tasks, tool_tasks, clean_tasks  # noqa
from mujodico.examples import benchmark_ippas as B
from simtools import sim_true, metric

W, Hh = 400, 300
DTS = []
try: FONT = ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans.ttf', 15); SMALL = ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans.ttf', 12)
except Exception: FONT = SMALL = ImageFont.load_default()


def make(task, seed):
    return T.TASKS[task](seed) if task in T.TASKS else B.make_task(task, seed)


def ghosts(t):
    """(type, size, pos, quat) boxes of the goal object."""
    m = t.model; g = np.asarray(t.x_goal); out = []
    try:
        a = int(m.jnt_qposadr[m.joint('cbar').id]); q = g[a + 3:a + 7]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); R = R.reshape(3, 3) @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        qq = np.zeros(4); mujoco.mju_mat2Quat(qq, R.ravel())
        out.append((mujoco.mjtGeom.mjGEOM_CAPSULE, [0.015, 0.07, 0], g[a:a + 3], qq))
    except Exception:
        pass
    for name in ('cubeA', 'object'):
        try: j = m.joint(name if name == 'cubeA' else 'object_slide_x')
        except Exception: continue
        if name == 'cubeA':
            a = int(m.jnt_qposadr[j.id]); out.append((mujoco.mjtGeom.mjGEOM_BOX, [0.025] * 3, g[a:a + 3], g[a + 3:a + 7]))
        else:   # planar T: slides x, y + hinge
            x, y, th = g[int(m.jnt_qposadr[m.joint('object_slide_x').id])], g[int(m.jnt_qposadr[m.joint('object_slide_y').id])], g[int(m.jnt_qposadr[m.joint('object_rotate').id])]
            q = np.array([np.cos(th / 2), 0, 0, np.sin(th / 2)])
            for gn in ('t_bar', 't_stem'):
                gg = m.geom(gn); p = np.array(gg.pos); c, s = np.cos(th), np.sin(th)
                out.append((mujoco.mjtGeom.mjGEOM_BOX, list(gg.size), [x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2]], q))
    return out


def cam_for(t):
    m = t.model
    for nm in ('cbar', 'sdriver'):
        try:
            a = int(m.jnt_qposadr[m.joint(nm).id]); p = t.x_0[a:a + 3]
            return dict(lookat=[p[0], p[1], 0.07], dist=0.5, az=135, el=-15)
        except Exception:
            pass
    try:
        a = int(m.jnt_qposadr[m.joint('cubeA').id]); p = t.x_0[a:a + 3]
        return dict(lookat=[p[0], p[1], 0.07], dist=0.42, az=135, el=-18)
    except Exception:
        return dict(lookat=[0.05, 0.03, 0.0], dist=1.0, az=90, el=-89.9)


def panel_frames(spec):
    parts = spec.split(':'); task, seed, npz, label = parts[0], int(parts[1]), parts[2], parts[3]
    n = int(parts[4]) if len(parts) > 4 else 1
    t = make(task, seed); us = np.load(npz)['us']
    if n > 1:
        fname = task + f'F{n}T'
        if fname not in T.TASKS:
            if task.startswith('Allegro'):   # DT / T_SEC tasks: dt / n, same duration, contact tc floored (xfer_allegro.fine_alg)
                base = T.TASKS[task]; tc = 2 * base.DT
                class _F(base):
                    DT = base.DT / n
                    def __init__(self, seed=0):
                        super().__init__(seed); pace_tasks.tc_floor(self.model, tc)
                _F.__name__ = _F.__qualname__ = fname; T.register(_F)
            else: pace_tasks.fine_tc(task, n)
        tf = T.TASKS[fname](seed); X = np.asarray(sim_true(tf, np.repeat(us, n, 0)))[::n]
    else: X = np.asarray(sim_true(t, us))
    met = [metric(t, x) for x in X]
    m = t.model; m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, Hh)
    d = mujoco.MjData(m); r = mujoco.Renderer(m, Hh, W)
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; cm = cam_for(t)
    c.lookat[:] = cm['lookat']; c.distance = cm['dist']; c.azimuth = cm['az']; c.elevation = cm['el']
    gs = ghosts(t); dt = m.opt.timestep; out = []; DTS.append(dt)
    ok = met[-1] < 0.01
    for k in range(len(X)):
        d.qpos[:] = X[k, :m.nq]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
        r.update_scene(d, camera=c)
        for typ, size, pos, quat in gs:
            if r.scene.ngeom >= r.scene.maxgeom: break
            mat = np.zeros(9); mujoco.mju_quat2Mat(mat, np.asarray(quat, float))
            mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], typ, np.asarray(size, float), np.asarray(pos, float), mat, np.array([0.15, 0.85, 0.35, 0.28], np.float32))
            r.scene.ngeom += 1
        im = Image.fromarray(r.render().copy()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 24], fill=(20, 24, 28)); dr.text((8, 4), label, fill=(240, 240, 240), font=FONT)
        txt = f't {k * dt:4.2f} s   goal metric {met[k]:.3f}'
        dr.rectangle([0, Hh - 22, W, Hh], fill=(20, 24, 28)); dr.text((8, Hh - 19), txt, fill=(220, 220, 220), font=SMALL)
        if k == len(X) - 1:
            tag, col = ('SOLVED', (60, 190, 100)) if ok else ('MISS', (220, 90, 70))
            dr.text((W - 70, Hh - 19), tag, fill=col, font=SMALL)
        out.append(im)
    r.close()
    return out, met[-1]


def main():
    out, title = sys.argv[2], sys.argv[3]
    P = [panel_frames(s) for s in sys.argv[4:]]
    L = max(len(f) for f, _ in P); frames = []
    for k in range(L):
        canvas = Image.new('RGB', (W * len(P) + 6 * (len(P) - 1), Hh), (255, 255, 255))
        for i, (f, _) in enumerate(P): canvas.paste(f[min(k, len(f) - 1)], (i * (W + 6), 0))
        frames.append(canvas)
    step = max(1, L // 70)                     # <= ~70 frames
    fr = frames[::step] + [frames[-1]] * 12    # hold the last frame
    dur = int(1000 * DTS[0] * step)              # real time
    fr = [f.convert('P', palette=Image.ADAPTIVE, colors=96) for f in fr]
    fr[0].save(out, save_all=True, append_images=fr[1:], duration=dur, loop=0, optimize=True)
    print(out, os.path.getsize(out) // 1024, 'KB', 'finals', [round(m, 4) for _, m in P])


if __name__ == '__main__': main()
