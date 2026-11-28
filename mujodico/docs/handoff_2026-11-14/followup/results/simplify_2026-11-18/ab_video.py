"""Render an Allegro ball trajectory: top-down + oblique view, with angle and finger-contact overlay.
usage: MUJOCO_GL=egl ab_video.py <Task> <seed> <traj.npz> <contacts.npy> <out_base> [slow=2] [title]"""
import sys, os, shutil, subprocess, numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '/storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-14/followup/scripts')
import hard_tasks  # noqa
from mujodico.examples.benchmark_ippas import make_task
T, seed, npz, cpath, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
slow = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
title = sys.argv[7] if len(sys.argv) > 7 else f'{T} seed {seed}'
t = make_task(T, seed); m = t.model; d = mujoco.MjData(m)
xs = np.load(npz)['xs']; C = np.load(cpath)
W = 420; r = mujoco.Renderer(m, W, W)
BG_WHITE = os.environ.get('BG', 'white') == 'white'
WORLD_GEOMS = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0]
HIDE_WORLD = os.environ.get('HIDE_WORLD', '1') == '1'
def yaw(q): return np.rad2deg(2 * np.arctan2(q[3], q[0]))
def rel(q):
    r = np.zeros(4); qi = np.zeros(4); mujoco.mju_negQuat(qi, xs[0, 19:23]); mujoco.mju_mulQuat(r, q, qi); return r
ang = np.rad2deg(np.unwrap(np.deg2rad([yaw(rel(x[19:23])) for x in xs]))); goal = yaw(rel(t.x_goal[19:23]))
d.qpos[:] = xs[0, :m.nq]; mujoco.mj_forward(m, d); c0 = d.xpos[m.body('object').id].copy()
cams = []
for el, az, dist in [(-89.9, 90.0, 0.32), (-35.0, 135.0, 0.38)]:
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = c0 + np.array([0.02, 0.0, 0.0]); c.elevation = el; c.azimuth = az; c.distance = dist; cams.append(c)
try: font = ImageFont.truetype('DejaVuSans.ttf', 15); small = ImageFont.truetype('DejaVuSans.ttf', 13)
except Exception: font = small = ImageFont.load_default()
names = ['ff', 'mf', 'rf', 'th', 'palm']; dt = m.opt.timestep
frames = []
for k in range(len(xs)):
    d.qpos[:] = xs[k, :m.nq]; mujoco.mj_forward(m, d)
    panels = []
    for c in cams:
        r.update_scene(d, c); rgb = r.render().copy()
        if BG_WHITE:   # pixels that hit no geometry (sky) -> white
            r.enable_segmentation_rendering(); r.update_scene(d, c); seg = r.render(); r.disable_segmentation_rendering()
            sky = seg[..., 0] < 0
            if HIDE_WORLD: sky |= np.isin(seg[..., 0], WORLD_GEOMS) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            rgb[sky] = 255
        panels.append(rgb)
    img = Image.fromarray(np.concatenate(panels, 1)); H = 64
    canvas = Image.new('RGB', (img.width, img.height + H), (255, 255, 255)); canvas.paste(img, (0, H))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 4), title, fill=(0, 0, 0), font=font)
    dr.text((8, 24), f't = {k * dt:4.2f} s    ball rotation {ang[k]:7.1f} deg    goal {goal:7.1f} deg', fill=(0, 0, 0), font=small)
    x0 = 8
    ck = C[min(k, len(C) - 1)]
    for j, n in enumerate(names):
        on = bool(ck[j]); col = (30, 160, 60) if on else (200, 200, 200)
        dr.rounded_rectangle([x0, 43, x0 + 52, 61], 4, fill=col); dr.text((x0 + 8, 45), n, fill=(255, 255, 255) if on else (90, 90, 90), font=small); x0 += 58
    dr.text((x0 + 6, 45), 'contact (green = touching)', fill=(90, 90, 90), font=small)
    frames.append(canvas)
fps = max(1, int(round(1.0 / (dt * slow))))
frames += [frames[-1]] * fps   # hold the last frame 1 s
frames[0].save(out + '.gif', save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
tmp = out + '_frames'; os.makedirs(tmp, exist_ok=True)
for i, im in enumerate(frames): im.save(f'{tmp}/{i:05d}.png')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{tmp}/%05d.png',
                '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', out + '.mp4'], check=True)
frames[len(frames) // 2].save(out + '_mid.png'); shutil.rmtree(tmp)
print(out, len(frames), 'frames', fps, 'fps')
