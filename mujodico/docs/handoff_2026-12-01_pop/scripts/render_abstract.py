"""GIF of an M1a abstract plan (pinch plane) next to the relaxation's mode marginals for the same seed."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from PIL import Image
import io
R = 'mujodico/docs/handoff_2026-12-01_pop/results'
s = int(sys.argv[1]); out = sys.argv[2]
z = np.load(f'{R}/e2/rr2_N15_d03_s{s}_plans.npz'); X, U = z['X'][0], z['U'][0]
ML = np.load(f'{R}/e2/plm_N15_d03_s{s}_round.npz')['ML']            # (N, 2, 6)
names = ['contact +y', 'contact -y', 'contact top', 'free +y', 'free -y', 'free top']
mL, mR = U[:, 4:10].argmax(1), U[:, 10:16].argmax(1)
h, D, r = 0.025, 0.045, 0.006; N = len(U)
frames = []
for k in range(N + 1):
    fig = plt.figure(figsize=(8.4, 3.4), dpi=90, facecolor='white')
    ax = fig.add_axes([0.05, 0.12, 0.38, 0.78]); ax.set_aspect('equal')
    cy, cz, yL, yR, zw = X[k]
    ax.add_patch(Rectangle((-0.2, -0.02), 0.4, 0.02, color='#b8a58a'))
    ax.add_patch(Rectangle((cy - h, cz - h), 2 * h, 2 * h, color='#d24b3e'))
    ax.add_patch(Rectangle((-h, h + 0.08 - h), 2 * h, 2 * h, fill=False, ec='#2e9e57', ls='--', lw=1.2))
    for y, c in ((yL, '#e0a020'), (yR, '#e0a020')):
        ax.plot([y, y], [zw - D, zw + 0.01], color='#333', lw=3); ax.add_patch(Circle((y, zw - D), r, color=c))
    ax.plot([yR, yL], [zw + 0.01, zw + 0.01], color='#333', lw=3)
    ax.set_xlim(-0.16, 0.1); ax.set_ylim(-0.02, 0.2); ax.set_xticks([]); ax.set_yticks([])
    lab = f'step {k}/{N}' + (f'   L: {names[mL[k]]}   R: {names[mR[k]]}' if k < N else '   (end)')
    ax.set_title('abstract plan (pinch plane, cube frame)\n' + lab, fontsize=8.5)
    for g, (gm, side) in enumerate(((mL, 'left pad'), (mR, 'right pad'))):
        a2 = fig.add_axes([0.53, 0.58 - 0.48 * g, 0.44, 0.30])
        a2.imshow(np.clip(ML[:, g].T, 0, 1), aspect='auto', cmap='Blues', vmin=0, vmax=1, origin='upper')
        a2.plot(np.arange(N), gm, 'o', ms=3.5, color='#d24b3e')
        a2.axvline(min(k, N - 1), color='#e0a020', lw=1.5)
        a2.set_yticks(range(6)); a2.set_yticklabels(names, fontsize=6.5); a2.tick_params(axis='x', labelsize=6.5)
        a2.set_title(f'{side}: relaxation mode probabilities (blue), rounded modes (red)', fontsize=7.5)
    buf = io.BytesIO(); fig.savefig(buf, format='png'); plt.close(fig); buf.seek(0)
    frames.append(Image.open(buf).convert('RGB'))
fr = frames + [frames[-1]] * 4
fr = [f.convert('P', palette=Image.ADAPTIVE, colors=128) for f in fr]
fr[0].save(out, save_all=True, append_images=fr[1:], duration=450, loop=0, optimize=True)
print(out)
