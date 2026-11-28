import sys, numpy as np
from mujodico.trajopt._src.fatrop_ref import ippas
d = np.load(sys.argv[1], allow_pickle=True)
tr = d['trace']; x0 = d['x0']
print('theta0 = %.3f rad (%.1f deg); contacts %s' % (x0[2], np.rad2deg(x0[2]), list(d['pairs'])))
ks = sorted(int(k.split('_')[1]) for k in d.files if k.startswith('xs_'))
H = 0.08; R = 0.02
def knob_frame(xs):
    th = xs[:, 2]; c, s = np.cos(th), np.sin(th)
    px, py = xs[:, 0], xs[:, 1]
    return c*px + s*py, -s*px + c*py          # pusher in knob frame
print(f"{'k':>4} {'goal':>8} {'thT_deg':>8} {'t*':>4} {'gam_n':>7} {'fc_n':>7} {'resid':>7} {'|xk|,|yk|@t*':>16} {'corner?':>7} {'mindist':>8} {'ncontact_stages':>8} {'maxinfeas_dyn':>12}")
for k in ks:
    xs, cfs, fcs, dist = d[f'xs_{k}'], d[f'cfs_{k}'], d[f'fcs_{k}'], d[f'dist_{k}']
    gn = cfs[:, 0]; fn = fcs[:, 0]
    t = int(np.argmax(gn)); xk, yk = knob_frame(xs[:-1])
    corner = (abs(abs(xk[t]) - (H + R)) < 0.03) and (abs(abs(yk[t]) - (H + R)) < 0.03)
    ge = d['rows'][ks.index(k), 1]
    print(f"{k:4d} {ge:8.4f} {np.rad2deg(xs[-1,2]):8.2f} {t:4d} {gn[t]:7.3f} {fn[t]:7.3f} {np.abs(cfs-fcs).max():7.3f} {abs(xk[t]):7.3f},{abs(yk[t]):7.3f} {str(corner):>7} {dist.min():8.4f} {(dist[:-1] < 0.005).sum():8d}")
# trace around restoration entry
mode = tr[:, 1]
if (mode == 1).any():
    i0 = int(np.argmax(mode == 1))
    print(f'\nrestoration first entered at trace row {i0} (iter {int(tr[i0,0])}); rows {max(0,i0-8)}..{min(len(tr), i0+30)}:')
    print(ippas.IpPasSolver.format_trace(tr[max(0, i0-8):i0+30]))
else:
    print('\nno restoration; last 12 trace rows:'); print(ippas.IpPasSolver.format_trace(tr[-12:]))
