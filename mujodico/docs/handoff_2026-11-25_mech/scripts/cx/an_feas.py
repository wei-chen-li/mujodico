"""Per first exploration: when does the IP lose primal feasibility for good (blow-up), and was there a FEASIBLE straddle before that."""
import sys, os, pickle, json
os.environ['JAX_PLATFORMS']='cpu'
H='mujodico/docs'
for d in ('handoff_2026-11-23_bench/scripts','handoff_2026-11-24_pace/scripts','handoff_2026-11-22/scripts','handoff_2026-11-14/followup/scripts','handoff_2026-11-25_mech/scripts'):
    sys.path.insert(0, os.path.join(H,d))
import numpy as np, mujoco
import bench_tasks as T
import mech_tasks
R=H+'/handoff_2026-11-25_mech/results'
PADS=('pad0','pad1','padr0','padr1'); PR=0.006; Hh=0.025
S_=os.path.dirname(__file__)
o=np.load(S_+'/feat.npy'); phi={int(r[0]):r[5] for r in o}; sf=json.load(open(S_+'/solvefrac.json'))
def feat(pl):
    c=np.clip(pl,-Hh,Hh); v=pl-c; d=np.linalg.norm(v)
    if d<1e-12:
        i=int(np.argmax(np.abs(pl))); n=np.zeros(3); n[i]=np.sign(pl[i]); return -(Hh-abs(pl[i]))-PR, n
    return d-PR, v/d
def cls(m,d,X):
    nq=m.nq; gid=[m.geom(n).id for n in PADS]; bid=m.body('cubeA').id; w=T._qpos_adr(m,'wx'); jl=T._qpos_adr(m,'jl'); jr=T._qpos_adr(m,'jr')
    best=None
    for k in range(X.shape[0]-1):
        d.qpos[:]=X[k,:nq]; mujoco.mj_kinematics(m,d)
        Rc=d.xmat[bid].reshape(3,3); pc=d.xpos[bid]
        fs=[feat(Rc.T@(d.geom_xpos[g]-pc)) for g in gid]
        gL=min(fs[0][0],fs[1][0]); gR=min(fs[2][0],fs[3][0])
        iL=int(np.argmin([fs[0][0],fs[1][0]])); iR=2+int(np.argmin([fs[2][0],fs[3][0]]))
        opp=-float(fs[iL][1]@fs[iR][1])
        if best is None or max(gL,gR)<best[0]: best=(max(gL,gR),opp,X[k,w+2],k,X[k,jl],X[k,jr])
    g,opp,wz,k,ql,qr=best
    c='STRAD' if (opp>=0.3 and g<0.006) else ('coll' if max(ql,qr)<0.010 else ('adj' if abs(opp)<0.3 and g<0.006 else ('same' if opp<=-0.3 and g<0.006 else 'far')))
    return c, opp, 1e3*wz, 1e3*ql, 1e3*qr
def phi_of(t):
    m=t.model; a=T._qpos_adr(m,'cubeA'); w=T._qpos_adr(m,'wx'); q=t.x_0[a+3:a+7]; ya=2*np.arctan2(q[3],q[0])
    rel=t.x_0[w:w+2]-t.x_0[a:a+2]; yw=t.x_0[w+5]
    ph=np.degrees(np.arctan2(rel[1],rel[0])-ya)
    return (ph-180)%90+180, np.degrees(ya-yw)
def analyse(lab, dr, seed, task='GripperCubeLift', quiet=False, cut_restart=None):
    """Per-record feasibility: a read-out iterate is feasible if the IP is in its original mode and inf_pr < 0.05 within the last 5
    iterations of that record's trace.  cut_restart: stop at the first trace restart (stage 2 of a two-stage run); default: only for
    labels that are not re-projection runs (env NOCUT=label,label)."""
    p=f'{R}/{dr}/{lab}_{seed}.pkl'
    if not os.path.exists(p): return None
    if cut_restart is None: cut_restart = lab not in os.environ.get('NOCUT','').split(',')
    recs=[r for r in pickle.load(open(p,'rb')) if r['kind']=='ip']
    first=[]
    for q in recs:
        if first and int(q['it'])<int(first[-1]['it']): break
        if cut_restart and 'tr' in q and first and int(np.asarray(q['tr'])[-1,0])<int(np.asarray(first[-1]['tr'])[-1,0]): break
        first.append(q)
    t=T.TASKS[task](seed); m=t.model; d=mujoco.MjData(m)
    def feas(q):
        tr=np.asarray(q['tr'])
        return bool(tr[-1,1]==0 and tr[-5:,3].min()<0.05)
    F=[feas(q) for q in first]
    kb=None
    if not F[-1]:
        last_ok=max([i for i,f in enumerate(F) if f], default=-1)
        kb=int(first[last_ok+1]['it'])
    ever=None; last_feas=None
    for q,f in zip(first,F):
        if not f: continue
        c=cls(m,d,np.asarray(q['X'])); last_feas=(int(q['it']),)+c
        if c[0]=='STRAD' and ever is None: ever=int(q['it'])
    end=cls(m,d,np.asarray(first[-1]['X']))
    ph,yw=phi_of(t)
    nres=sum(1 for i in range(1,len(first)) if np.asarray(first[i]['tr'])[-1,1]==1 and np.asarray(first[i-1]['tr'])[-1,1]==0)
    return dict(phi=ph, yawrel=yw, seed=seed, n=int(first[-1]['it']), status=int(first[-1]['status']), blow=kb, ever_feas=ever, last_feas=last_feas, end=end,
                pmin=min([float(q["p"]) for q,f in zip(first,F) if f] or [9.9]), rmin=min(float(q['r']) for q in first), nres=nres)
if __name__=='__main__':
    lab,dr,rng=sys.argv[1:4]; a,b=(int(v) for v in rng.split(':')); task=sys.argv[4] if len(sys.argv)>4 else 'GripperCubeLift'
    rows=[]
    allr=[analyse(lab,dr,seed,task) for seed in range(a,b)]
    for r in sorted([r for r in allr if r is not None], key=lambda r: r['phi']):
        seed=r['seed']
        rows.append(r); lf=r['last_feas'] or (0,'none',0,0,0,0)
        print(f"s{seed:2d} phi {r['phi']:5.1f} sol {sf[str(seed)][0]:2d}/{sf[str(seed)][1]:2d} | n {r['n']:3d} st {r['status']} blow-up at {str(r['blow']):>4s} | feasible straddle first at {str(r['ever_feas']):>4s} | last feasible: it {lf[0]:3d} {lf[1]:>5s} opp {lf[2]:5.2f} wz {lf[3]:3.0f} q {lf[4]:2.0f},{lf[5]:2.0f} | end: {r['end'][0]:>5s} | pmin {r['pmin']:.3f} rmin {r['rmin']:.3f}", flush=True)
    n=len(rows)
    for lo,hi in ((180,213.7),(213.7,241),(241,270)):
        sub=[r for r in rows if lo<=r['phi']<hi]
        print(f"   phi [{lo},{hi}): n {len(sub)} feasible straddle ever {sum(r['ever_feas'] is not None for r in sub)}, last feasible = straddle {sum((r['last_feas'] or (0,'none'))[1]=='STRAD' for r in sub)}, coll/same {sum((r['last_feas'] or (0,'none'))[1] in ('coll','same') for r in sub)}, blow-up before any straddle {sum(r['blow'] is not None and r['ever_feas'] is None for r in sub)}")
    print(f"== {lab} {rng}: n {n} | blow-ups {sum(r['blow'] is not None for r in rows)} (before it 100: {sum(r['blow'] is not None and r['blow']<100 for r in rows)}) | feasible straddle ever {sum(r['ever_feas'] is not None for r in rows)} | last feasible iterate is a straddle {sum((r['last_feas'] or (0,'none'))[1]=='STRAD' for r in rows)} | classes of last feasible: " + ', '.join(f"{c} {sum((r['last_feas'] or (0,'none'))[1]==c for r in rows)}" for c in ('STRAD','adj','same','coll','far')))
    json.dump(rows, open(f'{S_}/blow_{lab}_{dr}_{a}.json','w'), default=str)
