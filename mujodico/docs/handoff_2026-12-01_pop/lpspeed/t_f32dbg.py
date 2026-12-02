import sys, os, pickle, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm as BI, jax, jax.numpy as jnp
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb')); k=int(sys.argv[3]); K=int(sys.argv[4])
L64=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],dtype='float64')
L64._build(K,0.,1e-8,1e-6,ret_state=True); so=L64._fns[2]
st,(fl_,fu_,mf)=jax.jit(so)(L64.d,jnp.asarray(D['LB'][k]/L64.dc),jnp.asarray(D['UB'][k]/L64.dc))
x,s,yG,yA,sl,su,zl,zu=st
DG=yG/s; Dx=fl_*zl/sl+fu_*zu/su
print('DG range',float(DG.min()),float(DG.max()),'Dx max',float(Dx.max()))
for dt in ['float64','mixed']:
    L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],dtype=dt); L._build(K,0.,1e-8,1e-6); fac=L._fns[0]
    L.d  # ensure
    # factor uses closure d (set at solve_one call); use L.d directly by calling solve_one-free path
    import types
    Lw,F,Pc,Q,Nc,mp=jax.jit(fac)(DG,Dx,mf)
    for nm,M in [('Lw',Lw),('F',F),('Pc',Pc),('Q',Q),('Nc',Nc)]:
        M=np.asarray(M); print(dt,nm,'nan' if not np.isfinite(M).all() else 'ok', 'absmax %.2e'%np.nanmax(np.abs(M)), ('min diag %.2e'%np.nanmin(np.abs(np.diagonal(M,axis1=-2,axis2=-1))) if nm in ('Lw','Pc','Nc') else ''))
