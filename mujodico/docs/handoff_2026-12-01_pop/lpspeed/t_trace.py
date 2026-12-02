import sys, os, pickle, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scripts','auto'))
import block_ipm as BI
np.set_printoptions(linewidth=200, precision=3)
D=pickle.load(open(sys.argv[1],'rb')); S=pickle.load(open(sys.argv[2],'rb')); k=int(sys.argv[3])
L=BI.from_scipy(D['c'],D['Aub'],D['bub'],D['Aeq'],D['beq'],S['grp'],dtype=os.environ.get('DT','float64'),scale=int(os.environ.get('SC','10')))
import time; t=time.perf_counter(); T=L.trace(D['LB'][k],D['UB'][k],max_it=int(os.environ.get('IT','15')),reg_p=float(os.environ.get('RP','1e-9')),reg_d=float(os.environ.get('RD','1e-9'))); print('trace wall incl compile',round(time.perf_counter()-t,1))
print('pinf dinf gap pobj mu max|x| max|yA| max|yG| min s'); print(T)
