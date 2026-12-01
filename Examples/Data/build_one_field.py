"""Rebuild the 10,000-node public VarioCorreKrigE predictions for the CCK tutorial.

Run from notebook directory as: python Data/recompute_full_grid.py
Results are numerical examples with explicitly stated model/mean/neighbourhood rules.
The separately supplied source reference arrays are never used as predictions.
"""
import os,time,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np,pandas as pd
from sklearn.neighbors import KDTree
from VarioCorreKrigE.skrig import simple_kriging
from VarioCorreKrigE.okrig import ordinary_kriging
from VarioCorreKrigE.cckrig import (simple_cokriging,ordinary_cokriging,make_lmc_structure_spec,
    SCCK_MM1,SCCK_MM2,ICCK_MM1,ICCK_MM2)
root=Path('Data') if Path('Data/cluster1.out').exists() else Path(__file__).parent
primary=pd.read_csv(root/'cluster1.out'); secondary=pd.read_csv(root/'ydata.out')
P=primary[['X','Y']].to_numpy(float);S=secondary[['X','Y']].to_numpy(float)
Z=primary.Primary.to_numpy(float);Y=secondary.Secondary.to_numpy(float)
rho=float(primary[['Primary','Secondary']].corr().iloc[0,1]);factor=2/np.sqrt(3)
lmc=[make_lmc_structure_spec(B=[[.85,.6*rho],[.6*rho,.25]],model_family='variogram',model_type='spherical',params={'spatial_dim':2,'r_major':33.,'r_minor':15.,'azimuth':90.,'c0':1.,'b':0.},name='Short-range'),make_lmc_structure_spec(B=[[.15,.4*rho],[.4*rho,.75]],model_family='variogram',model_type='spherical',params={'spatial_dim':2,'r_major':40.,'r_minor':30.,'azimuth':90.,'c0':1.,'b':0.},name='Long-range')]
prior={'model_family':'variogram','model_type':'gaussian','params':{'spatial_dim':2,'r_major':24*factor,'r_minor':16*factor,'azimuth':90.,'c0':1.,'b':0.}}
second={'structures':[{'weight':.9,'model_family':'variogram','model_type':'spherical','params':{'spatial_dim':2,'r_major':42.,'r_minor':28.5,'azimuth':90.,'c0':1.,'b':0.}}, {'weight':.1,'model_family':'variogram','model_type':'gaussian','params':{'spatial_dim':2,'r_major':43*factor,'r_minor':30*factor,'azimuth':90.,'c0':1.,'b':0.}}]}
residual={'model_family':'variogram','model_type':'gaussian','params':{'spatial_dim':2,'r_major':18*factor,'r_minor':13*factor,'azimuth':90.,'c0':1.,'b':0.}}

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('method')
parser.add_argument('--start',type=int,default=0)
parser.add_argument('--end',type=int,default=10000)
a=parser.parse_args(); meth=a.method; a1=a.start;a2=a.end; T=S[a1:a2]
t0=time.time();print('start',meth,a1,a2,flush=True)
if meth=='SK':
 v=simple_kriging(Z,P,T,model_family='variogram',model_type='gaussian',params=prior['params'],distance_type='cartesian',mean=float(Z.mean()),max_neighbors=None)[0]
elif meth=='OK':
 v=ordinary_kriging(Z,P,T,model_family='variogram',model_type='gaussian',params=prior['params'],distance_type='cartesian',max_neighbors=None)[0]
elif meth=='SCK_LMC':
 v=simple_cokriging(Z,P,Y,S,T,covariance_mode='lmc',structures=lmc,distance_type='cartesian',standardize=True,max_neighbors_primary=60,max_neighbors_secondary=60,show_progress=False)[0]
elif meth=='OCK_LMC':
 v=ordinary_cokriging(Z,P,Y,S,T,covariance_mode='lmc',structures=lmc,distance_type='cartesian',standardize=True,mean_constraints='common',max_neighbors_primary=60,max_neighbors_secondary=60,show_progress=False)[0]
elif meth in ('SCCK_MM1','SCCK_MM2','ICCK_MM1','ICCK_MM2'):
 common=dict(primary_values=Z,primary_coords=P,collocated_secondary_values=Y[a1:a2],targets=T,
    rho0=rho,distance_type='cartesian',secondary_values_for_standardization=primary.Secondary.to_numpy(float),
    standardize=True,max_neighbors_primary=60,show_progress=False)
 if meth.startswith('ICCK'):
  common.update(secondary_values=primary.Secondary.to_numpy(float),secondary_coords=P)
 if meth=='SCCK_MM1':v=SCCK_MM1(primary_model=prior,**common)[0]
 elif meth=='SCCK_MM2':v=SCCK_MM2(secondary_model=second,residual_model=residual,**common)[0]
 elif meth=='ICCK_MM1':v=ICCK_MM1(primary_model=prior,**common)[0]
 else:v=ICCK_MM2(secondary_model=second,residual_model=residual,**common)[0]
elif meth in ('SCCK_MM1_source','SCCK_MM2_source','ICCK_MM1_source','ICCK_MM2_source'):
 near_p=KDTree(P).query(T,k=60,return_distance=False)
 v=np.empty(len(T),float)
 for j in range(len(T)):
  a=near_p[j]; kw=dict(primary_values=Z[a],primary_coords=P[a],
      collocated_secondary_values=Y[a1+j:a1+j+1],targets=T[j:j+1],
      rho0=rho,standardize=False,mean_primary=float(primary.Primary.mean()),
      mean_secondary=float(primary.Secondary.mean()),distance_type='cartesian',
      jitter=0.,show_progress=False)
  if meth.startswith('ICCK'):
   kw.update(secondary_values=primary.Secondary.to_numpy(float)[a],secondary_coords=P[a])
  if meth.endswith('MM1_source'): kw.update(primary_model=prior)
  else: kw.update(secondary_model=second,residual_model=residual)
  fn = {'SCCK_MM1_source':SCCK_MM1,'SCCK_MM2_source':SCCK_MM2,
        'ICCK_MM1_source':ICCK_MM1,'ICCK_MM2_source':ICCK_MM2}[meth]
  v[j]=fn(**kw)[0][0]
elif meth=='SCK_LMC_source_neighbours':
 near_p=KDTree(P).query(T,k=60,return_distance=False)
 near_s=KDTree(S).query(T,k=60,return_distance=False)
 v=np.empty(len(T),float)
 for j in range(len(T)):
  val,_=simple_cokriging(Z[near_p[j]],P[near_p[j]],Y[near_s[j]],S[near_s[j]],T[j:j+1],
     covariance_mode='lmc',structures=lmc,distance_type='cartesian',standardize=False,
     mean_primary=float(primary.Primary.mean()),mean_secondary=float(primary.Secondary.mean()),jitter=0.,show_progress=False)
  v[j]=val[0]
else:raise ValueError(meth)
assert len(v)==len(T) and np.isfinite(v).all()
fpath=root/f'public_{meth}_{a1:05d}_{a2:05d}.npy'
np.save(fpath,v)
print('saved',fpath,'seconds',round(time.time()-t0,2),flush=True)
