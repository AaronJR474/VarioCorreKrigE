"""Large secondary support must not allocate a global zero error matrix."""
import numpy as np
import pytest
from VarioCorreKrigE.cckrig import simple_cokriging, ordinary_cokriging
from VarioCorreKrigE import krig_utils

@pytest.mark.parametrize('fn',[simple_cokriging,ordinary_cokriging])
def test_no_dense_error_allocation_for_local_lmc(fn,monkeypatch):
    original=krig_utils._gaussian_error_covariance
    def checked(var,n,*,error_cov=None):
        if n>100:
            pytest.fail('Attempted global error allocation for a local neighborhood')
        return original(var,n,error_cov=error_cov)
    monkeypatch.setattr(krig_utils,'_gaussian_error_covariance',checked)
    X=np.array([[0.,0.],[1.,0.],[2.,1.],[4.,1.]])
    Y=np.c_[np.arange(30000.)*.05,np.full(30000,.1)]
    t=np.array([[1.112,.2],[2.217,.4]])
    z=np.array([.2,.5,-.3,.8]);y=np.sin(Y[:,0])
    structures=[dict(model_family='variogram',model_type='exponential',params=dict(r=4.,c0=1.,b=0.),B=np.array([[1.,.35],[.35,1.]]))]
    kw=dict(covariance_mode='lmc',structures=structures,standardize=False,primary_error_var=.02,secondary_error_var=.03,show_progress=False)
    if fn is simple_cokriging: kw.update(mean_primary=0.,mean_secondary=0.)
    a,b=fn(z,X,y,Y,t,max_neighbors_secondary=8,**kw)
    for i,target in enumerate(t):
        near=np.argsort(np.linalg.norm(Y-target,axis=1))[:8]
        c,d=fn(z,X,y[near],Y[near],target[None,:],**kw)
        np.testing.assert_allclose([a[i],b[i]],[c[0],d[0]],atol=1e-9)
