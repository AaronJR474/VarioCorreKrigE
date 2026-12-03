"""Small independent numerical and API checks for the 3.0 release.
Run from the repository root: python -m pytest -q tests
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from VarioCorreKrigE.variofit import variofit, VARIOGRAM_MODELS
from VarioCorreKrigE.correfit import correfit, CORRELATION_MODELS
from VarioCorreKrigE.krig_utils import (build_covariance_nn_nt,
    build_gaussian_covariance_blocks, _build_kriging_matrices, pairwise_distances)
from VarioCorreKrigE.skrig import simple_kriging, simple_kriging_custom_corr
from VarioCorreKrigE.okrig import ordinary_kriging
from VarioCorreKrigE.ukrig import universal_kriging
from VarioCorreKrigE.cmvns import cmvns
from VarioCorreKrigE.anisofit import covariance
from VarioCorreKrigE.lmcfit import lmc_cross_covariance, fit_lmc_likelihood
from VarioCorreKrigE.cckrig import multivariate_cokriging, bayesian_update
from VarioCorreKrigE.ikrig import indicator_kriging, sequential_indicator_simulation
from VarioCorreKrigE.gauss_transform import normal_score_transform

X = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
T = np.array([[.25,.25],[0.,0.],[.8,.4]])
Y = np.array([1.,2.,3.,4.])
KW = dict(model_family="variogram", model_type="exponential",
          params=dict(r=2.,c0=1.,b=.2), jitter=0.)

@pytest.mark.parametrize("model,extra", [
    ("exponential", {}), ("gaussian", {}), ("spherical", {}),
    ("cubic", {}), ("powered_exponential", {"beta":1.4}),
    ("matern", {"s":.8})])
def test_variogram_correlation_equivalence(model, extra):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(25,3)); t = x[:4]
    p = dict(r=2.,c0=1.,b=.2,**extra)
    a,b,v = build_covariance_nn_nt(x,t,model_family="variogram",model_type=model,params=p,jitter=0.)
    c,d,w = build_covariance_nn_nt(x,t,model_family="correlation",model_type=model,params=p,jitter=0.)
    assert_allclose(a,c,atol=1e-11); assert_allclose(b,d,atol=1e-11)
    assert_allclose(v,w)
    assert np.linalg.eigvalsh(a).min() > 0

def test_sk_ok_uk_independent_reference():
    K = np.exp(-3*cdist(X,X)/2)+.2*np.eye(len(X))
    C = np.exp(-3*cdist(X,T)/2)
    W = solve(K,C,assume_a="pos")
    mean, var = simple_kriging(Y,X,T,mean=0.,**KW)
    assert_allclose(mean,Y@W); assert_allclose(var,1.2-np.sum(C*W,axis=0))
    A = np.block([[K,np.ones((4,1))],[np.ones((1,4)),np.zeros((1,1))]])
    Q = solve(A,np.vstack([C,np.ones((1,len(T)))]))
    m,v,w = ordinary_kriging(Y,X,T,return_weights=True,**KW)
    assert_allclose(w,Q[:-1].T); assert_allclose(w.sum(axis=1),1.)
    assert_allclose(m,Y@Q[:-1]); assert_allclose(v,1.2-np.sum(C*Q[:-1],axis=0)-Q[-1])
    u,uv = universal_kriging(Y,X,T,**KW)
    assert_allclose(m,u); assert_allclose(v,uv)

@pytest.mark.parametrize("target_type", ["new","same","smooth","future"])
def test_marginal_covariance_equals_full(target_type):
    tar = X[:2] if target_type=="same" else T
    opts = {"same_observation_indices":[0,1]} if target_type=="same" else (
            {"future_error_var":.3} if target_type=="future" else {})
    opts.update(obs_error_var=.05,obs_error_cov=.02*np.eye(len(X)))
    K,C,F = build_gaussian_covariance_blocks(X,tar,target_type=target_type,**KW,**opts)
    k,c,d = _build_kriging_matrices(X,tar,target_type=target_type,**KW,**opts)
    assert_allclose(K,k); assert_allclose(C,c); assert_allclose(np.diag(F),d)
    m,v = simple_kriging(Y,X,tar,mean=0.,target_type=target_type,**KW,**opts)
    assert_allclose(m,Y@np.linalg.solve(K,C))
    assert_allclose(v,np.diag(F)-np.sum(C*np.linalg.solve(K,C),axis=0))

def test_observation_identity_and_noise():
    e,v = simple_kriging(Y,X,X,mean=0.,target_type="same",
                         same_observation_indices=np.arange(4),**KW)
    assert_allclose(e,Y); assert_allclose(v,0.,atol=1e-12)
    _,vn = simple_kriging(Y,X,X,mean=0.,**KW)
    assert np.all(vn>0)
    _,ve = simple_kriging(Y,X,X,mean=0.,target_type="same",
                         same_observation_indices=np.arange(4),obs_error_var=.1,**KW)
    assert np.all(ve>0)

@pytest.mark.parametrize("solver", [simple_kriging, ordinary_kriging, universal_kriging])
def test_local_identity_tied_and_metadata(solver):
    x=np.array([[0.,0.],[0.,0.],[1.,1.]])
    y=np.array([1.,2.,3.])
    for identity in (0,1):
        e,v = solver(y,x,x[identity:identity+1],target_type="same",
            same_observation_indices=[identity],max_neighbors=1,**KW)
        assert_allclose(e,y[identity]); assert_allclose(v,0.,atol=1e-12)
    with pytest.raises(ValueError):
        solver(y,x,x[:1],max_neighbors=1,same_observation_indices=[0],**KW)
    with pytest.raises(ValueError):
        solver(y,x,x[:1],max_neighbors=1,target_type="same",
               same_observation_indices=[.5],**KW)
    with pytest.raises(ValueError):
        solver(y,x,x[:1],max_neighbors=1,obs_error_cov=np.diag([.1,-.1,.1]),**KW)

def test_linear_drift_and_lvm():
    f=lambda x: 3+2*x[:,0]-x[:,1]
    m,v,w=universal_kriging(f(X),X,T,drift="linear",return_weights=True,**KW)
    assert_allclose(m,f(T)); assert_allclose(w@X,T,atol=1e-12)
    m,v=simple_kriging(f(X),X,T,mean="lvm",mean_obs=f(X),mean_targets=f(T),**KW)
    assert_allclose(m,f(T))

def test_angular_distance_and_local_prediction():
    x=np.array([0.,360.,359.,1.,180.])
    d,c=pairwise_distances(x,[0.,360.],distance_type="angular")
    assert_allclose(d[0],[0.,0.,1.,1.,180.]); assert_allclose(c[:,0],c[:,1])
    e,v=simple_kriging([1.,2.],[10.,10.],[10.],mean=0.,
        target_type="same",same_observation_indices=[1],max_neighbors=1,
        distance_type="angular",**KW)
    assert_allclose(e,2.); assert_allclose(v,0.,atol=1e-12)

@pytest.mark.parametrize("params,model", [
    (dict(r=-1,c0=1,b=0),"exponential"),
    (dict(r=1,c0=-1,b=2),"exponential"),
    (dict(r=1,c0=1,b=-.1),"exponential"),
    (dict(r=1,c0=1,b=0,beta=3),"powered_exponential"),
    (dict(r=1,c0=1,b=0,s=0),"matern")])
def test_invalid_prediction_parameters(params,model):
    with pytest.raises(ValueError):
        simple_kriging([1.],X[:1],T,model_family="variogram",model_type=model,params=params)

def test_invalid_custom_cross_covariance():
    def bad(a,b,t):
        return np.eye(1),np.full((1,1),2.)
    with pytest.raises(np.linalg.LinAlgError):
        simple_kriging_custom_corr([1.],{}, {}, bad, [], mean=0.)

@pytest.mark.parametrize("method",["direct","cbk"])
@pytest.mark.parametrize("constraints",["known","ordinary"])
def test_conditional_gaussian_moments(method,constraints):
    out=cmvns(Y,X,T,mean=0.,mean_constraints=constraints,method=method,
              n_realizations=12000,random_state=5,return_cov=True,**KW)
    m,v=(simple_kriging(Y,X,T,mean=0.,**KW) if constraints=="known"
         else ordinary_kriging(Y,X,T,**KW))
    assert_allclose(out["mean"],m); assert_allclose(out["variance"],v)
    assert_allclose(out["realizations"].mean(axis=0),m,atol=.035)
    assert_allclose(np.cov(out["realizations"],rowvar=False),out["covariance"],atol=.04)

def test_rotated_anisotropy_and_psd():
    p=dict(spatial_dim=2,r_major=4.,r_minor=1.,azimuth=0.,c0=1.,b=.2)
    c=covariance(np.array([[0.,2.],[2.,0.]]),p,"exponential",same_observation=False)
    assert c[0]>c[1]
    a,_,_=build_covariance_nn_nt(X,T,model_family="variogram",
        model_type="exponential",params=p,jitter=0.)
    assert np.linalg.eigvalsh(a).min()>0

def lmc_setup():
    p=dict(spatial_dim=2,r_major=2.,r_minor=2.,azimuth=0.,c0=1.,b=0.)
    B=np.array([[1.,.4,.2],[.4,1.2,-.1],[.2,-.1,.8]])
    return [dict(model_type="exponential",params=p,B=B),
            dict(model_type="nugget",B=.1*np.eye(3))]

def test_multivariate_lmc_unequal_support():
    s=lmc_setup()
    fields=[dict(coords=X,values=Y),dict(coords=X[:3]+.1,values=Y[:3]),
            dict(coords=X[1:]+.2,values=-Y[1:])]
    x=np.vstack([f["coords"] for f in fields]); y=np.concatenate([f["values"] for f in fields])
    l=np.repeat(np.arange(3),[4,3,3])
    K=s[0]["B"][l[:,None],l[None,:]]*np.exp(-3*cdist(x,x)/2)+.1*np.eye(len(x))
    C=s[0]["B"][l,0,None]*np.exp(-3*cdist(x,T)/2)
    assert_allclose(lmc_cross_covariance(x,l,x,l,s,same_observation=np.eye(len(x),dtype=bool)),K)
    e,v=multivariate_cokriging(fields,T,s,max_neighbors=None)
    w=np.linalg.solve(K,C)
    assert_allclose(e,y@w); assert_allclose(v,1.1-np.sum(C*w,axis=0))

@pytest.mark.parametrize("method",["ml","reml","composite"])
def test_univariate_fit_methods(method):
    rng=np.random.default_rng(71); x=rng.uniform(0,10,(40,2)); y=rng.normal(size=40)
    *_,p,_,_=variofit(y,x,"cartesian",10,2,"Matheron","exponential",
        fit_method=method,likelihood_options=dict(n_starts=1,maxiter=40))
    assert p["r"]>0 and p["c0"]>=0 and p["b"]>=0
    assert np.isfinite(p["estimation"]["nll"])

def test_empirical_variogram_permutation():
    rng=np.random.default_rng(71); x=rng.uniform(0,10,(40,2)); y=rng.normal(size=40)
    p=rng.permutation(len(x))
    a=variofit(y,x,"cartesian",10,2,"Matheron","exponential")
    b=variofit(y[p],x[p],"cartesian",10,2,"Matheron","exponential")
    for i in range(3): assert_allclose(a[i],b[i])

def test_indicator_probabilities_and_simulation():
    y=np.array([0,1,0,1])
    models={k:dict(model_type="exponential",params=dict(r=2.,c0=.25,b=0.)) for k in (0,1)}
    p=indicator_kriging(y,X,T,models=models,categories=[0,1],proportions=[.5,.5])
    assert_allclose(p.sum(axis=1),1.)
    assert np.all((p>=0)&(p<=1))
    assert_allclose(p[1],[1.,0.])
    sim=sequential_indicator_simulation(y,X,T,models=models,categories=[0,1],
        proportions=[.5,.5],n_realizations=5,random_state=3)
    assert np.isin(sim,[0,1]).all()

def test_bayesian_precision_update():
    m,v=bayesian_update([.4],[.6],secondary_conditional_mean=[.2],
        secondary_conditional_variance=[.7])
    expected=1/(1/.6+1/.7-1)
    assert_allclose(v,expected)
    assert_allclose(m,expected*(.4/.6+.2/.7))


def test_normal_score_roundtrip_and_ebk_mixture():
    from VarioCorreKrigE.bayes_krig import bayes_krig
    z,tr=normal_score_transform(np.array([1.,2.,2.,7.,20.]),return_transform=True)
    assert_allclose(tr.inverse_transform(z),[1.,2.,2.,7.,20.])
    pars=[dict(r=2.,c0=1.,b=.2),dict(r=3.,c0=.8,b=.2)]
    posterior,pred,poe,q=bayes_krig(Y,coords=X,targets=T,
        distance_type="cartesian",params=pars,mean=0.,progress=False)
    assert_allclose(pred["mu"],posterior["mu"].mean(axis=0))
    assert_allclose(pred["var"],posterior["var"].mean(axis=0)+posterior["mu"].var(axis=0))
    assert np.all((poe["poe"]>=0)&(poe["poe"]<=1))

def test_scck_mm1_independent_reference():
    from VarioCorreKrigE.cckrig import simple_collocated_cokriging
    rho=.45; sy=np.array([.3,-.1,.5])
    p=dict(model_family="correlation",model_type="exponential",params=dict(r=2.,alpha=1.))
    m,v=simple_collocated_cokriging(Y,X,sy,T,markov_model="mm1",rho0=rho,
        primary_model=p,standardize=False,mean_primary=0.,mean_secondary=0.,
        jitter=1e-10,show_progress=False)
    K=np.exp(-3*cdist(X,X)/2)
    C=np.exp(-3*cdist(X,T)/2)
    for j in range(len(T)):
        k=np.block([[K,(rho*C[:,j])[:,None]],[(rho*C[:,j])[None,:],np.ones((1,1))]])
        c=np.r_[C[:,j],rho]
        w=np.linalg.solve(k,c)
        assert_allclose(m[j],w@np.r_[Y,sy[j]],atol=1e-8)
        assert_allclose(v[j],1-w@c,atol=1e-8)

def test_lmc_likelihood_smoke():
    s=lmc_setup()[:1]
    s[0]["B"]=s[0]["B"][:2,:2]
    s[0]["fit"]=["r_major"]
    s[0]["fit_B"]=[]
    s[0]["bounds"]={"r_major":(2.,5.)}
    fields=[dict(coords=X,values=Y),dict(coords=X+.2,values=Y[::-1])]
    fitted,d=fit_lmc_likelihood(fields,structures=s,method="ml",
        n_starts=1,maxiter=20)
    assert np.isfinite(d["nll"])
    assert np.linalg.eigvalsh(fitted[0]["B"]).min()>=0


def test_directional_compatibility_imports():
    from VarioCorreKrigE import aniso_test, aniso_utils
    assert aniso_test.variofitdirect is aniso_utils.variofitdirect
    assert aniso_test.plot_directional_variograms is aniso_utils.plot_directional_variograms
