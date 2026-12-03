"""Independent analytical and MC checks for release-candidate extensions."""
import itertools
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import norm, spearmanr
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from VarioCorreKrigE.rmvns import rmvns, rmvns_lmc, GaussianSampler
from VarioCorreKrigE.cmvns import cmvns, gaussian_conditioner, markov_lmc_structures, cmvns_collocated
from VarioCorreKrigE.blockkrig import block_kriging, block_cmvns, block_rmvns, weighted_supports
from VarioCorreKrigE.krig_utils import build_support_covariance_blocks, support_covariance
from VarioCorreKrigE.regkrig import regression_kriging
from VarioCorreKrigE.validation import kriging_cv, spatial_cv_splits, prediction_metrics, categorical_metrics
from VarioCorreKrigE.skrig import simple_kriging
from VarioCorreKrigE.okrig import ordinary_kriging
from VarioCorreKrigE.ukrig import universal_kriging
from VarioCorreKrigE.ikrig import sequential_indicator_simulation
from VarioCorreKrigE.correfit import _stream_correlation_matrix

RNG=np.random.default_rng(271)
X=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.],[2.,.7],[.6,1.8]])
T=np.array([[.2,.4],[.8,.3],[1.2,.9]])
Y=np.array([.4,2.,-.1,.8,1.3,-.5])
MODEL=dict(model_family='variogram',model_type='exponential',params=dict(r=2.3,c0=1.1,b=.2))

def kernel(a,b,r=2.3): return np.exp(-3*cdist(a,b)/r)

def mc_check(draws,mean,cov):
    """Six MC standard errors per moment; deterministic modes tested separately."""
    R=len(draws); d=np.diag(cov)
    err=np.abs(draws.mean(axis=0)-mean)
    assert np.all(err<=6*np.sqrt(np.maximum(d,0)/R)+1e-9),err
    got=np.atleast_2d(np.cov(draws,rowvar=False))
    err=np.abs(got-cov)
    assert np.all(err<=6*np.sqrt(np.maximum(d[:,None]*d[None,:]+cov**2,0)/(R-1))+1e-9),err


def reference_predict(K,C,V,z,Fo=None,Ft=None,mu_o=0.,mu_t=0.):
    if Fo is None:
        W=np.linalg.solve(K,C).T
    else:
        p=Fo.shape[1]
        W=np.linalg.solve(np.block([[K,Fo],[Fo.T,np.zeros((p,p))]]),np.vstack([C,Ft.T]))[:len(z)].T
    return mu_t+W@(z-mu_o),V-W@C-C.T@W.T+W@K@W.T,W


@pytest.mark.parametrize('family',['variogram','correlation'])
@pytest.mark.parametrize('kind',['new','smooth','future'])
def test_rmvns_scalar_moments(family,kind):
    x=np.vstack([X[:4],X[0]])
    err=np.linspace(.01,.08,len(x)) if kind=='future' else None
    mean=np.linspace(-1,2,len(x))
    ans=rmvns(x,**dict(MODEL,model_family=family),mean=mean,target_type=kind,
              future_error_var=err,n_realizations=12000,return_cov=True,random_state=31)
    K=1.1*kernel(x,x)+(.2 if kind!='smooth' else 0.)*np.eye(len(x))
    if err is not None: K+=np.diag(err)
    assert_allclose(ans['covariance'],K,atol=1e-13)
    mc_check(ans['realizations'],mean,K)


def test_rmvns_heteroscedastic_and_random_drift():
    s=np.array([.5,0.,1.2,2.,.8,1.5]); m=np.arange(len(X))*.2
    F=np.c_[np.ones(len(X)),X[:,0]]; V=np.array([[.4,.05],[.05,.1]]); beta=np.array([.5,-.7])
    R=kernel(X,X)
    ans=rmvns(correlation=R,std=s,mean=m,drift_design=F,coefficient_mean=beta,
              coefficient_covariance=V,n_realizations=16000,random_state=9,return_cov=True)
    expected=R*s[:,None]*s[None,:]+F@V@F.T
    assert_allclose(ans['mean'],m+F@beta); assert_allclose(ans['covariance'],expected)
    mc_check(ans['realizations'],m+F@beta,expected)
    a=rmvns(X,model_family='correlation',model_type='exponential',params=dict(r=2.3,alpha=.8),std=s,target_type='smooth',return_cov=True)
    assert_allclose(a['covariance'],.8*R*s[:,None]*s[None,:])


def test_rmvns_singular_invalid_batch_and_storage():
    C=np.array([[1.,1.,0.],[1.,1.,0.],[0.,0.,0.]])
    sampler=GaussianSampler(C,mean=[2,2,4])
    a=sampler.sample(301,batch_size=1,random_state=4);b=sampler.sample(301,batch_size=27,random_state=4)
    assert_allclose(a,b,atol=2e-15);assert_allclose(a[:,0],a[:,1],atol=1e-12);assert_array_equal(a[:,2],4.)
    assert sampler.sample(2,dtype='float32').dtype==np.float32
    with pytest.raises(np.linalg.LinAlgError): rmvns(covariance=np.array([[1.,2.],[2.,1.]])*1e-12)
    with pytest.raises(ValueError): rmvns(correlation=[[2.,.3],[.3,2.]])
    with pytest.raises(ValueError): rmvns(covariance=np.eye(2),std=2.)
    with pytest.raises(ValueError): sampler.sample(2.5)


def test_nested_3d_rmvns():
    x=RNG.uniform(0,4,(7,3))
    p=dict(spatial_dim=3,r_major=5.,r_intermediate=2.,r_tertiary=1.,azimuth=0.,dip=0.,roll=0.,c0=1.2,b=0.)
    q=dict(p,r_major=4.,r_intermediate=3.,r_tertiary=2.,c0=.7)
    # At zero angles the major axis is north, intermediate east, tertiary depth.
    def scaled(r):return x/np.array([r['r_intermediate'],r['r_major'],r['r_tertiary']])
    K=1.2*np.exp(-3*cdist(scaled(p),scaled(p)))+.7*np.exp(-4*cdist(scaled(q),scaled(q))**2)+.15*np.eye(len(x))
    ans=rmvns(x,model_type='nested',params=dict(structures=[dict(model_type='exponential',params=p),dict(model_type='gaussian',params=q)],b=.15),
              n_realizations=12000,random_state=6,return_cov=True)
    assert_allclose(ans['covariance'],K,atol=1e-13);mc_check(ans['realizations'],np.zeros(len(x)),K)


def test_lmc_three_unequal_supports():
    B=np.array([[1.,.4,-.2],[.4,.8,.1],[-.2,.1,.6]])
    p=dict(spatial_dim=2,r_major=2.3,r_minor=2.3,azimuth=0.,c0=1.,b=0.)
    structures=[dict(model_type='exponential',params=p,B=B),dict(model_type='nugget',B=.1*np.eye(3))]
    fields=[X[:4],T,X[4:]]; x=np.vstack(fields); idx=np.repeat(np.arange(3),[4,3,2]); mean=np.repeat([.1,-1.,2.],[4,3,2])
    K=B[idx[:,None],idx[None,:]]*kernel(x,x)+.1*np.eye(len(x))
    out=rmvns_lmc(fields,structures,means=[.1,-1.,2.],n_realizations=14000,return_cov=True,random_state=1)
    assert_allclose(out['covariance'],K,atol=1e-13);assert out['field_slices'][1]==slice(4,7)
    mc_check(out['realizations'],mean,K)
    smooth=rmvns_lmc(fields,structures,target_type='smooth',return_cov=True)
    assert_allclose(smooth['covariance'],K-.1*np.eye(len(x)))


def spec(r):return dict(model_family='correlation',model_type='exponential',params=dict(r=r,alpha=1.))

@pytest.mark.parametrize('mode',['mm1','mm2'])
def test_markov_unconditional(mode):
    rho=-.4
    st=markov_lmc_structures(mode,rho,primary_model=spec(2.3),secondary_model=spec(4.),residual_model=spec(.9))
    zz=lambda a,b:kernel(a,b) if mode=='mm1' else rho*rho*kernel(a,b,4)+(1-rho*rho)*kernel(a,b,.9)
    yy=lambda a,b:kernel(a,b,2.3 if mode=='mm1' else 4.)
    cross=rho*yy(X,T)
    K=np.block([[zz(X,X),cross],[cross.T,yy(T,T)]])
    a=rmvns_lmc([X,T],st,n_realizations=16000,return_cov=True,random_state=2)
    assert_allclose(a['covariance'],K);mc_check(a['realizations'],np.zeros(len(K)),K)


@pytest.mark.parametrize('variant',['scck','occk','icck','oicck'])
@pytest.mark.parametrize('mode',['mm1','mm2'])
def test_markov_correction_full_covariance(variant,mode):
    ycoords=X[:3]+.13; y=np.array([.3,-.1,.5]); y0=np.array([.2,1.,-.3]);rho=-.4
    intrinsic='icck' in variant
    e1=np.linspace(.02,.06,len(X));e0=np.array([.03,.02,.05]);ey=.04
    extra=dict(secondary_values=y,secondary_coords=ycoords,secondary_error_var=ey) if intrinsic else {}
    a=cmvns_collocated(Y,X,y0,T,variant=variant,markov_model=mode,rho0=rho,
        primary_model=spec(2.3),secondary_model=spec(4.),residual_model=spec(.9),
        primary_error_var=e1,collocated_error_var=e0,**extra,n_realizations=9000,return_cov=True,random_state=25)
    assert not a['full_joint_posterior']
    zz=lambda x,t:kernel(x,t) if mode=='mm1' else rho*rho*kernel(x,t,4)+(1-rho*rho)*kernel(x,t,.9)
    yy=lambda x,t:kernel(x,t,2.3 if mode=='mm1' else 4.)
    sy=np.vstack([ycoords,T]) if intrinsic else T
    es=np.r_[np.full(len(y),ey),e0] if intrinsic else e0
    cross=rho*yy(X,sy)
    K=np.block([[zz(X,X)+np.diag(e1),cross],[cross.T,yy(sy,sy)+np.diag(es)]])
    C=np.vstack([zz(X,T),rho*yy(sy,T)]);V=zz(T,T);W=a['weights']
    expected=V-W@C-C.T@W.T+W@K@W.T
    assert_allclose(a['covariance'],expected,atol=1e-11);assert_allclose(a['variance'],a['reference_variance'])
    mc_check(a['realizations'],a['mean'],expected)


@pytest.mark.parametrize('method',['direct','cbk'])
@pytest.mark.parametrize('kind',['known','ordinary','universal','lvm'])
def test_cmvns_full_gaussian_conditioning(method,kind):
    error=np.linspace(.01,.1,len(X)); K=1.1*kernel(X,X)+np.diag(.2+error)
    C=1.1*kernel(X,T); V=1.1*kernel(T,T)+.2*np.eye(len(T))
    Fo=Ft=None; mu_o=mu_t=0.; opts={}
    if kind=='ordinary': Fo=np.ones((len(X),1));Ft=np.ones((len(T),1))
    elif kind=='universal': Fo=np.c_[np.ones(len(X)),X];Ft=np.c_[np.ones(len(T)),T];opts['drift']='linear'
    elif kind=='lvm': mu_o=2*X[:,0]-X[:,1];mu_t=2*T[:,0]-T[:,1];opts.update(mean_obs=mu_o,mean_targets=mu_t)
    m,c,w=reference_predict(K,C,V,Y,Fo,Ft,mu_o,mu_t)
    a=cmvns(Y,X,T,mean_constraints='known' if kind=='lvm' else kind,method=method,obs_error_var=error,
            n_realizations=12000,random_state=13,return_cov=True,**MODEL,**opts)
    assert_allclose(a['mean'],m);assert_allclose(a['covariance'],c,atol=1e-12);assert_allclose(a['weights'],w)
    mc_check(a['realizations'],m,c)


def test_conditional_invalid_joint_and_singular_override():
    with pytest.raises(np.linalg.LinAlgError):
        gaussian_conditioner([1.],[[1.]],[[2.]],[[1.]],F_observations=[[1.]],F_targets=[[0.]])
    g=gaussian_conditioner([1.,1.],np.ones((2,2)),np.array([[.4],[.4]]),[[1.]],weights_override=[[.4,0.]])
    a=g.sample(10000,method='cbk',random_state=5,return_cov=True)
    mc_check(a['realizations'],[.4],np.array([[.84]]))


@pytest.mark.parametrize('method',['sk','ok','uk'])
def test_block_predict_independent_supports(method):
    A=np.array([[.2,.8,0,0,0,0],[0,.3,.7,0,0,0],[0,0,0,1,0,0],[0,0,0,0,.6,.4]])
    W=np.array([[.4,.6,0],[0,.2,.8],[0,0,1.]])
    obs=A@Y; eo=np.array([.03,.04,.01,.02]); future=np.array([.01,.02,.03]); K0=1.1*kernel(X,X)+.2*np.eye(len(X));C0=1.1*kernel(X,T);V0=1.1*kernel(T,T)
    K=A@K0@A.T+np.diag(eo); C=A@C0@W.T; V=W@V0@W.T+np.diag(future)
    Fo=Ft=None;opts={}
    if method=='ok':Fo=np.ones((len(obs),1));Ft=np.ones((len(W),1))
    elif method=='uk':Fo=A@np.c_[np.ones(len(X)),X];Ft=W@np.c_[np.ones(len(T)),T];opts['drift']='linear'
    m,c,w=reference_predict(K,C,V,obs,Fo,Ft)
    kw=dict(observation_weights=A,target_weights=W,obs_error_var=eo,future_error_var=future,**MODEL,**opts)
    p,v,weights=block_kriging(obs,X,T,method=method,return_weights=True,**kw)
    assert_allclose(p,m);assert_allclose(v,np.diag(c));assert_allclose(weights,w,atol=1e-11)
    a=block_cmvns(obs,X,T,kriging_method=method,method='cbk',n_realizations=10000,return_cov=True,random_state=17,**kw)
    assert_allclose(a['covariance'],c,atol=1e-11);mc_check(a['realizations'],m,c)


@pytest.mark.parametrize('method',['sk','ok','uk'])
def test_block_point_equivalence(method):
    fn={'sk':simple_kriging,'ok':ordinary_kriging,'uk':universal_kriging}[method]
    kw={'mean':0.} if method=='sk' else ({'drift':'linear'} if method=='uk' else {})
    a=fn(Y,X,T,**MODEL,**kw,jitter=0.)
    b=block_kriging(Y,X,T,method=method,target_type='new',**kw,**MODEL)
    assert_allclose(a,b,atol=1e-11)


def test_block_overlap_identity_and_continuous_integral():
    # Node indices explicitly share nugget; distinct colocated nodes do not.
    nodes,W=weighted_supports([X[:2],X[1:3]],share_nodes=True)
    b=block_rmvns(nodes,weights=W,target_type='new',return_cov=True,**MODEL)
    expected=W@(1.1*kernel(nodes,nodes)+.2*np.eye(len(nodes)))@W.T
    assert_allclose(b['covariance'],expected)
    a=block_rmvns(nodes,weights=W,target_type='new',n_realizations=12000,random_state=4,**MODEL)
    mc_check(a['realizations'],np.zeros(len(W)),expected)
    p=rmvns(nodes,**MODEL,n_realizations=12000,random_state=4)
    mc_check(p['realizations']@W.T,np.zeros(len(W)),expected)
    K,C,V=build_support_covariance_blocks(X,X[:2],target_type='new',same_observation_indices=[0,1],full_target_cov=True,**MODEL)
    assert_allclose(C,K[:,:2]);assert_allclose(V,K[:2,:2])
    pred,var=block_kriging(Y,X,X[:2],target_type='new',same_observation_indices=[0,1],method='sk',**MODEL)
    assert_allclose(pred,Y[:2]);assert_allclose(var,0.,atol=1e-12)
    # Exact continuous 1D interval average of exponential covariance.
    L=3.; a=3/2.3; exact=2*1.1*(a*L-1+np.exp(-a*L))/(a*L)**2
    errors=[]
    for n in [8,32,128]:
        coords=(np.arange(n)+.5)*L/n
        C=support_covariance(coords,weights=np.ones(n)/n,target_type='smooth',**MODEL)
        errors.append(abs(C[0,0]-exact))
    assert errors[2]<errors[1]<errors[0] and errors[2]<1e-4


def test_regression_against_manual_and_prefit():
    Xf=np.c_[X[:,0],X[:,1]**2]; Tf=np.c_[T[:,0],T[:,1]**2]
    est=make_pipeline(StandardScaler(),Ridge(alpha=.4))
    p,v,d=regression_kriging(Y,X,T,predictors=Xf,target_predictors=Tf,estimator=est,return_details=True,**MODEL,jitter=0.)
    assert not hasattr(est[-1],'coef_')
    reference=make_pipeline(StandardScaler(),Ridge(alpha=.4)).fit(Xf,Y)
    k=1.1*kernel(X,X)+.2*np.eye(len(X));c=1.1*kernel(X,T)
    W=np.linalg.solve(k,c)
    assert_allclose(p,reference.predict(Tf)+(Y-reference.predict(Xf))@W)
    assert_allclose(v,1.3-np.sum(c*W,axis=0))
    assert_allclose(regression_kriging(Y,X,T,predictors=Xf,target_predictors=Tf,estimator=reference,prefit=True,**MODEL,jitter=0.)[:2],(p,v))
    q,unknown=regression_kriging(Y,X,T,predictors=Xf,target_predictors=Tf,estimator=reference,prefit=True,residual_correction=False)
    assert_allclose(q,reference.predict(Tf));assert np.isnan(unknown).all()


def test_regression_auto_fitting():
    from VarioCorreKrigE.variofit import variofit
    x=RNG.uniform(0,8,(50,2));z=.4*x[:,0]+RNG.normal(size=len(x));feat=x[:,:1]
    options=dict(max_distance=8.,bin_size=1.5)
    a,b,d=regression_kriging(z,x,T,predictors=feat,target_predictors=T[:,:1],fit_options=options,return_details=True,**dict(MODEL,params=None))
    m=LinearRegression().fit(feat,z);res=z-m.predict(feat)
    params=variofit(res,x,'euclidean',8.,1.5,'Matheron','exponential')[3]
    assert_allclose([d['params'][k] for k in ('r','c0','b')],[params[k] for k in ('r','c0','b')])
    p,v=simple_kriging(res,x,T,model_family='variogram',model_type='exponential',params=params,mean=0.)
    assert_allclose(a,m.predict(T[:,:1])+p);assert_allclose(b,v)


@pytest.mark.parametrize('method',['sk','ok','uk','lvm'])
def test_cv_fast_loo_vs_explicit(method):
    err=np.linspace(.02,.1,len(X)); values=pd.Series(Y,index=list('abcdef'))
    kw=dict(obs_error_var=err,**MODEL)
    if method=='sk':kw['mean']=.2
    if method=='uk':kw['drift']='linear'
    if method=='lvm':kw['mean_obs']=2*X[:,0]-X[:,1]
    a,s=kriging_cv(values,X,method=method,**kw)
    b,t=kriging_cv(values,X,method=method,fast=False,**kw)
    assert s.attrs['fast_loo'];assert not t.attrs['fast_loo'];assert_array_equal(a.index,values.index)
    assert_allclose(a[['predicted','variance']],b[['predicted','variance']],atol=1e-11)


def test_cv_correlated_error_and_metrics():
    E=.1*np.eye(len(X))+.03*np.ones((len(X),len(X))); K=1.1*kernel(X,X)+.2*np.eye(len(X))+E
    a,s=kriging_cv(Y,X,method='sk',mean=.3,obs_error_cov=E,**MODEL)
    for i in range(len(X)):
        j=np.arange(len(X))!=i;c=K[j,i]
        w=np.linalg.solve(K[np.ix_(j,j)],c)
        assert_allclose(a.predicted.iloc[i],.3+w@(Y[j]-.3))
        assert_allclose(a.variance.iloc[i],K[i,i]-c@w)
    score=prediction_metrics([1.,2.],[0.,2.],[1.,4.])
    assert_allclose(score['rmse'],np.sqrt(.5));assert_allclose(score['lppd'],norm.logpdf(1)+norm.logpdf(0,scale=2))
    assert_allclose(categorical_metrics([0,1],[[.8,.2],[.1,.9]],[0,1])['brier'],.05)


def test_cv_splits_group_buffer_regression_no_leakage():
    x=np.c_[np.arange(12.),np.zeros(12)];groups=np.repeat(np.arange(4),3);y=np.arange(12.)**2;features=x[:,:1]
    for train,test in spatial_cv_splits(x,cv='group',groups=groups,buffer=.9):
        assert not set(groups[train])&set(groups[test]);assert np.min(cdist(x[train],x[test]))>.9
    for train,test in spatial_cv_splits(x,cv='block',n_splits=3,block_size=[3.,1.],buffer=1.):
        assert not set((x[train,0]//3).astype(int))&set((x[test,0]//3).astype(int));assert np.min(cdist(x[train],x[test]))>1.
    p,s=kriging_cv(y,x,method='regression',cv='group',groups=groups,predictors=features,estimator=LinearRegression(),residual_correction=False)
    for train,test in spatial_cv_splits(x,cv='group',groups=groups):
        m=LinearRegression().fit(features[train],y[train]);assert_allclose(p.predicted.iloc[test],m.predict(features[test]))
    assert np.isnan(p.variance).all()


def test_cv_refit_and_custom_adapter():
    from VarioCorreKrigE.variofit import variofit
    x=RNG.uniform(0,10,(36,2));y=RNG.normal(size=len(x));opts=dict(max_distance=10.,bin_size=2.)
    split=list(spatial_cv_splits(x,cv='kfold',n_splits=3))
    p,s=kriging_cv(y,x,method='ok',cv=split,refit=True,fit_options=opts,model_type='exponential')
    assert s.attrs['refit'] and not s.attrs['fast_loo']
    def adapter(tr,te):
        params=variofit(y[tr],x[tr],'euclidean',10.,2.,'Matheron','exponential')[3]
        return ordinary_kriging(y[tr],x[tr],x[te],model_family='variogram',model_type='exponential',params=params,jitter=0.)
    q,_=kriging_cv(y,x,cv=split,method=adapter)
    assert_allclose(p.predicted,q.predicted);assert_allclose(p.variance,q.variance)


def test_unconditional_sis_two_site_distribution():
    x=np.array([[0.,0.],[1.,0.]])
    p=.35; rho=np.exp(-3/2.3); var=p*(1-p)
    models={k:dict(model_type='exponential',params=dict(r=2.3,c0=var,b=0.)) for k in [0,1]}
    sim=sequential_indicator_simulation(None,None,x,models=models,categories=[0,1],proportions=[1-p,p],n_realizations=2200,random_state=3)
    assert np.isin(sim,[0,1]).all()
    assert_allclose(sim.mean(axis=0),p,atol=.04)
    assert_allclose(np.cov(sim,rowvar=False)[0,1],var*rho,atol=.025)
    with pytest.raises(ValueError): sequential_indicator_simulation(None,None,x,models=models,categories=[0,1],proportions=[1-p,p],method='ok')


def test_multicross_diagonal_symmetric_cross_unchanged():
    x=RNG.uniform(0,5,(30,2));z=RNG.normal(size=(30,2));z[2,0]=np.nan
    for k in ['pearsonr','uncentered pearsonr','spearman']:
        h,c,a=_stream_correlation_matrix(z,x,'cartesian',6.,2.,k)
        _,_,b=_stream_correlation_matrix(z,x,'cartesian',6.,2.,k,symmetric_auto=False)
        assert_allclose(a[:,0,1],b[:,0,1],equal_nan=True);assert_allclose(a[:,1,0],b[:,1,0],equal_nan=True)
        for j in [0,1]:
            _,_,d=_stream_correlation_matrix(z[:,j],x,'cartesian',6.,2.,k)
            assert_allclose(a[:,j,j],d[:,0,0],equal_nan=True)
