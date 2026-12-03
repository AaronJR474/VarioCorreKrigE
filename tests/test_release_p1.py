"""Independent R4/P0-P1 checks, intentionally independent of example data."""
import itertools
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist
from scipy.linalg import block_diag
from VarioCorreKrigE.correfit import (correfit, correfitpool, correfitmulti,
    correfitdirect, crosscorrefit, pearsonr_symmetric, pearsonr_uncen_symmetric,
    _build_correlation_pair_arrays, _stream_correlation_matrix)
from VarioCorreKrigE.cckrig import (simple_collocated_cokriging,
    ordinary_collocated_cokriging, intrinsic_collocated_cokriging,
    ordinary_intrinsic_collocated_cokriging)
from VarioCorreKrigE.lmcfit import fit_lmc_likelihood
from VarioCorreKrigE.anisofit import nested_covariance
from VarioCorreKrigE.skrig import sgs_simple_kriging
from VarioCorreKrigE.okrig import sgs_ordinary_kriging
from VarioCorreKrigE.ikrig import fit_indicator_lmc, indicator_kriging, sequential_indicator_simulation

TYPES = ['pearsonr','uncentered pearsonr','spearman']

def reference(x,y,kind):
    good=np.isfinite(x)&np.isfinite(y)
    x,y=x[good],y[good]
    if len(x)<3:return np.nan
    a,b=np.r_[x,y],np.r_[y,x]
    if kind=='spearman':
        from scipy.stats import spearmanr
        return spearmanr(a,b).statistic
    if kind==TYPES[0]:
        # Center after translation for offset stability.
        a=a-a[0]; b=b-b[0]
        if np.ptp(a)==0:return np.nan
        a=a-a.mean();b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return a@b/den if den else np.nan

def ref_bins(d,x,y,kind,maximum=12.,width=2.):
    keep=(d<=maximum)&np.isfinite(x)&np.isfinite(y)
    d,x,y=d[keep],x[keep],y[keep]
    n=int(np.ceil(maximum/width));idx=np.minimum((d/width).astype(int),n-1)
    return (np.array([(idx==k).sum() for k in range(n)]),
            np.array([reference(x[idx==k],y[idx==k],kind) for k in range(n)]))

def field(seed=71,offset=0.):
    rng=np.random.default_rng(seed)
    x=rng.uniform(0,10,(48,2));y=offset+rng.normal(size=48)+x[:,0]*.2
    y[7]=np.nan
    return x,y

def pairs(x,y,azimuth=None,tolerance=90.):
    i,j=np.triu_indices(len(x),1);delta=x[j]-x[i];d=np.linalg.norm(delta,axis=1)
    if azimuth is not None:
        direction=np.array([np.sin(np.deg2rad(azimuth)),np.cos(np.deg2rad(azimuth))])
        good=np.abs(delta@direction)>=d*np.cos(np.deg2rad(tolerance))-1e-12
        i,j,d=i[good],j[good],d[good]
    return d,y[i],y[j]

def full_fit(f,n=6):
    h,c,r=f[:3];i=np.rint((h.ravel()-1)/2).astype(int)
    rho=np.full(n,np.nan);rho[i]=r.ravel()
    counts=np.zeros(n,int);counts[i]=c.ravel()
    return counts,rho

@pytest.mark.parametrize('kind',TYPES)
def test_symmetric_single_explicit_and_permutation(kind):
    x,y=field(offset=1e12 if kind==TYPES[0] else 1.)
    c,r=ref_bins(*pairs(x,y),kind)
    rng=np.random.default_rng(3)
    for perm in [np.arange(len(x)),rng.permutation(len(x))]:
        for chunk in [1,9,512]:
            h,cc,rr=_stream_correlation_matrix(y[perm],x[perm],'cartesian',12.,2.,kind,query_chunk_size=chunk)
            assert_array_equal(cc[:,0,0],c)
            assert_allclose(rr[:,0,0],r,atol=1e-12,equal_nan=True)
    f=correfit(y,x,'cartesian',12.,2.,kind,'exponential')
    cc,rr=full_fit(f)
    assert_allclose(rr,r,atol=1e-12,equal_nan=True)
    assert_array_equal(cc[np.isfinite(r)],c[np.isfinite(r)])

@pytest.mark.parametrize('kind',TYPES)
def test_symmetric_pooled_multi_directional_and_index(kind):
    fields=[field(i,3.*i) for i in [1,2,3]]
    df=pd.concat([pd.DataFrame(dict(x=x[:,0],y=x[:,1],z=y,g=k)) for k,(x,y) in enumerate(fields)],ignore_index=True)
    kw=dict(values_col='z',index_col='g',coord_cols=['x','y'],distance_type='cartesian',max_distance=12.,bin_size=2.,correlation_type=kind,model_type='exponential')
    ref=ref_bins(*(np.concatenate(a) for a in zip(*(pairs(x,y) for x,y in fields))),kind)
    for table in [df,df.sample(frac=1,random_state=9)]:
        f=correfitpool(table,show_progress=False,**kw)
        c,r=full_fit(f);assert_allclose(r,ref[1],atol=1e-12,equal_nan=True)
        assert_array_equal(c[np.isfinite(r)],ref[0][np.isfinite(r)])
    summary,counts,rhos,res=correfitmulti(df,**kw)
    for k,(x,y) in enumerate(fields):
        assert_allclose(full_fit(res[str(k)])[1],ref_bins(*pairs(x,y),kind)[1],atol=1e-12,equal_nan=True)
    for mode in ['index','pool']:
        args= dict(distance_type='cartesian',max_distance=12.,bin_size=2.,correlation_type=kind,model_type=None,azimuth=[0.,90.],tolerance=25.)
        chosen=fields[:1] if mode=='index' else fields
        for perm in [False,True]:
            if mode=='index':
                x,y=fields[0];p=np.random.default_rng(91).permutation(len(y)) if perm else np.arange(len(y)); inp=dict(values=y[p],coordinates=x[p])
            else:inp=dict(df=df.sample(frac=1,random_state=31) if perm else df,values_col='z',index_col='g',coord_cols=['x','y'])
            summ,counts,rhos,_=correfitdirect(mode=mode,**inp,**args)
            for row in summ.itertuples():
                d,x,y=(np.concatenate(a) for a in zip(*(pairs(xx,yy,row.azimuth,25.) for xx,yy in chosen)))
                cc,rr=ref_bins(d,x,y,kind)
                assert_array_equal(counts[row.direction],cc)
                assert_allclose(rhos[row.direction],rr,atol=1e-12,equal_nan=True)
    f=correfitpool(df,bootstrap='all',bootstrap_method='index',show_progress=False,**kw)
    boot=f[3]['bootstrap'];assert boot['successful_model_bootstrap']==3
    for k,omit in enumerate(boot['omitted_indices']):
        expected=correfitpool(df[df.g!=omit],show_progress=False,**kw)
        assert_allclose(boot['rho_samples'][k],full_fit(expected)[1],atol=1e-12,equal_nan=True)

@pytest.mark.parametrize('kind',TYPES)
@pytest.mark.parametrize('method',['pair','point'])
def test_symmetric_single_bootstrap_reference(kind,method):
    x,y=field(); seed=8
    kw=dict(distance_type='cartesian',max_distance=12.,bin_size=2.,correlation_type=kind,model_type='exponential')
    out=correfit(y,x,bootstrap=4,bootstrap_method=method,random_state=seed,**kw)
    samples=out[3]['bootstrap']['rho_samples']; rng=np.random.default_rng(seed)
    if method=='pair':d,a,b=_build_correlation_pair_arrays(y,x,'cartesian',12.,2.)
    for sample in samples:
        if method=='pair':
            p=rng.integers(len(d),size=len(d)); ref=ref_bins(d[p],a[p],b[p],kind)[1]
        else:
            p=rng.integers(len(y),size=len(y)); ref=ref_bins(*pairs(x[p],y[p]),kind)[1]
        assert_allclose(sample,ref,atol=1e-12,equal_nan=True)

@pytest.mark.parametrize('kind',TYPES)
@pytest.mark.parametrize('method',['pair','point'])
def test_symmetric_pooled_bootstrap_reference(kind,method):
    fs=[field(i) for i in [5,6,7]]
    df=pd.concat([pd.DataFrame(dict(x=x[:,0],y=x[:,1],z=y,g=i)) for i,(x,y) in enumerate(fs)],ignore_index=True)
    kw=dict(values_col='z',index_col='g',coord_cols=['x','y'],distance_type='cartesian',max_distance=12.,bin_size=2.,correlation_type=kind,model_type='exponential',show_progress=False)
    out=correfitpool(df,bootstrap=3,bootstrap_method=method,random_state=12,**kw)
    rng=np.random.default_rng(12)
    if method=='pair':
        ds=[];aa=[];bb=[]
        for x,y in fs:
            d,a,b=_build_correlation_pair_arrays(y,x,'cartesian',12.,2.); good=np.isfinite(a)&np.isfinite(b)
            ds.append(d[good]);aa.append(a[good]);bb.append(b[good])
        d,a,b=map(np.concatenate,[ds,aa,bb])
    for sample in out[3]['bootstrap']['rho_samples']:
        if method=='pair':
            p=rng.integers(len(d),size=len(d));ref=ref_bins(d[p],a[p],b[p],kind)[1]
        else:
            chunks=[]
            for x,y in fs:
                p=rng.integers(len(y),size=len(y));chunks.append(pairs(x[p],y[p]))
            ref=ref_bins(*(np.concatenate(v) for v in zip(*chunks)),kind)[1]
        assert_allclose(sample,ref,atol=1e-12,equal_nan=True)

def test_symmetric_degenerate_and_legacy():
    assert np.isnan(pearsonr_symmetric([3,3,3],[3,3,3]))
    assert_allclose(pearsonr_symmetric([1,1,1],[2,2,2]),-1.)
    assert_allclose(pearsonr_uncen_symmetric([3,3,3],[3,3,3]),1.)
    assert np.isnan(pearsonr_uncen_symmetric([0,0,0],[0,0,0]))
    assert np.isnan(pearsonr_symmetric([1,2],[2,3]))
    x,y=field();d,a,b=pairs(x,y); h,c,r=_stream_correlation_matrix(y,x,'cartesian',12.,2.,'pearsonr',symmetric_auto=False)
    for k in range(6):
        good=(d>=2*k)&(d<2*k+2)&np.isfinite(a)&np.isfinite(b)
        if good.sum()>=3:assert_allclose(r[k,0,0],np.corrcoef(a[good],b[good])[0,1],atol=1e-12)
    with pytest.raises(ValueError,match='Unknown correlation_type'):
        crosscorrefit(y,y,x,'cartesian',12.,2.,'symmetric pearsonr','exponential')

# Independent direct linear systems for all Markov closures and all variants.
X=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
S=np.array([[.3,.1],[.9,.2],[.2,.8],[1.2,1.1]])
T=np.array([[.15,.31],[.81,.63],[.51,.91]])
Z=np.array([1.,2.,-.4,.6]);Y=np.array([.6,-.1,1.,.2]);Y0=np.array([.3,-.1,.5])

def kern(a,b,r):return np.exp(-3*cdist(a,b)/r)
def model(r):return dict(model_family='correlation',model_type='exponential',params=dict(r=r,alpha=1.))

@pytest.mark.parametrize('markov',['mm1','mm2'])
@pytest.mark.parametrize('ordinary,intrinsic',list(itertools.product([False,True],repeat=2)))
@pytest.mark.parametrize('local',[False,True])
def test_markov_cokriging_independent(markov,ordinary,intrinsic,local):
    rho=-.47; ez=np.array([.01,.04,.09,.02]);ey=np.array([.08,.02,.05,.03]);e0=np.array([.07,.02,.1])
    zz=lambda a,b: kern(a,b,2.) if markov=='mm1' else rho*rho*kern(a,b,3.)+(1-rho*rho)*kern(a,b,.8)
    yy=lambda a,b:kern(a,b,2. if markov=='mm1' else 3.)
    zy=lambda a,b:rho*yy(a,b)
    opts=dict(markov_model=markov,rho0=rho,standardize=False,show_progress=False,jitter=0.,
              primary_model=model(2.),secondary_model=model(3.),residual_model=model(.8),
              primary_error_var=ez,collocated_error_var=e0,return_weights=True,target_batch_size=2)
    if not ordinary:opts.update(mean_primary=0.,mean_secondary=0.)
    if local:opts['max_neighbors_primary']=2
    if intrinsic:
        opts['secondary_error_var']=ey
        if local:opts['max_neighbors_secondary']=2
        f=ordinary_intrinsic_collocated_cokriging if ordinary else intrinsic_collocated_cokriging
        out=f(Z,X,Y,S,Y0,T,**opts)
    else:
        f=ordinary_collocated_cokriging if ordinary else simple_collocated_cokriging
        out=f(Z,X,Y0,T,**opts)
    for j,t in enumerate(T):
        t=t[None,:]; iz=np.argsort(cdist(X,t).ravel())[:2] if local else np.arange(len(X));iy=np.argsort(cdist(S,t).ravel())[:2] if local else np.arange(len(S))
        if intrinsic:sec=np.vstack([S[iy],t]);obs=np.r_[Z[iz],Y[iy],Y0[j]];err=np.r_[ez[iz],ey[iy],e0[j]]
        else:sec=t;obs=np.r_[Z[iz],Y0[j]];err=np.r_[ez[iz],e0[j]]
        a=X[iz]; K=np.block([[zz(a,a),zy(a,sec)],[zy(a,sec).T,yy(sec,sec)]])+np.diag(err)
        c=np.r_[zz(a,t).ravel(),zy(t,sec).ravel()]
        if ordinary:
            v=np.ones((len(K),1));wmu=np.linalg.solve(np.block([[K,v],[v.T,np.zeros((1,1))]]),np.r_[c,1.]);w,mu=wmu[:-1],wmu[-1];assert_allclose(w.sum(),1.)
        else:w=np.linalg.solve(K,c);mu=0.
        assert_allclose(out[0][j],w@obs,atol=1e-10);assert_allclose(out[1][j],1-w@c-mu,atol=1e-10)

@pytest.mark.parametrize('method',['ml','reml','composite'])
def test_multivariate_likelihood_independent_objective(method):
    rng=np.random.default_rng(18);coords=[rng.uniform(0,2,(8,2)),rng.uniform(0,2,(7,2)),rng.uniform(0,2,(6,2))]
    vals=[rng.normal(size=len(x)) for x in coords];errs=[np.linspace(.02,.1,len(x)) for x in coords]
    fs=[dict(coords=x,values=y,observation_error_var=e) for x,y,e in zip(coords,vals,errs)]
    B=np.array([[1.,.25,-.1],[.25,.8,.1],[-.1,.1,1.2]])
    ps=dict(spatial_dim=2,r_major=1.5,r_minor=1.5,azimuth=0.,c0=1.,b=0.)
    spec=[dict(model_type='exponential',params=ps,B=B,fit=['r_major'],bounds={'r_major':(1.5,3.)}),dict(model_type='nugget',B=.1*np.eye(3))]
    x=np.vstack(coords);y=np.concatenate(vals);labels=np.repeat(np.arange(3),[len(q) for q in vals]);F=np.eye(3)[labels]
    edges=np.array(list(itertools.combinations(range(len(y)),2)))
    options=dict(pairs=edges) if method=='composite' else {}
    fitted,diag=fit_lmc_likelihood(fs,structures=spec,method=method,n_starts=1,maxiter=50,**options)
    pp=fitted[0]['params'];d=x[:,None,:]-x[None,:,:];q=np.sqrt((d[:,:,0]/pp['r_minor'])**2+(d[:,:,1]/pp['r_major'])**2)
    K=fitted[0]['B'][labels[:,None],labels[None,:]]*np.exp(-3*q)+np.diag(np.concatenate(errs)+fitted[1]['B'][labels,labels])
    if method=='composite':
        weights=diag['pair_type_weights'];counts=diag['pair_type_counts'];H=np.zeros((3,3));v=np.zeros(3);terms=[]
        for i,j in diag['pair_selection']:
            ix=[i,j]; key=tuple(sorted([labels[i],labels[j]])); w=weights[key]/counts[key];V=K[np.ix_(ix,ix)]; A=F[ix];b=y[ix];H+=w*A.T@np.linalg.solve(V,A);v+=w*A.T@np.linalg.solve(V,b);terms.append((w,V,A,b))
        beta=np.linalg.solve(H,v);nll=0.
        for w,V,A,b in terms:
            z=b-A@beta;nll+=.5*w*(np.linalg.slogdet(V)[1]+z@np.linalg.solve(V,z)+2*np.log(2*np.pi))
    else:
        H=F.T@np.linalg.solve(K,F);beta=np.linalg.solve(H,F.T@np.linalg.solve(K,y));r=y-F@beta;nll=.5*(np.linalg.slogdet(K)[1]+r@np.linalg.solve(K,r)+len(y)*np.log(2*np.pi))
        if method=='reml':nll+=.5*(np.linalg.slogdet(H)[1]-3*np.log(2*np.pi))
    assert_allclose(diag['mean_coefficients'],beta,atol=1e-9);assert_allclose(diag['nll'],nll,atol=1e-9)


def test_nested_3d_covariance_independent():
    rng=np.random.default_rng(16);x=rng.normal(size=(15,3));delta=x[:,None,:]-x[None,:,:]
    p1=dict(spatial_dim=3,r_major=4.,r_intermediate=2.,r_tertiary=1.,azimuth=0.,dip=0.,roll=0.,c0=.8,b=.1)
    p2=dict(spatial_dim=3,r_major=3.,r_intermediate=1.5,r_tertiary=.7,azimuth=90.,dip=0.,roll=0.,c0=.4,b=.03)
    params=dict(spatial_dim=3,b=.02,structures=[dict(model_type='exponential',params=p1),dict(model_type='gaussian',params=p2)])
    a=np.linalg.norm(delta/np.array([2.,4.,1.]),axis=-1);b=np.linalg.norm(delta/np.array([3.,1.5,.7]),axis=-1)
    K=.8*np.exp(-3*a)+.4*np.exp(-4*b*b)+.15*np.eye(len(x))
    C=nested_covariance(delta,params,same_observation=np.eye(len(x),dtype=bool));assert_allclose(C,K,atol=1e-12);assert np.linalg.eigvalsh(C).min()>0

@pytest.mark.parametrize('ordinary',[False,True])
def test_sgs_conditional_moments(ordinary):
    from VarioCorreKrigE.cmvns import cmvns
    opts=dict(model_family='variogram',model_type='exponential',params=dict(r=2.,c0=1.,b=.1),distance_type='cartesian',obs_error_var=.05,jitter=0.)
    ref=cmvns(Z,X,T,mean_constraints='ordinary' if ordinary else 'known',mean=0.,return_cov=True,random_state=4,**opts)
    f=sgs_ordinary_kriging if ordinary else sgs_simple_kriging
    s,_=f(Z,X,T,n_realizations=2200,random_state=13,transform='none',progress=False,**opts)
    assert_allclose(s.mean(axis=0),ref['mean'],atol=.065);assert_allclose(np.cov(s,rowvar=False),ref['covariance'],atol=.065)


def test_categorical_lmc_fit_and_prediction():
    rng=np.random.default_rng(71);x=rng.uniform(0,10,(65,2));y=np.digitize(x[:,0]+rng.normal(size=len(x)),[3,6]);p=np.bincount(y,minlength=3)/len(y)
    a=dict(spatial_dim=2,r_major=4.,r_minor=2.,azimuth=0.,c0=1.,b=0.);b=dict(a,r_major=9.,r_minor=6.,azimuth=90.)
    spec=[dict(model_type='exponential',params=a),dict(model_type='gaussian',params=b)]
    fitted,d=fit_indicator_lmc(y,x,categories=[0,1,2],proportions=p,structures=spec,max_distance=10.,bin_size=2.,min_pairs=4,n_starts=1,max_nfev=60)
    B=[s['B'] for s in fitted];assert_allclose(sum(B),np.diag(p)-np.outer(p,p),atol=1e-10)
    for Q in B:assert_allclose(Q@np.ones(3),0.,atol=1e-10);assert np.linalg.eigvalsh(Q).min()>=-1e-10
    t=np.vstack([x[:3],rng.uniform(0,10,(5,2))]);pr,info=indicator_kriging(y,x,t,lmc_structures=fitted,categories=[0,1,2],proportions=p,return_diagnostics=True)
    assert_allclose(pr.sum(axis=1),1.);assert_allclose(pr[:3],np.eye(3)[y[:3]]);assert np.all((pr>=0)&(pr<=1));assert info['contrast_dimension']==2
    sim=sequential_indicator_simulation(y,x,t,lmc_structures=fitted,categories=[0,1,2],proportions=p,n_realizations=3,random_state=9)
    assert np.isin(sim,[0,1,2]).all()

@pytest.mark.parametrize('kind', TYPES)
def test_symmetric_3d_direction_and_angular(kind):
    rng = np.random.default_rng(61)
    x = rng.uniform(0, 7, (80, 3))
    y = rng.normal(size=len(x))
    i, j = np.triu_indices(len(x), 1)
    delta = x[j] - x[i]
    d = np.linalg.norm(delta, axis=1)
    az, dip, tol = np.deg2rad([40., 25., 35.])
    axis = np.array([np.sin(az)*np.cos(dip), np.cos(az)*np.cos(dip), np.sin(dip)])
    keep = np.abs(delta @ axis) >= d*np.cos(tol)
    expected = ref_bins(d[keep], y[i[keep]], y[j[keep]], kind)
    angles = rng.uniform(-360., 720., len(x))
    a = np.mod(angles, 360.)
    dist = np.abs(a[i] - a[j]); dist = np.minimum(dist, 360.-dist)
    angular = ref_bins(dist, y[i], y[j], kind, maximum=180., width=30.)
    for p in [np.arange(len(y)), rng.permutation(len(y))]:
        summary, counts, rho, _ = correfitdirect(
            values=y[p], coordinates=x[p], distance_type='euclidean',
            max_distance=12., bin_size=2., correlation_type=kind,
            model_type=None, azimuth=40., dip=25., tolerance=35.)
        label = summary.iloc[0]['direction']
        assert_array_equal(counts[label], expected[0])
        assert_allclose(rho[label], expected[1], atol=1e-12, equal_nan=True)
        _, count, rho = _stream_correlation_matrix(y[p], angles[p, None], 'angular', 180., 30., kind)
        assert_array_equal(count[:, 0, 0], angular[0])
        assert_allclose(rho[:, 0, 0], angular[1], atol=1e-12, equal_nan=True)


def test_symmetric_indicator():
    from VarioCorreKrigE.correfit import indicator_correfit
    x, y = field()
    p = np.random.default_rng(8).permutation(len(y))
    kw = dict(threshold=1., distance_type='cartesian', max_distance=12., bin_size=2.,
              correlation_type='pearsonr', model_type='exponential')
    f = indicator_correfit(y, x, **kw)
    g = indicator_correfit(y[p], x[p], **kw)
    assert_allclose(f[2], g[2], atol=1e-12)
    z = np.where(np.isfinite(y), (y <= 1.).astype(float), np.nan)
    assert_allclose(full_fit(f)[1], ref_bins(*pairs(x,z), TYPES[0])[1], atol=1e-12, equal_nan=True)
