import numpy as np
import pytest
from VarioCorreKrigE.validation import loo_from_covariance
from VarioCorreKrigE.krig_utils import build_covariance_nn_nt, build_covariance_custom_correlation
from VarioCorreKrigE.skrig import simple_kriging
from VarioCorreKrigE.okrig import ordinary_kriging, ordinary_kriging_custom_corr
from scipy.spatial.distance import cdist

@pytest.mark.parametrize('kind',['sk','ok'])
def test_covariance_loo_jitter_and_nugget(kind):
    X=np.array([[0.,0.],[1.,0.],[2.,1.],[4.,1.],[3.,4.]])
    z=np.array([.2,.5,-.3,.8,1.]);kw=dict(model_family='variogram',model_type='exponential',params=dict(r=4.,c0=.8,b=.2),jitter=1e-10)
    K,_,v=build_covariance_nn_nt(X,X[:1],**kw)
    p,var=loo_from_covariance(z,K,design=np.ones((len(z),1)) if kind=='ok' else None,target_variance=v)
    for i in range(len(z)):
        keep=np.arange(len(z))!=i
        e,w=(ordinary_kriging if kind=='ok' else simple_kriging)(z[keep],X[keep],X[i:i+1],**kw,**({'mean':0.} if kind=='sk' else {}))
        np.testing.assert_allclose([p[i],var[i]],[e[0],w[0]],atol=1e-9)


def test_custom_correlation_loo_fold_scale():
    X=np.arange(5.)[:,None];D=cdist(X,X);z=np.array([.2,.5,-.3,.8,1.])
    def kernel(nn,nt,theta):
        r,b=theta
        return (np.exp(-nn['E']/r)+b*np.eye(len(nn['E'])))/(1+b),np.exp(-nt['E']/r)/(1+b)
    K,_,_=build_covariance_custom_correlation({'E':D},{'E':D[:,:1]},kernel,(2.,.3),sigma2=1.)
    p,var=loo_from_covariance(z,K,design=np.ones((len(z),1)),target_variance=1.)
    for i in range(len(z)):
        keep=np.arange(len(z))!=i;scale=np.var(z[keep]);e,w=ordinary_kriging_custom_corr(z[keep],{'E':D[np.ix_(keep,keep)]},{'E':D[keep,i:i+1]},kernel,(2.,.3),sigma2=scale)
        np.testing.assert_allclose([p[i],var[i]*scale],[e[0],w[0]],atol=1e-9)


def test_automatic_regression_error_must_match_fit_and_prediction():
    from VarioCorreKrigE.regkrig import regression_kriging
    from VarioCorreKrigE.validation import kriging_cv
    rng=np.random.default_rng(11); X=rng.uniform(0,10,(24,2)); z=.3*X[:,0]+rng.normal(size=len(X))
    opts=dict(max_distance=10.,bin_size=2.)
    with pytest.raises(ValueError,match='Empirical residual fitting'):
        regression_kriging(z,X,X[:2],predictors=X[:,:1],target_predictors=X[:2,:1],fit_options=opts,obs_error_var=.1)
    with pytest.raises(ValueError,match='Specify observation error using obs_error_var'):
        regression_kriging(z,X,X[:2],predictors=X[:,:1],target_predictors=X[:2,:1],fit_options=dict(opts,fit_method='ml',likelihood_options={'observation_error_var':.1}))
    with pytest.raises(ValueError,match='Empirical refitting'):
        kriging_cv(z,X,method='ok',cv='kfold',n_splits=3,refit=True,fit_options=opts,obs_error_var=.1)
