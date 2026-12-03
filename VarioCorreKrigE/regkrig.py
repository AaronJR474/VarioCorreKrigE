"""Regression kriging using scikit-learn and the existing SK/OK engines."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from .skrig import simple_kriging
from .okrig import ordinary_kriging


def fit_spatial_model(values, coords, *, model_family, model_type, distance_type,
                      fit_options):
    """Fit a residual/response model using the existing empirical or ML API.

    Returns (params, sigma2). A correlation fit estimates shape, not scale;
    its total variance defaults to the sample variance (ddof=1). Override
    sigma2 explicitly at the caller for a known residual variance.
    """
    z=np.asarray(values,float)
    opts=dict(fit_options or {})
    if 'max_distance' not in opts or 'bin_size' not in opts:
        raise ValueError('Automatic fitting requires fit_options with max_distance and bin_size.')
    if set(opts) & {'values','coordinates','model_type','distance_type'}:
        raise ValueError('Specify coordinates, distance_type and model_type outside fit_options.')
    opts.setdefault('plot',False)
    if model_family=='variogram':
        from .variofit import variofit
        opts.setdefault('estimator_type','Matheron')
        fit=variofit(z,coords,distance_type=distance_type,model_type=model_type,**opts)
        return fit[3],None
    if model_family=='correlation':
        from .correfit import correfit
        opts.setdefault('correlation_type','pearsonr')
        fit=correfit(z,coords,distance_type=distance_type,model_type=model_type,**opts)
        # Likelihood fits may already estimate a dimensional sigma2; preserve it.
        p=fit[3]
        if str(opts.get('fit_method')).lower() in ('ml','reml','composite'):
            return p,None
        v=float(np.var(z,ddof=1))
        if not np.isfinite(v) or v<=0: raise ValueError('Cannot infer variance from constant residuals.')
        return p,v
    raise ValueError("model_family must be 'variogram' or 'correlation'.")


def regression_kriging(values, coords, targets, *, predictors, target_predictors,
                       estimator=None, prefit=False, residual_method='sk',
                       residual_correction=True, model_family='variogram',
                       model_type='exponential', params=None, theta=None, sigma2=None,
                       distance_type='euclidean', fit_options=None,
                       return_details=False, **kriging_options):
    """Fit a regression trend, model its residuals, and krige the correction.

    ``estimator`` is a scikit-learn compatible regressor or Pipeline. The
    supplied estimator is cloned before fitting unless prefit=True. Provide
    params/theta for a fixed residual model, or fit_options for automatic
    variogram/correlogram fitting. All spatial covariance, neighbourhood and
    observation-error options are delegated to the existing SK/OK solvers.
    The regression trend is treated as fixed; returned variance excludes
    regression/model-parameter uncertainty. Training residuals may be overly
    optimistic for a flexible regressor; use externally calibrated covariance
    parameters or fold-wise validation to assess predictive calibration.
    With known nonzero measurement errors, automatic residual fitting requires
    ML/REML/composite likelihood and obs_error_var, or a specified latent
    covariance. This avoids counting measurement variance in both the fitted
    empirical residual covariance and the observation model.

    Returns (prediction, variance); return_details=True appends a dictionary
    with fitted estimator, residuals, regression trend, spatial correction,
    and fitted model. If residual_correction=False, variance is NaN (unknown),
    not zero. No automatic nonlinear transformation of response or errors.
    """
    z=np.asarray(values,float)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all() or len(coords)!=len(z):
        raise ValueError('Provide one finite response per observation coordinate.')
    if len(predictors)!=len(z) or len(target_predictors)!=len(targets):
        raise ValueError('Predictor rows must match observation and target coordinates.')
    if residual_method not in ('sk','ok'): raise ValueError('residual_method must be sk or ok.')
    if set(kriging_options) & {'mean','mean_obs','mean_targets','return_weights'}:
        raise ValueError('Regression kriging manages the residual mean and weights internally.')
    if prefit:
        if estimator is None: raise ValueError('prefit=True requires a fitted estimator.')
        fitted=estimator
    else:
        fitted=clone(LinearRegression() if estimator is None else estimator)
        fitted.fit(predictors,z)
    train_mean=np.asarray(fitted.predict(predictors),float)
    target_mean=np.asarray(fitted.predict(target_predictors),float)
    if train_mean.shape!=z.shape or target_mean.shape!=(len(targets),) or not np.isfinite(train_mean).all() or not np.isfinite(target_mean).all():
        raise ValueError('Regression estimator must return finite single-response predictions.')
    residual=z-train_mean
    if residual_correction:
        if params is None and theta is None:
            if np.ptp(residual)<=np.finfo(float).eps*max(1.,np.max(np.abs(z)))*16:
                raise ValueError('Regression residuals are constant; supply a justified residual model or disable correction.')
            fit_kw=dict(fit_options or {})
            fit_method=str(fit_kw.get('fit_method')).lower()
            if kriging_options.get('obs_error_cov') is not None:
                raise ValueError('Automatic residual fitting does not support a full correlated observation-error covariance; supply a fixed latent-process model.')
            error=kriging_options.get('obs_error_var')
            if fit_method not in ('ml','reml','composite') and error is not None and np.any(np.asarray(error)!=0):
                raise ValueError('Empirical residual fitting includes measurement error in the fitted covariance. Use ML/REML/composite with obs_error_var or supply a fixed latent-process model.')
            if fit_method in ('ml','reml','composite'):
                lo=dict(fit_kw.get('likelihood_options') or {})
                if 'observation_error_var' in lo:
                    raise ValueError('Specify observation error using obs_error_var so fitting and prediction use the same variances.')
                if error is not None:
                    lo['observation_error_var']=error
                if residual_method=='sk' and fit_method!='reml': lo.setdefault('mean_coefficients',[0.])
                fit_kw['likelihood_options']=lo
            params, inferred=fit_spatial_model(residual,coords,model_family=model_family,
                                      model_type=model_type,distance_type=distance_type,fit_options=fit_kw)
            if sigma2 is None: sigma2=inferred
        elif fit_options is not None:
            raise ValueError('Provide a fixed residual model or fit_options, not both.')
        kw=dict(model_family=model_family,model_type=model_type,params=params,theta=theta,
                sigma2=sigma2,distance_type=distance_type,**kriging_options)
        if residual_method=='sk':
            correction,var=simple_kriging(residual,coords,targets,mean=0.,**kw)
        else:
            correction,var=ordinary_kriging(residual,coords,targets,**kw)
    else:
        correction=np.zeros(len(targets)); var=np.full(len(targets),np.nan)
    prediction=target_mean+correction
    details=dict(estimator=fitted, residuals=residual, observation_trend=train_mean,
                 regression_prediction=target_mean, spatial_correction=correction,
                 params=params, theta=theta, sigma2=sigma2, model_family=model_family,
                 model_type=model_type, variance_conditional_on_trend=True)
    return (prediction,var,details) if return_details else (prediction,var)
