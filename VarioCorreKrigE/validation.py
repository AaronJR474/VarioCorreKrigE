"""Spatial prediction validation with explicit fold and uncertainty semantics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr
from scipy.stats import norm
from sklearn.model_selection import LeaveOneOut, KFold, LeaveOneGroupOut, GroupKFold
from .krig_utils import (build_covariance_nn_nt, _gaussian_error_covariance,
    _observation_error_variances, _support_coordinates, pairwise_distances,
    _checked_prediction_variance)
from .rmvns import _as_offset
from .ukrig import _design_matrices
from .regkrig import fit_spatial_model, regression_kriging


def spatial_cv_splits(coords, *, cv='loo', n_splits=5, groups=None,
                      block_size=None, block_coordinates=None, buffer=0.,
                      distance_type='euclidean', projection='WGS84',
                      shuffle=False, random_state=None):
    """Yield (training, test) positional indices for spatial CV.

    cv: loo, kfold, group (leave-one-group-out), groupkfold, block, or an
    iterable of explicit splits. Block sizes use Cartesian coordinates or
    explicitly supplied projected block_coordinates. The buffer uses the
    selected distance metric (km for geographic; degrees for angular).
    Observations in the buffer are removed from training, not moved to test.
    """
    X=_support_coordinates(coords,'coords'); n=len(X)
    if n<2: raise ValueError('Cross-validation requires at least two observations.')
    if not np.isfinite(buffer) or buffer<0: raise ValueError('buffer must be nonnegative.')
    if isinstance(cv,str):
        cv=cv.lower()
        if cv=='loo': splits=LeaveOneOut().split(X)
        elif cv=='kfold':
            splits=KFold(n_splits=n_splits,shuffle=shuffle,random_state=random_state if shuffle else None).split(X)
        elif cv in ('group','groupkfold','block'):
            if cv=='block':
                if block_size is None: raise ValueError('Block CV requires block_size.')
                if block_coordinates is None and distance_type not in ('euclidean','cartesian'):
                    raise ValueError('For non-Cartesian data, supply projected block_coordinates.')
                B=X if block_coordinates is None else _support_coordinates(block_coordinates,'block_coordinates')
                if len(B)!=n: raise ValueError('block_coordinates must match observations.')
                size=np.broadcast_to(np.asarray(block_size,float),(B.shape[1],))
                if not np.isfinite(size).all() or np.any(size<=0): raise ValueError('block_size must be positive.')
                _,g=np.unique(np.floor((B-B.min(axis=0))/size),axis=0,return_inverse=True)
            else:
                if groups is None: raise ValueError('Grouped validation requires groups.')
                g=np.asarray(groups)
                if g.shape!=(n,) or pd.isna(g).any(): raise ValueError('groups must contain one nonmissing ID per observation.')
            splits=(LeaveOneGroupOut() if cv=='group' else GroupKFold(n_splits=n_splits)).split(X,groups=g)
        else: raise ValueError('Unknown cv strategy; use loo, kfold, group, groupkfold, block or explicit splits.')
    else: splits=iter(cv)
    for train,test in splits:
        train,test=np.asarray(train),np.asarray(test)
        if (train.ndim!=1 or test.ndim!=1 or not np.issubdtype(train.dtype,np.integer)
            or not np.issubdtype(test.dtype,np.integer) or not len(train) or not len(test)
            or np.any(train<0) or np.any(train>=n) or np.any(test<0) or np.any(test>=n)
            or len(np.unique(train))!=len(train) or len(np.unique(test))!=len(test)
            or np.intersect1d(train,test).size):
            raise ValueError('Each split needs disjoint, unique, nonempty valid integer indices.')
        if buffer>0:
            _,D=pairwise_distances(X[test],X[train],distance_type=distance_type,projection=projection)
            train=train[np.min(D,axis=0)>buffer]
            if not len(train): raise ValueError('Spatial buffer removed all training observations in a fold.')
        yield train,test


def _take(a, indices):
    if hasattr(a,'iloc'): return a.iloc[indices]
    return np.asarray(a)[indices]


def _slice_vector(a, ids, n, name):
    if a is None or np.asarray(a).ndim==0: return a
    v=np.asarray(a)
    if v.shape!=(n,): raise ValueError(f'{name} must be scalar or one value per observation.')
    return v[ids]


def loo_from_covariance(values, covariance, *, mean=0., design=None,
                        target_variance=None):
    """Exact global leave-one-out Gaussian prediction from one covariance.

    ``covariance`` is the full observation covariance K (including any
    observation error or numerical jitter). A held-out target must have the
    same covariance with all remaining observations as the corresponding
    off-diagonal column of K. For independent target errors/nugget conventions
    with a different marginal variance, supply ``target_variance`` (scalar or
    n-vector); otherwise its marginal variance is diag(K). This identity is
    not valid for smooth/identity targets whose cross-covariances differ.
    ``mean`` is a specified offset; ``design`` contains unknown mean basis
    functions evaluated at all locations (None: SK; ones: OK; general: UK).
    The covariance, mean and design are fixed across folds. Returns one
    prediction and variance per observation without refitting the model.
    """
    z=np.asarray(values,float); K=np.asarray(covariance,float)
    if z.ndim!=1 or len(z)<2 or K.shape!=(len(z),len(z)) or not np.isfinite(z).all() or not np.isfinite(K).all():
        raise ValueError('Expected finite values and a matching square covariance.')
    if not np.allclose(K,K.T,rtol=1e-12,atol=1e-12*max(np.max(abs(K)),np.finfo(float).tiny)):
        raise ValueError('Covariance must be symmetric.')
    Q=cho_solve(cho_factor(K,lower=True),np.eye(len(z)))
    if design is not None:
        F=np.asarray(design,float)
        if F.ndim!=2 or F.shape[0]!=len(z) or not F.shape[1] or not np.isfinite(F).all():
            raise ValueError('Design must be a finite (n,p) matrix.')
        QF=Q@F; H=F.T@QF
        if np.linalg.matrix_rank(H)<len(H): raise ValueError('Drift is not identifiable.')
        P=Q-QF@np.linalg.solve(H,QF.T)
    else: P=Q
    diag=np.diag(P)
    if np.any(diag<=np.finfo(float).eps*max(np.max(np.diag(Q)),np.finfo(float).tiny)*100):
        raise ValueError('LOO drift or covariance system is not identifiable in at least one fold.')
    centered=z-_as_offset(mean,len(z),name='mean')
    var=1./diag
    if target_variance is not None:
        v=_as_offset(target_variance,len(z),name='target_variance')
        if np.any(v<0): raise ValueError('Target variance must be nonnegative.')
        var=_checked_prediction_variance(var+v-np.diag(K),v)
    return z-(P@centered)/diag,var


def _fast_loo(z,X,method,kw):
    """Observed-process LOO with one factorization, including unknown drift."""
    n=len(z)
    model={k:kw[k] for k in ('model_family','model_type','params','theta','sigma2','distance_type','projection') if k in kw}
    K,_,_=build_covariance_nn_nt(X,X[:1],jitter=0.,**model)
    K+=_gaussian_error_covariance(kw.get('obs_error_var'),n,error_cov=kw.get('obs_error_cov'))
    F=None; mu=0.
    if method in ('ok','uk'):
        drift=kw.get('drift','constant') if method=='uk' else 'constant'
        F,_=_design_matrices(X,X,drift,kw.get('drift_obs'),kw.get('drift_obs'),kw.get('add_intercept',True))
    else:
        mu=kw.get('mean',0.) if method=='sk' else kw.get('mean_obs')
    return loo_from_covariance(z,K,mean=mu,design=F)


def prediction_metrics(observed,predicted,variance=None,*,intervals=(.68,.90,.95)):
    """Deterministic and marginal Gaussian predictive metrics (residual=y-pred).

    LPPD is the sum of pointwise Gaussian log densities, not a joint density.
    Gaussian density and standardized residuals require strictly positive
    variance. CRPS also includes deterministic (zero variance) predictions.
    """
    y,p=np.asarray(observed,float),np.asarray(predicted,float)
    if y.shape!=p.shape or y.ndim!=1 or not np.isfinite(y).all() or not np.isfinite(p).all() or not len(y):
        raise ValueError('Metrics require finite matching nonempty response vectors.')
    e=y-p; denom=np.sum((y-y.mean())**2)
    out=dict(n=len(y),bias=float(e.mean()),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e))),
             median_absolute_error=float(np.median(abs(e))),r2=float(1-(e@e)/denom) if denom>0 else np.nan,
             pearson=float(np.corrcoef(y,p)[0,1]) if len(y)>1 and np.ptp(y)>0 and np.ptp(p)>0 else np.nan)
    if variance is None: return out
    v=np.asarray(variance,float)
    if v.shape!=y.shape or np.any(v<0) or np.isinf(v).any(): raise ValueError('Variance must be nonnegative or NaN.')
    valid=np.isfinite(v); positive=valid&(v>0)
    sd=np.sqrt(v[positive]); q=e[positive]/sd
    logp=-.5*(np.log(2*np.pi*v[positive])+q*q)
    out.update(n_variance=int(valid.sum()),n_density=int(positive.sum()),
               mean_standardized_residual=float(q.mean()) if len(q) else np.nan,
               std_standardized_residual=float(q.std(ddof=1)) if len(q)>1 else np.nan,
               rms_standardized_error=float(np.sqrt(np.mean(q*q))) if len(q) else np.nan,
               lppd=float(logp.sum()) if len(q) else np.nan,mean_log_density=float(logp.mean()) if len(q) else np.nan,
               mean_predictive_sd=float(np.sqrt(v[valid]).mean()) if valid.any() else np.nan)
    crps=np.empty(valid.sum()); vp=v[valid]; ep=e[valid]; pos=vp>0
    crps[~pos]=abs(ep[~pos]); a=ep[pos]/np.sqrt(vp[pos]);
    crps[pos]=np.sqrt(vp[pos])*(a*(2*ndtr(a)-1)+2*norm.pdf(a)-1/np.sqrt(np.pi))
    out['crps']=float(crps.mean()) if len(crps) else np.nan
    for level in intervals:
        if not 0<level<1: raise ValueError('Interval probabilities must be in (0,1).')
        out[f'coverage_{100*level:g}']=float(np.mean(abs(ep)<=norm.ppf((1+level)/2)*np.sqrt(vp))) if len(vp) else np.nan
    return out


def categorical_metrics(observed, probabilities, categories):
    """Multiclass Brier score (sum over categories), log loss and accuracy."""
    y=np.asarray(observed); c=np.asarray(categories); p=np.asarray(probabilities,float)
    if (c.ndim!=1 or len(c)<2 or len(np.unique(c))!=len(c) or p.shape!=(len(y),len(c))
        or not len(y) or not np.isin(y,c).all() or not np.isfinite(p).all()
        or np.any(p<0) or not np.allclose(p.sum(axis=1),1.,atol=1e-8)):
        raise ValueError('Invalid categorical probabilities or labels.')
    truth=y[:,None]==c[None,:]
    with np.errstate(divide='ignore'):
        logloss=-np.log(p[truth]).mean()  # zero probability on realized category has infinite loss
    return dict(n=len(y),accuracy=float(np.mean(c[np.argmax(p,axis=1)]==y)),
                brier=float(np.mean(np.sum((p-truth)**2,axis=1))),log_loss=float(logloss))


def kriging_cv(values, coords, *, method='ok', cv='loo', n_splits=5,
               groups=None, block_size=None, block_coordinates=None, buffer=0.,
               shuffle=False, random_state=None, model_family='variogram',
               model_type='exponential', params=None, theta=None, sigma2=None,
               distance_type='euclidean', projection='WGS84', fit_options=None,
               refit=False, fast=True, prediction_target='observation',
               predictors=None, estimator=None, categories=None,
               intervals=(.68,.90,.95), **kriging_options):
    """Cross-validate the existing prediction workflow and report calibration.

    Native methods: 'sk', 'ok', 'uk', 'lvm', 'regression', 'ik'. For more
    specialized methods (CCK, EBK, LMC, custom kernels, transformations), pass
    a callable method(train_indices, test_indices) returning (mean, variance)
    or a probability matrix for categorical predictions; the callable manages
    its own fold-specific fitting, auxiliary information and measurement model.

    Fixed-model validation requires params/theta (except IK/callables); refit
    uses fit_options within each training fold. Regression is cloned/refitted
    within each fold unless prefit=True was explicitly supplied. A covariance
    estimated on all data is fixed-model validation, not an independent test
    of fitting. Native validation scores held-out observed values by default,
    including their measurement-error variance. For smooth latent validation,
    supply true smooth responses and prediction_target='smooth'. Correlated
    observation error is supported by exact global fast LOO; otherwise use a
    callable that handles training-to-test error covariance.

    Returns (results, summary), both DataFrames. Original input index is
    preserved in results; position and fold columns handle repeated test
    appearances. Summary contains pooled and per-fold metrics. No claim is
    made that a user-supplied callable is free of information leakage.
    """
    X=_support_coordinates(coords,'coords'); z=np.asarray(values)
    if z.shape!=(len(X),) or pd.isna(z).any(): raise ValueError('One nonmissing value per location required.')
    index=values.index if isinstance(values,pd.Series) else pd.RangeIndex(len(z))
    custom=callable(method); kind='custom' if custom else str(method).lower()
    if kind not in ('custom','sk','ok','uk','lvm','regression','ik'): raise ValueError('Unknown prediction method.')
    cat=kind=='ik' or categories is not None
    if cat:
        categories=np.unique(z) if categories is None else np.asarray(categories)
        if not np.isin(z,categories).all(): raise ValueError('All labels must belong to categories.')
    else:
        z=z.astype(float)
        if not np.isfinite(z).all(): raise ValueError('Responses must be finite.')
    if prediction_target not in ('observation','smooth','new'): raise ValueError('Unknown prediction_target.')
    if set(kriging_options)&{'target_type','same_observation_indices','future_error_var','return_weights','return_details','return_diagnostics'}:
        raise ValueError('CV manages target identity, errors and result options internally.')
    if cat and not (custom or kind=='ik'):
        raise ValueError('categories is only for indicator or categorical callable validation.')
    if not custom and kind!='ik':
        if refit and (params is not None or theta is not None): raise ValueError('Refitted CV requires fit_options, not fixed params/theta.')
        if not refit and params is None and theta is None and not (kind=='regression' and not kriging_options.get('residual_correction',True)):
            raise ValueError('Fixed-model CV requires params/theta; use refit=True for fold-specific fitting.')
        if not refit and fit_options is not None: raise ValueError('fit_options requires refit=True.')
    if kind=='ik' and refit: raise ValueError('For refitting indicator models use a fold callable.')
    if kind=='regression' and (predictors is None or len(predictors)!=len(z)):
        raise ValueError('Regression CV requires one predictor row per observation.')
    splits=list(spatial_cv_splits(X,cv=cv,n_splits=n_splits,groups=groups,block_size=block_size,
                   block_coordinates=block_coordinates,buffer=buffer,distance_type=distance_type,
                   projection=projection,shuffle=shuffle,random_state=random_state))
    if not splits: raise ValueError('No cross-validation splits supplied.')
    common=dict(model_family=model_family,model_type=model_type,params=params,theta=theta,sigma2=sigma2,
                distance_type=distance_type,projection=projection)
    opts=dict(kriging_options)
    if kind=='lvm':
        if 'mean_obs' not in opts: raise ValueError('LVM CV requires mean_obs evaluated at all locations.')
        if 'mean_targets' in opts: raise ValueError('For CV supply mean_obs only, evaluated at all locations.')
    if kind=='uk' and 'drift_targets' in opts: raise ValueError('For CV supply drift_obs only, evaluated at all locations.')
    if kind=='ik' and opts.get('honor_observations',False): raise ValueError('IK CV does not force hard reproduction of withheld observations.')
    if kind=='sk':
        opts.setdefault('mean',0.)
        if not isinstance(opts['mean'],str) and np.ndim(opts['mean'])!=0: raise ValueError('Use method=lvm for a mean vector.')
    if kind=='lvm' and 'mean' in opts: raise ValueError('LVM uses mean_obs rather than mean.')
    # No artificial jitter is added to held-out target variance. Users may
    # request training jitter explicitly; that disables the fast identity.
    if not custom and kind!='ik': opts.setdefault('jitter',0.)
    fast_keys={'mean','mean_obs','obs_error_var','obs_error_cov','jitter','max_neighbors','drift','drift_obs','add_intercept','chunk_cols','balltree_leaf_size'}
    do_fast=(fast and isinstance(cv,str) and cv=='loo' and buffer==0 and not refit
             and kind in ('sk','ok','uk','lvm') and prediction_target=='observation'
             and opts.get('max_neighbors') is None and opts.get('jitter',0.)==0
             and (kind!='sk' or not isinstance(opts.get('mean'),str))
             and not (set(opts)-fast_keys))
    if do_fast: full_pred,full_var=_fast_loo(z,X,kind,{**common,**opts})
    # Handle correlated errors only when predicting full observed-process LOO.
    if not custom and not do_fast and opts.get('obs_error_cov') is not None:
        E=np.asarray(opts['obs_error_cov'],float)
        if E.shape!=(len(z),len(z)) or not np.isfinite(E).all(): raise ValueError('Invalid obs_error_cov shape or entries.')
        if np.any(E!=np.diag(np.diag(E))): raise ValueError('Correlated observation errors require fast global LOO or a fold callable.')
        _gaussian_error_covariance(None,len(z),error_cov=E)
        opts['obs_error_var']=_observation_error_variances(opts.get('obs_error_var'),len(z))+np.diag(E)
        opts.pop('obs_error_cov')
    rows=[]; scores=[]
    for fold,(train,test) in enumerate(splits):
        if custom:
            out=method(train,test)
        elif do_fast:
            out=full_pred[test],full_var[test]
        elif kind=='ik':
            from .ikrig import indicator_kriging
            op=dict(opts)
            if 'local_proportions_obs' in op:
                if 'local_proportions_targets' in op: raise ValueError('For IK CV supply local_proportions_obs at all locations only.')
                all_p=np.asarray(op.pop('local_proportions_obs'))
                op['local_proportions_obs']=all_p[train];op['local_proportions_targets']=all_p[test]
            if 'weights' in op: op['weights']=_slice_vector(op['weights'],train,len(z),'weights')
            for key in ('soft_probabilities_obs','soft_error_var'):
                if key in op and op[key] is not None and np.ndim(op[key])>0:
                    op[key]=_take(op[key],train)
            op.setdefault('honor_observations',False)
            ik_method=op.pop('indicator_method','sk')
            out=indicator_kriging(z[train],X[train],X[test],method=ik_method,categories=categories,
                                  distance_type=distance_type,projection=projection,**op)
        else:
            op=dict(opts); model=dict(common)
            all_error=op.pop('obs_error_var',None)
            op['obs_error_var']=_slice_vector(all_error,train,len(z),'obs_error_var')
            if prediction_target=='observation':
                op['target_type']='future'
                op['future_error_var']=_slice_vector(all_error,test,len(z),'obs_error_var')
            else: op['target_type']=prediction_target
            if kind=='uk' and 'drift_obs' in op:
                a=op.pop('drift_obs'); op.update(drift_obs=_take(a,train),drift_targets=_take(a,test))
            if kind=='lvm':
                mu=op.pop('mean_obs'); op.update(mean='lvm',mean_obs=_take(mu,train),mean_targets=_take(mu,test))
            if refit and kind!='regression':
                # Estimate spatial dependence from the residual process for a
                # known trend, or fit a linear trend on training data only.
                yfit=z[train].copy(); fit_kw=dict(fit_options or {})
                likelihood=str(fit_kw.get('fit_method')).lower() in ('ml','reml','composite')
                if not likelihood and op['obs_error_var'] is not None and np.any(np.asarray(op['obs_error_var'])!=0):
                    raise ValueError('Empirical refitting includes measurement error. Use likelihood fitting with obs_error_var or a fixed latent-process model.')
                if likelihood:
                    lo=dict(fit_kw.get('likelihood_options') or {})
                    # Pair-graph, design, error or group arrays require a
                    # caller that explicitly constructs fold-specific inputs.
                    forbidden={'design_matrix','mean_coefficients','observation_error_var','pairs','pair_weights','anchor_indices','pair_group_labels','independent_groups'}
                    if set(lo)&forbidden: raise ValueError('Use a fold callable for custom likelihood data arrays.')
                    if op['obs_error_var'] is not None: lo['observation_error_var']=op['obs_error_var']
                    fit_kw['likelihood_options']=lo
                if kind=='lvm':
                    yfit-=np.asarray(op['mean_obs'],float)
                    if likelihood and str(fit_kw.get('fit_method')).lower()!='reml':
                        lo['mean_coefficients']=[0.]
                elif kind=='sk' and not isinstance(op.get('mean'),str):
                    yfit-=float(op['mean'])
                    if likelihood and str(fit_kw.get('fit_method')).lower()!='reml':
                        lo['mean_coefficients']=[0.]
                elif kind=='uk':
                    F,_=_design_matrices(X[train],X[test],op.get('drift','constant'),op.get('drift_obs'),op.get('drift_targets'),op.get('add_intercept',True))
                    if np.linalg.matrix_rank(F)<F.shape[1]: raise ValueError('Rank-deficient training drift.')
                    if likelihood:
                        lo['design_matrix']=F
                    else:
                        yfit-=F@np.linalg.lstsq(F,yfit,rcond=None)[0]
                model['params'],v=fit_spatial_model(yfit,X[train],model_family=model_family,
                    model_type=model_type,distance_type=distance_type,fit_options=fit_kw)
                if sigma2 is None: model['sigma2']=v
            if kind=='regression':
                if refit and fit_options and set((fit_options.get('likelihood_options') or {})) & {'design_matrix','mean_coefficients','observation_error_var','pairs','pair_weights','anchor_indices','pair_group_labels','independent_groups'}:
                    raise ValueError('Use a fold callable for custom likelihood data arrays.')
                out=regression_kriging(z[train],X[train],X[test],predictors=_take(predictors,train),
                    target_predictors=_take(predictors,test),estimator=estimator,fit_options=fit_options if refit else None,
                    **model,**op)
            elif kind in ('sk','lvm'):
                from .skrig import simple_kriging
                out=simple_kriging(z[train],X[train],X[test],**model,**op)
            elif kind=='ok':
                from .okrig import ordinary_kriging
                out=ordinary_kriging(z[train],X[train],X[test],**model,**op)
            else:
                from .ukrig import universal_kriging
                out=universal_kriging(z[train],X[train],X[test],**model,**op)
        base=dict(position=test,fold=fold,n_train=len(train),observed=z[test])
        if cat:
            probs=np.asarray(out,float)
            score=categorical_metrics(z[test],probs,categories)
            base['predicted']=categories[np.argmax(probs,axis=1)]
            for j in range(len(categories)): base[f'probability_{j}']=probs[:,j]
        else:
            pred,var=map(lambda a:np.asarray(a,float),out[:2])
            score=prediction_metrics(z[test],pred,var,intervals=intervals)
            e=z[test]-pred; q=np.full(len(test),np.nan); lp=q.copy(); good=np.isfinite(var)&(var>0)
            q[good]=e[good]/np.sqrt(var[good]); lp[good]=-.5*(np.log(2*np.pi*var[good])+q[good]**2)
            base.update(predicted=pred,variance=var,residual=e,standardized_residual=q,log_density=lp)
        rows.append(pd.DataFrame(base,index=index.take(test)))
        scores.append(dict(scope='fold',fold=fold,**score))
    result=pd.concat(rows).sort_values('position',kind='stable')
    if cat:
        result.attrs['categories']=list(categories)
        pooled=categorical_metrics(result.observed,result[[f'probability_{j}' for j in range(len(categories))]],categories)
    else: pooled=prediction_metrics(result.observed,result.predicted,result.variance,intervals=intervals)
    summary=pd.DataFrame([dict(scope='pooled',fold=-1,**pooled),*scores])
    summary.attrs.update(fast_loo=bool(do_fast),refit=bool(refit),prediction_target=prediction_target,
                         covariance_validation='callable-managed' if custom else ('refitted' if refit else 'fixed'))
    return result,summary
