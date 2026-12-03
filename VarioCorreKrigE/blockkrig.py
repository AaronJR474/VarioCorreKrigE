"""Kriging and Gaussian simulation of weighted spatial averages.

The covariance model always describes point support. No deconvolution or
inference of point covariance from block averages is performed here.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .krig_utils import (build_support_covariance_blocks, support_covariance,
    _support_coordinates, _support_weights, _checked_prediction_variance)
from .ukrig import _design_matrices, _uk_from_cov
from .rmvns import rmvns, _as_offset


def weighted_supports(blocks, weights=None, *, share_nodes=False):
    """Convert a list of discretized supports to (nodes, averaging matrix).

    Each block is an array of (n_nodes, spatial_dim) quadrature locations.
    Weights default to equal; otherwise supply one normalized vector per block.
    By default nodes in different blocks are separate process identities.
    With share_nodes=True, exactly coincident nodes are identified, so discrete
    nuggets are shared across supports. Smooth covariance is unaffected.
    """
    arrays = [_support_coordinates(b,'block') for b in blocks]
    if not arrays or any(a.shape[1]!=arrays[0].shape[1] for a in arrays):
        raise ValueError('Provide nonempty blocks of a common dimension.')
    wlist = [None]*len(arrays) if weights is None else list(weights)
    if len(wlist)!=len(arrays): raise ValueError('Provide weights for every block.')
    X = np.vstack(arrays)
    W = np.zeros((len(arrays),len(X)))
    pos=0
    for i,(a,w) in enumerate(zip(arrays,wlist)):
        w = np.full(len(a),1./len(a)) if w is None else np.asarray(w,float)
        if w.shape!=(len(a),): raise ValueError('One weight per block node required.')
        W[i,pos:pos+len(a)] = w
        pos += len(a)
    W = _support_weights(W,len(X),name='weights')
    if share_nodes:
        X, ids = np.unique(X,axis=0,return_inverse=True)
        merged=np.zeros((len(W),len(X)))
        for i,w in enumerate(W): np.add.at(merged[i],ids,w)
        W=merged
    return X,W


def _support_mean_design(X,T,A,W,method,mean,mean_obs,mean_targets,
                         drift,drift_obs,drift_targets,add_intercept):
    if (mean_obs is None)!=(mean_targets is None):
        raise ValueError('Supply both mean_obs and mean_targets (at nodes).')
    mu_o = A @ _as_offset(mean if mean_obs is None else mean_obs,len(X),name='mean_obs')
    mu_t = W @ _as_offset(mean if mean_targets is None else mean_targets,len(T),name='mean_targets')
    if method in ('sk','lvm'):
        if method=='lvm' and mean_obs is None: raise ValueError('LVM requires node means.')
        if drift!='constant' or drift_obs is not None or drift_targets is not None or not add_intercept:
            raise ValueError('Drift options require method=uk.')
        Fo,Ft = np.zeros((len(A),0)),np.zeros((len(W),0))
    elif method in ('ok','uk'):
        if method=='ok' and (drift!='constant' or drift_obs is not None or drift_targets is not None or not add_intercept):
            raise ValueError('Nonconstant drift requires method=uk.')
        f,g = _design_matrices(X,T,drift,drift_obs,drift_targets,add_intercept)
        Fo,Ft = A@f,W@g
    else: raise ValueError('method must be sk, lvm, ok or uk.')
    return mu_o,mu_t,Fo,Ft


def block_kriging(values, coords, targets, *, observation_weights=None,
                  target_weights=None, method='ok', mean=0., mean_obs=None,
                  mean_targets=None, drift='constant', drift_obs=None,
                  drift_targets=None, add_intercept=True, return_weights=False,
                  **covariance_options):
    """Predict weighted supports by SK/LVM/OK/UK, using point covariance.

    ``coords``, ``targets`` are node coordinates. ``observation_weights`` and
    ``target_weights`` are matrices with one row per averaged support, columns
    indexing nodes; None means each node is a separate point support. For
    ordinary point kriging with a nugget, specify target_type='new'; smooth
    continuous block averages (default) exclude the independent point nugget.
    ``values`` contains one observed value per observation weight row.
    Means and drift covariates are specified at nodes, then averaged exactly
    like the field. Observation and future error are specified per support.
    All other covariance keywords are from build_support_covariance_blocks.
    Global dense implementation; returns (prediction, variance[, weights]).
    """
    X,T = _support_coordinates(coords,'coords'),_support_coordinates(targets,'targets')
    A,W = _support_weights(observation_weights,len(X),name='observation_weights'),_support_weights(target_weights,len(T),name='target_weights')
    z=np.asarray(values,float)
    if z.shape!=(len(A),) or not np.isfinite(z).all(): raise ValueError('One finite value per observation support required.')
    mu_o,mu_t,Fo,Ft=_support_mean_design(X,T,A,W,method,mean,mean_obs,mean_targets,drift,drift_obs,drift_targets,add_intercept)
    if 'full_target_cov' in covariance_options: raise ValueError('Use block_cmvns for a full conditional covariance.')
    K,C,v=build_support_covariance_blocks(X,T,observation_weights=A,target_weights=W,**covariance_options)
    if Fo.shape[1]:
        p,var,weights=_uk_from_cov(z-mu_o,K,C,v,Fo,Ft,return_weights=return_weights)
    else:
        weights=cho_solve(cho_factor(K,lower=True),C).T
        p=weights@(z-mu_o)
        var=_checked_prediction_variance(v-np.einsum('ij,ji->i',weights,C),v)
    p += mu_t
    return (p,var,weights) if return_weights else (p,var)


def block_cmvns(values, coords, targets, *, observation_weights=None,
                target_weights=None, kriging_method='ok', mean=0., mean_obs=None,
                mean_targets=None, drift='constant', drift_obs=None,
                drift_targets=None, add_intercept=True, method='direct',
                n_realizations=1, batch_size=256, random_state=None, return_cov=False,
                **covariance_options):
    """Conditional Gaussian simulation on block supports (direct or CBK)."""
    from .cmvns import GaussianConditioner
    X,T = _support_coordinates(coords,'coords'),_support_coordinates(targets,'targets')
    A,W = _support_weights(observation_weights,len(X),name='observation_weights'),_support_weights(target_weights,len(T),name='target_weights')
    z=np.asarray(values,float)
    if z.shape!=(len(A),) or not np.isfinite(z).all(): raise ValueError('One finite value per observation support required.')
    mu_o,mu_t,Fo,Ft=_support_mean_design(X,T,A,W,kriging_method,mean,mean_obs,mean_targets,drift,drift_obs,drift_targets,add_intercept)
    K,C,V=build_support_covariance_blocks(X,T,observation_weights=A,target_weights=W,full_target_cov=True,**covariance_options)
    obj=GaussianConditioner(z,K,C,V,mean_observations=mu_o,mean_targets=mu_t,F_observations=Fo,F_targets=Ft)
    return obj.sample(n_realizations,method=method,batch_size=batch_size,random_state=random_state,return_cov=return_cov)


def block_rmvns(coordinates, *, weights=None, mean=0., n_realizations=1,
                batch_size=256, random_state=None, return_cov=False, dtype=np.float64,
                **covariance_options):
    """Unconditional simulation of weighted supports under a specified mean."""
    X=_support_coordinates(coordinates,'coordinates')
    W=_support_weights(weights,len(X),name='weights')
    C=support_covariance(X,weights=W,**covariance_options)
    mu=W@_as_offset(mean,len(X),name='mean')
    return rmvns(covariance=C,mean=mu,n_realizations=n_realizations,batch_size=batch_size,
                 random_state=random_state,return_cov=return_cov,dtype=dtype)
