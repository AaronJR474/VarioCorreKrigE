"""Universal kriging using the same covariance builder as SK and OK.

The predictor is the generalized-least-squares best linear unbiased predictor
for a mean F(s) beta with unknown beta. The covariance model describes the
stationary residual field, with optional observation error and process nugget.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from VarioCorreKrigE.krig_utils import (
    _build_kriging_matrices,
    _observation_error_variances,
    query_nearest_neighbors_balltree,
)


def _design_matrices(coords, targets, drift, drift_obs, drift_targets, add_intercept):
    X = np.asarray(coords, dtype=float)
    T = np.asarray(targets, dtype=float)
    n, m = len(X), len(T)

    if callable(drift):
        if drift_obs is not None or drift_targets is not None:
            raise ValueError("Pass either a callable drift or specified drift arrays, not both.")
        Dn, Dt = drift(X), drift(T)
    elif drift_obs is not None or drift_targets is not None or drift == "specified":
        if drift_obs is None or drift_targets is None:
            raise ValueError("Specified drift requires both drift_obs and drift_targets.")
        Dn, Dt = drift_obs, drift_targets
    elif drift in (None, "constant"):
        Dn = np.empty((n, 0))
        Dt = np.empty((m, 0))
    elif drift in ("linear", "quadratic"):
        if X.ndim != 2 or T.ndim != 2 or X.shape[1] != T.shape[1]:
            raise ValueError("Observation and target coordinates must have matching dimensions.")
        centre = np.mean(X, axis=0)
        scale = np.std(X, axis=0)
        scale = np.where(scale > 0, scale, 1.)
        U, V = (X-centre)/scale, (T-centre)/scale
        Dn, Dt = U, V
        if drift == "quadratic":
            pairs = list(combinations_with_replacement(range(X.shape[1]), 2))
            Dn = np.column_stack([Dn] + [U[:, i]*U[:, j] for i,j in pairs])
            Dt = np.column_stack([Dt] + [V[:, i]*V[:, j] for i,j in pairs])
    else:
        raise ValueError("drift must be 'constant', 'linear', 'quadratic', 'specified' or callable.")

    Dn, Dt = np.asarray(Dn, dtype=float), np.asarray(Dt, dtype=float)
    if Dn.ndim == 1: Dn = Dn[:, None]
    if Dt.ndim == 1: Dt = Dt[:, None]
    if Dn.ndim != 2 or Dt.ndim != 2 or Dn.shape[0] != n or Dt.shape[0] != m or Dn.shape[1] != Dt.shape[1]:
        raise ValueError("Drift arrays must have shapes (n,p) and (m,p) with the same number of columns.")
    if not np.isfinite(Dn).all() or not np.isfinite(Dt).all():
        raise ValueError("Drift arrays must contain only finite entries.")
    if add_intercept:
        Dn = np.column_stack([np.ones(n), Dn]); Dt = np.column_stack([np.ones(m), Dt])
    if Dn.shape[1] == 0:
        raise ValueError("At least one drift basis function is required.")
    return Dn, Dt


def _uk_from_cov(y, K, C, tvar, F, FT, *, return_weights):
    """GLS/BLUP in the covariance formulation; no augmented indefinite solve."""
    n, p = F.shape
    if n < p:
        raise ValueError(f"Universal kriging requires at least {p} conditioning data for {p} drift terms.")
    cF = cho_factor(K, lower=True, check_finite=False)
    KiF = cho_solve(cF, F, check_finite=False)
    KiC = cho_solve(cF, C, check_finite=False)
    # Robust to translated/scaled drift bases: detect genuine rank deficiency.
    L = np.tril(cF[0]); F_white = solve_triangular(L, F, lower=True, check_finite=False)
    singular = np.linalg.svd(F_white, compute_uv=False)
    if singular[-1] <= singular[0]*1e-11:
        raise ValueError("Drift design matrix is rank-deficient on the selected conditioning observations; use fewer terms or more neighbours.")
    S = F.T @ KiF
    cS = cho_factor(S, lower=True, check_finite=False)
    D = FT.T - F.T @ KiC            # shape (p, m)
    correction = cho_solve(cS, D, check_finite=False)
    Wt = KiC + KiF @ correction     # shape (n, m)
    pred = Wt.T @ y
    variance = tvar - np.einsum('ij,ij->j', C, KiC) + np.einsum('ij,ij->j', D, correction)
    if np.min(variance) < -1e-7*max(float(np.max(np.abs(tvar))), 1.):
        raise RuntimeError("Negative universal kriging variance indicates an invalid covariance or unstable solve.")
    variance = np.maximum(variance, 0.)
    return pred, variance, Wt.T if return_weights else None


def universal_kriging(
    values, coords, targets, *, model_family: str, model_type: str,
    theta: Optional[Sequence[float]] = None, params: Optional[dict] = None,
    sigma2: Optional[float] = None, distance_type: str = "euclidean",
    projection: str = "WGS84", drift="constant", drift_obs=None,
    drift_targets=None, add_intercept=True, jitter=1e-10, chunk_cols=None,
    max_neighbors=None, balltree_leaf_size=40, return_weights=False,
    obs_error_var=None, obs_error_cov=None, target_type="new",
    same_observation_indices=None, future_error_var=None,
):
    """Universal kriging (GLS/BLUP) in 1D, 2D or 3D.

    Parameters
    ----------
    values, coords, targets : arrays
        Observations and locations, with 1, 2 or 3 spatial coordinates.
        Cartesian inputs have consistent linear units, with depth positive down.
        Geographic inputs use [latitude, longitude] in degrees, optionally
        followed by depth in kilometres relative to the WGS84 ellipsoid.
        Geographic 3D is converted to Earth-centred 3D coordinates internally;
        for physically directional anisotropy use projected East/North/Depth.
    model_family, model_type, theta, params, sigma2 :
        Existing VarioCorreKrigE covariance specification (isotropic, single
        anisotropic or nested anisotropic). The mean and covariance are distinct.
    drift : {'constant', 'linear', 'quadratic', 'specified'} or callable
        Mean-design specification. 'constant' is identical to ordinary kriging.
        'linear' and 'quadratic' produce polynomial bases from the coordinates;
        'specified' uses the supplied design matrices. A callable accepts an
        (n,d) array and returns one or more drift columns for those locations.
        Polynomial terms use the supplied coordinate columns, centred and
        scaled at the observations. For geographic coordinates the basis is
        therefore formed from degrees and depth in km, not projected metres;
        use projected coordinates or a specified drift for physical gradients.
    drift_obs, drift_targets : arrays, optional
        User-specified non-intercept mean basis values, (n,p) and (m,p).
        Both must be supplied. They may represent external environmental
        covariates. Do not fit/standardize using withheld target responses.
    add_intercept : bool, default True
        Add a column of ones to the mean design (default, recommended).
    max_neighbors : int, optional
        Target-specific nearest-neighbour conditioning, using the same
        anisotropic/covariance-based search as SK and OK. Each local design
        matrix must be identifiable (full rank). Supplying max_neighbors
        bounds the size of each covariance factorization.
    obs_error_var, obs_error_cov :
        Additional observation measurement-error variance and covariance.
    target_type : {'new', 'same', 'smooth', 'future'}
        Nugget/observation-identity convention as in simple_kriging.
    return_weights : bool, default False
        Return observation weights as (m,n) array if True.

    Returns
    -------
    estimates, variances : ndarray, shape (m,)
        GLS-unbiased predictions and full universal kriging variances,
        **including the uncertainty from estimating drift coefficients**.
    weights : ndarray, shape (m,n), optional
        Observation weights if return_weights=True.

    Notes
    -----
    With constant drift this method is the ordinary-kriging BLUP. With a known
    location-varying mean, use simple_kriging(mean='lvm') instead. Neither
    method by itself makes the residual covariance spatially non-stationary.
    """
    y = np.asarray(values, float).reshape(-1)
    X, T = np.asarray(coords, float), np.asarray(targets, float)
    if X.ndim != 2 or T.ndim != 2 or X.shape[1] != T.shape[1] or len(X) != len(y) or len(T) == 0:
        raise ValueError("values, coords and targets must have compatible nonempty shapes (n,), (n,d), (m,d).")
    if not np.isfinite(y).all() or not np.isfinite(X).all() or not np.isfinite(T).all():
        raise ValueError("Kriging coordinates and values must be finite.")
    F, FT = _design_matrices(X, T, drift, drift_obs, drift_targets, add_intercept)
    n, m = len(X), len(T)
    error_variance = _observation_error_variances(obs_error_var, n)
    use_local = (max_neighbors is not None and int(max_neighbors) < n)
    common = dict(model_family=model_family, model_type=model_type, theta=theta,
                  params=params, sigma2=sigma2, distance_type=distance_type,
                  projection=projection, jitter=jitter, chunk_cols=chunk_cols,
                  target_type=target_type)
    if not use_local:
        K, C, tvar = _build_kriging_matrices(X, T, **common,
            obs_error_var=error_variance, obs_error_cov=obs_error_cov,
            same_observation_indices=same_observation_indices,
            future_error_var=future_error_var)
        est, var, W = _uk_from_cov(y, K, C, tvar, F, FT, return_weights=return_weights)
        return (est, var, W) if return_weights else (est, var)

    nn = query_nearest_neighbors_balltree(
        X, T, distance_type=distance_type, max_neighbors=max_neighbors,
        balltree_leaf_size=balltree_leaf_size, params=params)
    if int(max_neighbors) < F.shape[1]:
        raise ValueError("max_neighbors is smaller than the number of drift terms.")
    pred, vpred = np.empty(m), np.empty(m)
    Wfull = np.zeros((m, n)) if return_weights else None
    for j, idx in enumerate(nn):
        idx = np.asarray(idx, dtype=int)
        if target_type == "same":
            if same_observation_indices is None:
                raise ValueError("target_type='same' requires same_observation_indices.")
            selected = np.flatnonzero(idx == int(np.asarray(same_observation_indices)[j]))
            if selected.size != 1:
                raise ValueError("An identified target observation is absent from its neighbourhood.")
            identity = selected
        else:
            identity = None
        errcov = None if obs_error_cov is None else np.asarray(obs_error_cov)[np.ix_(idx, idx)]
        future_err = None if future_error_var is None else _observation_error_variances(
            future_error_var, m, name='future_error_var')[j]
        K, C, tvar = _build_kriging_matrices(X[idx], T[j:j+1], **common,
            obs_error_var=error_variance[idx], obs_error_cov=errcov,
            same_observation_indices=identity, future_error_var=future_err)
        e, v, w = _uk_from_cov(y[idx], K, C, tvar, F[idx], FT[j:j+1], return_weights=return_weights)
        pred[j], vpred[j] = e[0], v[0]
        if return_weights: Wfull[j, idx] = w[0]
    return (pred, vpred, Wfull) if return_weights else (pred, vpred)
