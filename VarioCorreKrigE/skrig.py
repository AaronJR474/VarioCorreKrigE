"""
Simple kriging and related simulation utilities for built-in and custom
variogram/correlation models.
"""

# import modules
import numpy as np
from numpy.random import default_rng
from scipy.stats import norm
from scipy.linalg import cho_factor, cho_solve
from typing import Callable, Dict, Optional, Sequence, Tuple, Union, Literal
from tqdm.auto import tqdm

from VarioCorreKrigE.krig_utils import (
    geodesic_pairwise,
    pairwise_distances,
    _prepare_balltree_coordinates,
    query_nearest_neighbors_balltree,
    _resolve_model_theta,
    _resolve_correlation_components,
    _resolve_variogram_components,
    build_covariance_nn_nt,
    build_covariance_custom_correlation,
    build_covariance_custom_variogram,
    merge_blocks,
    build_blocks_all,
)

# Estimation of mean for Simple Kriging
def estimate_mean_gls_from_C(z: np.ndarray, C: np.ndarray) -> float:
    """
    Estimate a constant global mean using generalized least squares.

    The estimator is

        m_hat = (1^T C^{-1} z) / (1^T C^{-1} 1)

    Parameters
    ----------
    z : array_like, shape (n,)
        Observed values.
    C : ndarray, shape (n, n)
        Covariance matrix among observations.

    Returns
    -------
    float
        GLS estimate of the constant mean.

    Notes
    -----
    If the GLS denominator is non-finite or non-positive, the arithmetic mean is returned.
    """
    z = np.asarray(z, float).ravel()
    n = z.size
    ones = np.ones(n, float)
    cF = cho_factor(C, overwrite_a=False, check_finite=False)
    Ci1 = cho_solve(cF, ones, check_finite=False)
    Ciz = cho_solve(cF, z,   check_finite=False)
    denom = float(ones @ Ci1)
    if not np.isfinite(denom) or denom <= 0:
        return float(np.mean(z))
    return float((ones @ Ciz) / denom)

def _known_local_means(mean_obs, mean_targets, n, m):
    """Validate explicit, known local means; do not infer them from test data."""
    if mean_obs is None or mean_targets is None:
        raise ValueError("mean='lvm' requires both mean_obs and mean_targets (or use a precomputed mean model).")
    obs = np.asarray(mean_obs, float).reshape(-1)
    tar = np.asarray(mean_targets, float).reshape(-1)
    if obs.shape != (n,) or tar.shape != (m,) or not np.isfinite(obs).all() or not np.isfinite(tar).all():
        raise ValueError("mean_obs and mean_targets must be finite arrays matching observations and targets.")
    return obs, tar


# Simple Kriging Function: Default
def simple_kriging(
    values,
    coords,
    targets,
    *,
    model_family: str,
    model_type: str,
    theta: Optional[Sequence[float]] = None,
    params: Optional[dict] = None,
    sigma2: Optional[float] = None,
    distance_type: str = "euclidean",
    projection: str = "WGS84",
    mean: Union[str, float] = "gls",
    jitter: float = 1e-10,
    chunk_cols: Optional[int] = None,
    max_neighbors: Optional[int] = None,
    balltree_leaf_size: int = 40,
    return_weights: bool = False,
    obs_error_var=None,
    obs_error_cov=None,
    target_type="new",
    same_observation_indices=None,
    future_error_var=None,
    mean_obs=None,
    mean_targets=None,
) -> Union[Tuple[np.ndarray, np.ndarray],
           Tuple[np.ndarray, np.ndarray, np.ndarray]]:

    """
    Simple Kriging with either a variogram or a correlation model.

    Estimator (per target x0)
    -------------------------
    w solves C_nn w = C_nt(:, x0)

    z_SK(x0) = m + w^T (z - m 1)
             = sum_i w_i z_i + (1 - sum_i w_i) m

    var_SK(x0) = sigma2 - w^T C_nt(:, x0)

    Parameters
    ----------
    values : (n,) array_like
        Observed values at `coords`.
    coords : (n, d) array_like
        Observation locations.
    targets : (m, d) array_like
        Target locations to estimate.
    model_family : {'variogram', 'correlation'}
        Model family used to build the covariance.
    model_type : str
        Built-in model name.
    theta : sequence of float, optional
        Callable-order parameter vector. Used only when `params` is not given.
    params : dict, optional
        Existing isotropic parameters, or an ``anisofit`` parameter dictionary
        with spatial_dim, principal ranges, azimuth and optional dip/roll.
        Anisotropic coordinates must be projected Cartesian East/North[/Depth],
        with positive depth downward. Local neighbours are automatically ranked
        using the fitted anisotropic distance.
    sigma2 : float, optional
        Total variance scale for correlation models. If provided, it overrides the
        total sill implied by `params`; any `alpha` or `c0`/`b` information in
        `params` is then used only to define the structured-versus-nugget split.
        If neither `sigma2` nor `params['c0']`/`params['b']` is provided, a unit
        variance scale is used.
    distance_type : {'euclidean', 'cartesian', 'geographic', 'angular'}
        Euclidean/Cartesian inputs may be 1D, 2D or 3D with consistent units.
        Geographic coordinates use [latitude, longitude] in degrees and may
        include depth in kilometres as a third column, positive downward from
        the WGS84 reference ellipsoid. Geographic 3D uses ECEF distances;
        use projected East/North/Depth for directional anisotropy.
    projection : str, default 'WGS84'
        Ellipsoid name used for geographic distances.
    mean : {'gls', 'zero'} or floating[any], default 'gls'
        Mean used by simple kriging.
        - 'gls'  : estimate the global mean under the current covariance model
        - 'zero' : use 0.0
        - float  : use a fixed numeric mean
        - 'lvm'  : use known location-varying means supplied as mean_obs and mean_targets.
    mean_obs, mean_targets : array_like, optional
        Required for mean='lvm', with lengths n and m. Values are known on
        the working data scale, not fitted using the held-out targets. The
        residual covariance model is stationary; only the mean is variable.
    jitter : float, default 1e-10
        Diagonal stabilization factor multiplied by sigma2.
    chunk_cols : int or None, default None
        Optional column chunk size used during pairwise distance construction to
        reduce peak memory usage. Returned covariance matrices are still dense.
    max_neighbors : int or None, default None
        If provided, use only the `max_neighbors` nearest conditioning points
        for each target. Neighbor selection is performed with BallTree for all
        supported distance types:
        - geographic   : haversine for 2D, ECEF Euclidean distance for 3D
        - euclidean    : Euclidean ranking
        - cartesian    : Euclidean ranking
        - angular      : Euclidean ranking on unit-circle embedding
        If None, all observations are used.
    balltree_leaf_size : int, default 40
        Leaf size passed to BallTree when `max_neighbors` is used.
    obs_error_var : float, array_like or None, default None
        Independent measurement-error **variance** for each observed value,
        either a shared scalar or one value per observation. This is additional
        to the model nugget and enters only the conditioning covariance diagonal.
        Prediction variance is for a new spatial field value, excluding any
        future measurement error. Zero (default) retains the previous behaviour.
    obs_error_cov : ndarray or None, default None
        Optional full known observation-error covariance. Adds to the independent
        ``obs_error_var`` diagonal; do not specify the same uncertainty twice.
    target_type : {'new', 'same', 'smooth', 'future'}, default 'new'
        'new' predicts a distinct spatial value (the original nugget convention);
        'same' predicts the identified original latent observation, enabling
        exact interpolation when obs_error_var is zero;
        'smooth' excludes independent process nugget at the target;
        'future' includes additional new measurement error at the target.
    same_observation_indices : array_like or None
        Required for 'same'; one zero-based conditioning observation index per
        target. Matching coordinates alone do not establish observation identity.
    future_error_var : scalar or array_like or None
        New measurement-error variance at targets, only for 'future'.
    return_weights : bool, default False
        If True, also return kriging weights.

    Returns
    -------
    est : (m,) ndarray
        Simple-kriging estimates at targets.
    var : (m,) ndarray
        Simple-kriging variances at targets.
    W : (m, n) ndarray, optional
        Kriging weights for each target, returned only when `return_weights=True`.

    Notes
    -----
    When `max_neighbors` is used, the kriging system is solved separately for
    each target using its local neighborhood. In that case, if `mean='gls'`,
    the GLS mean is computed on the local neighborhood covariance matrix, not on
    the full global dataset.

    """

    z  = np.asarray(values, float).ravel()
    X  = np.asarray(coords, float)
    XT = np.asarray(targets, float)

    from VarioCorreKrigE.krig_utils import _validate_kriging_inputs, _checked_prediction_variance
    z, X, XT, target_type = _validate_kriging_inputs(
        z, X, XT, distance_type, max_neighbors, target_type,
        same_observation_indices, future_error_var, obs_error_cov)

    n = z.size
    m = XT.shape[0]
    lvm = isinstance(mean, str) and mean.lower() == "lvm"
    if lvm:
        m_obs, m_tar = _known_local_means(mean_obs, mean_targets, n, m)
    elif mean_obs is not None or mean_targets is not None:
        raise ValueError("mean_obs/mean_targets are only used with mean='lvm'.")

    from VarioCorreKrigE.krig_utils import _build_kriging_matrices

    # Additional independent observation-error variance; never treat it as part
    # of the spatial nugget or as uncertainty of a kriging target.
    from VarioCorreKrigE.krig_utils import _observation_error_variances
    observation_variance = _observation_error_variances(obs_error_var, n)

    # ------------------------------------------------------------------
    # Global solve: use all observations for all targets
    # ------------------------------------------------------------------
    use_local = (max_neighbors is not None) and (int(max_neighbors) < n)

    if not use_local:
        C_nn, C_nt, target_variance = _build_kriging_matrices(
            X, XT,
            model_family=model_family,
            model_type=model_type,
            theta=theta,
            params=params,
            sigma2=sigma2,
            distance_type=distance_type,
            projection=projection,
            jitter=jitter,
            chunk_cols=chunk_cols,
            obs_error_var=observation_variance,
            obs_error_cov=obs_error_cov,
            target_type=target_type,
            same_observation_indices=same_observation_indices,
            future_error_var=future_error_var,
        )

        if lvm:
            mval = None
        elif isinstance(mean, (int, float)):
            mval = float(mean)
        elif mean == "zero":
            mval = 0.0
        elif mean == "gls":
            mval = estimate_mean_gls_from_C(z, C_nn)
        else:
            raise ValueError("mean must be 'gls', 'zero', 'lvm', or a numeric value")

        cF = cho_factor(C_nn, overwrite_a=False, check_finite=False)
        Wt = cho_solve(cF, C_nt, check_finite=False)  # (n, m)
        W  = Wt.T                                     # (m, n)
        sumw = W.sum(axis=1)

        est = (m_tar + W @ (z - m_obs)) if lvm else (W @ z + (1.0 - sumw) * mval)
        var = _checked_prediction_variance(target_variance - np.einsum("ij,ij->i", W, C_nt.T), target_variance)

        return (est, var, W) if return_weights else (est, var)

    # ------------------------------------------------------------------
    # Local solve: target-specific nearest-neighbor subsets via BallTree
    # ------------------------------------------------------------------
    nn_ind = query_nearest_neighbors_balltree(
        X,
        XT,
        distance_type=distance_type,
        max_neighbors=max_neighbors,
        balltree_leaf_size=balltree_leaf_size,
        params=params,
    )

    est = np.empty(m, dtype=float)
    var = np.empty(m, dtype=float)
    W_full = np.zeros((m, n), dtype=float) if return_weights else None

    for j in range(m):
        idx = np.asarray(nn_ind[j], dtype=int)

        if target_type == "same":
            # A tied collocated neighbour must not displace the identified record.
            global_id = int(same_observation_indices[j])
            if global_id not in idx:
                idx = idx.copy()
                idx[-1] = global_id
        X_loc = X[idx]
        z_loc = z[idx]

        if target_type == "same":
            if same_observation_indices is None:
                raise ValueError("target_type='same' requires same_observation_indices.")
            global_id = int(np.asarray(same_observation_indices)[j])
            matches = np.flatnonzero(idx == global_id)
            if len(matches) != 1:
                raise ValueError("Identical target observation is not in its local neighbourhood.")
            local_identity = matches.astype(int)
        else:
            local_identity = None
        local_error_cov = None if obs_error_cov is None else np.asarray(obs_error_cov)[np.ix_(idx,idx)]
        local_future_error = (None if future_error_var is None else
                              _observation_error_variances(future_error_var, m, name="future_error_var")[j])

        C_nn, C_nt, target_variance = _build_kriging_matrices(
            X_loc, XT[j:j+1, :],
            model_family=model_family,
            model_type=model_type,
            theta=theta,
            params=params,
            sigma2=sigma2,
            distance_type=distance_type,
            projection=projection,
            jitter=jitter,
            chunk_cols=chunk_cols,
            obs_error_var=observation_variance[idx],
            obs_error_cov=local_error_cov,
            target_type=target_type,
            same_observation_indices=local_identity,
            future_error_var=local_future_error,
        )

        if lvm:
            mval = None
        elif isinstance(mean, (int, float)):
            mval = float(mean)
        elif mean == "zero":
            mval = 0.0
        elif mean == "gls":
            mval = estimate_mean_gls_from_C(z_loc, C_nn)
        else:
            raise ValueError("mean must be 'gls', 'zero', 'lvm', or a numeric value")

        cF = cho_factor(C_nn, overwrite_a=False, check_finite=False)
        w = cho_solve(cF, C_nt, check_finite=False).ravel()

        est[j] = (m_tar[j] + w @ (z_loc - m_obs[idx])) if lvm else (w @ z_loc + (1.0 - np.sum(w)) * mval)
        var[j] = _checked_prediction_variance(target_variance[0] - (w @ C_nt[:, 0]), target_variance[0])

        if return_weights:
            W_full[j, idx] = w

    return (est, var, W_full) if return_weights else (est, var)

# Simple Kriging Function: Custom correlation
def simple_kriging_custom_corr(values, blocks_nn, blocks_nt, custom_kernel, theta,
                               sigma2=1.0, mean='gls', jitter=1e-10, return_weights=False,
                               mean_obs=None, mean_targets=None):
    """
    Simple kriging using a custom correlation kernel.

    The custom kernel must return correlation blocks `(R_nn, R_nt)` from the
    supplied distance or dissimilarity blocks. Covariance is then formed as

        C(h) = sigma2 * rho(h).

    Parameters
    ----------
    values : array_like, shape (n,)
        Observed values.
    blocks_nn : dict[str, ndarray]
        Distance or dissimilarity blocks among observations.
    blocks_nt : dict[str, ndarray]
        Distance or dissimilarity blocks from observations to targets.
    custom_kernel: Callable[
        [Dict[str, np.ndarray], Dict[str, np.ndarray], Sequence[float]],
        Tuple[np.ndarray, np.ndarray]
    ],
    theta : sequence of float
        Parameter vector passed directly to `custom_kernel`.
    sigma2 : float, default 1.0
        Total variance used to scale the correlation model.
    mean : {'gls', 'zero', 'lvm'} or float, default 'gls'
        Mean used by simple kriging. With mean='lvm', also supply known
        mean_obs and mean_targets on the observation/target working scale.
    jitter : float, default 1e-10
        Small diagonal stabilization factor.
    return_weights : bool, default False
        If True, also return the kriging weights.

    Returns
    -------
    est : ndarray, shape (m,)
        Simple-kriging estimates at the targets.
    var : ndarray, shape (m,)
        Simple-kriging variances at the targets.
    W : ndarray, shape (m, n), optional
        Kriging weights, returned only when `return_weights=True`.
    """
    z = np.asarray(values, float).ravel()
    n = z.size

    # Build covariance from blocks + kernel
    C_nn, C_nt, sigma2_used = build_covariance_custom_correlation(
        blocks_nn, blocks_nt, custom_kernel, theta, sigma2=sigma2, jitter=jitter
    )
    C_nn = 0.5 * (C_nn + C_nn.T)

    lvm = isinstance(mean, str) and mean.lower() == 'lvm'
    if lvm:
        m_obs, m_tar = _known_local_means(mean_obs, mean_targets, n, C_nt.shape[1])
    elif mean_obs is not None or mean_targets is not None:
        raise ValueError("mean_obs/mean_targets require mean='lvm'.")

    # Mean
    if lvm:
        mval = None
    elif isinstance(mean, (int, float)):
        mval = float(mean)
    elif mean == "zero":
        mval = 0.0
    elif mean == "gls":
        mval = estimate_mean_gls_from_C(z, C_nn)
    else:
        raise ValueError("mean must be 'gls', 'zero', 'lvm', or a numeric value")

    # Solve for weights
    cF = cho_factor(C_nn, overwrite_a=False, check_finite=False)
    Wt = cho_solve(cF, C_nt, check_finite=False)  # (n,m)
    W  = Wt.T                                     # (m,n)
    sumw = W.sum(axis=1)
    # Est & Var
    est = (m_tar + W @ (z - m_obs)) if lvm else (W @ z + (1.0 - sumw) * mval)
    from .krig_utils import _checked_prediction_variance
    var = _checked_prediction_variance(sigma2_used - np.einsum("ij,ij->i", W, C_nt.T), sigma2_used)
    return (est, var, W) if return_weights else (est, var)

# Simple Kriging Function: Custom variogram
def simple_kriging_custom_vario(
    values,
    blocks_nn,
    blocks_nt,
    custom_kernel,
    theta,
    mean='gls',
    jitter=1e-10,
    return_weights=False,
    mean_obs=None,
    mean_targets=None,
):
    """
    Simple kriging using a custom variogram kernel.

    The custom kernel must return semivariogram blocks `(G_nn, G_nt)` from the
    supplied distance or dissimilarity blocks. Covariance is then formed internally as

        C(h) = (c0 + b) - gamma(h).

    Parameters
    ----------
    values : array_like, shape (n,)
        Observed values.
    blocks_nn : dict[str, ndarray]
        Distance or dissimilarity blocks among observations.
    blocks_nt : dict[str, ndarray]
        Distance or dissimilarity blocks from observations to targets.
    custom_kernel : callable
        Function with signature
            custom_kernel(blocks_nn, blocks_nt, theta) -> (G_nn, G_nt)
        returning semivariogram blocks.
    theta : sequence of float
        Parameter vector passed directly to `custom_kernel`.
    c0 : float
        Partial sill.
    b : float
        Nugget.
    mean : {'gls', 'zero', 'lvm'} or float, default 'gls'
        Mean used by simple kriging. With mean='lvm', also supply known
        mean_obs and mean_targets on the observation/target working scale.
    jitter : float, default 1e-10
        Small diagonal stabilization factor applied inside the covariance builder.
    return_weights : bool, default False
        If True, also return the kriging weights.

    Returns
    -------
    est : ndarray, shape (m,)
        Simple-kriging estimates at the targets.
    var : ndarray, shape (m,)
        Simple-kriging variances at the targets.
    W : ndarray, shape (m, n), optional
        Kriging weights, returned only when `return_weights=True`.
    """
    z = np.asarray(values, float).ravel()

    C_nn, C_nt, sigma2 = build_covariance_custom_variogram(
        blocks_nn, blocks_nt, custom_kernel, theta, jitter=jitter
    )
    C_nn = 0.5 * (C_nn + C_nn.T)

    lvm = isinstance(mean, str) and mean.lower() == 'lvm'
    if lvm:
        m_obs, m_tar = _known_local_means(mean_obs, mean_targets, len(z), C_nt.shape[1])
    elif mean_obs is not None or mean_targets is not None:
        raise ValueError("mean_obs/mean_targets require mean='lvm'.")

    if lvm:
        mval = None
    elif isinstance(mean, (int, float)):
        mval = float(mean)
    elif mean == "zero":
        mval = 0.0
    elif mean == "gls":
        mval = estimate_mean_gls_from_C(z, C_nn)
    else:
        raise ValueError("mean must be 'gls', 'zero', 'lvm', or a numeric value")

    cF = cho_factor(C_nn, overwrite_a=False, check_finite=False)
    Wt = cho_solve(cF, C_nt, check_finite=False)
    W = Wt.T

    est = (m_tar + W @ (z - m_obs)) if lvm else (W @ z + (1.0 - W.sum(axis=1)) * mval)
    from .krig_utils import _checked_prediction_variance
    var = _checked_prediction_variance(sigma2 - np.einsum("ij,ij->i", W, C_nt.T), sigma2)

    return (est, var, W) if return_weights else (est, var)


# Simple Kriging: SGS
# normal score transform from 0 - 1
def normal_score_transform(y: np.ndarray, eps: float = 1e-6):
    """Historical Hazen normal-score mapping, retained for SGS compatibility.

    The implementation now lives in :mod:`gauss_transform`. For new analyses,
    prefer the fitted ``NormalScoreTransform`` (ties, weights, reusable inverse,
    and explicit tail options). Returns ``(scores, inverse_callable)``.
    """
    from VarioCorreKrigE.gauss_transform import legacy_normal_score_transform
    return legacy_normal_score_transform(y, method="hazen", eps=eps)

# Simple Kriging: Sequential Gaussian Simulation
def sgs_simple_kriging(
    values: np.ndarray,
    coords: np.ndarray,
    targets: np.ndarray,
    *,
    model_family: Literal["variogram", "correlation"],
    model_type: str,
    theta: Optional[Sequence[float]] = None,
    params: Optional[dict] = None,
    sigma2: Optional[float] = None,
    distance_type: Literal["euclidean", "cartesian", "geographic", "angular"] = "euclidean",
    mean: Union[Literal["gls", "zero"], float] = "zero",
    n_realizations: int = 1,
    transform: Literal["ns", "none"] = "ns",
    random_state: Optional[int] = None,
    jitter: float = 1e-10,
    chunk_cols: Optional[int] = None,
    progress: bool = True,
    max_neighbors: Optional[int] = None,
    balltree_leaf_size: int = 40,
    obs_error_var=None,
    obs_error_cov=None,
    gaussian_transform=None,
    mean_obs=None,
    mean_targets=None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Sequential Gaussian Simulation (SGS) using simple kriging as the local solver.

    Parameters
    ----------
    values : (n,) array_like
        Conditioning data values at `coords`.
    coords : (n, d) array_like
        Conditioning locations.
    targets : (m, d) array_like
        Simulation nodes.
    model_family : {'variogram', 'correlation'}
        Model family used by the local simple-kriging solve.
    model_type : str
        Built-in model name.
    theta : sequence of float, optional
        Callable-order parameter vector. Used only when `params` is not given.
    params : dict, optional
        Preferred parameter representation for the local kriging model.
    sigma2 : float, optional
        Total variance scale for correlation models. If provided, it overrides the
        total sill implied by `params`; any `alpha` or `c0`/`b` information in
        `params` is then used only to define the structured-versus-nugget split.
    distance_type : {'euclidean', 'cartesian', 'geographic', 'angular'}
        Distance metric used by the local kriging solve.
    mean : {'gls', 'zero', 'lvm'} or float, default 'zero'
        Mean passed to the local simple-kriging solve. For 'lvm' supply the
        known means at observations and simulation nodes on the Gaussian
        working scale and set transform='none'.
    mean_obs, mean_targets : array_like, optional
        Known local means at conditioning data and all simulation nodes.
        Each newly simulated node carries its local mean into later solves.
    n_realizations : int, default 1
        Number of independent realizations.
    transform : {'ns', 'none'}, default 'ns'
        'ns'   : normal-score transform before simulation, then back-transform.
        'none' : simulate directly on the provided scale.
    random_state : int, optional
        RNG seed for random visiting paths and Gaussian draws.
    jitter : float, default 1e-10
        Diagonal stabilization factor used in local kriging solves.
    chunk_cols : int or None, default None
        Optional chunk size passed to local distance construction.
    obs_error_cov : ndarray or None, default None
        Optional full known error covariance among the original conditioning
        observations. The errors of newly simulated nodes are exactly zero.
        Additive to obs_error_var, so do not count the same errors twice.
    gaussian_transform : fitted NormalScoreTransform or None
        Optional fitted reusable mapping when transform='ns'. If omitted, the
        historical SGS normal-score mapping is retained for compatibility.
        A covariance fitted on the Gaussian-score scale is still required.
    progress : bool, default True
        Show tqdm progress bars.
    max_neighbors : int or None, default None
        If provided, use only the nearest conditioning points in each local solve.
        Neighbor selection is delegated to `simple_kriging(...)`, which uses
        BallTree for all supported distance types.
    balltree_leaf_size : int, default 40
        Leaf size passed to BallTree when `max_neighbors` is used.
    obs_error_var : scalar, array_like or None, default None
        Nonnegative independent measurement-error variances at the original
        conditioning observations; scalar or length n. Not standard deviations.
        New simulated nodes are conditioned exactly on their sampled values,
        with zero additional measurement-error variance. When errors are positive,
        transform='none' is required so that the Gaussian error model is valid.

    Notes
    -----
    Measurement uncertainties are independent additive Gaussian errors on the
    original conditioning values. Simulated nodes are latent values and receive
    zero observation-error variance. With a fixed mean, Gaussian data and full
    neighbourhoods, sequential simulation samples the exact joint conditional
    Gaussian distribution (up to numerical precision). A re-estimated mean or
    restricted local neighbourhood defines an approximate procedure.

    Returns
    -------
    sims : (n_realizations, m) ndarray
        Simulated values at target nodes, on the original scale when transform='ns'.
    sims_ns : (n_realizations, m) ndarray or None
        Simulated values on the normal-score scale, returned only when transform='ns'.

    """

    rng = np.random.default_rng(random_state)

    v = np.asarray(values, float).ravel()
    X = np.asarray(coords,  float)
    T = np.asarray(targets, float)
    n, d = X.shape
    m = T.shape[0]
    lvm = isinstance(mean, str) and mean.lower() == "lvm"
    if lvm:
        m_obs, m_tar = _known_local_means(mean_obs, mean_targets, n, m)
        if transform != "none":
            raise ValueError("For LVM SGS, use transform='none' and known means on the Gaussian working scale.")
    elif mean_obs is not None or mean_targets is not None:
        raise ValueError("mean_obs/mean_targets require mean='lvm'.")

    from VarioCorreKrigE.krig_utils import _observation_error_variances
    initial_error = _observation_error_variances(obs_error_var, n)
    if transform == "ns" and obs_error_cov is not None and np.any(np.asarray(obs_error_cov) != 0):
        raise ValueError("Correlated original-scale measurement errors cannot be "
                         "automatically mapped through a nonlinear normal-score transform.")
    if transform == "ns" and np.any(initial_error > 0):
        raise ValueError("obs_error_var with transform='ns' is not supported: "
                         "a nonlinear normal-score transform does not preserve Gaussian "
                         "measurement-error variances. Use transform='none' and data "
                         "already expressed on the Gaussian working scale.")

    # normal-score transform (if requested)
    if transform == "ns":
        if gaussian_transform is None:
            v_ns, inv_ns = normal_score_transform(v)
        else:
            v_ns = np.asarray(gaussian_transform.transform(v), float)
            inv_ns = gaussian_transform.inverse_transform
        to_sim_scale = inv_ns
        cond_vals0 = v_ns
    elif transform == "none":
        to_sim_scale = lambda z: z
        cond_vals0 = v
    else:
        raise ValueError("transform must be 'ns' or 'none'")

    # pre-allocate outputs
    sims = np.empty((n_realizations, m), float)
    sims_ns = np.empty((n_realizations, m), float) if transform == "ns" else None

    # pre-allocate growing conditioning arrays
    # We keep capacity for n + m points and use a moving length 'ncond'
    cX_buf = np.empty((n + m, d), float)
    cX_buf[:n] = X
    cz_buf = np.empty(n + m, float)
    cz_buf[:n] = cond_vals0
    mean_buf = np.empty(n + m, dtype=float) if lvm else None
    if lvm:
        mean_buf[:n] = m_obs
    error_buf = np.zeros(n + m, dtype=float)
    error_buf[:n] = initial_error
    if obs_error_cov is not None:
        from VarioCorreKrigE.krig_utils import _gaussian_error_covariance
        original_error_cov = _gaussian_error_covariance(None,n,error_cov=obs_error_cov)
        error_matrix = np.zeros((n + m, n + m), dtype=float)
        error_matrix[:n,:n] = original_error_cov
    else:
        error_matrix = None


    # progress bars
    try:
        pbar_outer = tqdm(range(n_realizations), disable=not progress, desc="SGS realizations")
    except Exception:
        # tqdm not available
        pbar_outer = range(n_realizations)

    for rix in pbar_outer:
        # fresh random path each realization
        path = rng.permutation(m)

        # reset conditioning head index
        ncond = n
        # (copy initial conditioning values so we don't overwrite previous realization)
        cX_buf[:n] = X
        cz_buf[:n] = cond_vals0
        sim_ns = np.empty(m, float)

        # inner progress
        try:
            inner_iter = tqdm(path, disable=not progress, desc=f"nodes (realization {rix+1}/{n_realizations})", total=m)
        except Exception:
            inner_iter = path

        for j in inner_iter:
            # optional kNN neighbor selection (Euclidean/Cartesian only)
            est, var = simple_kriging(
                values=cz_buf[:ncond],
                coords=cX_buf[:ncond],
                targets=T[j:j+1, :],
                model_family=model_family,
                model_type=model_type,
                theta=theta,
                params=params,
                sigma2=sigma2,
                distance_type=distance_type,
                mean=mean,
                mean_obs=mean_buf[:ncond] if lvm else None,
                mean_targets=m_tar[j:j+1] if lvm else None,
                jitter=jitter,
                chunk_cols=chunk_cols,
                max_neighbors=max_neighbors,
                balltree_leaf_size=balltree_leaf_size,
                return_weights=False,
                obs_error_var=error_buf[:ncond],
                obs_error_cov=None if error_matrix is None else error_matrix[:ncond,:ncond],
            )

            mu = float(est[0])
            s2 = float(max(var[0], 0.0))

            # Gaussian draw
            draw = rng.normal(mu, np.sqrt(s2), size=1)[0]

            # append to conditioning set
            cz_buf[ncond] = draw
            if lvm:
                mean_buf[ncond] = m_tar[j]
            cX_buf[ncond] = T[j]
            ncond += 1

            # record in path position
            sim_ns[j] = draw

        # save realization
        if transform == "ns":
            sims_ns[rix] = sim_ns
            sims[rix] = to_sim_scale(sim_ns)
        else:
            sims[rix] = sim_ns

    return (sims, sims_ns) if transform == "ns" else (sims, None)

# Simple Kriging: Custom Sequential Gaussian Simulation
def sgs_simple_kriging_custom_corr(
    values: np.ndarray,
    blocks_all: Dict[str, np.ndarray],
    n_obs: int,
    *,
    custom_kernel: Callable[
        [Dict[str, np.ndarray], Dict[str, np.ndarray], Sequence[float]],
        Tuple[np.ndarray, np.ndarray]
    ],
    theta: Sequence[float],
    sigma2: float,
    n_realizations: int = 1,
    mean: Union[str, float] = "zero",
    random_state: Optional[int] = None,
    jitter: float = 1e-10,
    max_neighbors: Optional[int] = None,
    neighbor_metric: Optional[str] = None,
    progress: bool = True,
) -> np.ndarray:
    """
    Sequential Gaussian Simulation (SGS) using a custom correlation kernel and
    prebuilt full (N,N) distance blocks (N = n_obs + m_targets).

    The targets are assumed to be the last m rows/cols in each blocks_all[k].

    Parameters
    ----------
    values : (n,) array_like
        Conditioning data values at the first `n_obs` positions.
    blocks_all : dict[str, ndarray]
        For each metric key (e.g. 'E','S','A'), a full symmetric (N,N) distance
        matrix with the top-left (n_obs,n_obs) block = data–data, bottom-right
        (m,m) block = target–target, and off-diagonals data–target/target–data.
    n_obs : int
        Number of original data points (first n rows/cols).
    custom_kernel : callable
        Function with signature
            custom_kernel(blocks_nn, blocks_nt, theta) -> (R_nn, R_nt)
        returning correlation blocks.
    theta : sequence of float
        Parameter vector passed directly to `custom_kernel`.
    sigma2 : float
        Total variance to scale the correlation matrix to covariance.
    n_realizations : int, default 1
        Number of independent realizations.
    mean : {'gls','zero'} or float, default 'zero'
        Simple-kriging mean passed through to the inner SK solver
        used inside `simple_kriging_custom_corr`.
    random_state : int, optional
        RNG seed.
    jitter : float, default 1e-10
        Diagonal jitter passed through to SK solver.
    max_neighbors : int, optional
        If provided, restrict each local SK to the K nearest conditioning points
        (measured with `neighbor_metric` in `blocks_all`).
    neighbor_metric : str, optional
        Which key in `blocks_all` to use for neighbor ranking. If None, the first
        key in `blocks_all` is used.
    progress : bool, default True
        Show tqdm progress bars.

    Returns
    -------
    sims : (n_realizations, m) ndarray
        Simulated values at the m target nodes, in the same order as the
        last m indices of the provided `blocks_all` matrices.
    """
    rng = default_rng(random_state)
    z0 = np.asarray(values, float).ravel()
    n = int(n_obs)
    first_block = next(iter(blocks_all.values()))
    N = first_block.shape[0]
    m = N - n
    if m <= 0:
        raise ValueError("blocks_all must include targets (N = n_obs + m_targets, with m_targets > 0).")

    # choose metric for neighbor selection
    if neighbor_metric is None:
        neighbor_metric = next(iter(blocks_all.keys()))
    if neighbor_metric not in blocks_all:
        raise KeyError(f"neighbor_metric '{neighbor_metric}' not found in blocks_all keys {list(blocks_all.keys())}")

    sims = np.empty((n_realizations, m), float)
    target_indices_global = np.arange(n, n + m, dtype=int)

    outer_iter = tqdm(range(n_realizations), desc="SGS realizations") if progress else range(n_realizations)
    for rix in outer_iter:
        # fresh conditioning set for this realization
        obs_idx = list(range(n))   # global indices of current conditioning points
        cz = z0.copy()
        path = rng.permutation(m)  # simulate targets in random order
        sim = np.empty(m, float)

        inner_iter = tqdm(path, total=m, desc=f"nodes (realization {rix+1}/{n_realizations})") if progress else path
        for jj in inner_iter:
            g_t = target_indices_global[jj]  # global index of the current target

            # --- Neighbor selection (if requested) ---
            if (max_neighbors is not None) and (len(obs_idx) > max_neighbors):
                # distances from current conditioning points to current target,
                # in the neighbor_metric’s full (N,N) matrix
                B_sel = blocks_all[neighbor_metric]
                dvec = B_sel[np.array(obs_idx, dtype=int), g_t]   # shape (n_cur,)
                # pick K smallest finite distances
                finite = np.isfinite(dvec)
                if not np.any(finite):
                    # fall back: no finite distances -> use all
                    obs_sel = obs_idx
                else:
                    # order only finite entries
                    fin_pos = np.nonzero(finite)[0]
                    order = np.argsort(dvec[finite])
                    take = min(max_neighbors, fin_pos.size)
                    sel_local = fin_pos[order[:take]]             # positions in obs_idx
                    obs_sel = [obs_idx[i] for i in sel_local]
            else:
                obs_sel = obs_idx

            # slice (n_cur x n_cur) and (n_cur x 1) blocks for each metric to the chosen neighbors
            idx_arr = np.array(obs_sel, dtype=int)
            blocks_nn = {k: B[np.ix_(idx_arr, idx_arr)] for k, B in blocks_all.items()}
            blocks_nt = {k: B[np.ix_(idx_arr, [g_t])]    for k, B in blocks_all.items()}

            # local SK with custom correlation
            est, var = simple_kriging_custom_corr(
                values=cz if obs_sel is obs_idx else cz[np.array([obs_idx.index(i) for i in obs_sel], dtype=int)],
                blocks_nn=blocks_nn,
                blocks_nt=blocks_nt,
                custom_kernel=custom_kernel,
                theta=theta,
                sigma2=sigma2,
                mean=mean,
                jitter=jitter,
                return_weights=False
            )

            mu = float(est[0]); s2 = float(max(var[0], 0.0))
            draw = rng.normal(mu, np.sqrt(s2), size=1)[0]

            # grow conditioning set
            obs_idx.append(g_t)
            cz = np.append(cz, draw)
            sim[jj] = draw

            if progress:
                inner_iter.set_postfix_str(f"cond={len(obs_idx)}")

        sims[rix, :] = sim

    return sims

def simple_kriging_covariance(values, covariance_obs, covariance_obs_targets,
                              target_variance, *, mean=0., mean_obs=None,
                              mean_targets=None, obs_error_var=None,
                              obs_error_cov=None, return_weights=False):
    """Simple kriging from user-supplied covariance blocks.

    The covariance may be stationary, nonstationary, user-defined, multilevel
    or derived from a physically motivated covariance model. Its validity is
    the user's responsibility. This function does not create or fit a kernel.

    Parameters
    ----------
    values : (n,) array
        Observations on the same scale as the means.
    covariance_obs : (n,n) array
        Symmetric latent observation covariance, excluding measurement error.
    covariance_obs_targets : (n,m) array
        Latent observation-to-target covariance. For a distinct target, do
        not include an independent nugget contribution at coincident sites.
    target_variance : float or (m,) array
        Marginal latent target variances, including the target's nugget.
    mean : float, default 0
        Known constant mean. With nonstationary known means, supply both
        mean_obs and mean_targets instead.
    mean_obs, mean_targets : scalar or arrays, optional
        Known mean values at observations and targets, respectively.
    obs_error_var : float or (n,) array, optional
        Independent measurement-error variances (not standard deviations).
    obs_error_cov : (n,n) array, optional
        Additional known correlated observation-error covariance.
    return_weights : bool, default False
        Return the (m,n) kriging weights as a third output.

    Notes
    -----
    Supply prediction locations in manageable batches. This function needs
    only the diagonal of the target covariance, not an (m,m) dense matrix.
    For conditional *field simulation*, use ``gaussian_conditioner`` with
    the full target covariance. The returned variance is conditional on the
    supplied covariance and known means; parameter uncertainty is excluded.
    """
    from scipy.linalg import cho_factor, cho_solve
    z=np.asarray(values,float).reshape(-1);n=len(z)
    K=np.asarray(covariance_obs,float);C=np.asarray(covariance_obs_targets,float)
    if K.shape!=(n,n) or C.ndim!=2 or C.shape[0]!=n:
        raise ValueError('Incompatible covariance block dimensions.')
    m=C.shape[1]
    if not np.isfinite(K).all() or not np.isfinite(C).all() or not np.allclose(K,K.T,rtol=1e-10,atol=1e-10):
        raise ValueError('Covariance blocks must be finite and observation covariance symmetric.')
    tar=np.broadcast_to(np.asarray(target_variance,float),(m,))
    mo=np.broadcast_to(np.asarray(mean if mean_obs is None else mean_obs,float),(n,))
    mt=np.broadcast_to(np.asarray(mean if mean_targets is None else mean_targets,float),(m,))
    oe=np.zeros(n) if obs_error_var is None else np.broadcast_to(np.asarray(obs_error_var,float),(n,))
    if np.any(~np.isfinite(tar)) or np.any(tar<0) or not np.isfinite(mo).all() or not np.isfinite(mt).all() or not np.isfinite(oe).all() or np.any(oe<0):
        raise ValueError('Nonfinite inputs or negative marginal/measurement-error variances.')
    if obs_error_cov is not None:
        E=np.asarray(obs_error_cov,float)
        if E.shape!=(n,n) or not np.isfinite(E).all() or not np.allclose(E,E.T,atol=1e-10) or np.linalg.eigvalsh(E).min()<-1e-9:
            raise ValueError('obs_error_cov must be symmetric positive semidefinite.')
        K=K+E
    K=K.copy();K[np.diag_indices_from(K)]+=oe
    try:factor=cho_factor(K,lower=True,check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError('Observation covariance is not positive definite; check duplicates, errors and kernels.') from exc
    W=cho_solve(factor,C,check_finite=False)
    est=mt+(z-mo) @ W
    variance=tar-np.sum(C*W,axis=0)
    if np.any(variance < -1e-8*max(1.,float(np.max(tar,initial=0)))):
        raise np.linalg.LinAlgError('Negative conditional variance; full joint covariance is invalid.')
    variance=np.maximum(0.,variance)
    return (est,variance,W.T) if return_weights else (est,variance)
