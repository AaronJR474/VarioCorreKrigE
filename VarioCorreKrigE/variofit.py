"""
Utilities for estimating and fitting auto- and cross-semivariograms.

The module supports distance-based and angular lags, optional
correlation-form output, grouped fitting, and matrix-style summaries.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)
from tqdm.auto import tqdm
from matplotlib import gridspec
from scipy import special
from scipy.optimize import minimize
from numba import njit
from sklearn.neighbors import BallTree

# Suppress noisy pandas performance warnings triggered by wide-frame operations.
warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

# plotting utils
def _set_ylim_from_points_and_fit(ax, gamma_pts, gamma_fit, allow_negative=False, pad_frac=0.05, min_pad=0.1):
    """
    Set a sensible y-range from experimental points and fitted values.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to update.
    gamma_pts, gamma_fit : array_like
        Experimental ordinates and fitted ordinates already being plotted.
    allow_negative : bool, default False
        If True, keep both positive and negative values in view.
        If False, force the lower limit to 0.
    pad_frac : float, default 0.05
        Fractional padding based on the plotted data span.
    min_pad : float, default 0.1
        Minimum absolute padding added to the limits.
    """
    y = np.concatenate([np.asarray(gamma_pts).ravel(), np.asarray(gamma_fit).ravel()])
    y = y[np.isfinite(y)]
    if y.size == 0:
        ax.set_ylim(-1, 1)
        return

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    span = max(1e-6, y_max - y_min)
    pad = max(min_pad, pad_frac * span)

    if allow_negative:
        ax.set_ylim(y_min - pad, y_max + pad)
    else:
        ax.set_ylim(0, y_max + pad)

# Geographical Distance Function
def haversine_oq(lon1, lat1, lon2, lat2, radians=False, earth_rad=6371.227):
    """
    Compute great-circle distance using the haversine formula.

    Parameters
    ----------
    lon1, lat1 : array_like or float
        Longitudes and latitudes of the first set of locations.
    lon2, lat2 : array_like or float
        Longitudes and latitudes of the second set of locations.
    radians : bool, default False
        If False, inputs are assumed to be in degrees and are converted to radians.
    earth_rad : float, default 6371.227
        Earth radius in kilometres.

    Returns
    -------
    distance : ndarray
        Pairwise distance matrix in kilometres with shape (nlocs1, nlocs2).

    Notes
    -----
    This function preserves the original OpenQuake-style behaviour used elsewhere
    in the codebase.
    """
    if not radians:
        cfact = np.pi / 180.
        lon1 = cfact * lon1
        lat1 = cfact * lat1
        lon2 = cfact * lon2
        lat2 = cfact * lat2

    # Number of locations in each set of points
    if not np.shape(lon1):
        nlocs1 = 1
        lon1 = np.array([lon1])
        lat1 = np.array([lat1])
    else:
        nlocs1 = np.max(np.shape(lon1))
    if not np.shape(lon2):
        nlocs2 = 1
        lon2 = np.array([lon2])
        lat2 = np.array([lat2])
    else:
        nlocs2 = np.max(np.shape(lon2))
    # Pre-allocate array
    distance = np.zeros((nlocs1, nlocs2))
    i = 0
    while i < nlocs2:
        # Perform distance calculation
        dlat = lat1 - lat2[i]
        dlon = lon1 - lon2[i]
        aval = (np.sin(dlat / 2.) ** 2.) + (np.cos(lat1) * np.cos(lat2[i]) * (np.sin(dlon / 2.) ** 2.))
        distance[:, i] = (2. * earth_rad * np.arctan2(np.sqrt(aval), np.sqrt(1 - aval))).T
        i += 1
    return distance

# Semivariogram Estimators
@njit
def matheron(x):
    """Matheron (classical) semivariogram from increments x = |z_i - z_j|.

    References
    Matheron, G. (1962): Traité de Géostatistique Appliqué, Tonne 1. Memoires de Bureau de Recherches Géologiques et Miniéres, Paris.

    Matheron, G. (1965): Les variables regionalisées et leur estimation. Editions Masson et Cie, 212 S., Paris.

    """
    if x.size == 0:
        return np.nan

    return 0.5 * np.sum(x**2) / x.size

@njit
def cross_matheron(dz1, dz2):
    """
    Classical (Matheron-style) experimental cross-semivariogram estimator.

        γ12(h) = 0.5 * mean( dz1 * dz2 )

    Parameters
    ----------
    dz1, dz2 : 1D arrays of float
        Paired increments for the two variables in a bin.

    Returns
    -------
    gamma12 : float
        Cross-semivariance estimate for this bin.
    """
    n = dz1.shape[0]
    if n == 0:
        return 0.0  # or np.nan, but we never call this with empty bins

    s = 0.0
    for k in range(n):
        s += dz1[k] * dz2[k]

    return 0.5 * (s / n)

@njit
def cressie_hawkins(x):
    """Cressie–Hawkins robust estimator.

    References
    Cressie, N., and D. Hawkins (1980): Robust estimation of the variogram. Math. Geol., 12, 115-125.

    """
    n = x.size

    if x.size == 0:
        return np.nan

    A = 0.457 + 0.494/n + 0.045/(n**2)
    return 0.5 * (np.mean(np.sqrt(x))**4) / A

@njit
def dowd(x):
    """Dowd median-based estimator.

    References
    Dowd, P. A., (1984): The variogram and kriging: Robust and resistant estimators, in Geostatistics for Natural Resources Characterization. Edited by G. Verly et al., pp. 91 - 106, D. Reidel, Dordrecht.

    """
    return 1.099 * (np.nanmedian(x)**2)

# Semivariogram Models
def spherical(h, r, c0, b=0.0):
    """
    Semivariogram: Spherical (compact support)

    Definition
    ----------
    Set a = r and x = h / a. Then
        γ(h) = b + c0 * [ 1.5 x - 0.5 x^3 ]     for 0 <= x <= 1
                b + c0                          for x  >  1

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; equals the compact-support radius a.
    c0 : float
        Partial sill (γ plateau height minus nugget).
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `h`.

    Notes
    -----
    Reaches the sill exactly at h = r (compact support).
    """

    a = r
    h = np.asarray(h, float)
    x = h / a
    part = b + c0 * (1.5*x - 0.5*x**3)
    out = np.where(h <= a, part, b + c0)
    return out

def exponential(h, r, c0, b=0.0):
    """
    Semivariogram: Exponential

    Definition
    ----------
    Use a = r / 3 (≈95% of the sill at h = r). Then
        γ(h) = b + c0 * ( 1 - exp(-h / a) )

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; mapping a = r / 3.
    c0 : float
        Partial sill.
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `h`.

    Notes
    -----
    Approaches the sill asymptotically (never exactly reaches it).
    """

    a = r / 3.0
    h = np.asarray(h, float)
    return b + c0 * (1.0 - np.exp(-h / a))

def gaussian(h, r, c0, b=0.0):
    """
    Semivariogram: Gaussian

    Definition
    ----------
    Use a = r / 2 (≈95% of the sill at h = r). Then
        γ(h) = b + c0 * ( 1 - exp( - (h / a)^2 ) )

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; mapping a = r / 2.
    c0 : float
        Partial sill.
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `h`.

    Notes
    -----
    Very smooth near the origin; faster decay than exponential.
    """

    a = r / 2.0
    h = np.asarray(h, float)
    return b + c0 * (1.0 - np.exp(-(h / a)**2))

def cubic(h, r, c0, b=0.0):
    """
    Semivariogram: Cubic (compact support)

    Definition
    ----------
    Set a = r and x = h / a. Then
        γ(h) = b + c0 * [ 7 x^2 - (35/4) x^3 + (7/2) x^5 - (3/4) x^7 ]  for 0 <= x < 1
                b + c0                                                   for x >= 1

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; equals the compact-support radius a.
    c0 : float
        Partial sill.
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `h`.

    Notes
    -----
    Compact support like spherical, with a different interior polynomial.
    """

    a = r
    h = np.asarray(h, float)
    x = h / a
    poly = 7*x**2 - (35.0/4.0)*x**3 + (7.0/2.0)*x**5 - (3.0/4.0)*x**7
    out = np.where(h < a, b + c0 * poly, b + c0)
    return out

def powered_exponential(h, r, c0, beta, b=0.0):
    """
    Semivariogram: Powered exponential (a.k.a. Stable)

    Definition
    ----------
    Use a = r / (3)^(1/beta) (≈95% of the sill at h = r). Then
        γ(h) = b + c0 * ( 1 - exp( - (h / a)^beta ) ),   0 < beta <= 2

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; mapping a = r / (3)^(1/beta).
    c0 : float
        Partial sill.
    beta : float
        Shape exponent, 0 < beta <= 2.  beta=1 → exponential, beta=2 → Gaussian.
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `h`.

    Notes
    -----
    Interpolates smoothly between exponential and Gaussian behaviors.
    """

    a = r / (3.0 ** (1.0 / beta))
    h = np.asarray(h, float)
    return b + c0 * (1.0 - np.exp(- (h / a)**beta))

def matern(h, r, c0, s, b=0.0):
    """
    Semivariogram: Matérn

    Definition
    ----------
    Set a = r / 2 and u = 2 * (h * sqrt(s)) / a. Then
        γ(h) = b + c0 * [ 1 - (2 / Γ(s)) * ((h * sqrt(s)) / a)^s * K_s( 2 * (h * sqrt(s)) / a ) ]
    where K_s is the modified Bessel function of the second kind.

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; mapping a = r / 2 (≈95% of the sill at h = r).
    c0 : float
        Partial sill.
    s : float
        Smoothness parameter (ν = s > 0). Smaller s → rougher field; large s → Gaussian-like.
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `h`.

    Notes
    -----
    Implemented with safe handling at h=0 (returns b). Requires scipy.special.kv.
    """

    a = r / 2.0
    h = np.asarray(h, float)
    u = 2.0 * (h * np.sqrt(s)) / a
    # Avoid NaNs at h=0: set gamma(0)=b
    with np.errstate(divide='ignore', invalid='ignore'):
        term = (2.0 / special.gamma(s)) * ((h * np.sqrt(s)) / a)**s * special.kv(s, u)
    out = b + c0 * (1.0 - term)
    out = np.where(h == 0.0, b, out)
    return out

def damped_cosine_angle(theta_deg, c, c0, b=0.0):
    """
    Semivariogram: Damped-cosine in angle (degrees)

    Definition
    ----------
    For angular separation θ (in degrees), define the correlation-like term
        R(θ) = cos(θ * π/180) * exp(-θ / c)
    and set
        γ(θ) = b + c0 * [ 1 - R(θ) ].

    Parameters
    ----------
    theta_deg : array-like or float
        Angular separation(s) in degrees (typical range 0–180).
    c : float
        Damping angle in degrees; larger c → slower angular decorrelation.
    c0 : float
        Partial sill.
    b : float, default 0.0
        Nugget.

    Returns
    -------
    gamma : ndarray or float
        Semivariogram values with the same shape as `theta_deg`.

    Notes
    -----
    Use only where lags are angular (e.g., directional models on a sphere).
    Not a standard Euclidean variogram model; intended for angular dependence.
    """

    theta_deg = np.asarray(theta_deg, float)
    th = np.radians(theta_deg)
    return b + c0 * (1.0 - np.cos(th) * np.exp(-theta_deg / c))

def angular_dissimilarity(theta_deg, c, c0, b=0.0):
    """
    Angular semivariogram (Padonou–Roustant, 2016) in DEGREES.

    R0(θ) = (1 + θ/c) * (1 - θ/180)^(180/c),  with θ in [0, 180].
    γ(θ)  = b + c0 * [1 - R0(θ)]

    Parameters
    ----------
    theta_deg : array_like
        Angular separation(s) in degrees.
    c : float
        Positive damping/scale parameter (>0).
    c0 : float
        Partial sill (>=0).
    b : float, default 0.0
        Nugget (>=0).

    Returns
    -------
    gamma : ndarray
        Semivariogram values with the same shape as `theta_deg`.
    """
    theta = np.asarray(theta_deg, dtype=float)
    # clamp to valid domain [0, 180]
    th = np.clip(theta, 0.0, 180.0)

    c = float(c)
    if c <= 0.0:
        raise ValueError("Parameter c must be > 0 for angular_dissimilarity.")

    # base in [0,1]
    base = np.clip(1.0 - th / 180.0, 0.0, 1.0)
    exponent = 180.0 / c
    pref = 1.0 + (th / c)

    # stable power: base**exponent where base>0, else 0
    pow_term = np.where(base > 0.0, np.power(base, exponent), 0.0)
    R0 = pref * pow_term  # correlation kernel in [0,1]

    return b + c0 * (1.0 - R0)

VARIOGRAM_MODELS = {
    "spherical": spherical,
    "exponential": exponential,
    "gaussian": gaussian,
    "cubic": cubic,
    "powered_exponential": powered_exponential,
    "matern": matern,
    "damped_cosine_angle": damped_cosine_angle,
    "angular_dissimilarity": angular_dissimilarity,
}


# Define Fitting Weights
def compute_distance_weights(h_lag, n_j, weight_type='inverse-linear weighting', weight_params=None):
    """
    Compute lag-bin weights for model fitting.

    The returned weights are applied at the bin level in the weighted least-squares
    objective. Most schemes combine a distance-decay term with the number of pairs
    falling in the bin.

    Parameters
    ----------
    h_lag : array_like, shape (k,)
        Lag-bin centres.
    n_j : array_like, shape (k,)
        Number of pairs in each lag bin.
    weight_type : {'inverse-linear weighting', 'inverse-linear squared weighting',
                   'exponential weighting', 'powered weighting',
                   'linear weighting', None, 'ols'}, default 'inverse-linear weighting'
        Weighting rule used to construct the bin weights.
    weight_params : list, tuple, dict, or None, default None
        Parameters controlling the chosen weighting rule.

        If a sequence is provided, the expected order is [b, alpha].
        If a dictionary is provided, the expected keys are {'b', 'alpha'}.

        The parameter `alpha` is only used for 'powered weighting'.

    Returns
    -------
    weights : ndarray, shape (k,)
        Weight assigned to each lag bin.

    Raises
    ------
    ValueError
        If the weighting scheme is unknown or required parameters are missing.
    """
    h_lag = np.asarray(h_lag, float)
    n_j = np.asarray(n_j, float)

    b = None
    alpha = None

    if isinstance(weight_params, dict):
        b = weight_params.get("b", None)
        alpha = weight_params.get("alpha", None)
    elif weight_params is not None:
        wp = list(weight_params)
        if len(wp) >= 1:
            b = wp[0]
        if len(wp) >= 2:
            alpha = wp[1]

    if weight_type == 'inverse-linear weighting':
        if b is None or b <= 0:
            raise ValueError("inverse-linear weighting requires weight_params['b'] > 0")
        w = n_j / (1.0 + h_lag / b)

    elif weight_type == 'exponential weighting':
        if b is None or b <= 0:
            raise ValueError("exponential weighting requires weight_params['b'] > 0")
        w = n_j * np.exp(-h_lag / b)

    elif weight_type == 'powered weighting':
        if b is None or b <= 0 or alpha is None:
            raise ValueError("powered weighting requires weight_params with b > 0 and alpha")
        w = n_j * (1.0 + h_lag / b) ** (-alpha)

    elif weight_type == 'linear weighting':
        w = n_j * np.ones_like(h_lag, dtype=float)

    elif weight_type == 'inverse-linear squared weighting':
        w = np.where(h_lag > 0.0, n_j / h_lag**2, 0.0)

    elif weight_type is None or weight_type == 'ols':
        w = np.ones_like(h_lag, dtype=float)

    else:
        raise ValueError(
            "Invalid weight_type: choose None/'ols', 'inverse-linear weighting', "
            "'inverse-linear squared weighting', 'exponential weighting', "
            "'powered weighting' or 'linear weighting'"
        )

    return w

# Objective Function(s) for Fitting
def _expand_theta_fixed_total_sill(model_type, theta_free):
    """
    Expand the reduced parameter vector used under the constraint c0 + b = 1.

    When the total sill is fixed to 1 and the nugget is free, the optimizer works
    with a reduced parameter vector. This helper reconstructs the full parameter
    vector expected by the variogram model.

    Parameters
    ----------
    model_type : str
        Name of the variogram model.
    theta_free : array_like
        Reduced parameter vector used in the constrained optimisation.

    Returns
    -------
    theta_full : list[float]
        Full parameter vector in the order expected by the selected model.
    """
    th = list(np.asarray(theta_free, float).ravel())

    if model_type in ("spherical", "exponential", "gaussian", "cubic"):
        # full: (r, c0, b)
        r, b = th
        c0 = 1.0 - b
        return [r, c0, b]

    elif model_type == "powered_exponential":
        # full: (r, c0, beta, b)
        r, beta, b = th
        c0 = 1.0 - b
        return [r, c0, beta, b]

    elif model_type == "matern":
        # full: (r, c0, s, b)
        r, s, b = th
        c0 = 1.0 - b
        return [r, c0, s, b]

    elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
        # full: (c, c0, b)
        c, b = th
        c0 = 1.0 - b
        return [c, c0, b]

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _compress_init_bounds_fixed_total_sill(model_type, x0_full, bounds_full):
    """
    Convert full initial values and bounds to the reduced form used when c0 + b = 1.

    This is the inverse companion to `_expand_theta_fixed_total_sill()`. It removes
    the redundant sill parameter so the optimiser only sees the free parameters.

    Parameters
    ----------
    model_type : str
        Name of the variogram model.
    x0_full : sequence of float
        Initial parameter vector in the full model parameterisation.
    bounds_full : sequence of tuple
        Bounds in the full model parameterisation.

    Returns
    -------
    x0 : list[float]
        Reduced initial parameter vector.
    bounds : list[tuple]
        Reduced bounds aligned with `x0`.
    """
    x0_full = list(np.asarray(x0_full, float).ravel())
    bounds_full = list(bounds_full)

    b_bounds = (0.0, 1.0)

    if model_type in ("spherical", "exponential", "gaussian", "cubic"):
        # full: (r, c0, b) -> free: (r, b)
        x0 = [x0_full[0], np.clip(x0_full[2], 0.0, 1.0)]
        bounds = [bounds_full[0], b_bounds]

    elif model_type == "powered_exponential":
        # full: (r, c0, beta, b) -> free: (r, beta, b)
        x0 = [x0_full[0], x0_full[2], np.clip(x0_full[3], 0.0, 1.0)]
        bounds = [bounds_full[0], bounds_full[2], b_bounds]

    elif model_type == "matern":
        # full: (r, c0, s, b) -> free: (r, s, b)
        x0 = [x0_full[0], x0_full[2], np.clip(x0_full[3], 0.0, 1.0)]
        bounds = [bounds_full[0], bounds_full[2], b_bounds]

    elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
        # full: (c, c0, b) -> free: (c, b)
        x0 = [x0_full[0], np.clip(x0_full[2], 0.0, 1.0)]
        bounds = [bounds_full[0], b_bounds]

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return x0, bounds


def _objective_func_fixed_total_sill(theta_free, h, g, weights, model_type, semivariomodel_fn):
    """
    Objective under the constraint c0 + b = 1.
    """
    theta_full = _expand_theta_fixed_total_sill(model_type, theta_free)
    return objective_func(theta_full, h, g, weights, semivariomodel_fn)

def objective_func(params, h, gamma, weights, semivario_fn):

    """
    Weighted least-squares objective used for variogram fitting.

    The objective is

        sum_i w_i [gamma_i - model(h_i; theta)]^2.

    Parameters
    ----------
    params : sequence of float
        Model parameters in the order expected by `semivario_fn`.
    h : array_like, shape (k,)
        Lag-bin centres.
    gamma : array_like, shape (k,)
        Experimental ordinates at the bin centres.
    weights : array_like, shape (k,)
        Bin weights.
    semivario_fn : callable
        Model function with signature `semivario_fn(h, *params)`.

    Returns
    -------
    float
        Weighted sum of squared residuals.
    """

    gamma_pred = semivario_fn(h, *params)
    return np.sum(weights * (gamma - gamma_pred)**2)

def make_init_and_bounds(model, h, gamma, xmax_factor=2.0, fix_nugget=True, fix_sill=False):
    """
    Build initial values and parameter bounds for a chosen variogram model.

    This is an internal helper used by the fitting routines. At this helper level,
    `fix_sill=True` means the partial sill parameter `c0` is fixed at 1. In the
    higher-level fitting functions, additional logic may instead enforce the total
    sill constraint `c0 + b = 1` when the nugget is free.

    Parameters
    ----------
    model : {'spherical', 'exponential', 'gaussian', 'cubic',
             'powered_exponential', 'matern', 'damped_cosine_angle',
             'angular_dissimilarity'}
        Variogram model name.
    h : array_like, shape (k,)
        Lag-bin centres.
    gamma : array_like, shape (k,)
        Experimental ordinates at the lag-bin centres.
    xmax_factor : float or None, default 2.0
        Multiplier used to cap the upper bound of the range-like parameter.
        If None, no upper bound is imposed.
    fix_nugget : bool, default True
        If True, fix the nugget parameter `b` at 0.
    fix_sill : bool, default False
        If True, fix the partial sill parameter `c0` at 1 within this helper.

    Returns
    -------
    x0 : tuple
        Initial parameter vector.
    bounds : tuple of tuple
        Bounds aligned with `x0`.

    Notes
    -----
    Range-like parameters are lower-bounded away from zero. When `xmax_factor`
    is not None, they are upper-bounded by `xmax_factor * max(h)`; when None,
    no upper bound is imposed.
    """

    h = np.asarray(h, float).ravel()
    g = np.asarray(gamma, float).ravel()

    # robust lag scales
    mask_pos = np.isfinite(h) & (h > 0)
    h_min = float(np.nanmin(h[mask_pos])) if np.any(mask_pos) else 1.0
    h_max = float(np.nanmax(h[mask_pos])) if np.any(mask_pos) else 1.0

    # simple inits
    r0 = 0.25 * h_max                       # range start
    b0 = float(np.nanmin(g))               # nugget start
    c0 = max(float(np.nanmax(g) - b0), 1e-9)  # partial sill

    # range bounds: positive; optionally upper-capped by xmax_factor*max(h)
    r_lo = max(1e-3, 0.25 * h_min)
    r_hi = (
        None if xmax_factor is None
        else xmax_factor * h_max if np.isfinite(h_max) and h_max > 0
        else None
    )
    r_bounds = (r_lo, r_hi)

    if model in ("spherical", "exponential", "gaussian", "cubic"):
        x0 = (r0, c0, 0.0 if fix_nugget else b0)
        bounds = (
            r_bounds,                                           # r
            (1.0, 1.0) if fix_sill else (0.0, None),           # c0
            (0.0, 0.0) if fix_nugget else (0.0, None),         # b
        )

    elif model == "powered_exponential":
        x0 = (r0, c0, 1.0, 0.0 if fix_nugget else b0)           # (r, c0, beta, b)
        bounds = (
            r_bounds,                                           # r
            (1.0, 1.0) if fix_sill else (0.0, None),           # c0
            (1e-2, 2.0),                                       # beta
            (0.0, 0.0) if fix_nugget else (0.0, None),         # b
        )

    elif model == "matern":
        x0 = (r0, c0, 0.5, 0.0 if fix_nugget else b0)           # (r, c0, s, b)
        bounds = (
            r_bounds,                                           # r
            (1.0, 1.0) if fix_sill else (0.0, None),           # c0
            (1e-3, 5.0),                                       # s (=nu)
            (0.0, 0.0) if fix_nugget else (0.0, None),         # b
        )

    elif model in ("damped_cosine_angle", "angular_dissimilarity"):
        # h must be in DEGREES here (0..180)
        deg_cap = 180.0

        mask_pos = np.isfinite(h) & (h > 0)
        h_min = float(np.nanmin(h[mask_pos])) if np.any(mask_pos) else 1.0
        h_max = float(np.nanmax(h[mask_pos])) if np.any(mask_pos) else 1.0

        # initial guess for angular scale (degrees)
        c_init = max(1e-3, 0.5 * h_max)
        c_lo = max(1e-3, 0.5 * h_min)

        # per-model cap; xmax_factor=None removes the upper bound
        if xmax_factor is None:
            c_hi = None
        else:
            if model == "damped_cosine_angle":
                model_factor = xmax_factor  # e.g., 2.0
            else:  # "angular_dissimilarity"
                model_factor = min(xmax_factor, 1.0)

            # cap by data AND domain
            c_hi_raw = model_factor * h_max if (np.isfinite(h_max) and h_max > 0.0) else deg_cap
            c_hi = min(deg_cap, c_hi_raw)

            # guard against degenerate ranges (tiny/identical angles)
            if not np.isfinite(c_hi) or c_hi <= c_lo:
                c_hi = c_lo * 1.01

        # make sure the initial guess is feasible
        c_init = float(max(c_init, c_lo) if c_hi is None else np.clip(c_init, c_lo, c_hi))

        # (c_deg, c0, b) for variogram family
        x0 = (c_init, 1.0 if fix_sill else c0, 0.0 if fix_nugget else b0)
        bounds = (
            (c_lo, c_hi),  # c_deg (scale in degrees)
            (1.0, 1.0) if fix_sill else (0.0, None),  # c0 (partial sill)
            (0.0, 0.0) if fix_nugget else (0.0, None),  # b  (nugget)
        )

    else:
        raise ValueError("Unknown model")

    return x0, bounds

# R2 and Packing Semivariogram model parameters
def r2_score_weighted(y, yhat, w=None):
    """
    Weighted coefficient of determination, R^2.

    Computes
        R^2_w = 1 - SSE_w / SST_w
    where
        SSE_w = Σ_i w_i (y_i - ŷ_i)^2
        SST_w = Σ_i w_i (y_i - ȳ_w)^2
        ȳ_w   = (Σ_i w_i y_i) / (Σ_i w_i)

    If `w` is None, all weights are treated as 1 (ordinary R^2).

    Parameters
    ----------
    y : array-like, shape (n,) or (n, 1)
        Observed values at bin centers (or targets in general).
    yhat : array-like, shape (n,) or (n, 1)
        Model predictions at the same locations.
    w : array-like, shape (n,), optional
        Nonnegative weights (e.g., pair counts, or distance-decay × counts).
        If None, uses equal weights.

    Returns
    -------
    r2 : float
        Weighted R^2 in (-inf, 1]. Returns `np.nan` if the weighted variance
        `SST_w` is zero (e.g., all `y` identical under the weights).

    Notes
    -----
    • When `w ≡ 1`, R^2_w reduces to ordinary R^2.
    • For variogram/correlogram fitting, a common choice is `w = N(h)` (pair
      counts) or `w = N(h) × decay(h)` to emphasize short lags.
    • R^2 measures goodness of fit relative to the (weighted) mean, not absolute
      error magnitude.
    """

    y = np.asarray(y, float).ravel()
    yhat = np.asarray(yhat, float).ravel()
    if w is None:
        ybar = np.mean(y)
        ss_res = np.sum((y - yhat)**2)
        ss_tot = np.sum((y - ybar)**2)
    else:
        w = np.asarray(w, float).ravel()
        wsum = np.sum(w)
        if wsum == 0:
            return np.nan
        ybar = np.sum(w * y) / wsum
        ss_res = np.sum(w * (y - yhat)**2)
        ss_tot = np.sum(w * (y - ybar)**2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

def pack_params(model_type, theta):

    """
    Pack a fitted parameter vector into a named dictionary.

    The returned dictionary uses parameter names consistent with the selected model,
    which makes later plotting, reporting, and transformation steps easier to read.

    Parameters
    ----------
    model_type : str
        Name of the fitted variogram model.
    theta : sequence of float
        Parameter vector in the order expected by that model.

    Returns
    -------
    params : dict
        Dictionary mapping parameter names to fitted values.
    """

    if model_type in ("spherical", "exponential", "gaussian", "cubic"):
        names = ("r", "c0", "b")
    elif model_type == "powered_exponential":
        names = ("r", "c0", "beta", "b")
    elif model_type == "matern":
        names = ("r", "c0", "s", "b")
    elif model_type in ("damped_cosine_angle","angular_dissimilarity"):
        names = ("c", "c0", "b")          # c = damping (degrees)
    else:
        raise ValueError("Unknown model_type")
    return {k: float(v) for k, v in zip(names, theta)}

def theta_from_params(params, model_type):
    """
    Unpack in the same order expected by VARIOGRAM_MODELS signatures.
    """
    if model_type in ("spherical","exponential","gaussian","cubic"):
        order = ("r","c0","b")
    elif model_type == "powered_exponential":
        order = ("r","c0","beta","b")
    elif model_type == "matern":
        order = ("r","c0","s","b")
    elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
        order = ("c","c0","b")     # damping c (deg), c0, b
    else:
        raise ValueError("Unknown model_type")
    return [float(params[k]) for k in order]

def _validate_transform(transform):
    if transform not in (None, "correlation"):
        raise ValueError("transform must be None or 'correlation'")


def _get_total_sill_from_params(params, eps=1e-12):
    """
    Extract the total sill c0 + b from a parameter dictionary.

    Parameters
    ----------
    params : dict
        Parameter dictionary expected to contain at least `c0` and optionally `b`.
    eps : float, default 1e-12
        Small tolerance used to reject zero or negative sill values.

    Returns
    -------
    sill : float
        Total sill c0 + b.

    Raises
    ------
    ValueError
        If the total sill is missing, non-finite, or not strictly positive.
    """
    params = {} if params is None else dict(params)
    c0 = float(params.get("c0", np.nan))
    b = float(params.get("b", 0.0))
    sill = c0 + b

    if not np.isfinite(sill) or sill <= eps:
        raise ValueError("Total sill c0 + b must be finite and > 0 for correlation transform.")
    return sill


def _gamma_to_correlation(gamma, sill):
    """
    Convert semivariogram ordinates to correlation ordinates.

    The transformation is

        rho(h) = 1 - gamma(h) / sill.

    Parameters
    ----------
    gamma : array_like
        Semivariogram ordinates.
    sill : float
        Positive sill used for normalization.

    Returns
    -------
    rho : ndarray
        Correlation ordinates on the same shape as `gamma`.
    """
    gamma = np.asarray(gamma, float)
    return 1.0 - gamma / float(sill)


def _pack_corr_params_from_vario(model_type, params, eps=1e-12):
    """
    Normalize fitted semivariogram parameters into correlation form.

    The range and shape parameters are left unchanged. The sill-related parameters
    are rescaled so that

        c0 + b = 1.

    Parameters
    ----------
    model_type : str
        Name of the fitted model. Included for interface consistency.
    params : dict
        Fitted semivariogram parameters.
    eps : float, default 1e-12
        Tolerance passed to the sill check.

    Returns
    -------
    params_corr : dict
        Parameter dictionary in normalized correlation form.
    """
    p = dict(params)
    sill = _get_total_sill_from_params(p, eps=eps)

    p["c0"] = float(p["c0"]) / sill
    p["b"]  = float(p["b"])  / sill
    return p


def _renormalize_correlation_params(params, eps=1e-12):
    """
    Used only for aggregated mean/median params in summary plots so that
    the correlation-form params remain on the c0 + b = 1 constraint.
    """
    p = dict(params)
    if ("c0" in p) and ("b" in p):
        s = float(p["c0"]) + float(p["b"])
        if np.isfinite(s) and s > eps:
            p["c0"] = float(p["c0"]) / s
            p["b"]  = float(p["b"])  / s
    return p


def _evaluate_model_from_params(model_type, h, params, transform=None):
    """
    Evaluate a fitted model from its parameter dictionary.

    Parameters
    ----------
    model_type : str
        Name of the fitted model.
    h : array_like
        Lag values at which the model should be evaluated.
    params : dict
        Parameter dictionary for the selected model.
    transform : {None, 'correlation'}, default None
        If None, evaluate the model in semivariogram space.
        If 'correlation', evaluate the normalized correlation-form model.

    Returns
    -------
    y : ndarray
        Model ordinates evaluated at `h`.

    Notes
    -----
    For `transform='correlation'`, `params` are assumed to already be normalized so
    that c0 + b = 1.
    """
    h = np.asarray(h, float)
    theta = theta_from_params(params, model_type)
    gamma_like = VARIOGRAM_MODELS[model_type](h, *theta)

    if transform is None:
        return gamma_like

    elif transform == "correlation":
        # Since c0+b=1 in the normalized correlation-form params,
        # the positive-lag correlation is just 1 - gamma(h).
        rho = 1.0 - gamma_like

        # exact zero-lag value is 1, not the 0+ limit
        rho0 = float(params.get("c0", 0.0)) + float(params.get("b", 0.0))
        rho = np.where(h == 0.0, rho0, rho)
        return rho

    else:
        raise ValueError("transform must be None or 'correlation'")


def _plot_correlation_model_piecewise(ax, x, y, params, color="k", lw=2.0, ls="-",
                                      label=None, zorder=4, alpha_plot=1.0,
                                      show_zero_point=True, jump_ls=":"):
    """
    Plot a correlation model with explicit nugget discontinuity:

        rho(0)  = 1
        rho(0+) = 1 - b

    Here params are assumed to be in normalized correlation form:
        c0 + b = 1
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    b0 = float(params.get("b", 0.0))
    has_nugget = np.isfinite(b0) and (b0 > 1e-12)

    pos = x > 0

    if has_nugget:
        ax.plot(
            x[pos], y[pos],
            color=color, lw=lw, ls=ls, label=label,
            zorder=zorder, alpha=alpha_plot
        )

        ax.plot(
            [0.0, 0.0], [1.0, 1.0 - b0],
            color=color, lw=max(1.0, lw * 0.8), ls=jump_ls,
            zorder=zorder, alpha=alpha_plot
        )

        if show_zero_point:
            ax.plot(
                0.0, 1.0, "o",
                ms=4, mfc="white", mec=color,
                zorder=zorder + 0.1, alpha=alpha_plot
            )
    else:
        ax.plot(
            x, y,
            color=color, lw=lw, ls=ls, label=label,
            zorder=zorder, alpha=alpha_plot
        )

# Pair construction and binning helpers
def _make_lag_axis(nmax, bin_size, lag_repr="center", max_distance=None):
    """Return representative lags for ``nmax`` equal-width bins.

    Bins are ``[k * bin_size, (k + 1) * bin_size)``, with the last bin
    truncated at ``max_distance`` when supplied. The upper endpoint is
    inclusive for pairs exactly at ``max_distance``.

    Parameters
    ----------
    nmax : int
        Number of lag bins.
    bin_size : float
        Bin width in the units of the distance metric.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Use bin midpoint ('center') or upper boundary ('edge'/'upper').
    max_distance : float or None, default None
        Maximum retained lag; also the upper edge of a truncated last bin.

    Returns
    -------
    ndarray, shape (nmax,)
        Representative lag of each bin.
    """
    lag_repr = str(lag_repr).lower().strip()
    lower = np.arange(nmax, dtype=float) * float(bin_size)
    upper = lower + float(bin_size)
    if max_distance is not None:
        upper = np.minimum(upper, float(max_distance))
    if lag_repr == "center":
        return (lower + upper) / 2.0
    if lag_repr in ("edge", "upper"):
        return upper
    raise ValueError("lag_repr must be one of {'center', 'edge', 'upper'}.")

def _prepare_balltree_lag_search(
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    balltree_leaf_size=40,
):
    """
    Prepare a BallTree and its query radius for one of the supported lag metrics.

    This helper centralizes the coordinate conversion used by the pair-building
    and streaming variogram routines. The BallTree search radius intentionally
    retains the existing buffer

        max_distance + 0.5 * bin_size

    so that candidate pairs close to the requested outer lag boundary are not
    omitted by the neighbour search. Distances are still checked against
    `max_distance` after conversion back to the user-facing lag units, so the
    experimental semivariogram retains the same formal maximum lag.

    Parameters
    ----------
    coordinates : array_like, shape (n, d) or (n,)
        Observation coordinates.

        - ``geographic``: two columns ordered as latitude and longitude in
          decimal degrees.
        - ``cartesian``: two columns containing x and y coordinates.
        - ``euclidean``: one or more columns in a common linear coordinate
          system.
        - ``angular``: one angle in degrees per observation.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used by the variogram calculation. ``geographical`` is
        accepted as an alias of ``geographic``.
    max_distance : float
        Maximum lag retained by the experimental semivariogram, expressed in
        kilometres for geographic coordinates, coordinate units for linear
        coordinates, or degrees for angular coordinates.
    bin_size : float
        Width of the equal-width lag bins in the same units as
        `max_distance`.
    balltree_leaf_size : int, default 40
        Leaf size passed to :class:`sklearn.neighbors.BallTree`.

    Returns
    -------
    tree : sklearn.neighbors.BallTree
        BallTree constructed in the metric space used for neighbour queries.
    points : ndarray, shape (n, q)
        Coordinates supplied to the BallTree. Geographic coordinates are in
        radians; angular coordinates are represented on the unit circle.
    search_radius : float
        Radius passed to ``BallTree.query_radius`` in the BallTree metric.
    normalized_distance_type : str
        Normalized distance-type label used to convert returned distances back
        to the user-facing lag units.

    Notes
    -----
    Geographic searches use the haversine metric and an Earth radius of
    6371.227 km, consistent with the rest of this module. Angular searches map
    each angle to ``(cos(theta), sin(theta))`` and query using chord distance;
    this avoids constructing an ``n x n`` angular-distance matrix.
    """
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim == 1:
        coords = coords.reshape(-1, 1)

    if coords.ndim != 2:
        raise ValueError(
            "coordinates must be a one- or two-dimensional numeric array."
        )
    if coords.shape[0] < 2:
        raise ValueError("Need at least two coordinates to construct spatial pairs.")
    if not np.all(np.isfinite(coords)):
        raise ValueError("coordinates contain NaN or infinite values.")
    if float(max_distance) <= 0.0:
        raise ValueError("max_distance must be > 0.")
    if float(bin_size) <= 0.0:
        raise ValueError("bin_size must be > 0.")
    if int(balltree_leaf_size) < 1:
        raise ValueError("balltree_leaf_size must be a positive integer.")

    dt = str(distance_type).lower().strip()
    if dt == "geographical":
        dt = "geographic"

    earth_rad = 6371.227
    search_distance = float(max_distance) + 0.5 * float(bin_size)

    if dt == "geographic":
        if coords.shape[1] != 2:
            raise ValueError(
                "geographic coordinates must have shape (n, 2): latitude, longitude."
            )

        points = np.deg2rad(coords[:, [0, 1]])
        tree = BallTree(
            points,
            metric="haversine",
            leaf_size=int(balltree_leaf_size),
        )
        search_radius = search_distance / earth_rad

    elif dt == "cartesian":
        if coords.shape[1] != 2:
            raise ValueError(
                "cartesian coordinates must have shape (n, 2): (x, y)."
            )

        points = coords
        tree = BallTree(
            points,
            metric="euclidean",
            leaf_size=int(balltree_leaf_size),
        )
        search_radius = search_distance

    elif dt == "euclidean":
        points = coords
        tree = BallTree(
            points,
            metric="euclidean",
            leaf_size=int(balltree_leaf_size),
        )
        search_radius = search_distance

    elif dt == "angular":
        if coords.shape[1] != 1:
            raise ValueError(
                "angular distance requires one angular coordinate per row."
            )

        theta = np.deg2rad(coords[:, 0])
        points = np.column_stack([np.cos(theta), np.sin(theta)])
        tree = BallTree(
            points,
            metric="euclidean",
            leaf_size=int(balltree_leaf_size),
        )

        angular_search_distance = min(search_distance, 180.0)
        search_radius = 2.0 * np.sin(
            np.deg2rad(angular_search_distance) / 2.0
        )

    else:
        raise ValueError(
            "distance_type must be 'geographic', 'cartesian', "
            "'euclidean', or 'angular'."
        )

    return tree, points, float(search_radius), dt

def _convert_balltree_distances(distances, distance_type):
    """
    Convert BallTree distances back to the lag units used by the public API.

    Parameters
    ----------
    distances : array_like
        Distances returned by ``BallTree.query_radius``.
    distance_type : {'geographic', 'geographical', 'cartesian',
                 'euclidean', 'angular'}
        Normalized distance-type label returned by
        `_prepare_balltree_lag_search`.

    Returns
    -------
    converted : ndarray
        Distances in kilometres for geographic coordinates, degrees for angular
        coordinates, or unchanged coordinate units for cartesian/euclidean
        coordinates.
    """
    d = np.asarray(distances, dtype=float)

    if distance_type == "geographic":
        return d * 6371.227

    if distance_type == "angular":
        chord = np.clip(d, 0.0, 2.0)
        return np.rad2deg(2.0 * np.arcsin(0.5 * chord))

    return d

def _iter_unique_balltree_pairs(
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Yield unique ``i < j`` neighbour pairs in memory-bounded query chunks.

    The original implementation queried every observation at once, causing
    ``BallTree.query_radius`` to return object arrays containing the complete
    neighbour graph before any per-point filtering occurred. This generator
    instead queries only `query_chunk_size` source observations at a time and
    yields ordinary arrays for that chunk. Consequently, downstream routines
    can either concatenate the chunks when individual pairs are required or
    aggregate directly into lag bins without ever storing the complete pair
    set.

    Parameters
    ----------
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify neighbouring observations.
    max_distance : float
        Maximum lag ultimately retained. The BallTree query itself uses
        ``max_distance + 0.5 * bin_size``; returned distances are then checked
        against `max_distance` in user-facing units.
    bin_size : float
        Lag-bin width. It contributes to the retained BallTree search buffer.
    balltree_leaf_size : int, default 40
        Leaf size used when constructing the BallTree.
    max_neighbors : int or None, default None
        Optional number of nearest forward neighbours retained for each source
        observation after enforcing ``j > i`` and the maximum lag. This is an
        approximation intended to reduce the total number of retained pairs.
        Because the cap is applied per source observation, results can depend on
        row ordering when this option is used.
    query_chunk_size : int, default 512
        Number of source observations submitted to each `query_radius` call.
        Lower values reduce peak memory at the expense of additional query
        overhead. Values between 64 and 512 are generally appropriate for large
        datasets, depending on neighbour density.

    Yields
    ------
    i_idx : ndarray of int64
        Source indices for one chunk of unique pairs.
    j_idx : ndarray of int64
        Target indices satisfying ``j_idx > i_idx``.
    distances : ndarray of float
        Pair distances in the public lag units.

    Notes
    -----
    `query_chunk_size` limits the size of the BallTree result held at one time.
    `max_neighbors` limits retained pairs only after each chunk query has been
    returned; it should therefore not be treated as the primary peak-memory
    control.
    """
    tree, points, search_radius, dt = _prepare_balltree_lag_search(
        coordinates,
        distance_type,
        max_distance,
        bin_size,
        balltree_leaf_size=balltree_leaf_size,
    )

    n = points.shape[0]
    query_chunk_size = int(query_chunk_size)
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be a positive integer.")

    if max_neighbors is not None:
        max_neighbors = int(max_neighbors)
        if max_neighbors < 1:
            raise ValueError(
                "max_neighbors must be None or a positive integer."
            )

    distance_limit = float(max_distance)
    distance_tolerance = (
        32.0 * np.finfo(float).eps * max(1.0, abs(distance_limit))
    )

    for start in range(0, n, query_chunk_size):
        stop = min(start + query_chunk_size, n)

        ind_list, dist_list = tree.query_radius(
            points[start:stop],
            r=search_radius,
            return_distance=True,
            sort_results=(max_neighbors is not None),
        )

        i_parts = []
        j_parts = []
        distance_parts = []

        for local_i, (indices, raw_distances) in enumerate(
            zip(ind_list, dist_list)
        ):
            i = start + local_i
            indices = np.asarray(indices, dtype=np.int64)
            raw_distances = np.asarray(raw_distances, dtype=float)

            forward = indices > i
            if not np.any(forward):
                continue

            js = indices[forward]
            d_ij = _convert_balltree_distances(
                raw_distances[forward], dt
            )

            within_limit = d_ij <= distance_limit + distance_tolerance
            if not np.any(within_limit):
                continue

            js = js[within_limit]
            d_ij = d_ij[within_limit]

            if max_neighbors is not None:
                js = js[:max_neighbors]
                d_ij = d_ij[:max_neighbors]

            if js.size == 0:
                continue

            i_parts.append(np.full(js.size, i, dtype=np.int64))
            j_parts.append(js)
            distance_parts.append(d_ij)

        del ind_list, dist_list

        if i_parts:
            yield (
                np.concatenate(i_parts),
                np.concatenate(j_parts),
                np.concatenate(distance_parts),
            )

def _build_pair_arrays(
    values,
    coords,
    distance_type,
    max_distance,
    bin_size,
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Construct unique pair-distance and absolute-increment arrays in chunks.

    This is the memory-safer replacement for the original `_build_pair_arrays`.
    It uses the shared chunked BallTree iterator for every supported distance
    type, including angular lags, and never falls back to an ``n x n`` dense
    distance matrix.

    The function still returns complete pair arrays because `variofit` requires
    individual pairs for robust estimators and pair/point bootstrap resampling.
    Thus, its final memory requirement remains proportional to the number of
    retained pairs. The chunked query primarily prevents the neighbour-search
    result itself from being materialized for all observations simultaneously.
    The fully streaming Matheron implementation used by `multicrossvariofit`
    avoids storing the complete pair set altogether.

    Parameters
    ----------
    values : array_like, shape (n,)
        Observation values.
    coords : array_like
        Coordinates associated with the observations.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to construct spatial pairs.
    max_distance : float
        Maximum lag retained by the experimental semivariogram.
    bin_size : float
        Lag-bin width. The BallTree search radius remains
        ``max_distance + 0.5 * bin_size``.
    balltree_leaf_size : int, default 40
        Leaf size used by BallTree.
    max_neighbors : int or None, default None
        Optional cap on the nearest forward neighbours retained per source
        observation.
    query_chunk_size : int, default 512
        Number of source observations queried at one time. Reduce this value
        when the spatial network is dense and each observation has many
        neighbours inside the search radius.

    Returns
    -------
    distances : ndarray, shape (n_pairs,)
        Distances for finite-valued unique pairs satisfying ``i < j``.
    increments : ndarray, shape (n_pairs,)
        Absolute increments ``|z_i - z_j|`` for the same pairs.

    Notes
    -----
    If no finite-valued pairs are found, two empty arrays are returned. The
    downstream binning function will then issue the existing no-pairs error.
    """
    values = np.asarray(values, dtype=float).ravel()
    coords = np.asarray(coords, dtype=float)

    if values.shape[0] != coords.shape[0]:
        raise ValueError(
            "values and coords must contain the same number of rows."
        )

    distance_parts = []
    increment_parts = []

    for i_idx, j_idx, distances in _iter_unique_balltree_pairs(
        coords,
        distance_type,
        max_distance,
        bin_size,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    ):
        finite = np.isfinite(values[i_idx]) & np.isfinite(values[j_idx])
        if not np.any(finite):
            continue

        i_use = i_idx[finite]
        j_use = j_idx[finite]

        distance_parts.append(distances[finite])
        increment_parts.append(np.abs(values[i_use] - values[j_use]))

    if not distance_parts:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    return np.concatenate(distance_parts), np.concatenate(increment_parts)

def _binned_semivariogram_from_pairs(
    d,
    dz,
    bin_size,
    max_distance,
    estimator_type,
    semivarioest_fn,
    lag_repr="center",
):
    """
    Bin pairwise distances and increments into experimental semivariogram ordinates.

    Pair membership is defined by interval binning:
        bin k contains distances in [k*bin_size, (k+1)*bin_size),
    with the final bin capped at `max_distance`.

    Parameters
    ----------
    d : array_like
        Pairwise distances.
    dz : array_like
        Pairwise increments |z_i - z_j|.
    bin_size : float
        Bin width.
    max_distance : float
        Maximum retained lag distance.
    estimator_type : {'Matheron', 'CressieHawkins', 'Dowd'}
        Experimental semivariogram estimator.
    semivarioest_fn : callable
        Bin-level estimator used when `estimator_type != "Matheron"`.
    lag_repr : {"center", "edge", "upper"}, default "center"
        Representative lag attached to each bin:
        - "center": midpoint of [k*bin_size, (k+1)*bin_size)
        - "edge"/"upper": upper edge of [k*bin_size, (k+1)*bin_size)

    Returns
    -------
    h_full : ndarray, shape (nmax, 1)
        Representative lag values for all bins.
    counts_full : ndarray, shape (nmax, 1)
        Pair counts for all bins.
    gamma_full : ndarray, shape (nmax, 1)
        Experimental semivariance for all bins; NaN for empty bins.
    h_valid : ndarray, shape (k, 1)
        Representative lag values for non-empty bins.
    counts_valid : ndarray, shape (k, 1)
        Pair counts for non-empty bins.
    gamma_valid : ndarray, shape (k, 1)
        Experimental semivariance for non-empty bins.
    """
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    d = np.asarray(d, dtype=float).ravel()
    dz = np.asarray(dz, dtype=float).ravel()

    if d.shape != dz.shape:
        raise ValueError("d and dz must have the same shape.")

    mask = np.isfinite(d) & np.isfinite(dz) & (d >= 0.0) & (d <= float(max_distance))
    if not np.any(mask):
        raise ValueError(
            "No pair distances fell into [0, max_distance]; check max_distance/bin_size."
        )

    d_use = d[mask]
    dz_use = dz[mask]

    bin_idx = np.floor(d_use / float(bin_size)).astype(int)
    bin_idx = np.minimum(bin_idx, nmax - 1)

    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)
    counts = np.bincount(bin_idx, minlength=nmax).astype(float)

    gamma_full = np.full(nmax, np.nan, dtype=float)

    if estimator_type == "Matheron":
        sum_w = np.bincount(bin_idx, weights=0.5 * dz_use**2, minlength=nmax)
        with np.errstate(invalid="ignore", divide="ignore"):
            gamma_full = sum_w / counts
        gamma_full[counts == 0] = np.nan
    else:
        for k in range(nmax):
            mask_k = (bin_idx == k)
            if not np.any(mask_k):
                continue
            gamma_full[k] = semivarioest_fn(dz_use[mask_k])

    keep = np.isfinite(gamma_full)

    return (
        h_full.reshape(-1, 1),
        counts.reshape(-1, 1),
        gamma_full.reshape(-1, 1),
        h_full[keep].reshape(-1, 1),
        counts[keep].reshape(-1, 1),
        gamma_full[keep].reshape(-1, 1),
    )

def _stream_scalar_matheron(values, coords, distance_type, max_distance, bin_size,
                            *, balltree_leaf_size=40, max_neighbors=None,
                            query_chunk_size=512, lag_repr="center"):
    """Exact binned scalar Matheron estimator without retaining all pairs.

    Use the same finite-value and strict lag masks as the pair-array path.
    Accumulation order may change floating-point sums at roundoff scale.
    """
    values=np.asarray(values,float).ravel()
    nmax=int(np.ceil(float(max_distance)/float(bin_size)))
    if nmax<=0: raise ValueError("max_distance / bin_size must be > 0.")
    count=np.zeros(nmax,dtype=np.int64); total=np.zeros(nmax,dtype=float)
    for i,j,d in _iter_unique_balltree_pairs(coords,distance_type,max_distance,bin_size,
            balltree_leaf_size=balltree_leaf_size,max_neighbors=max_neighbors,query_chunk_size=query_chunk_size):
        dz=np.abs(values[i]-values[j])
        keep=np.isfinite(d)&np.isfinite(dz)&(d>=0)&(d<=float(max_distance))
        k=np.minimum(np.floor(d[keep]/float(bin_size)).astype(np.int64),nmax-1)
        count+=np.bincount(k,minlength=nmax)
        total+=np.bincount(k,weights=.5*dz[keep]**2,minlength=nmax)
    if not count.any(): raise ValueError("No pair distances fell into [0, max_distance]; check max_distance/bin_size.")
    h=_make_lag_axis(nmax,bin_size,lag_repr=lag_repr,max_distance=max_distance)
    g=np.full(nmax,np.nan);np.divide(total,count,out=g,where=count>0)
    use=np.isfinite(g)
    return tuple(a.reshape(-1,1) for a in (h,count.astype(float),g,h[use],count[use].astype(float),g[use]))


def _bootstrap_summary(arr, qlo=2.5, qhi=97.5):
    """
    Summarise bootstrap samples column-wise.

    Parameters
    ----------
    arr : array_like
        Bootstrap samples with shape (n_boot, n_points) or (n_points,).
    qlo, qhi : float, default 2.5, 97.5
        Lower and upper percentiles used for the interval summary.

    Returns
    -------
    mean : ndarray
        Column-wise mean across valid bootstrap samples.
    q_low : ndarray
        Lower percentile bound.
    q_high : ndarray
        Upper percentile bound.
    n_valid : int
        Number of bootstrap rows containing at least one finite value.
    """
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        arr = arr[None, :]

    valid_rows = np.any(np.isfinite(arr), axis=1)
    if not np.any(valid_rows):
        out = np.full(arr.shape[1], np.nan, dtype=float)
        return out, out.copy(), out.copy(), 0

    arrv = arr[valid_rows]
    return (
        np.nanmean(arrv, axis=0),
        np.nanpercentile(arrv, qlo, axis=0),
        np.nanpercentile(arrv, qhi, axis=0),
        int(arrv.shape[0]),
    )


def variofit(values, coordinates, distance_type, max_distance, bin_size, estimator_type, model_type, weight_fn=None,
             weight_params=None, xmax_factor=2.0, fix_nugget=True, fix_sill=False, plot=False, plot_path=None,
             balltree_leaf_size=40, max_neighbors=None,
             bootstrap=None, bootstrap_method="pair", bootstrap_ci=(2.5, 97.5), random_state=None,
             transform=None, lag_repr="center", query_chunk_size=512,
             fit_method=None, likelihood_options=None, axes=None):
    """
    Compute an experimental semivariogram and fit a user-selected variogram model,
    optionally with bootstrap resampling for uncertainty quantification.

    Parameters
    ----------
    values : array_like, shape (n,)
        Sample values z_i at each coordinate.
    coordinates : array_like, shape (n, d)
        Sample locations.
        If distance_type == 'geographic', coordinates[:, 0] = latitude (deg),
        coordinates[:, 1] = longitude (deg).
        If distance_type == 'cartesian', coordinates are (x, y).
        If distance_type == 'euclidean', coordinates are in linear units
        (e.g., km, m, or dimensionless).
    distance_type : {'geographic', 'geographical', 'cartesian',
                 'euclidean', 'angular'}
        Distance metric for lag computation.
        'geographic' uses haversine distance over a sphere
        (Earth radius 6371.227 km), returning lags in km.
        'cartesian' uses Euclidean distance on (x, y).
        'euclidean' uses the Euclidean norm in the coordinate space provided.
        'angular' expects site angles in degrees as input and computes angular
        separation lags in degrees.
    max_distance : float
        Maximum lag to include (same units as the chosen distance_type).
    bin_size : float
        Width of each lag bin (same units as `max_distance`).

    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag attached to each equal-width bin:
        - 'center': midpoint of [k*bin_size, (k+1)*bin_size)
        - 'edge'/'upper': upper edge of [k*bin_size, (k+1)*bin_size)

        This affects the x-values used for plotting, weighting, and fitting, but
        does not change which pairs fall into each bin.
    estimator_type : {'Matheron', 'CressieHawkins', 'Dowd'}
        Semivariogram estimator applied within each lag bin using increments
        |z_i - z_j|.
    model_type : {'exponential', 'cubic', 'powered_exponential', 'matern',
                  'gaussian', 'spherical', 'damped_cosine_angle',
                  'angular_dissimilarity'}
        Variogram model to fit. See Notes for parameterizations.
    weight_fn : {None, 'ols', 'inverse-linear weighting',
                 'exponential weighting', 'powered weighting',
                 'linear weighting', inverse-linear squared weighting}
        Bin weight scheme for fitting. None or 'ols' gives equal weights per bin.
        Other schemes multiply a distance-decay weight by the bin pair count.
    weight_params : list or dict or None
        Parameters for the chosen `weight_fn`.
        If list, expected format is [b, alpha].
        If dict, expected keys are {'b', 'alpha'}.
        `alpha` is ignored for 'inverse-linear weighting' and
        'exponential weighting'.
        If None, defaults to b = 0.25 * max(h), alpha = 1.0.
    xmax_factor : float or None, default 2.0
        Scaling factor used when constructing the upper bound of the model
        range parameter in `make_init_and_bounds`. If None, no upper bound
        is imposed.
    fix_nugget : bool, default True
        If True, fixes the nugget (b) to 0.0 during fitting.
    fix_sill : bool, default False
        If True, fixes the total sill (c0 + b) to 1.0 during fitting.
        If the nugget is also free, the partial sill is constrained as c0 = 1 - b.
    plot : bool, default False
        If True, shows a two-panel plot of lag counts and the experimental
        semivariogram with the fitted model. When bootstrapping is enabled,
        the plot additionally shows bootstrap sample curves, the bootstrap mean,
        and the percentile confidence band.
    plot_path : str or None, default None
        Optional file path for saving the plot. If None, the plot is shown
        interactively.
    balltree_leaf_size : int, default 40
        Leaf size used by the BallTree for every supported distance type.
        Angular lags are represented on the unit circle and queried using
        Euclidean chord distance.
    max_neighbors : int or None, default None
        Maximum number of nearest forward neighbours retained for each source
        observation after enforcing ``j > i`` and `max_distance`.

        If None, every unique pair within `max_distance` is retained. A positive
        integer produces an approximate variogram and can make the result depend
        on observation row order.
    query_chunk_size : int, default 512
        Number of source observations submitted to each BallTree radius query.
        This controls temporary neighbour-query memory only and does not remove,
        subsample, or otherwise change the retained pair set. Lower values reduce
        peak memory at the cost of additional query overhead.
    bootstrap : int or None, default None
        Number of bootstrap replicates. If None, no bootstrapping is performed
        and only the fitted experimental semivariogram is returned.
    bootstrap_method : {'pair', 'point'}, default 'pair'
        Bootstrap resampling scheme used when `bootstrap` is not None.

        - 'pair' resamples the already-constructed pair list (distance and
          increment pairs) with replacement.
        - 'point' resamples observation points with replacement and rebuilds
          the pair list from the resampled dataset.

        The 'pair' method is typically more stable, whereas 'point' is usually
        more conservative because it perturbs the underlying site configuration.
    bootstrap_ci : tuple(float, float), default (2.5, 97.5)
        Lower and upper percentile bounds used for the bootstrap confidence
        interval, e.g. (5, 95) for a 5th–95th percentile interval.
    random_state : int or None, default None
        Seed for reproducible bootstrap resampling.
    transform : {None, 'correlation'}, default None
        Output transform applied after fitting.

        - None:
            Return the usual semivariogram outputs.
        - 'correlation':
            Keep fitting in semivariogram space, but return:
              * experimental ordinates transformed to correlation space
              * fitted parameters in normalized correlation-form
              * fitted/bootstrapped curves evaluated in correlation space

        For the auto-case, the transformed parameterization uses:
            c0_corr = c0 / (c0 + b)
            b_corr  = b  / (c0 + b)
        with all range/shape parameters unchanged.

    fit_method : {None, 'ols', 'wls', 'ml', 'reml', 'composite'}, default None
        None retains the legacy weighted/ordinary least-squares behavior.
        'ols' requires no nontrivial ``weight_fn``; 'wls' requires one.
        ML/REML/pairwise composite likelihood fit the ORIGINAL measured
        values under a valid stationary Gaussian covariance, rather than
        fitting a Gaussian likelihood to estimated variogram-bin ordinates.
        Likelihood methods need Cartesian/Euclidean coordinates and an
        admissible Euclidean covariance kernel. Experimental semivariogram
        estimates and descriptive fit metrics remain available.
    likelihood_options : dict or None, default None
        Advanced Gaussian-likelihood controls passed to the shared estimator,
        such as a user-defined mean design, observation-error variances,
        parameter bounds and a fixed composite-pair graph. These options are
        ignored under legacy OLS/WLS. Ordinary pair/bootstrap uncertainty
        must not be interpreted as Gaussian composite-likelihood uncertainty.
    axes : sequence of two Matplotlib axes or None, default None
        Plot into these existing axes when ``plot=True``; axes stay editable
        after return. Existing automatic plotting behavior is unchanged.

    Returns
    -------
    h_lag : ndarray, shape (k, 1)
        Representative lag values of the non-empty bins, according to `lag_repr`.
    n_obs : ndarray, shape (k, 1)
        Pair counts per bin.
    gamma : ndarray, shape (k, 1)
        Experimental semivariogram values per bin.
    params : dict
        Dictionary of fitted model parameters (keys depend on `model_type`).

        If bootstrapping is enabled, bootstrap results are also stored under
        `params["bootstrap"]`, including the bootstrap sample curves, bootstrap
        mean, percentile confidence intervals, and sampled fitted parameters.
        If bootstrapping is disabled, `params["bootstrap"]` is None.
    r2_wls : float
        Weighted R² computed at the representative lag values using the same
        weights passed to the fitting objective.
    r2_ols : float
        Ordinary R² computed at the representative lag values using equal weights.

    Notes
    -----
    - Estimators:
      * Matheron:
            gamma(h) = 0.5 * mean((z_i - z_j)^2)
      * Cressie–Hawkins:
            robust estimator with small-sample bias correction.
      * Dowd:
            median-based robust estimator.

    - Model parameterizations (following the exact implementations used here):
      * exponential:
            gamma(h) = b + c0 * (1 - exp(-h / a)), with internal a = r / 3
      * gaussian:
            gamma(h) = b + c0 * (1 - exp(-(h / a)^2)), with a = r / 2
      * spherical:
            compact-support model, where r is the effective range
      * cubic:
            compact-support model, where r is the effective range
      * powered_exponential:
            gamma(h) = b + c0 * (1 - exp(-(h / a)^beta)),
            with a = r / 3^(1 / beta)
      * matern:
            gamma(h) = b + c0 * [1 - (2 / Gamma(s)) * ((h * sqrt(s)) / a)^s
            * K_s(2 * (h * sqrt(s)) / a)], with a = r / 2
      * damped_cosine_angle:
            gamma(theta) = b + c0 * [1 - cos(theta) * exp(-theta / c)]
      * angular_dissimilarity:
            angular semivariogram based on angular lag in degrees, with c
            representing a damping angle in degrees

    - Angular vs distance lags:
      * 'damped_cosine_angle' and 'angular_dissimilarity' expect angular lags
        in degrees. If distance-based lags are passed, the fitted model will
        not be meaningful.

    - Weights:
      * 'inverse-linear weighting':
            n_j * 1 / (1 + h / b)
      * 'exponential weighting':
            n_j * exp(-h / b)
      * 'powered weighting':
            n_j * (1 + h / b)^(-alpha)
      * 'linear weighting':
            n_j
      * 'ols':
            1
        These are applied at the bin level, with distance-based weights
        multiplied by the corresponding bin pair counts.

    - Optimization:
      The fit minimizes

          sum_i w_i * [gamma_i - model(h_i; theta)]^2

      with bounds and initial guesses chosen by `make_init_and_bounds`.

    - Bootstrap interpretation:
      * 'pair' bootstrap quantifies uncertainty conditional on the observed
        pair structure and is generally smoother and more stable.
      * 'point' bootstrap quantifies uncertainty at the observation/site level
        and is usually more variable because the pair structure is rebuilt each
        replicate.
    """

    _validate_transform(transform)

    values = np.asarray(values, float)
    coords = np.asarray(coordinates, float)
    n = len(values)

    if n < 2:
        raise ValueError("Need at least 2 points to compute a variogram.")

    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    # estimator
    if estimator_type == "Matheron":
        semivarioest_fn = matheron
    elif estimator_type == "CressieHawkins":
        semivarioest_fn = cressie_hawkins
    elif estimator_type == "Dowd":
        semivarioest_fn = dowd
    else:
        raise ValueError("Invalid estimator: choose from 'Matheron', 'CressieHawkins', or 'Dowd'")

    # model
    if model_type == "exponential":
        semivariomodel_fn = exponential
    elif model_type == "cubic":
        semivariomodel_fn = cubic
    elif model_type == "powered_exponential":
        semivariomodel_fn = powered_exponential
    elif model_type == "matern":
        semivariomodel_fn = matern
    elif model_type == "gaussian":
        semivariomodel_fn = gaussian
    elif model_type == "spherical":
        semivariomodel_fn = spherical
    elif model_type == "damped_cosine_angle":
        semivariomodel_fn = damped_cosine_angle
    elif model_type == "angular_dissimilarity":
        semivariomodel_fn = angular_dissimilarity
    else:
        raise ValueError(
            "Invalid Model: Choose from 'exponential', 'cubic', 'powered_exponential', "
            "'matern', 'spherical', 'gaussian', 'angular_dissimilarity' or 'damped_cosine_angle'"
        )

    # -------------------------------------------------
    # main pair list and experimental semivariogram
    # -------------------------------------------------
    if estimator_type == "Matheron" and bootstrap is None:
        h_full, n_full, gamma_full, h_lag, n_obs, gamma = _stream_scalar_matheron(
            values, coords, distance_type, max_distance, bin_size,
            balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size, lag_repr=lag_repr)
    else:
        d, dz = _build_pair_arrays(
            values, coords, distance_type, max_distance, bin_size,
            balltree_leaf_size=balltree_leaf_size,
            max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        )
        h_full, n_full, gamma_full, h_lag, n_obs, gamma = _binned_semivariogram_from_pairs(
            d, dz, bin_size, max_distance, estimator_type, semivarioest_fn, lag_repr=lag_repr
        )

    if h_lag.size == 0:
        raise ValueError(
            "No valid lag bins with a defined experimental semivariance were found. "
            "Check the data, bin_size, max_distance, and the available pair structure."
        )

    if fit_method is not None and str(fit_method).lower() not in ('ols','wls','ml','reml','composite'):
        raise ValueError("fit_method must be None, 'ols', 'wls', 'ml', 'reml', or 'composite'.")
    # An explicit method must not contradict the weighting convention.
    # None retains every legacy OLS/WLS setting unchanged.
    if fit_method is not None and str(fit_method).lower() in ('ols', 'wls'):
        has_weights = weight_fn is not None and str(weight_fn).lower() != 'ols'
        if str(fit_method).lower() == 'ols' and has_weights:
            raise ValueError("fit_method='ols' conflicts with a non-OLS weight_fn.")
        if str(fit_method).lower() == 'wls' and not has_weights:
            raise ValueError("fit_method='wls' requires a non-OLS weight_fn.")
    likelihood_method = str(fit_method).lower() in ('ml','reml','composite')
    if likelihood_method:
        if distance_type not in ('cartesian','euclidean'):
            raise ValueError('Gaussian spatial likelihood requires projected Euclidean coordinates.')
        if model_type not in ('exponential','spherical','gaussian','cubic','powered_exponential','matern'):
            raise ValueError('The selected angular model is not a PSD Euclidean Gaussian covariance.')
        if bootstrap is not None:
            raise ValueError('Pair/site bootstrap does not quantify Gaussian-likelihood uncertainty. '
                             'Use dependence-preserving parametric bootstrap instead.')
    # -------------------------------------------------
    # main fit
    # -------------------------------------------------
    h = h_lag.ravel()
    g = gamma.ravel()
    m = n_obs.ravel()

    if weight_fn is None or str(weight_fn).lower() == "ols":
        weights = np.ones_like(h, dtype=float)
    else:
        if weight_params is None:
            weight_params_fit = [0.25 * float(h.max()) if h.size else 1.0, 1.0]
        elif isinstance(weight_params, dict):
            b = weight_params.get("b", 0.25 * float(h.max()) if h.size else 1.0)
            alpha = weight_params.get("alpha", 1.0)
            weight_params_fit = [b, alpha]
        else:
            weight_params_fit = weight_params

        weights = compute_distance_weights(
            h, m, weight_type=weight_fn, weight_params=weight_params_fit
        )

    if likelihood_method:
        from .anisofit import fit_isotropic_likelihood
        params_likelihood, likelihood_diagnostics = fit_isotropic_likelihood(
            coords, values, model_type=model_type, method=str(fit_method).lower(),
            initial={'r':max(float(np.median(h)),1.e-3),
                     'c0':1. if fix_sill else max(float(np.var(values)),.05),
                     'b':0. if fix_nugget else max(float(np.var(values))*.08,.002)},
            fix_nugget=fix_nugget, fix_sill=fix_sill,
            likelihood_options=likelihood_options)
        theta_hat=np.asarray(theta_from_params(params_likelihood,model_type),float)
    else:
        if fix_sill and not fix_nugget:
            # Enforce total sill = 1, so c0 = 1 - b
            x0_full, bounds_full = make_init_and_bounds(
                model_type, h, g, xmax_factor, fix_nugget=False, fix_sill=False
            )
            x0, bounds = _compress_init_bounds_fixed_total_sill(model_type, x0_full, bounds_full)

            res = minimize(
                fun=lambda th: _objective_func_fixed_total_sill(
                    th, h, g, weights, model_type, semivariomodel_fn
                ),
                x0=x0,
                bounds=bounds,
            )
            if not res.success:
                raise RuntimeError(f"Variogram-model optimization failed: {res.message}")
            theta_hat = np.asarray(_expand_theta_fixed_total_sill(model_type, res.x), float)

        else:
            x0, bounds = make_init_and_bounds(
                model_type, h, g, xmax_factor, fix_nugget, fix_sill
            )

            res = minimize(
                fun=lambda th: objective_func(th, h, g, weights, semivariomodel_fn),
                x0=x0,
                bounds=bounds,
            )
            if not res.success:
                raise RuntimeError(f"Variogram-model optimization failed: {res.message}")
            theta_hat = np.asarray(res.x, float)

    # raw semivariogram-space fit diagnostics
    g_fit_bins_raw = semivariomodel_fn(h, *theta_hat)
    r2_wls = r2_score_weighted(g, g_fit_bins_raw, w=weights)
    r2_ols = r2_score_weighted(g, g_fit_bins_raw, w=None)

    params_raw = pack_params(model_type, theta_hat)
    if likelihood_method:
        params_raw['estimation'] = {'method':str(fit_method).lower(),
                                    'nll':likelihood_diagnostics['nll'],
                                    'diagnostics':likelihood_diagnostics}
    xlag_fit = np.linspace(0.0, float(np.max(h_lag[:, 0]) + bin_size / 2.0), 1000)
    gamma_pred_raw = semivariomodel_fn(xlag_fit, *theta_hat)

    if transform is None:
        gamma = np.asarray(gamma, float)
        params = params_raw
        g_fit_bins = g_fit_bins_raw
        gamma_pred = gamma_pred_raw

    elif transform == "correlation":
        sill = _get_total_sill_from_params(params_raw)
        params = _pack_corr_params_from_vario(model_type, params_raw)

        # experimental ordinates: transform from fitted semivariogram sill
        gamma = _gamma_to_correlation(np.asarray(gamma[:, 0], float), sill).reshape(-1, 1)

        # fitted curve / fitted bin ordinates: evaluate in correlation-form model space
        g_fit_bins = _evaluate_model_from_params(model_type, h, params, transform="correlation")
        gamma_pred = _evaluate_model_from_params(model_type, xlag_fit, params, transform="correlation")

    param_keys = list(params.keys())

    # -------------------------------------------------
    # bootstrap
    # -------------------------------------------------
    boot = None
    if bootstrap is not None:
        n_boot = int(bootstrap)
        if n_boot < 1:
            raise ValueError("bootstrap must be None or a positive integer.")

        method = str(bootstrap_method).lower()
        if method not in {"pair", "point"}:
            raise ValueError("bootstrap_method must be 'pair' or 'point'.")

        qlo, qhi = map(float, bootstrap_ci)
        if not (0.0 <= qlo < qhi <= 100.0):
            raise ValueError("bootstrap_ci must satisfy 0 <= low < high <= 100.")

        rng = np.random.default_rng(random_state)

        gamma_boot = np.full((n_boot, h_full.shape[0]), np.nan, dtype=float)
        model_boot = np.full((n_boot, xlag_fit.size), np.nan, dtype=float)

        param_boot = {k: np.full(n_boot, np.nan, dtype=float) for k in param_keys}
        r2_wls_boot = np.full(n_boot, np.nan, dtype=float)
        r2_ols_boot = np.full(n_boot, np.nan, dtype=float)

        for b_ix in range(n_boot):
            try:
                # --------------------------
                # resample
                # --------------------------
                if method == "pair":
                    draw = rng.integers(0, d.size, size=d.size)
                    d_b = d[draw]
                    dz_b = dz[draw]

                elif method == "point":
                    point_draw = rng.integers(0, n, size=n)
                    values_b = values[point_draw]
                    coords_b = coords[point_draw]

                    d_b, dz_b = _build_pair_arrays(
                        values_b,
                        coords_b,
                        distance_type,
                        max_distance,
                        bin_size,
                        balltree_leaf_size=balltree_leaf_size,
                        max_neighbors=max_neighbors,
                        query_chunk_size=query_chunk_size,
                    )

                # --------------------------
                # experimental variogram
                # --------------------------
                h_full_b, n_full_b, gamma_full_b, h_lag_b, n_obs_b, gamma_b = _binned_semivariogram_from_pairs(
                    d_b, dz_b, bin_size, max_distance, estimator_type, semivarioest_fn, lag_repr=lag_repr
                )

                gamma_boot[b_ix, :] = gamma_full_b.ravel()

                # --------------------------
                # fit model
                # --------------------------
                h_b = h_lag_b.ravel()
                g_b = gamma_b.ravel()
                m_b = n_obs_b.ravel()

                if weight_fn is None or str(weight_fn).lower() == "ols":
                    weights_b = np.ones_like(h_b, dtype=float)
                else:
                    if weight_params is None:
                        weight_params_b = [0.25 * float(h_b.max()) if h_b.size else 1.0, 1.0]
                    elif isinstance(weight_params, dict):
                        wb = weight_params.get("b", 0.25 * float(h_b.max()) if h_b.size else 1.0)
                        wa = weight_params.get("alpha", 1.0)
                        weight_params_b = [wb, wa]
                    else:
                        weight_params_b = weight_params

                    weights_b = compute_distance_weights(
                        h_b, m_b, weight_type=weight_fn, weight_params=weight_params_b
                    )

                if fix_sill and not fix_nugget:
                    x0_full_b, bounds_full_b = make_init_and_bounds(
                        model_type, h_b, g_b, xmax_factor, fix_nugget=False, fix_sill=False
                    )
                    x0_b, bounds_b = _compress_init_bounds_fixed_total_sill(
                        model_type, x0_full_b, bounds_full_b
                    )

                    res_b = minimize(
                        fun=lambda th: _objective_func_fixed_total_sill(
                            th, h_b, g_b, weights_b, model_type, semivariomodel_fn
                        ),
                        x0=x0_b,
                        bounds=bounds_b,
                    )
                    if not res_b.success:
                        continue
                    theta_b = np.asarray(_expand_theta_fixed_total_sill(model_type, res_b.x), float)

                else:
                    x0_b, bounds_b = make_init_and_bounds(
                        model_type, h_b, g_b, xmax_factor, fix_nugget, fix_sill
                    )

                    res_b = minimize(
                        fun=lambda th: objective_func(th, h_b, g_b, weights_b, semivariomodel_fn),
                        x0=x0_b,
                        bounds=bounds_b,
                    )
                    if not res_b.success:
                        continue
                    theta_b = np.asarray(res_b.x, float)

                # raw fitted values for fit diagnostics
                g_fit_b_raw = semivariomodel_fn(h_b, *theta_b)
                r2_wls_boot[b_ix] = r2_score_weighted(g_b, g_fit_b_raw, w=weights_b)
                r2_ols_boot[b_ix] = r2_score_weighted(g_b, g_fit_b_raw, w=None)

                p_b_raw = pack_params(model_type, theta_b)

                if transform is None:
                    gamma_boot[b_ix, :] = gamma_full_b.ravel()
                    model_boot[b_ix, :] = semivariomodel_fn(xlag_fit, *theta_b)
                    p_b_store = p_b_raw

                elif transform == "correlation":
                    sill_b = _get_total_sill_from_params(p_b_raw)
                    p_b_store = _pack_corr_params_from_vario(model_type, p_b_raw)

                    gamma_boot[b_ix, :] = _gamma_to_correlation(gamma_full_b.ravel(), sill_b)
                    model_boot[b_ix, :] = _evaluate_model_from_params(
                        model_type, xlag_fit, p_b_store, transform="correlation"
                    )

                for k in param_keys:
                    param_boot[k][b_ix] = p_b_store[k]

            except Exception:
                # keep NaNs for failed replicate
                continue

        gamma_mean, gamma_q05, gamma_q95, n_gamma_success = _bootstrap_summary(gamma_boot, qlo, qhi)
        model_mean, model_q05, model_q95, n_model_success = _bootstrap_summary(model_boot, qlo, qhi)

        boot = {
            "n_bootstrap": n_boot,
            "method": method,
            "ci": (qlo, qhi),
            "random_state": random_state,
            "successful_gamma_bootstrap": n_gamma_success,
            "successful_model_bootstrap": n_model_success,
            "h_lag_full": h_full[:, 0].copy(),
            "n_obs_full": n_full[:, 0].copy(),
            "gamma_samples": gamma_boot,
            "gamma_mean": gamma_mean,
            "gamma_q05": gamma_q05,
            "gamma_q95": gamma_q95,
            "xlag_fit": xlag_fit.copy(),
            "model_samples": model_boot,
            "model_mean": model_mean,
            "model_q05": model_q05,
            "model_q95": model_q95,
            "param_samples": param_boot,
            "r2_wls_samples": r2_wls_boot,
            "r2_ols_samples": r2_ols_boot,
        }

    if boot is not None:
        params["bootstrap"] = boot

    # -------------------------------------------------
    # plot
    # -------------------------------------------------
    if plot:
        # Existing plotting layout is unchanged. When the caller supplies two
        # Matplotlib axes, draw onto them without closing their figure, so
        # publication-specific adjustments remain under the user's control.
        if axes is None:
            fig = plt.figure(figsize=(12, 7), dpi=200)
            gs_plot = gridspec.GridSpec(2, 1, height_ratios=[1, 3])
            ax0 = plt.subplot(gs_plot[0])
        else:
            if len(axes) != 2 or axes[0].figure is not axes[1].figure:
                raise ValueError('axes must be two axes belonging to one Matplotlib figure.')
            ax0, ax1 = axes
            fig = ax0.figure
        ax0.bar(
            h_lag[:, 0],
            n_obs[:, 0],
            edgecolor="black",
            align="center",
            width=bin_size / 2.0,
        )
        ax0.grid(which="minor")

        if axes is None:
            ax1 = plt.subplot(gs_plot[1], sharex=ax0)

        # experimental points
        ax1.plot(
                h_lag[:, 0], gamma[:, 0],
                "o", markeredgecolor="black", color="tab:blue",
                label="Experimental", zorder=5
        )

        # bootstrap fitted curves + mean + CI
        if boot is not None:
            first = True
            for yb in boot["model_samples"]:
                if np.any(np.isfinite(yb)):
                    ax1.plot(
                        xlag_fit, yb,
                        color="0.7", lw=0.8, alpha=0.2,
                        label="Bootstrap samples" if first else None,
                        zorder=1
                    )
                    first = False

            if np.any(np.isfinite(boot["model_q05"])) and np.any(np.isfinite(boot["model_q95"])):
                ax1.fill_between(
                    xlag_fit,
                    boot["model_q05"],
                    boot["model_q95"],
                    color="tab:orange",
                    alpha=0.20,
                    label=f"Bootstrap {boot['ci'][0]:g}-{boot['ci'][1]:g}% CI",
                    zorder=2
                )

            if np.any(np.isfinite(boot["model_mean"])):
                ax1.plot(
                    xlag_fit, boot["model_mean"],
                    color="tab:orange", lw=2.0,
                    label="Bootstrap mean",
                    zorder=3
                )

        # main fitted curve
        if fit_method in ('ml', 'reml', 'composite'):
            fit_label = (f'{fit_method.upper()} model, descriptive '
                         rf'$R^2$ (lag bins) = {r2_ols:.2f}')
        else:
            fit_label = r"Model, $R^2$ (WLS|OLS) = %.2f|%.2f" % (r2_wls, r2_ols)
        if transform is None:
            _plot_variogram_model_piecewise(
                ax1,
                xlag_fit,
                gamma_pred,
                params=params,
                color="k",
                lw=2.0,
                ls="-",
                label=fit_label,
                zorder=4,
                show_zero_point=True
            )
        else:
            _plot_correlation_model_piecewise(
                ax1,
                xlag_fit,
                gamma_pred,
                params=params,
                color="k",
                lw=2.0,
                ls="-",
                label=fit_label,
                zorder=4,
                show_zero_point=True
            )

        plt.setp(ax0.get_xticklabels(), visible=False)

        if transform is None:
            yticks = ax1.yaxis.get_major_ticks()
            if yticks:
                yticks[-1].label1.set_visible(False)

        ax0.set_ylabel("Number of Lags, N")
        ax0.set_ylim(0, max(n_obs[:, 0]))

        ax1.legend(loc="upper left")

        ax1.set_xticks(h_lag[:, 0])
        num_ticks = len(h_lag[:, 0])

        if num_ticks <= 30:
            step = 1
        elif num_ticks <= 50:
            step = 2
        elif num_ticks <= 70:
            step = 3
        elif num_ticks <= 90:
            step = 4
        else:
            step = max(1, num_ticks // 20)

        for i, label in enumerate(ax1.get_xticklabels()):
            if i % step != 0:
                label.set_visible(False)

        ax0.xaxis.grid(True, which="major", linestyle="--")
        ax1.xaxis.grid(True, which="major", linestyle="--")

        y_candidates = [
            gamma[:, 0],
            gamma_pred,
        ]
        if boot is not None:
            y_candidates.extend([
                boot["model_mean"],
                boot["model_q05"],
                boot["model_q95"],
            ])

        y_all = np.concatenate([np.asarray(yc, float).ravel() for yc in y_candidates])
        y_all = y_all[np.isfinite(y_all)]

        ax1.set_xlim(0, float(np.max(h_lag[:, 0]) + bin_size / 2.0))

        if transform is None:
            ymax = np.nanmax(y_all) if y_all.size else 1.0
            ax1.set_ylim(0, ymax + 0.075)
            ax1.set_ylabel(r"Semivariance, $\gamma$ (%s)" % estimator_type)

        else:
            ax0.set_ylabel("Number of Lags, N", labelpad=22)
            ax1.set_yticks([-1.00, -0.75, -0.50, -0.25, 0.00, 0.25, 0.50, 0.75, 1.00])
            ax1.set_ylim(-1, 1)
            ax1.set_ylabel(r"Correlation, $\rho$")
            ax1.legend(loc="lower left")

        ax1.set_xlabel("lag distance")

        plt.subplots_adjust(hspace=0.0)

        if plot_path is not None:
            fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        elif axes is None:
            plt.show()
        if axes is None:
            plt.close(fig)
    return h_lag, n_obs, gamma, params, r2_wls, r2_ols

def variofitpool(
    df,
    values_col,
    index_col,
    coord_cols,
    distance_type,
    max_distance,
    bin_size,
    estimator_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_nugget=True,
    fix_sill=False,
    plot=False,
    plot_path=None,
    show_progress=True,
    balltree_leaf_size=40,
    max_neighbors=None,
    transform=None,
    lag_repr="center",
    query_chunk_size=512,
    bootstrap=None, bootstrap_method="pair", bootstrap_ci=(2.5, 97.5), random_state=None,
):
    """
    Fit one stationary variogram to within-group spatial pairs pooled across fields.

    Spatial pairs are constructed only within each level of `index_col`,
    and lag-bin statistics are pooled before fitting a common stationary
    variogram. No pairs are formed between groups. This is useful for
    collections of event-specific ground-motion residual fields. The common
    model is a pooled descriptive approximation when spatial structure differs
    across events, rather than a separate fit to each event.

    For the Matheron estimator, pair contributions are accumulated directly
    into lag bins without storing the full pair population. Its estimator is

        gamma_hat(h)
            = [sum_e sum_(j,k in B_h,e) 0.5 * (z_ej - z_ek)^2]
              / [sum_e N_e(h)],

    where e indexes groups/events and N_e(h) is the number of retained
    within-group pairs in lag bin h.

    Thus, the estimator is pair-weighted: events contributing more valid
    within-event pairs to a lag bin contribute proportionally more information
    to that bin.

    For Cressie-Hawkins and Dowd, within-group increments are collected across
    groups and the selected robust estimator is applied to the pooled sample
    in each bin. These estimators still require memory proportional to the
    retained pair population.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table containing the values, group IDs, and coordinates.
    values_col : str
        Column containing the scalar field to variogram, e.g. a standardized
        within-event residual such as 'pSA_1.0'.
    index_col : str
        Column identifying one spatial field, e.g. the rupture identifier when
        each rupture contributes one realization-averaged or sampled field.
        Only observations in the same group form pairs. Do not combine several
        raw realizations under one group ID without first aggregating them:
        this would create pairs across different realizations.
    coord_cols : tuple[str, str], list[str], or str
        Coordinate columns interpreted according to `distance_type`:

        - geographic/geographical: (lat_col, lon_col), in degrees;
        - cartesian: (x_col, y_col), in linear units;
        - euclidean: one or more coordinate columns;
        - angular: one angular column in degrees.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Spatial lag metric. Geographic lags are returned in km.
    max_distance : float
        Maximum retained lag.
    bin_size : float
        Equal-width lag-bin size.
    estimator_type : {'Matheron', 'CressieHawkins', 'Dowd'}
        Experimental semivariogram estimator.
    model_type : {'exponential', 'cubic', 'powered_exponential', 'matern',
                  'gaussian', 'spherical', 'damped_cosine_angle',
                  'angular_dissimilarity'}
        Stationary variogram model to fit.
    weight_fn : {None, 'ols', 'inverse-linear weighting',
                 'inverse-linear squared weighting', 'exponential weighting',
                 'powered weighting', 'linear weighting'}, default None
        Lag-bin weighting used in the WLS model fit.
    weight_params : list, dict, or None, default None
        Parameters controlling `weight_fn`.
    xmax_factor : float or None, default 2.0
        Multiplier used by `make_init_and_bounds` for the upper range bound.
    fix_nugget : bool, default True
        If True, fix the nugget parameter to zero.
    fix_sill : bool, default False
        If True, constrain total sill c0 + b to one.
    plot : bool, default False
        If True, plot the pooled experimental variogram and fitted model.
    plot_path : str or None, default None
        Optional output path for the figure.
    show_progress : bool, default True
        If True, show progress while constructing within-group pair sets.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional maximum number of retained forward neighbours per observation,
        applied independently within each group.
    transform : {None, 'correlation'}, default None
        If 'correlation', fit in semivariogram space but return the normalized
        correlation-form ordinates and parameters used elsewhere in this module.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag attached to each bin.
    query_chunk_size : int, default 512
        Number of source observations passed to each BallTree radius query.

    bootstrap : int, 'all', or None, default None
        Number of bootstrap replicates. None disables resampling. With
        bootstrap_method='index', the value caps the number of distinct
        omitted groups; 'all' evaluates every leave-one-group-out fit.
    bootstrap_method : {'pair', 'point', 'index'}, default 'pair'
        'pair' resamples pooled within-group spatial pairs with replacement;
        'point' resamples sites with replacement separately within each group
        (and may create repeated coordinates);
        'index' removes one complete group per replicate (leave-one-index-out
        sensitivity, i.e. a jackknife, not a conventional bootstrap).
        Exact pair resampling and the robust estimators may require substantial
        memory; point and index methods rebuild the within-group pairs.
    bootstrap_ci : tuple of float, default (2.5, 97.5)
        Pointwise percentile limits of the replicate curves. For 'index', these
        describe a sensitivity envelope, NOT a bootstrap confidence interval.
    random_state : int or None, default None
        Reproducible sampling seed. Full index omission is deterministic.

    Returns
    -------
    h_lag : ndarray, shape (k, 1)
        Representative lags for non-empty pooled bins.
    n_obs : ndarray, shape (k, 1)
        Total number of within-group pairs in each pooled bin.
    gamma : ndarray, shape (k, 1)
        Pooled experimental semivariance, or correlation if
        `transform='correlation'`.
    params : dict
        Fitted stationary model parameters. When resampling is enabled,
        params["bootstrap"] contains the replicate curves, fitted parameters,
        summaries and any omitted group identifiers.
    r2_wls : float
        Weighted R-squared of the fitted model.
    r2_ols : float
        Ordinary R-squared of the fitted model.

    Notes
    -----
    `variofitpool` differs from `variofitmulti`:

    - `variofitmulti` fits one variogram independently for each group;
    - `variofitpool` constructs pairs independently within each group but fits
      one common stationary variogram to the pooled pair population.

    The pooled estimator is pair-weighted rather than event-weighted; groups
    with more valid pairs contribute more strongly. When
    ``transform='correlation'``, normalization uses the fitted pooled sill,
    not the individual group variances. An interpretable stationary correlation
    therefore requires adequately detrended residuals and a reasonably common
    covariance structure across groups. Use ``max_neighbors=None`` for exact
    pooling; a finite neighbour cap is an order-dependent approximation.
    """
    _validate_transform(transform)

    if values_col not in df.columns:
        raise ValueError(f"values_col '{values_col}' is not present in df.")

    if index_col not in df.columns:
        raise ValueError(f"index_col '{index_col}' is not present in df.")

    dt = str(distance_type).lower().strip()

    if dt == "geographical":
        dt_pass = "geographical"
    elif dt in {"geographic", "cartesian", "euclidean", "angular"}:
        dt_pass = dt
    else:
        raise ValueError(
            "Invalid distance_type: choose 'geographic', 'geographical', "
            "'cartesian', 'euclidean', or 'angular'."
        )

    if estimator_type == "Matheron":
        semivarioest_fn = matheron
    elif estimator_type == "CressieHawkins":
        semivarioest_fn = cressie_hawkins
    elif estimator_type == "Dowd":
        semivarioest_fn = dowd
    else:
        raise ValueError(
            "Invalid estimator: choose 'Matheron', 'CressieHawkins', or 'Dowd'."
        )

    if model_type not in VARIOGRAM_MODELS:
        raise ValueError(
            "Invalid model_type. Choose one of: "
            + ", ".join(VARIOGRAM_MODELS.keys())
        )

    semivariomodel_fn = VARIOGRAM_MODELS[model_type]

    if float(max_distance) <= 0.0:
        raise ValueError("max_distance must be > 0.")

    if float(bin_size) <= 0.0:
        raise ValueError("bin_size must be > 0.")

    def get_coords(gdf):
        if dt in ("geographic", "geographical"):
            if not isinstance(coord_cols, (list, tuple)) or len(coord_cols) != 2:
                raise ValueError(
                    "geographic/geographical requires "
                    "coord_cols=(lat_col, lon_col)."
                )

            return gdf[list(coord_cols)].to_numpy(dtype=float)

        if dt == "cartesian":
            if not isinstance(coord_cols, (list, tuple)) or len(coord_cols) != 2:
                raise ValueError(
                    "cartesian requires coord_cols=(x_col, y_col)."
                )

            return gdf[list(coord_cols)].to_numpy(dtype=float)

        if dt == "euclidean":
            if isinstance(coord_cols, str):
                cols = [coord_cols]
            else:
                cols = list(coord_cols)

            if len(cols) < 1:
                raise ValueError(
                    "euclidean requires at least one coordinate column."
                )

            return gdf[cols].to_numpy(dtype=float)

        if isinstance(coord_cols, str):
            col = coord_cols
        elif isinstance(coord_cols, (list, tuple)) and len(coord_cols) == 1:
            col = coord_cols[0]
        else:
            raise ValueError(
                "angular requires one coordinate column."
            )

        return gdf[col].to_numpy(dtype=float)

    # Grouping is read-only; do not duplicate the full input dataframe.
    work = df.loc[df[index_col].notna()]

    gb = work.groupby(
        index_col,
        sort=False,
        observed=False,
    )

    # Stream the classical estimator directly into lag bins. Robust estimators
    # still require the pooled increment samples within each bin.
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if estimator_type == "Matheron":
        pooled_sum = np.zeros(nmax, dtype=np.float64)
        pooled_count = np.zeros(nmax, dtype=np.int64)
    else:
        distance_parts = []
        increment_parts = []

    group_iter = gb

    if show_progress:
        group_iter = tqdm(
            gb,
            total=gb.ngroups,
            desc="Pooling within-group pairs",
        )

    for _, gdf in group_iter:
        vals = gdf[values_col].to_numpy(dtype=float)
        coords = get_coords(gdf)

        coords_array = np.asarray(coords, dtype=float)

        if coords_array.ndim == 1:
            coord_valid = np.isfinite(coords_array)
        else:
            coord_valid = np.all(
                np.isfinite(coords_array),
                axis=1,
            )

        valid = np.isfinite(vals) & coord_valid

        if np.count_nonzero(valid) < 2:
            continue

        vals = vals[valid]
        coords = coords[valid]

        if estimator_type == "Matheron":
            for i_idx, j_idx, d_g in _iter_unique_balltree_pairs(
                coords, dt_pass, max_distance, bin_size,
                balltree_leaf_size=balltree_leaf_size,
                max_neighbors=max_neighbors,
                query_chunk_size=query_chunk_size,
            ):
                bin_idx = np.minimum(
                    np.floor(d_g / float(bin_size)).astype(np.intp), nmax - 1
                )
                increments = vals[i_idx] - vals[j_idx]
                pooled_sum += np.bincount(
                    bin_idx, weights=0.5 * increments**2, minlength=nmax
                )
                pooled_count += np.bincount(bin_idx, minlength=nmax)
        else:
            d_g, dz_g = _build_pair_arrays(
                vals, coords, dt_pass, max_distance, bin_size,
                balltree_leaf_size=balltree_leaf_size,
                max_neighbors=max_neighbors,
                query_chunk_size=query_chunk_size,
            )
            if d_g.size:
                distance_parts.append(d_g)
                increment_parts.append(dz_g)

    if estimator_type == "Matheron":
        keep = pooled_count > 0
        if not np.any(keep):
            raise ValueError("No valid within-group spatial pairs were found.")
        h_lag = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)[keep].reshape(-1, 1)
        n_obs = pooled_count[keep].astype(float).reshape(-1, 1)
        gamma_raw = (pooled_sum[keep] / pooled_count[keep]).reshape(-1, 1)
    else:
        if not distance_parts:
            raise ValueError("No valid within-group spatial pairs were found.")
        d = np.concatenate(distance_parts)
        dz = np.concatenate(increment_parts)
        _, _, _, h_lag, n_obs, gamma_raw = _binned_semivariogram_from_pairs(
            d, dz, bin_size, max_distance, estimator_type, semivarioest_fn,
            lag_repr=lag_repr,
        )

    if h_lag.size == 0:
        raise ValueError(
            "No non-empty pooled lag bins were found after "
            "within-group pairing."
        )

    h = h_lag.ravel()
    g = gamma_raw.ravel()
    m = n_obs.ravel()

    if weight_fn is None or str(weight_fn).lower() == "ols":
        weights = np.ones_like(
            h,
            dtype=float,
        )

    else:
        if weight_params is None:
            weight_params_fit = [
                0.25 * float(h.max()),
                1.0,
            ]

        elif isinstance(weight_params, dict):
            weight_params_fit = [
                weight_params.get(
                    "b",
                    0.25 * float(h.max()),
                ),
                weight_params.get(
                    "alpha",
                    1.0,
                ),
            ]

        else:
            weight_params_fit = list(weight_params)

        weights = compute_distance_weights(
            h,
            m,
            weight_type=weight_fn,
            weight_params=weight_params_fit,
        )

    if fix_sill and not fix_nugget:
        x0_full, bounds_full = make_init_and_bounds(
            model_type,
            h,
            g,
            xmax_factor=xmax_factor,
            fix_nugget=False,
            fix_sill=False,
        )

        x0, bounds = \
            _compress_init_bounds_fixed_total_sill(
                model_type,
                x0_full,
                bounds_full,
            )

        result = minimize(
            fun=lambda theta: _objective_func_fixed_total_sill(
                theta,
                h,
                g,
                weights,
                model_type,
                semivariomodel_fn,
            ),
            x0=x0,
            bounds=bounds,
        )

        if not result.success:
            raise RuntimeError(
                "Variogram-model optimization failed: "
                f"{result.message}"
            )

        theta_hat = np.asarray(
            _expand_theta_fixed_total_sill(
                model_type,
                result.x,
            ),
            dtype=float,
        )

    else:
        x0, bounds = make_init_and_bounds(
            model_type,
            h,
            g,
            xmax_factor=xmax_factor,
            fix_nugget=fix_nugget,
            fix_sill=fix_sill,
        )

        result = minimize(
            fun=lambda theta: objective_func(
                theta,
                h,
                g,
                weights,
                semivariomodel_fn,
            ),
            x0=x0,
            bounds=bounds,
        )

        if not result.success:
            raise RuntimeError(
                "Variogram-model optimization failed: "
                f"{result.message}"
            )

        theta_hat = np.asarray(
            result.x,
            dtype=float,
        )

    g_fit_bins_raw = semivariomodel_fn(
        h,
        *theta_hat,
    )

    r2_wls = r2_score_weighted(
        g,
        g_fit_bins_raw,
        w=weights,
    )

    r2_ols = r2_score_weighted(
        g,
        g_fit_bins_raw,
        w=None,
    )

    params_raw = pack_params(
        model_type,
        theta_hat,
    )

    xlag_fit = np.linspace(0.0, float(max_distance), 1000)

    gamma_pred_raw = semivariomodel_fn(
        xlag_fit,
        *theta_hat,
    )

    if transform is None:
        gamma = np.asarray(
            gamma_raw,
            dtype=float,
        )

        params = params_raw
        gamma_pred = gamma_pred_raw

    else:
        sill = _get_total_sill_from_params(
            params_raw
        )

        params = _pack_corr_params_from_vario(
            model_type,
            params_raw,
        )

        gamma = _gamma_to_correlation(
            np.asarray(
                gamma_raw[:, 0],
                dtype=float,
            ),
            sill,
        ).reshape(-1, 1)

        gamma_pred = _evaluate_model_from_params(
            model_type,
            xlag_fit,
            params,
            transform="correlation",
        )

    boot = None
    if bootstrap is not None:
        boot = _bootstrap_variofitpool(
            df=df, values_col=values_col, index_col=index_col, coord_cols=coord_cols,
            distance_type=dt_pass, max_distance=max_distance, bin_size=bin_size,
            estimator_type=estimator_type, model_type=model_type, weight_fn=weight_fn,
            weight_params=weight_params, xmax_factor=xmax_factor, fix_nugget=fix_nugget,
            fix_sill=fix_sill, transform=transform, lag_repr=lag_repr,
            balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size, bootstrap=bootstrap,
            bootstrap_method=bootstrap_method, bootstrap_ci=bootstrap_ci,
            random_state=random_state, xlag_fit=xlag_fit, params=params,
            h_lag=h_lag, n_obs=n_obs,
        )
        params["bootstrap"] = boot

    if plot:
        fig = plt.figure(
            figsize=(12, 7),
            dpi=200,
        )

        gs_plot = gridspec.GridSpec(
            2,
            1,
            height_ratios=[1, 3],
        )

        ax0 = plt.subplot(
            gs_plot[0]
        )

        ax0.bar(
            h_lag[:, 0],
            n_obs[:, 0],
            edgecolor="black",
            align="center",
            width=bin_size / 2.0,
        )

        ax0.grid(
            which="minor"
        )

        ax1 = plt.subplot(
            gs_plot[1],
            sharex=ax0,
        )

        ax1.plot(
            h_lag[:, 0],
            gamma[:, 0],
            "o",
            markeredgecolor="black",
            color="tab:blue",
            label="Pooled experimental",
            zorder=5,
        )

        if boot is not None:
            first = True
            for curve in boot["model_samples"]:
                if np.any(np.isfinite(curve)):
                    ax1.plot(xlag_fit, curve, color="0.7", lw=0.8, alpha=0.2,
                             label="Resampled fits" if first else None, zorder=1)
                    first = False
            if np.any(np.isfinite(boot["model_q05"])):
                label = (f"Leave-one-index-out {boot['ci'][0]:g}-{boot['ci'][1]:g}% envelope"
                         if boot["method"] == "index" else
                         f"Bootstrap {boot['ci'][0]:g}-{boot['ci'][1]:g}% CI")
                ax1.fill_between(xlag_fit, boot["model_q05"], boot["model_q95"],
                                 color="tab:orange", alpha=0.2, label=label, zorder=2)
            if np.any(np.isfinite(boot["model_mean"])):
                ax1.plot(xlag_fit, boot["model_mean"], color="tab:orange", lw=2,
                         label="Replicate mean", zorder=3)

        if transform is None:
            _plot_variogram_model_piecewise(
                ax1,
                xlag_fit,
                gamma_pred,
                params=params,
                color="k",
                lw=2.0,
                ls="-",
                label=(
                    r"Model, $R^2$ (WLS|OLS) = "
                    r"%.2f|%.2f"
                    % (r2_wls, r2_ols)
                ),
                zorder=4,
                show_zero_point=True,
            )

        else:
            _plot_correlation_model_piecewise(
                ax1,
                xlag_fit,
                gamma_pred,
                params=params,
                color="k",
                lw=2.0,
                ls="-",
                label=(
                    r"Model, $R^2$ (WLS|OLS) = "
                    r"%.2f|%.2f"
                    % (r2_wls, r2_ols)
                ),
                zorder=4,
                show_zero_point=True,
            )

        plt.setp(
            ax0.get_xticklabels(),
            visible=False,
        )

        ax0.set_ylabel("Number of Lags, N")

        ax0.set_ylim(0, max(n_obs[:, 0]))
        # Avoid overlapping the top-panel zero tick with the lower-panel labels.
        yticks = ax0.get_yticks()
        if yticks.size > 1:
            ax0.set_yticks(yticks[1:])

        ax1.set_xlim(0, float(max_distance))

        ax1.set_xlabel(
            "lag distance"
        )

        ax1.legend(
            loc="upper left"
            if transform is None
            else "lower left"
        )

        ax1.set_xticks(
            h_lag[:, 0]
        )

        num_ticks = len(
            h_lag[:, 0]
        )

        if num_ticks <= 30:
            step = 1
        elif num_ticks <= 50:
            step = 2
        elif num_ticks <= 70:
            step = 3
        elif num_ticks <= 90:
            step = 4
        else:
            step = max(
                1,
                num_ticks // 20,
            )

        for i, label in enumerate(
            ax1.get_xticklabels()
        ):
            if i % step != 0:
                label.set_visible(
                    False
                )

        ax0.xaxis.grid(
            True,
            which="major",
            linestyle="--",
        )

        ax1.xaxis.grid(
            True,
            which="major",
            linestyle="--",
        )

        if transform is None:
            y_all = np.concatenate([
                np.asarray(
                    gamma[:, 0],
                    dtype=float,
                ),
                np.asarray(
                    gamma_pred,
                    dtype=float,
                ),
            ])

            y_all = y_all[
                np.isfinite(y_all)
            ]

            ymax = (
                np.nanmax(y_all)
                if y_all.size
                else 1.0
            )

            ax1.set_ylim(
                0,
                ymax + 0.075,
            )

            ax1.set_ylabel(
                r"Semivariance, $\gamma$ (%s)"
                % estimator_type
            )

        else:
            ax1.set_yticks([
                -1.00,
                -0.75,
                -0.50,
                -0.25,
                0.00,
                0.25,
                0.50,
                0.75,
                1.00,
            ])

            ax1.set_ylim(
                -1,
                1,
            )

            ax1.set_ylabel(
                r"Correlation, $\rho$"
            )

        plt.subplots_adjust(
            hspace=0.0
        )

        if plot_path is not None:
            fig.savefig(
                plot_path,
                dpi=200,
                bbox_inches="tight",
            )

            plt.close(
                fig
            )

        else:
            plt.show()
            plt.close(
                fig
            )

    return (
        h_lag,
        n_obs,
        gamma,
        params,
        r2_wls,
        r2_ols,
    )

# Grouped variogram fitting

def _bootstrap_variofitpool(
    df, values_col, index_col, coord_cols, distance_type, max_distance, bin_size,
    estimator_type, model_type, weight_fn, weight_params, xmax_factor,
    fix_nugget, fix_sill, transform, lag_repr, balltree_leaf_size,
    max_neighbors, query_chunk_size, bootstrap, bootstrap_method, bootstrap_ci,
    random_state, xlag_fit, params, h_lag, n_obs,
):
    """Resample a pooled variogram without ever creating cross-group pairs.

    Pair and point are ordinary nonparametric bootstraps. Index removes one
    whole independent field per replicate, so its percentiles are a
    leave-one-group-out sensitivity envelope, not confidence limits.
    """
    method = str(bootstrap_method).lower().strip()
    if method not in ("pair", "point", "index"):
        raise ValueError("bootstrap_method must be 'pair', 'point', or 'index'.")
    qlo, qhi = map(float, bootstrap_ci)
    if not 0 <= qlo < qhi <= 100:
        raise ValueError("bootstrap_ci must satisfy 0 <= lower < upper <= 100.")

    groups = list(df.groupby(index_col, sort=False, observed=True, dropna=True))
    if method == "index" and len(groups) < 2:
        raise ValueError("Leave-one-index-out requires at least two independent groups.")
    if bootstrap == "all":
        if method != "index":
            raise ValueError("bootstrap='all' is only valid for bootstrap_method='index'.")
        n_boot = len(groups)
    else:
        n_boot = int(bootstrap)
        if n_boot < 1:
            raise ValueError("bootstrap must be a positive integer or 'all' for index.")
        if method == "index":
            n_boot = min(n_boot, len(groups))

    rng = np.random.default_rng(random_state)
    group_labels = [name for name, _ in groups]
    omitted = None
    if method == "index":
        picks = (np.arange(len(groups)) if n_boot == len(groups)
                 else rng.choice(len(groups), size=n_boot, replace=False))
        omitted = [group_labels[int(i)] for i in picks]

    nmax = int(np.ceil(max_distance / bin_size))
    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)
    counts_full = np.zeros(nmax, dtype=float)
    counts_full[np.searchsorted(h_full, np.asarray(h_lag).ravel())] = np.asarray(n_obs).ravel()
    experimental_boot = np.full((n_boot, nmax), np.nan)
    model_boot = np.full((n_boot, xlag_fit.size), np.nan)
    param_keys = [key for key, value in params.items() if np.isscalar(value)]
    param_boot = {key: np.full(n_boot, np.nan) for key in param_keys}
    r2w_boot, r2o_boot = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    failure_messages = {}

    if method == "pair":
        distances, increments = [], []
        columns = [coord_cols] if isinstance(coord_cols, str) else list(coord_cols)
        for _, part in groups:
            vals = part[values_col].to_numpy(float)
            coords = part[columns].to_numpy(float)
            valid = np.isfinite(vals) & np.isfinite(coords).all(axis=1)
            if valid.sum() < 2:
                continue
            d, dz = _build_pair_arrays(
                vals[valid], coords[valid], distance_type, max_distance, bin_size,
                balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
                query_chunk_size=query_chunk_size,
            )
            if d.size:
                distances.append(d)
                increments.append(dz)
        if not distances:
            raise ValueError("No pairs are available for pooled pair bootstrap.")
        d_all = np.concatenate(distances)
        dz_all = np.concatenate(increments)
        estimator_fn = {"Matheron": matheron, "CressieHawkins": cressie_hawkins,
                        "Dowd": dowd}[estimator_type]

    # For classical Matheron, retain O(groups * lag_bins) sufficient statistics
    # rather than rebuilding all other groups for each omitted index.
    if method == "index" and estimator_type == "Matheron":
        columns = [coord_cols] if isinstance(coord_cols, str) else list(coord_cols)
        per_group_stats = []
        total_sum = np.zeros(nmax, dtype=float)
        total_count = np.zeros(nmax, dtype=np.int64)
        for _, part in groups:
            group_sum = np.zeros(nmax, dtype=float)
            group_count = np.zeros(nmax, dtype=np.int64)
            vals = part[values_col].to_numpy(dtype=float)
            coords = part[columns].to_numpy(dtype=float)
            valid = np.isfinite(vals) & np.isfinite(coords).all(axis=1)
            if np.count_nonzero(valid) >= 2:
                vals, coords = vals[valid], coords[valid]
                for i, j, dist in _iter_unique_balltree_pairs(
                    coords, distance_type, max_distance, bin_size,
                    balltree_leaf_size=balltree_leaf_size,
                    max_neighbors=max_neighbors, query_chunk_size=query_chunk_size,
                ):
                    kbin = np.minimum(np.floor(dist / bin_size).astype(np.intp), nmax - 1)
                    group_count += np.bincount(kbin, minlength=nmax)
                    group_sum += np.bincount(kbin, weights=0.5 * (vals[i]-vals[j])**2,
                                             minlength=nmax)
            per_group_stats.append((group_sum, group_count))
            total_sum += group_sum
            total_count += group_count

    common_kwargs = dict(
        values_col=values_col, index_col=index_col, coord_cols=coord_cols,
        distance_type=distance_type, max_distance=max_distance, bin_size=bin_size,
        estimator_type=estimator_type, model_type=model_type, weight_fn=weight_fn,
        weight_params=weight_params, xmax_factor=xmax_factor, fix_nugget=fix_nugget,
        fix_sill=fix_sill, plot=False, show_progress=False,
        balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
        transform=transform, lag_repr=lag_repr, query_chunk_size=query_chunk_size,
        bootstrap=None,
    )
    model_fn = VARIOGRAM_MODELS[model_type]
    for k in range(n_boot):
        try:
            if method == "pair":
                draw = rng.integers(d_all.size, size=d_all.size)
                _, _, gamma_full_b, h_b, n_b, gamma_b = _binned_semivariogram_from_pairs(
                    d_all[draw], dz_all[draw], bin_size, max_distance,
                    estimator_type, estimator_fn, lag_repr=lag_repr,
                )
                experimental_boot[k] = gamma_full_b.ravel()
                fit = _fit_variogram_from_binned_data(
                    h_b, n_b, gamma_b, model_type=model_type,
                    weight_fn=weight_fn, weight_params=weight_params,
                    xmax_factor=xmax_factor, fix_nugget=fix_nugget,
                    fix_sill=fix_sill, transform=None,
                )
                _, _, _, raw_params, r2w, r2o = fit
                if transform is None:
                    experimental_boot[k] = gamma_full_b.ravel()
                    pfit = raw_params
                    curve = model_fn(xlag_fit, *theta_from_params(raw_params, model_type))
                else:
                    sill = _get_total_sill_from_params(raw_params)
                    experimental_boot[k] = _gamma_to_correlation(gamma_full_b.ravel(), sill)
                    pfit = _pack_corr_params_from_vario(model_type, raw_params)
                    curve = _evaluate_model_from_params(model_type, xlag_fit, pfit,
                                                        transform="correlation")
            elif method == "index" and estimator_type == "Matheron":
                gsum, gcnt = per_group_stats[int(picks[k])]
                cnt = total_count - gcnt
                with np.errstate(divide="ignore", invalid="ignore"):
                    gam = np.divide(total_sum - gsum, cnt,
                                    out=np.full(nmax, np.nan), where=cnt > 0)
                experimental_boot[k] = gam
                fit = _fit_variogram_from_binned_data(
                    h_full, cnt, gam, model_type=model_type, weight_fn=weight_fn,
                    weight_params=weight_params, xmax_factor=xmax_factor,
                    fix_nugget=fix_nugget, fix_sill=fix_sill, transform=None,
                )
                _, _, _, raw_params, r2w, r2o = fit
                if transform is None:
                    experimental_boot[k] = gam
                    pfit = raw_params
                else:
                    sill = _get_total_sill_from_params(raw_params)
                    experimental_boot[k] = _gamma_to_correlation(gam, sill)
                    pfit = _pack_corr_params_from_vario(model_type, raw_params)
                curve = _evaluate_model_from_params(model_type, xlag_fit, pfit,
                                                    transform=transform)
            else:
                if method == "point":
                    pieces = [part.iloc[rng.integers(len(part), size=len(part))]
                              for _, part in groups]
                    resampled = pd.concat(pieces, ignore_index=True)
                else:
                    resampled = pd.concat([part for name, part in groups
                                           if name != omitted[k]], ignore_index=True)
                h_b, _, experimental_b, pfit, r2w, r2o = variofitpool(
                    df=resampled, **common_kwargs,
                )
                experimental_boot[k, np.searchsorted(h_full, h_b.ravel())] = experimental_b.ravel()
                curve = _evaluate_model_from_params(model_type, xlag_fit, pfit,
                                                    transform=transform)
            model_boot[k] = curve
            r2w_boot[k], r2o_boot[k] = r2w, r2o
            for key in param_keys:
                param_boot[key][k] = float(pfit[key])
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            failure_messages[k] = str(exc)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        g_mean, g_lo, g_hi, ng = _bootstrap_summary(experimental_boot, qlo, qhi)
        m_mean, m_lo, m_hi, nm = _bootstrap_summary(model_boot, qlo, qhi)
    if nm == 0:
        warnings.warn("No pooled variogram resampling fits succeeded; inspect failure_messages.", RuntimeWarning)
    return dict(
        n_bootstrap=n_boot, method=method, ci=(qlo, qhi), random_state=random_state,
        resampling="leave_one_index_out" if method == "index" else "bootstrap",
        omitted_indices=omitted, successful_gamma_bootstrap=ng,
        successful_model_bootstrap=nm, failure_messages=failure_messages,
        h_lag_full=h_full, n_obs_full=counts_full, gamma_samples=experimental_boot,
        gamma_mean=g_mean, gamma_q05=g_lo, gamma_q95=g_hi, xlag_fit=xlag_fit.copy(),
        model_samples=model_boot, model_mean=m_mean, model_q05=m_lo, model_q95=m_hi,
        param_samples=param_boot, r2_wls_samples=r2w_boot, r2_ols_samples=r2o_boot,
    )

def variofitmulti(
    df,
    values_col,
    index_col,
    coord_cols,
    distance_type,
    max_distance,
    bin_size,
    estimator_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_nugget=True,
    fix_sill=False,
    plot_single=False,
    plot_summary=False,
    summary_figpath=None,
    show_progress=True,
    balltree_leaf_size=40,
    max_neighbors=None,
    transform=None,
    lag_repr="center",
    query_chunk_size=512,
    on_error="raise",
):
    """
    Fit an experimental variogram separately for each group in a table.

    For each unique value of `index_col`, the function subsets the data, calls
    `variofit`, and stores the experimental ordinates, fitted parameters, and fit
    statistics. Because all groups share the same lag-bin definition, the outputs
    can also be assembled into wide lag-by-group tables for later comparison or
    summary plotting.

    All groups share a **common equal-width bin grid** defined by `max_distance`
    and `bin_size`. The representative lag axis attached to that grid is controlled
    by `lag_repr`, so the results can be combined into wide matrices with one
    column per group.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table containing the values, grouping IDs, and coordinates.
    values_col : str
        Column name of the variable to be variogrammed (e.g. 'PGA', residuals).
    index_col : str
        Column whose values define groups (e.g. 'evid' for event-wise variograms).
    coord_cols : tuple[str, str] or list[str] or str
        Coordinate columns, depending on `distance_type`:

        - 'geographic' or 'geographical':
            (lat_col, lon_col) in degrees.
        - 'cartesian':
            (x_col, y_col) in the same linear units as `bin_size`.
        - 'euclidean':
            list/tuple of columns forming an (n, d) coordinate array.
        - 'angular':
            single column name or (colname,) with angles in degrees.

    distance_type : {'geographic', 'geographical', 'cartesian', 'angular', 'euclidean'}
        Passed directly to `variofit` to select the distance metric.
    max_distance : float
        Maximum lag used to define the bin grid. Together with `bin_size` this
        sets the number of bins used by `variofit`.
    bin_size : float
        Width of each lag bin (same units as `max_distance`).
    estimator_type : {'Matheron', 'CressieHawkins', 'Dowd'}
        Semivariogram estimator passed through to `variofit`.
    model_type : {'exponential', 'cubic', 'powered_exponential', 'matern',
                  'gaussian', 'spherical', 'damped_cosine_angle',
                  'angular_dissimilarity'}
        Variogram model to fit in each group (see `variofit` for details).
    weight_fn : {None, 'ols', 'inverse-linear weighting', 'exponential weighting',
                 'powered weighting', 'linear weighting'}, optional
        Bin weighting scheme for the WLS fit in `variofit`.
    weight_params : list, dict, or None, optional
        Parameters for `weight_fn` (e.g. {'b': 50.0, 'alpha': 1.0}). See `variofit`.
    xmax_factor : float or None, default 2.0
        Scaling factor used when constructing upper bounds and initial guesses
        for the model range parameter in `make_init_and_bounds`.
    fix_nugget : bool, default True
        If True, fixes the nugget (b) to 0.0 during fitting.
    fix_sill : bool, default False
        If True, fixes the total sill (c0 + b) to 1.0 during fitting.
        If the nugget is also free, the partial sill is constrained as c0 = 1 - b.
    plot_single : bool, default False
        If True, `variofit` produces a two-panel plot for each group.
    plot_summary : bool, default False
        If True, produce a single summary figure showing:
          - all experimental semivariograms as coloured points (by n_obs), and
          - mean / median fitted curves plus 5–95% envelope over groups.
    summary_figpath : str or None, default None
        If not None and `plot_summary` is True, save the summary figure to this path.
    show_progress : bool, default True
        If True, wrap the group loop in a tqdm progress bar.
    balltree_leaf_size : int, default 40
        Passed to `variofit`. Leaf size for the BallTree used for every supported
        distance type, including the unit-circle representation of angular lags.
    max_neighbors : int or None, default None
        Passed to `variofit`. If None, all unique pairs within `max_distance`
        are retained. A positive integer caps the nearest forward neighbours
        retained per source observation, producing an approximate result that
        can depend on row ordering.
    query_chunk_size : int, default 512
        Passed to `variofit`. Number of source observations submitted to each
        BallTree radius query within a group. This controls temporary query
        memory only and does not change pair membership.
    transform : {None, 'correlation'}, default None
        Output transform applied after fitting.

        - None:
            Return the usual semivariogram outputs.
        - 'correlation':
            Keep fitting in semivariogram space, but return:
              * experimental ordinates transformed to correlation space
              * fitted parameters in normalized correlation-form
              * fitted/bootstrapped curves evaluated in correlation space

        For the auto-case, the transformed parameterization uses:
            c0_corr = c0 / (c0 + b)
            b_corr  = b  / (c0 + b)
        with all range/shape parameters unchanged.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag attached to each equal-width bin. This controls the
        x-axis used in the returned wide lag tables and in the per-group fitting,
        but does not change bin membership.
    on_error : {'raise', 'skip'}, default 'raise'
        Behaviour when fitting an individual group fails. 'raise' propagates the
        error with the group identifier; 'skip' issues a RuntimeWarning and
        continues fitting the remaining groups.
    Returns
    -------
    summary : pandas.DataFrame
        One row per group with:
          - 'values_index' : group ID (from `index_col`)
          - 'n_samples'    : number of observations in the group
          - 'mean', 'std'  : sample statistics of `values_col`
          - 'n_bins'       : number of non-empty variogram bins
          - 'r2_wls', 'r2_ols' : weighted and unweighted R² of the fitted model
          - plus one column per model parameter (e.g. 'r', 'c0', 'b').
    df_n_obs : pandas.DataFrame
        Wide matrix of pair counts per bin. First column 'h_lag' is the global
        representative lag axis; one additional column per group with n_obs at each lag.
    df_gamma : pandas.DataFrame
        Wide matrix of experimental semivariance on the same lag axis as df_n_obs.
    results : dict
        Mapping {group_id: (h_lag, n_obs, gamma, params, r2_wls, r2_ols)} with
        the raw `variofit` output for each group.
    """

    _validate_transform(transform)

    if on_error not in ("raise", "skip"):
        raise ValueError("on_error must be 'raise' or 'skip'.")

    font_size = 12
    results = {}
    summary_rows = []

    # full list of representative lag values (global index for wide frames)
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    full_h = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)
    full_h = np.round(full_h, 12)

    # initialize wide frames with the global bin axis
    df_n_obs = pd.DataFrame({"h_lag": full_h})
    df_gamma = pd.DataFrame({"h_lag": full_h})

    param_keys = None

    df = df.copy()
    df[index_col] = df[index_col].astype(str).str.strip()
    gb = df.groupby(index_col, sort=False, observed=False)

    dt = str(distance_type).lower().strip()

    if show_progress:
        group_iter = tqdm(gb, total=gb.ngroups, desc="Fitting groups")
    else:
        group_iter = gb

    for gid, gdf in group_iter:

        # values
        vals = gdf[values_col].to_numpy(dtype=float)
        mu = float(np.mean(vals))
        sig = float(np.std(vals, ddof=1))

        # coordinates (match variofit capability)
        if dt in ("geographic", "geographical"):
            lat = gdf[coord_cols[0]].to_numpy(dtype=float)
            lon = gdf[coord_cols[1]].to_numpy(dtype=float)
            coords = np.column_stack([lat, lon])
            distance_type_pass = "geographic" if dt == "geographic" else "geographical"

        elif dt == "cartesian":
            if len(coord_cols) != 2:
                raise ValueError("cartesian requires coord_cols=(x_col, y_col)")
            x = gdf[coord_cols[0]].to_numpy(dtype=float)
            y = gdf[coord_cols[1]].to_numpy(dtype=float)
            coords = np.column_stack([x, y])
            distance_type_pass = "cartesian"

        elif dt == "euclidean":
            coords = gdf[list(coord_cols)].to_numpy(dtype=float)
            distance_type_pass = "euclidean"

        elif dt == "angular":
            # allow "theta" or ("theta",)
            if isinstance(coord_cols, str):
                theta = gdf[coord_cols].to_numpy(dtype=float)
            elif isinstance(coord_cols, (list, tuple)) and len(coord_cols) == 1:
                theta = gdf[coord_cols[0]].to_numpy(dtype=float)
            else:
                raise ValueError("angular requires a single column name in coord_cols")
            coords = theta
            distance_type_pass = "angular"

        else:
            raise ValueError(
                "Invalid distance_type: choose 'geographic', 'geographical', "
                "'cartesian', 'angular', or 'euclidean'"
            )

        # call variofit main function
        try:
            res = variofit(
                values=vals,
                coordinates=coords,
                distance_type=distance_type_pass,
                max_distance=max_distance,
                bin_size=bin_size,
                estimator_type=estimator_type,
                model_type=model_type,
                weight_fn=weight_fn,
                weight_params=weight_params,
                xmax_factor=xmax_factor,
                fix_nugget=fix_nugget,
                fix_sill=fix_sill,
                plot=plot_single,
                balltree_leaf_size=balltree_leaf_size,
                max_neighbors=max_neighbors,
                query_chunk_size=query_chunk_size,
                transform=transform,
                lag_repr=lag_repr,
            )

        except RuntimeError as exc:
            msg = (
                f"Variogram fit failed for {index_col}={gid!r}, "
                f"values_col={values_col!r}, n={len(vals)}, "
                f"model_type={model_type!r}: {exc}"
            )

            if on_error == "raise":
                raise RuntimeError(msg) from exc

            warnings.warn(msg, RuntimeWarning)
            continue

        h_lag, n_obs, gamma, params, r2_wls, r2_ols = res

        results[gid] = res

        if param_keys is None:
            param_keys = list(params.keys())
            # param_keys = [k for k in params.keys() if k != "bootstrap"]

        # align this group's vectors to the global bin axis
        h = np.round(np.asarray(h_lag).ravel(), 12)
        s_n = pd.Series(np.asarray(n_obs).ravel(), index=h)
        s_g = pd.Series(np.asarray(gamma).ravel(), index=h)

        df_n_obs[gid] = s_n.reindex(full_h).to_numpy()
        df_gamma[gid] = s_g.reindex(full_h).to_numpy()

        summary_rows.append({
            "values_index": gid,
            "n_samples": int(len(vals)),
            "mean": mu,
            "std": sig,
            "n_bins": int(h_lag.shape[0] if hasattr(h_lag, "shape") else len(h_lag)),
            "r2_wls": float(r2_wls),
            "r2_ols": float(r2_ols),
            **{k: float(params.get(k, np.nan)) for k in param_keys},
        })

    summary = pd.DataFrame(
        summary_rows,
        columns=(["values_index","n_samples","mean","std","n_bins","r2_wls","r2_ols"] + (param_keys or []))
    )

    # ---- summary plot block unchanged (your existing code) ----
    if plot_summary:
        # long (tidy) data for plotting
        g_long = df_gamma.melt(id_vars='h_lag', var_name='group', value_name='gamma')
        n_long = df_n_obs.melt(id_vars='h_lag', var_name='group', value_name='n_obs')
        M = g_long.merge(n_long, on=['h_lag','group'])
        M = M[M['gamma'].notna()]

        fig, ax = plt.subplots(figsize=(12, 7), dpi=200)
        sc = ax.scatter(
            M['h_lag'].to_numpy(),
            M['gamma'].to_numpy(),
            c=M['n_obs'].to_numpy(),
            s=12,
            cmap=plt.get_cmap("coolwarm"),
            norm=mpl.colors.LogNorm(),
            alpha=0.8,
            edgecolor='k',
            linewidths=0.1,
            zorder=1
        )

        x_plot_max = float(np.max(full_h) + bin_size / 2.0)
        xlag_fit = np.linspace(0.0, x_plot_max, 1000)

        # aggregated params
        params_mean = {}
        params_median = {}

        for k in param_keys:
            vals_k = []
            for _, (_, _, _, params_g, _, _) in results.items():
                vals_k.append(float(params_g.get(k, np.nan)))
            vals_k = np.asarray(vals_k, float)
            params_mean[k] = float(np.nanmean(vals_k))
            params_median[k] = float(np.nanmedian(vals_k))

        if transform == "correlation":
            params_mean = _renormalize_correlation_params(params_mean)
            params_median = _renormalize_correlation_params(params_median)

        y_mean = _evaluate_model_from_params(model_type, xlag_fit, params_mean, transform=transform)
        y_median = _evaluate_model_from_params(model_type, xlag_fit, params_median, transform=transform)

        Ys = []
        for gid, res_g in results.items():
            try:
                _, _, _, params_g, *_ = res_g
            except Exception:
                continue
            Ys.append(_evaluate_model_from_params(model_type, xlag_fit, params_g, transform=transform))

        if Ys:
            Y = np.asarray(Ys, dtype=float)
            y_lo = np.nanpercentile(Y, 5.0, axis=0)
            y_hi = np.nanpercentile(Y, 95.0, axis=0)

            lo = np.minimum(y_lo, y_hi)
            hi = np.maximum(y_lo, y_hi)

            if transform is None:
                # semivariograms should be nondecreasing
                y_lo = np.maximum.accumulate(lo)
                y_hi = np.maximum.accumulate(hi)
            else:
                # correlations should be nonincreasing
                y_lo = np.minimum.accumulate(lo)
                y_hi = np.minimum.accumulate(hi)

        else:
            y_lo = y_median.copy()
            y_hi = y_median.copy()

        if transform is None:
            _plot_variogram_model_piecewise(
                ax, xlag_fit, y_mean, params_mean,
                color='k', lw=1.5, ls='-',
                label='mean fit', zorder=1000, show_zero_point=True
            )
            _plot_variogram_model_piecewise(
                ax, xlag_fit, y_median, params_median,
                color='k', lw=1.5, ls='--',
                label='median fit', zorder=1000, show_zero_point=True
            )
        else:
            _plot_correlation_model_piecewise(
                ax, xlag_fit, y_mean, params_mean,
                color='k', lw=1.5, ls='-',
                label='mean fit', zorder=1000, show_zero_point=True
            )
            _plot_correlation_model_piecewise(
                ax, xlag_fit, y_median, params_median,
                color='k', lw=1.5, ls='--',
                label='median fit', zorder=1000, show_zero_point=True
            )

        ax.fill_between(xlag_fit, y_lo, y_hi, color='forestgreen', alpha=0.15, label='5–95% fit', zorder=0)

        for gid, (h_lag_g, n_obs_g, gamma_g, params_g, r2_wls_g, r2_ols_g) in results.items():
            y_fit_g = _evaluate_model_from_params(model_type, xlag_fit, params_g, transform=transform)
            ax.plot(xlag_fit, y_fit_g, '-k', lw=0.2, alpha=0.6)

        cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.04, aspect=40)
        cb.set_label('Observations per bin, n', fontsize = font_size)
        cb.ax.tick_params(labelsize=font_size)
        ax.legend(loc='best', frameon=False, fontsize = font_size)

        ax.set_xlabel("lag distance", fontsize=font_size)

        if transform is None:
            ax.set_ylabel(r'Semivariance, $\gamma$ (%s)' % estimator_type, fontsize=font_size)
            ax.set_ylim(0, float(np.nanmax(M['gamma'].to_numpy())))

        else:
            ax.set_ylabel(r'Correlation, $\rho$', fontsize=font_size)
            ax.set_ylim(-1, 1)

        ax.tick_params(axis='both', labelsize=font_size)
        ax.set_xlim(0, x_plot_max)
        ax.grid(True, linestyle='--', alpha=0.3)

        if summary_figpath is not None:
            fig.savefig(summary_figpath, dpi=200, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()
            plt.close(fig)
    return summary, df_n_obs, df_gamma, results

# Cross-variogram fitting and helper functions
def _compute_distance_and_ratio(coords, distance_type, bin_size):
    """
    Compute the full pairwise distance matrix and its floor-based bin-index matrix.

    This helper is only used in the parts of the cross-variogram workflow that
    still rely on the dense distance-ratio formulation rather than the pair-list
    workflow used elsewhere.

    Parameters
    ----------
    coords : array_like, shape (n, d)
        Coordinates for all observations.
    distance_type : {'geographic', 'geographical', 'cartesian', 'euclidean', 'angular'}
        Distance metric used to construct the full distance matrix.
    bin_size : float
        Lag-bin width used to convert distances to floor-based interval-bin indices.

    Returns
    -------
    distance : ndarray, shape (n, n)
        Full pairwise distance matrix.
    distance_ratio : ndarray, shape (n, n)
        Floor(distance / bin_size) matrix used for interval-based lag assignment.
    """
    coords = np.asarray(coords, float)

    distance_type = str(distance_type).lower().strip()
    if distance_type == "geographical":
        distance_type = "geographic"

    if distance_type == 'geographic':
        # coords[:,0]=lat, coords[:,1]=lon
        lat = coords[:, 0]
        lon = coords[:, 1]
        distance = np.asarray(
            haversine_oq(lon, lat, lon, lat, radians=False, earth_rad=6371.227),
            dtype=float
        )
        distance_ratio = np.floor(distance / float(bin_size)).astype(int)

    elif distance_type == 'cartesian':
        # coords: (n,2) = (x,y)
        if coords.shape[1] != 2:
            raise ValueError("cartesian requires coordinates shape (n,2): (x, y)")
        dx = coords[:, None, 0] - coords[None, :, 0]
        dy = coords[:, None, 1] - coords[None, :, 1]
        distance = np.hypot(dx, dy)
        distance_ratio = np.floor(distance / float(bin_size)).astype(int)

    elif distance_type == 'euclidean':
        diff = coords[:, None, :] - coords[None, :, :]
        distance = np.linalg.norm(diff, axis=-1)
        distance_ratio = np.floor(distance / float(bin_size)).astype(int)

    elif distance_type == 'angular':
        # coords expected as angles in degrees
        theta_deg = np.asarray(coords, float)
        if theta_deg.ndim == 2:
            if theta_deg.shape[1] != 1:
                raise ValueError("angular distance requires a single angular coordinate per row.")
        theta = np.mod(theta_deg.ravel(), 360.0)
        delta = np.abs(theta[:, None] - theta[None, :])
        distance = np.minimum(delta, 360.0 - delta)
        distance_ratio = np.floor(distance / float(bin_size)).astype(int)

    else:
        raise ValueError(
            "Invalid distance_type: choose 'geographic', 'cartesian', 'angular', or 'euclidean'"
        )

    return distance, distance_ratio

def _adjust_bounds_for_cross(model_type, x0, bounds, g, allow_negative_sill=True):
    """
    Relax the partial-sill bounds for cross-variogram fitting.

    Cross-variograms can legitimately have negative fitted partial sills, so this
    helper widens the bounds on `c0` around zero while leaving all other bounds
    unchanged. If the partial sill is already fixed, the bounds are returned
    unchanged.

    Parameters
    ----------
    model_type : str
        Name of the fitted model.
    x0 : sequence of float
        Initial parameter vector.
    bounds : sequence of tuple
        Bounds aligned with `x0`.
    g : array_like
        Experimental cross-semivariogram ordinates.
    allow_negative_sill : bool, default True
        If False, return the input values unchanged.

    Returns
    -------
    x0 : tuple
        Possibly adjusted initial parameter vector.
    bounds : tuple
        Possibly adjusted bounds.
    """
    if not allow_negative_sill:
        return x0, bounds

    # In your parameterizations, c0 is always the 2nd parameter
    c0_idx = 1

    g = np.asarray(g, float)
    gmax = float(np.nanmax(np.abs(g))) if g.size else 1.0

    # numeric cap based on observed magnitude
    cap = max(1e-6, 2.0 * gmax)

    bounds = list(bounds)

    # If c0 is fixed, do not relax
    try:
        lo0, hi0 = bounds[c0_idx]
    except Exception:
        return x0, tuple(bounds)

    if lo0 is not None and hi0 is not None and float(lo0) == float(hi0):
        return x0, tuple(bounds)

    lo, hi = -cap, cap
    bounds[c0_idx] = (lo, hi)

    x0 = list(x0)
    x0[c0_idx] = float(np.clip(x0[c0_idx], lo, hi))

    return tuple(x0), tuple(bounds)

def _get_nugget_from_params(params):
    """
    Safely extract the nugget parameter from a parameter dictionary.

    Parameters
    ----------
    params : dict or None
        Parameter dictionary that may contain `b`.

    Returns
    -------
    b0 : float
        Nugget value if present and finite; otherwise 0.
    """
    params = {} if params is None else dict(params)
    b0 = float(params.get("b", 0.0))
    return b0 if np.isfinite(b0) else 0.0


def _plot_variogram_model_piecewise(ax, x, y, params, color="k", lw=2.0, ls="-",
                                    label=None, zorder=4, alpha_plot=1.0,
                                    show_zero_point=True, jump_ls=":"):
    """
    Plot a variogram model with explicit nugget discontinuity:

        gamma(0)  = 0
        gamma(0+) = b

    The positive-lag branch is plotted for x > 0 only, and a vertical jump
    is drawn at x = 0 when b > 0.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    b0 = _get_nugget_from_params(params)
    has_nugget = np.isfinite(b0) and (b0 > 1e-12)

    pos = x > 0

    if has_nugget:
        ax.plot(
            x[pos], y[pos],
            color=color, lw=lw, ls=ls, label=label,
            zorder=zorder, alpha=alpha_plot
        )

        ax.plot(
            [0.0, 0.0], [0.0, b0],
            color=color, lw=max(1.0, lw * 0.8), ls=jump_ls,
            zorder=zorder, alpha=alpha_plot
        )

        if show_zero_point:
            ax.plot(
                0.0, 0.0, "o",
                ms=4, mfc="white", mec=color,
                zorder=zorder + 0.1, alpha=alpha_plot
            )
    else:
        ax.plot(
            x, y,
            color=color, lw=lw, ls=ls, label=label,
            zorder=zorder, alpha=alpha_plot
        )

def _binned_cross_semivariogram_from_pairs(
    d,
    dz1,
    dz2,
    bin_size,
    max_distance,
    lag_repr="center",
):
    """
    Bin pairwise distances and paired increments into experimental
    cross-semivariogram ordinates.

    Pair membership is defined by interval binning:
        bin k contains distances in [k*bin_size, (k+1)*bin_size),
    with the final bin capped at `max_distance`.

    Parameters
    ----------
    d : array_like
        Pairwise distances.
    dz1, dz2 : array_like
        Paired increments (z1_i - z1_j) and (z2_i - z2_j).
    bin_size : float
        Bin width.
    max_distance : float
        Maximum retained lag distance.
    lag_repr : {"center", "edge", "upper"}, default "center"
        Representative lag attached to each bin:
        - "center": midpoint of [k*bin_size, (k+1)*bin_size)
        - "edge"/"upper": upper edge of [k*bin_size, (k+1)*bin_size)

    Returns
    -------
    h_full : ndarray, shape (nmax, 1)
        Representative lag values for all bins.
    counts_full : ndarray, shape (nmax, 1)
        Pair counts for all bins.
    gamma_full : ndarray, shape (nmax, 1)
        Experimental cross-semivariance for all bins; NaN for empty bins.
    h_valid : ndarray, shape (k, 1)
        Representative lag values for non-empty bins.
    counts_valid : ndarray, shape (k, 1)
        Pair counts for non-empty bins.
    gamma_valid : ndarray, shape (k, 1)
        Experimental cross-semivariance for non-empty bins.
    """
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    d = np.asarray(d, dtype=float).ravel()
    dz1 = np.asarray(dz1, dtype=float).ravel()
    dz2 = np.asarray(dz2, dtype=float).ravel()

    if not (d.shape == dz1.shape == dz2.shape):
        raise ValueError("d, dz1, and dz2 must have the same shape.")

    mask = (
        np.isfinite(d)
        & np.isfinite(dz1)
        & np.isfinite(dz2)
        & (d >= 0.0)
        & (d <= float(max_distance))
    )
    if not np.any(mask):
        raise ValueError(
            "No pair distances fell into [0, max_distance]; check max_distance/bin_size."
        )

    d_use = d[mask]
    dz1_use = dz1[mask]
    dz2_use = dz2[mask]

    bin_idx = np.floor(d_use / float(bin_size)).astype(int)
    bin_idx = np.minimum(bin_idx, nmax - 1)

    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)
    counts = np.bincount(bin_idx, minlength=nmax).astype(float)

    cp = 0.5 * dz1_use * dz2_use
    sumcp = np.bincount(bin_idx, weights=cp, minlength=nmax)

    gamma_full = np.full(nmax, np.nan, dtype=float)
    nonempty = counts > 0
    gamma_full[nonempty] = sumcp[nonempty] / counts[nonempty]

    keep = np.isfinite(gamma_full)

    return (
        h_full.reshape(-1, 1),
        counts.reshape(-1, 1),
        gamma_full.reshape(-1, 1),
        h_full[keep].reshape(-1, 1),
        counts[keep].reshape(-1, 1),
        gamma_full[keep].reshape(-1, 1),
    )

def _stream_matheron_variogram_matrix(
    values,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Compute all auto- and cross-Matheron semivariograms in one streamed pass.

    For a vector of variables at each observation, define the increment vector
    for spatial pair ``q = (i, j)`` as

        delta_q = Z_i - Z_j.

    For variables ``a`` and ``b`` in lag bin ``k``, let
    ``P_{k,ab}`` denote the unique spatial pairs for which both corresponding
    increments are finite. Each matrix component is then

        Gamma[k, a, b]
            = [1 / (2 N[k, a, b])]
              * sum_{q in P_{k,ab}} delta[q, a] * delta[q, b],

    where ``N[k, a, b] = len(P_{k,ab})``. Consequently, different matrix
    components may have different counts when the variables contain different
    missing-value patterns.

    Diagonal entries are ordinary Matheron semivariograms and off-diagonal
    entries are Matheron cross-semivariograms.

    Pair chunks are consumed immediately and discarded. The complete arrays of
    pair distances and increments are therefore never stored, making this the
    appropriate path for large `multicrossvariofit` datasets.

    Parameters
    ----------
    values : array_like, shape (n, p) or (n,)
        Values for `p` variables at `n` common coordinates. A one-dimensional
        input is treated as one variable.
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify pairs.
    max_distance : float
        Maximum lag included in the experimental semivariograms.
    bin_size : float
        Equal lag-bin width. Candidate search uses
        ``max_distance + 0.5 * bin_size`` and final membership uses
        `max_distance`.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to each bin.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional nearest-forward-neighbour cap applied per source observation.
        If None, all unique pairs within `max_distance` are retained. A positive
        value produces an approximation that can depend on observation ordering.
    query_chunk_size : int, default 512
        Number of source observations queried at a time. This is the principal
        peak-memory control for the neighbour search.

    Returns
    -------
    h_full : ndarray, shape (n_bins,)
        Representative lag value for every bin.
    counts : ndarray of int64, shape (n_bins, p, p)
        Number of unique spatial pairs with finite increments for both variables
        contributing to each auto/cross component in each lag bin.
    gamma : ndarray, shape (n_bins, p, p)
        Experimental Matheron auto/cross-semivariogram matrix for each bin.
        Entries with zero contributing pairs are NaN.

    Notes
    -----
    The accumulator uses float64 sums and int64 counts. Peak memory is governed
    primarily by one neighbour-query chunk and one increment matrix of shape
    ``(pairs_in_chunk, p)``, rather than by the total number of retained pairs.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)

    if values.ndim != 2:
        raise ValueError("values must have shape (n,) or (n, p).")

    coords = np.asarray(coordinates, dtype=float)
    if values.shape[0] != coords.shape[0]:
        raise ValueError(
            "values and coordinates must contain the same number of rows."
        )

    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    n_variables = values.shape[1]
    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)

    cross_sum = np.zeros(
        (nmax, n_variables, n_variables), dtype=np.float64
    )
    counts = np.zeros(
        (nmax, n_variables, n_variables), dtype=np.int64
    )

    n_pair_chunks = 0

    for i_idx, j_idx, distances in _iter_unique_balltree_pairs(
        coords,
        distance_type,
        max_distance,
        bin_size,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    ):
        n_pair_chunks += 1

        bin_idx = np.floor(distances / float(bin_size)).astype(np.int64)
        bin_idx = np.minimum(bin_idx, nmax - 1)

        increments = values[i_idx, :] - values[j_idx, :]

        for k in np.unique(bin_idx):
            increment_k = increments[bin_idx == k, :]
            valid = np.isfinite(increment_k)

            if not np.any(valid):
                continue

            increment_zeroed = np.where(valid, increment_k, 0.0)
            valid_int = valid.astype(np.int64, copy=False)

            cross_sum[k] += 0.5 * (
                increment_zeroed.T @ increment_zeroed
            )
            counts[k] += valid_int.T @ valid_int

    if n_pair_chunks == 0:
        raise ValueError(
            "No unique neighbour pairs were found within max_distance."
        )

    gamma = np.full(
        (nmax, n_variables, n_variables), np.nan, dtype=float
    )
    np.divide(cross_sum, counts, out=gamma, where=counts > 0)

    return h_full, counts, gamma

def _fit_variogram_from_binned_data(
    h_lag,
    n_obs,
    gamma,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_nugget=True,
    fix_sill=False,
    is_cross=False,
    allow_negative_sill=False,
    transform=None,
    plot=False,
    plot_title=None,
    max_distance=None,
    bin_size=None,
):
    """
    Fit one variogram model to already-aggregated experimental lag bins.

    This helper separates model fitting from pair construction. It is used by
    the streaming cross- and matrix-variogram routines so that each component
    can be fitted from the small arrays of bin locations, counts and
    semivariances produced by `_stream_matheron_variogram_matrix`.

    Parameters
    ----------
    h_lag : array_like
        Representative lag values for all or selected bins.
    n_obs : array_like
        Pair counts associated with `h_lag`.
    gamma : array_like
        Experimental auto- or cross-semivariance ordinates.
    model_type : str
        Name of a model in `VARIOGRAM_MODELS`.
    weight_fn : str or None, default None
        Bin-weighting scheme accepted by `compute_distance_weights`. ``None``
        and ``'ols'`` use equal bin weights.
    weight_params : sequence, dict, or None, default None
        Parameters for the selected weight rule. When omitted for a weighted
        fit, the default is ``b = 0.25 * max(h)`` and ``alpha = 1``.
    xmax_factor : float or None, default 2.0
        Upper-range multiplier passed to `make_init_and_bounds`.
    fix_nugget : bool, default True
        If True, constrain the nugget `b` to zero.
    fix_sill : bool, default False
        If True, use the same fixed-sill rules as `variofit` and
        `crossvariofit`.
    is_cross : bool, default False
        If True, treat `gamma` as a cross-semivariogram and optionally relax the
        partial-sill bounds.
    allow_negative_sill : bool, default False
        For cross terms, allow a negative fitted partial sill. Ignored for auto
        terms.
    transform : {None, 'correlation'}, default None
        If ``'correlation'``, fit in semivariogram space and transform the
        returned ordinates and parameter dictionary to the normalized
        correlation form used elsewhere in the module.
    plot : bool, default False
        If True, show a two-panel count and fitted-model plot.
    plot_title : str or None, default None
        Optional title displayed on the count panel.
    max_distance : float or None, default None
        Requested maximum lag used to define the smooth plotting grid. If None,
        the largest retained representative lag is used.
    bin_size : float or None, default None
        Bin width. When supplied, half a bin is added to the plotting limit and
        used as the bar width scale.

    Returns
    -------
    h_valid : ndarray, shape (k, 1)
        Lag representatives for bins with finite ordinates and positive counts.
    n_valid : ndarray, shape (k, 1)
        Pair counts for the returned bins.
    gamma_or_rho : ndarray, shape (k, 1)
        Experimental semivariogram ordinates, or transformed correlation
        ordinates when `transform='correlation'`.
    params : dict
        Fitted model parameters in semivariogram or normalized correlation form.
    r2_wls : float
        Weighted R-squared evaluated in the original semivariogram fitting space.
    r2_ols : float
        Ordinary R-squared evaluated in the original semivariogram fitting space.

    Notes
    -----
    A cross-semivariogram with a non-positive fitted cross-sill cannot be
    converted using the module's current ``1 - gamma / sill`` correlation
    transform; the same validation used by `crossvariofit` is retained here.
    """
    _validate_transform(transform)

    if model_type not in VARIOGRAM_MODELS:
        raise ValueError(f"Invalid model_type: {model_type!r}.")

    if is_cross and fix_sill and allow_negative_sill:
        raise ValueError(
            "fix_sill=True is incompatible with "
            "allow_negative_sill=True for cross-variograms."
        )

    h = np.asarray(h_lag, dtype=float).ravel()
    counts = np.asarray(n_obs, dtype=float).ravel()
    g = np.asarray(gamma, dtype=float).ravel()

    if not (h.shape == counts.shape == g.shape):
        raise ValueError(
            "h_lag, n_obs, and gamma must have matching shapes."
        )

    keep = (
        np.isfinite(h)
        & np.isfinite(counts)
        & np.isfinite(g)
        & (counts > 0.0)
    )
    h = h[keep]
    counts = counts[keep]
    g = g[keep]

    if h.size == 0:
        quantity = "cross-semivariance" if is_cross else "semivariance"
        raise ValueError(
            f"No valid lag bins with a defined experimental {quantity} were found."
        )

    if weight_fn is None or str(weight_fn).lower() == "ols":
        weights = np.ones_like(h, dtype=float)
    else:
        if weight_params is None:
            weight_params_fit = [0.25 * float(h.max()), 1.0]
        elif isinstance(weight_params, dict):
            weight_params_fit = [
                weight_params.get("b", 0.25 * float(h.max())),
                weight_params.get("alpha", 1.0),
            ]
        else:
            weight_params_fit = list(weight_params)

        weights = compute_distance_weights(
            h,
            counts,
            weight_type=weight_fn,
            weight_params=weight_params_fit,
        )

    model_fn = VARIOGRAM_MODELS[model_type]

    if fix_sill and not fix_nugget:
        x0_full, bounds_full = make_init_and_bounds(
            model_type,
            h,
            g,
            xmax_factor=xmax_factor,
            fix_nugget=False,
            fix_sill=False,
        )
        x0, bounds = _compress_init_bounds_fixed_total_sill(
            model_type, x0_full, bounds_full
        )

        result = minimize(
            fun=lambda theta: _objective_func_fixed_total_sill(
                theta,
                h,
                g,
                weights,
                model_type,
                model_fn,
            ),
            x0=x0,
            bounds=bounds,
        )

        if not result.success:
            raise RuntimeError(
                f"Variogram-model optimization failed: {result.message}"
            )

        theta_hat = np.asarray(
            _expand_theta_fixed_total_sill(model_type, result.x),
            dtype=float,
        )

    else:
        x0, bounds = make_init_and_bounds(
            model_type,
            h,
            g,
            xmax_factor=xmax_factor,
            fix_nugget=fix_nugget,
            fix_sill=fix_sill,
        )

        if is_cross:
            x0, bounds = _adjust_bounds_for_cross(
                model_type,
                x0,
                bounds,
                g,
                allow_negative_sill=allow_negative_sill,
            )

        result = minimize(
            fun=lambda theta: objective_func(
                theta, h, g, weights, model_fn
            ),
            x0=x0,
            bounds=bounds,
        )

        if not result.success:
            raise RuntimeError(
                f"Variogram-model optimization failed: {result.message}"
            )

        theta_hat = np.asarray(result.x, dtype=float)

    fitted_bins_raw = model_fn(h, *theta_hat)
    r2_wls = r2_score_weighted(g, fitted_bins_raw, w=weights)
    r2_ols = r2_score_weighted(g, fitted_bins_raw, w=None)

    params_raw = pack_params(model_type, theta_hat)

    if max_distance is None:
        x_max = float(np.max(h))
    else:
        x_max = float(max_distance)

    if bin_size is not None:
        x_max += 0.5 * float(bin_size)

    xfit = np.linspace(0.0, x_max, 1000)
    fitted_curve_raw = model_fn(xfit, *theta_hat)

    if transform is None:
        values_out = g.reshape(-1, 1)
        params = params_raw
        fitted_curve = fitted_curve_raw

    else:
        sill = (
            float(params_raw.get("c0", np.nan))
            + float(params_raw.get("b", 0.0))
        )

        if not np.isfinite(sill) or sill <= 0.0:
            sill_name = "cross-sill" if is_cross else "sill"
            raise ValueError(
                "transform='correlation' requires a positive fitted "
                f"{sill_name} (c0 + b > 0)."
            )

        params = _pack_corr_params_from_vario(model_type, params_raw)
        values_out = _gamma_to_correlation(g, sill).reshape(-1, 1)
        fitted_curve = _evaluate_model_from_params(
            model_type,
            xfit,
            params,
            transform="correlation",
        )

    h_out = h.reshape(-1, 1)
    counts_out = counts.reshape(-1, 1)

    if plot:
        fig = plt.figure(figsize=(12, 7), dpi=200)
        gs_plot = gridspec.GridSpec(2, 1, height_ratios=[1, 3])

        ax0 = plt.subplot(gs_plot[0])
        bar_width = (
            0.5 * float(bin_size) if bin_size is not None else None
        )
        ax0.bar(
            h,
            counts,
            edgecolor="black",
            align="center",
            width=bar_width,
        )
        ax0.set_ylabel("Number of Lags, N")
        ax0.set_ylim(0.0, float(np.nanmax(counts)))

        if plot_title is not None:
            ax0.set_title(str(plot_title))

        ax1 = plt.subplot(gs_plot[1], sharex=ax0)
        point_label = "Cross Experimental" if is_cross else "Experimental"
        ax1.plot(
            h,
            values_out[:, 0],
            "o",
            markeredgecolor="black",
            label=point_label,
            zorder=5,
        )

        model_label = (
            r"Model, $R^2$ (WLS|OLS) = %.2f|%.2f"
            % (r2_wls, r2_ols)
        )

        if transform is None:
            _plot_variogram_model_piecewise(
                ax1,
                xfit,
                fitted_curve,
                params=params,
                color="k",
                lw=2.0,
                ls="-",
                label=model_label,
                zorder=4,
                show_zero_point=True,
            )
            _set_ylim_from_points_and_fit(
                ax1,
                values_out[:, 0],
                fitted_curve,
                allow_negative=(is_cross and allow_negative_sill),
            )
            ax1.set_ylabel(
                r"Cross-semivariance, $\gamma_{12}$"
                if is_cross
                else r"Semivariance, $\gamma$"
            )
            ax1.legend(loc="upper left")

        else:
            _plot_correlation_model_piecewise(
                ax1,
                xfit,
                fitted_curve,
                params=params,
                color="k",
                lw=2.0,
                ls="-",
                label=model_label,
                zorder=4,
                show_zero_point=True,
            )
            ax1.set_ylim(-1.0, 1.0)
            ax1.set_yticks(
                [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
            )
            ax1.set_ylabel(
                r"Cross-correlation, $\rho_{12}$"
                if is_cross
                else r"Correlation, $\rho$"
            )
            ax1.legend(loc="lower left")

        ax1.set_xlim(0.0, x_max)
        ax1.set_xlabel("lag distance")
        ax0.xaxis.grid(True, which="major", linestyle="--")
        ax1.xaxis.grid(True, which="major", linestyle="--")
        plt.setp(ax0.get_xticklabels(), visible=False)
        plt.subplots_adjust(hspace=0.0)
        plt.show()
        plt.close(fig)

    return (
        h_out,
        counts_out,
        values_out,
        params,
        float(r2_wls),
        float(r2_ols),
    )

def crossvariofit(
    values1,
    values2,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    estimator_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_nugget=True,
    fix_sill=False,
    allow_negative_sill=True,
    plot=False,
    balltree_leaf_size=40,
    max_neighbors=None,
    transform=None,
    lag_repr="center",
    query_chunk_size=512,
):
    """
    Compute and fit a memory-efficient Matheron cross-semivariogram.

    Spatial pairs are queried in chunks and accumulated directly into lag bins.
    The complete arrays of pair distances and paired increments are never
    materialized. The experimental estimator is

        gamma_12(h) = 0.5 * mean[
            (z1_i - z1_j) * (z2_i - z2_j)
        ].

    Parameters
    ----------
    values1, values2 : array_like, shape (n,)
        Two variables observed at the same coordinates.
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify unique ``i < j`` pairs.
    max_distance : float
        Maximum lag retained in the experimental cross-semivariogram.
    bin_size : float
        Lag-bin width. The neighbour search retains the existing
        ``max_distance + 0.5 * bin_size`` candidate radius.
    estimator_type : str
        Must be ``'Matheron'``. Other estimators are not defined by this cross
        implementation.
    model_type : str
        Variogram model name present in `VARIOGRAM_MODELS`.
    weight_fn : {None, 'ols', 'inverse-linear weighting',
                 'inverse-linear squared weighting', 'exponential weighting',
                 'powered weighting', 'linear weighting'}, default None
        Lag-bin weighting scheme used for model fitting. None or ``'ols'``
        assigns equal weight to each valid bin.
    weight_params : sequence, dict, or None, default None
        Parameters for `weight_fn`. A sequence is interpreted as
        ``[b, alpha]`` and a dictionary may contain ``{'b', 'alpha'}``.
        When omitted for a weighted fit, ``b`` defaults to
        ``0.25 * max(h)`` and ``alpha`` defaults to 1.
    xmax_factor : float or None, default 2.0
        Range-bound multiplier used during model fitting.
    fix_nugget : bool, default True
        If True, constrain the nugget to zero.
    fix_sill : bool, default False
        If True, apply the existing fixed-sill fitting logic.
    allow_negative_sill : bool, default True
        If True, allow negative cross-partial-sill values.
    plot : bool, default False
        If True, plot counts, experimental ordinates and the fitted model.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Maximum number of nearest forward neighbours retained per source
        observation. If None, all unique pairs within `max_distance` are used.
        A positive integer produces an approximate result that may depend on
        row ordering.
    transform : {None, 'correlation'}, default None
        Optional post-fit correlation transform.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to each bin.
    query_chunk_size : int, default 512
        Number of source observations submitted to each radius query. Lower
        values reduce peak memory for dense spatial networks.

    Returns
    -------
    h_lag : ndarray, shape (k, 1)
        Representative lags of valid bins.
    n_obs : ndarray, shape (k, 1)
        Pair counts in the valid bins.
    gamma_or_rho : ndarray, shape (k, 1)
        Experimental cross-semivariogram, or transformed cross-correlation.
    params : dict
        Fitted model parameters.
    r2_wls, r2_ols : float
        Weighted and ordinary R-squared values evaluated in semivariogram space.

    Notes
    -----
    `query_chunk_size` changes only how the neighbour search is partitioned.
    It does not change pair membership. With `max_neighbors=None`, every unique
    pair satisfying ``i < j`` and ``distance <= max_distance`` is retained.

    Experimental ordinates and model fitting remain in cross-semivariogram
    space. When `transform='correlation'`, only the returned ordinates and
    parameter representation are transformed; the reported R-squared values
    remain those calculated in cross-semivariogram space.
    """
    _validate_transform(transform)

    if estimator_type != "Matheron":
        raise ValueError(
            "For cross-variograms, only 'Matheron' is currently supported."
        )

    values1 = np.asarray(values1, dtype=float).ravel()
    values2 = np.asarray(values2, dtype=float).ravel()

    if values1.shape != values2.shape:
        raise ValueError("values1 and values2 must have the same shape.")

    h_full, count_matrices, gamma_matrices = (
        _stream_matheron_variogram_matrix(
            np.column_stack([values1, values2]),
            coordinates,
            distance_type,
            max_distance,
            bin_size,
            lag_repr=lag_repr,
            balltree_leaf_size=balltree_leaf_size,
            max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        )
    )

    return _fit_variogram_from_binned_data(
        h_full,
        count_matrices[:, 0, 1],
        gamma_matrices[:, 0, 1],
        model_type=model_type,
        weight_fn=weight_fn,
        weight_params=weight_params,
        xmax_factor=xmax_factor,
        fix_nugget=fix_nugget,
        fix_sill=fix_sill,
        is_cross=True,
        allow_negative_sill=allow_negative_sill,
        transform=transform,
        plot=plot,
        max_distance=max_distance,
        bin_size=bin_size,
    )

def multicrossvariofit(
    df,
    values_cols,
    coord_cols,
    distance_type,
    max_distance,
    bin_size,
    estimator_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_nugget=True,
    fix_sill=False,
    allow_negative_sill=True,
    plot_single=False,
    plot_matrix=False,
    balltree_leaf_size=40,
    max_neighbors=None,
    transform=None,
    lag_repr="center",
    query_chunk_size=512,
):
    """
    Fit a full auto/cross variogram matrix using one streamed neighbour pass.

    Unlike the previous implementation, this function does not call `variofit`
    and `crossvariofit` independently for every matrix component. It constructs
    the BallTree once, visits each retained unique spatial pair once, and
    accumulates all diagonal and off-diagonal Matheron ordinates simultaneously.
    Each component model is then fitted from its small set of aggregated lag-bin
    values.

    This removes the principal source of excessive memory use for large tables:
    repeated construction and materialization of the same pair geometry for
    every auto- and cross-component.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table containing all value and coordinate columns.
    values_cols : sequence of str
        Variables included in the auto/cross variogram matrix.
    coord_cols : sequence of str or str
        Coordinate columns interpreted according to `distance_type`.

        - ``geographic``: ``(latitude, longitude)`` in degrees.
        - ``cartesian``: ``(x, y)``.
        - ``euclidean``: one or more coordinate columns.
        - ``angular``: one angle column in degrees.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify unique spatial pairs.
    max_distance : float
        Maximum lag retained in each experimental component.
    bin_size : float
        Equal lag-bin width. The BallTree candidate radius remains
        ``max_distance + 0.5 * bin_size``.
    estimator_type : str
        Must be ``'Matheron'`` because the matrix accumulator relies on the
        bilinear Matheron auto/cross estimator.
    model_type : str
        Variogram model fitted independently to each matrix component.
    weight_fn : str or None, default None
        Bin-weighting rule used in every component fit.
    weight_params : sequence, dict, or None, default None
        Parameters passed to `compute_distance_weights`.
    xmax_factor : float or None, default 2.0
        Range-bound multiplier used by each model fit.
    fix_nugget : bool, default True
        If True, constrain every component nugget to zero.
    fix_sill : bool, default False
        If True, apply the existing fixed-sill logic to each component.
    allow_negative_sill : bool, default True
        If True, permit negative partial sills for off-diagonal components.
        Diagonal components always retain non-negative sill bounds.
    plot_single : bool, default False
        If True, plot every independently fitted matrix component.
    plot_matrix : bool, default False
        If True, plot the fitted lower-triangular variogram or correlation
        matrix after all fits are complete.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional nearest-forward-neighbour cap per source observation. This can
        greatly reduce total work, but produces an approximation that can
        depend on dataframe row order.
    transform : {None, 'correlation'}, default None
        Optional output transform applied independently to each fitted component.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to each equal-width bin.
    query_chunk_size : int, default 512
        Number of source observations queried at a time. This controls peak
        neighbour-search memory. For a dense 140,000-row network, values such as
        64, 128 or 256 may be safer than 512.

    Returns
    -------
    summary : pandas.DataFrame
        One row per unique matrix component with fit statistics and model
        parameters. Rows are ordered as all diagonal auto-variograms in
        `values_cols` order, followed by the unique ``i < j`` cross-variograms.
    results : dict
        Raw six-element fit tuples keyed by ``(var_i, var_j)``. Symmetric keys
        refer to the same result tuple.
    param_mats : dict[str, pandas.DataFrame]
        Square parameter matrices indexed by `values_cols`.
    r2_mats : dict[str, pandas.DataFrame]
        Weighted and ordinary R-squared matrices.

    Notes
    -----
    With `p` variables and `B` lag bins, the persistent accumulator scales as
    ``O(B p^2)``. Temporary memory scales with the number of neighbour pairs in
    one query chunk rather than the total number of retained pairs.

    `query_chunk_size` changes only how the radius search is partitioned. With
    `max_neighbors=None`, every unique pair satisfying ``i < j`` and
    ``distance <= max_distance`` is retained. Setting `max_neighbors` to a
    positive integer deliberately produces an approximate, row-order-dependent
    pair set.
    """
    _validate_transform(transform)

    dt = str(distance_type).lower().strip()
    if dt == "geographical":
        dt = "geographic"

    if estimator_type != "Matheron":
        raise ValueError(
            "For cross-variograms, only 'Matheron' is supported."
        )

    values_cols = list(values_cols)

    if not values_cols:
        raise ValueError("values_cols must contain at least one column name.")

    missing_values = [c for c in values_cols if c not in df.columns]
    if missing_values:
        raise ValueError(f"Missing value columns in df: {missing_values}")

    if dt == "geographic":
        if not isinstance(coord_cols, (list, tuple)) or len(coord_cols) != 2:
            raise ValueError(
                "For geographic distance, coord_cols must contain "
                "[latitude_column, longitude_column]."
            )
        coords = df[[coord_cols[0], coord_cols[1]]].to_numpy(dtype=float)

    elif dt == "cartesian":
        if not isinstance(coord_cols, (list, tuple)) or len(coord_cols) != 2:
            raise ValueError(
                "For cartesian distance, coord_cols must contain "
                "[x_column, y_column]."
            )
        coords = df[[coord_cols[0], coord_cols[1]]].to_numpy(dtype=float)

    elif dt == "euclidean":
        if isinstance(coord_cols, str):
            coord_names = [coord_cols]
        else:
            coord_names = list(coord_cols)
        if not coord_names:
            raise ValueError(
                "For euclidean distance, coord_cols must contain at least one column."
            )
        coords = df[coord_names].to_numpy(dtype=float)

    elif dt == "angular":
        if isinstance(coord_cols, str):
            angle_col = coord_cols
        elif isinstance(coord_cols, (list, tuple)) and len(coord_cols) == 1:
            angle_col = coord_cols[0]
        else:
            raise ValueError(
                "For angular distance, provide exactly one column in coord_cols."
            )
        coords = df[[angle_col]].to_numpy(dtype=float)

    else:
        raise ValueError(
            "distance_type must be 'geographic', 'cartesian', "
            "'euclidean', or 'angular'."
        )

    values = df[values_cols].to_numpy(dtype=float)

    h_full, count_matrices, gamma_matrices = (
        _stream_matheron_variogram_matrix(
            values,
            coords,
            dt,
            max_distance,
            bin_size,
            lag_repr=lag_repr,
            balltree_leaf_size=balltree_leaf_size,
            max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        )
    )

    results = {}
    summary_rows = []
    param_keys = None

    n_variables = len(values_cols)
    n_samples = int(len(df))

    for i, var_i in enumerate(values_cols):
        for j in range(i, n_variables):
            var_j = values_cols[j]
            is_cross = i != j

            result = _fit_variogram_from_binned_data(
                h_full,
                count_matrices[:, i, j],
                gamma_matrices[:, i, j],
                model_type=model_type,
                weight_fn=weight_fn,
                weight_params=weight_params,
                xmax_factor=xmax_factor,
                fix_nugget=fix_nugget,
                fix_sill=fix_sill,
                is_cross=is_cross,
                allow_negative_sill=(
                    allow_negative_sill if is_cross else False
                ),
                transform=transform,
                plot=plot_single,
                plot_title=(
                    f"{var_i} x {var_j}" if is_cross else var_i
                ),
                max_distance=max_distance,
                bin_size=bin_size,
            )

            results[(var_i, var_j)] = result
            results[(var_j, var_i)] = result

            h_lag, n_obs, gamma, params, r2_wls, r2_ols = result

            if param_keys is None:
                param_keys = list(params.keys())

            summary_rows.append(
                {
                    "var_i": var_i,
                    "var_j": var_j,
                    "type": "cross" if is_cross else "auto",
                    "n_samples": n_samples,
                    "n_bins": int(h_lag.shape[0]),
                    "r2_wls": float(r2_wls),
                    "r2_ols": float(r2_ols),
                    **{
                        key: float(params.get(key, np.nan))
                        for key in param_keys
                    },
                }
            )

    summary = pd.DataFrame(
        summary_rows,
        columns=[
            "var_i",
            "var_j",
            "type",
            "n_samples",
            "n_bins",
            "r2_wls",
            "r2_ols",
            *(param_keys or []),
        ],
    )

    # Restore the archived public ordering:
    # all auto-variograms first, followed by unique i < j cross-variograms.
    component_order = [
        (var, var)
        for var in values_cols
    ] + [
        (values_cols[i], values_cols[j])
        for i in range(n_variables)
        for j in range(i + 1, n_variables)
    ]

    component_rank = {
        pair: rank
        for rank, pair in enumerate(component_order)
    }

    summary["_component_rank"] = [
        component_rank[(var_i, var_j)]
        for var_i, var_j in zip(summary["var_i"], summary["var_j"])
    ]

    summary = (
        summary
        .sort_values("_component_rank")
        .drop(columns="_component_rank")
        .reset_index(drop=True)
    )

    param_mats = {}

    for key in (param_keys or []):
        matrix = pd.DataFrame(
            np.nan,
            index=values_cols,
            columns=values_cols,
            dtype=float,
        )
        for var_i in values_cols:
            for var_j in values_cols:
                matrix.loc[var_i, var_j] = float(
                    results[(var_i, var_j)][3].get(key, np.nan)
                )
        param_mats[key] = matrix

    r2_wls_mat = pd.DataFrame(
        np.nan,
        index=values_cols,
        columns=values_cols,
        dtype=float,
    )
    r2_ols_mat = pd.DataFrame(
        np.nan,
        index=values_cols,
        columns=values_cols,
        dtype=float,
    )

    for var_i in values_cols:
        for var_j in values_cols:
            result = results[(var_i, var_j)]
            r2_wls_mat.loc[var_i, var_j] = float(result[4])
            r2_ols_mat.loc[var_i, var_j] = float(result[5])

    r2_mats = {
        "r2_wls": r2_wls_mat,
        "r2_ols": r2_ols_mat,
    }

    if plot_matrix:
        x_plot_max = float(max_distance) + 0.5 * float(bin_size)
        xfit = np.linspace(0.0, x_plot_max, 600)

        if transform is None:
            plotted_values = np.concatenate(
                [
                    results[(values_cols[i], values_cols[j])][2].ravel()
                    for i in range(n_variables)
                    for j in range(i + 1)
                ]
            )
            y_min = min(0.0, float(np.nanmin(plotted_values)))
            y_max = float(np.nanmax(plotted_values))
            padding = 0.05 * max(1e-12, y_max - y_min)
        else:
            y_min = -1.0
            y_max = 1.0
            padding = 0.0

        fig, axes = plt.subplots(
            n_variables,
            n_variables,
            figsize=(2.4 * n_variables, 2.4 * n_variables),
            dpi=200,
            sharex=False,
            sharey=True,
        )

        if n_variables == 1:
            axes = np.array([[axes]])

        for i, var_i in enumerate(values_cols):
            for j, var_j in enumerate(values_cols):
                ax = axes[i, j]

                if j > i:
                    ax.set_axis_off()
                    continue

                h_lag, n_obs, gamma, params, r2_wls, r2_ols = results[
                    (var_i, var_j)
                ]

                fitted_curve = _evaluate_model_from_params(
                    model_type,
                    xfit,
                    params,
                    transform=transform,
                )

                ax.plot(
                    h_lag.ravel(),
                    gamma.ravel(),
                    "o",
                    ms=2.5,
                    markeredgecolor="black",
                )

                if transform is None:
                    _plot_variogram_model_piecewise(
                        ax,
                        xfit,
                        fitted_curve,
                        params=params,
                        color="k",
                        lw=0.8,
                        ls="-",
                        zorder=2,
                        show_zero_point=True,
                    )
                else:
                    _plot_correlation_model_piecewise(
                        ax,
                        xfit,
                        fitted_curve,
                        params=params,
                        color="k",
                        lw=0.8,
                        ls="-",
                        zorder=2,
                        show_zero_point=True,
                    )

                ax.set_title(
                    f"{var_i} x {var_j}" if i != j else var_i,
                    fontsize=8,
                )
                ax.set_xlim(0.0, x_plot_max)
                ax.set_ylim(y_min - padding, y_max + padding)
                ax.grid(True, linestyle="--", alpha=0.2)

                if transform == "correlation":
                    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])

                if i == n_variables - 1:
                    ax.set_xlabel("lag", fontsize=8)

                if j == 0:
                    ax.set_ylabel(
                        r"$\rho$" if transform == "correlation" else r"$\gamma$",
                        fontsize=8,
                    )

        plt.tight_layout()
        plt.show()
        plt.close(fig)

    return summary, results, param_mats, r2_mats


# Directional variograms keep the public entry point beside variofit and variofitpool.
def variofitdirect(
    df=None, values_col=None, index_col=None, coord_cols=None,
    distance_type="cartesian", max_distance=None, bin_size=None,
    estimator_type="Matheron", model_type="exponential",
    weight_fn=None, weight_params=None, xmax_factor=2.0,
    fix_nugget=True, fix_sill=False,
    azimuth=0.0, tolerance=22.5, bandwidth=None, dip=0.0,
    mode="index", plot=False, plot_path=None, show_progress=False,
    balltree_leaf_size=40, max_neighbors=None, transform=None,
    lag_repr="center", query_chunk_size=64, on_error="raise",
    values=None, coordinates=None, vertical_scale=1.0,
    dip_tolerance=None, horizontal_bandwidth=None, vertical_bandwidth=None,
):
    """Fit 2D/3D directional semivariograms using the established variofit models.

    In ``mode='index'``, fit the directional variograms of one field. In
    ``mode='pool'``, form pairs within each independent ``index_col`` group
    and aggregate those pair contributions before fitting. Repeated coordinate
    geometries are reused automatically for Matheron's estimator. The output
    is ``summary, n_obs, gamma, results`` in the established four-part form.

    ``azimuth`` is clockwise from north; in 3D, ``dip`` and coordinate depth
    are positive downward. ``tolerance``/``bandwidth`` specify the legacy
    cone; ``dip_tolerance`` and split transverse bandwidths enable the more
    flexible 3D selector. All distance units must agree. ``xmax_factor=None``
    leaves the upper range bound open. With ``weight_fn=None``, fitting is OLS.

    This function fits each specified direction separately; the resulting
    directional parameter sets are not a joint positive-semidefinite covariance
    model. Directional bootstrapping is deliberately not included here.
    See ``aniso_utils.variofitdirect`` for the full input and output contract,
    including geometric restrictions and pooling semantics.
    """
    if __package__:
        from .aniso_utils import variofitdirect as _directional
    else:
        from aniso_utils import variofitdirect as _directional
    return _directional(
        df=df, values_col=values_col, index_col=index_col, coord_cols=coord_cols,
        distance_type=distance_type, max_distance=max_distance, bin_size=bin_size,
        estimator_type=estimator_type, model_type=model_type, weight_fn=weight_fn,
        weight_params=weight_params, xmax_factor=xmax_factor,
        fix_nugget=fix_nugget, fix_sill=fix_sill, azimuth=azimuth,
        tolerance=tolerance, bandwidth=bandwidth, dip=dip, mode=mode,
        plot=plot, plot_path=plot_path, show_progress=show_progress,
        balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
        transform=transform, lag_repr=lag_repr, query_chunk_size=query_chunk_size,
        on_error=on_error, values=values, coordinates=coordinates,
        vertical_scale=vertical_scale, dip_tolerance=dip_tolerance,
        horizontal_bandwidth=horizontal_bandwidth,
        vertical_bandwidth=vertical_bandwidth,
    )


# -----------------------------------------------------------------------------
# Indicator geostatistics (E2): binary transforms and variance-constrained fits
# -----------------------------------------------------------------------------
def indicator_transform(values, *, categories=None, thresholds=None,
                        threshold_operator='le', weights=None, normalize=False):
    """Prepare categorical or threshold indicators without changing spatial support.

    Exactly one of ``categories`` and ``thresholds`` must be supplied.
    Categorical indicators encode 1 for membership and 0 otherwise. Threshold
    indicators use ``Z <= t`` (``threshold_operator='le'``), or ``Z > t``
    (``'gt'``). Missing source observations remain NaN, not zero.

    Parameters
    ----------
    values : one-dimensional array-like
        Original categorical or continuous measurements.
    categories : sequence, optional
        Labels for mutually exclusive categories. Explicit labels prevent a
        continuous variable from accidentally yielding thousands of classes.
    thresholds : sequence of finite numbers, optional
        Thresholds defining a sequence of indicator CDF/exceedance ordinates.
    threshold_operator : {'le', 'gt'}, default 'le'
        Non-strict lower-tail CDF, or strict upper-tail exceedance.
    weights : array-like, optional
        Nonnegative declustering weights for estimating the marginal
        proportions. Values at missing observations are ignored.
    normalize : bool, default False
        If True, return (I-p)/sqrt(p*(1-p)) rather than original 0/1. This
        yields theoretical sill one for a stationary standardized indicator,
        *not* the physical Bernoulli sill p*(1-p).

    Returns
    -------
    indicators : pandas.DataFrame
        One column per requested category/threshold, row-aligned to ``values``.
    metadata : pandas.DataFrame
        Label, category/threshold, n_valid, n_one, proportion, indicator sill,
        and normalized-status. Useful for model interpretation and IK/SIS.

    Notes
    -----
    A constant indicator (p=0 or p=1) is returned in the raw 0/1 mode; it
    cannot be normalized and cannot constrain a spatial covariance model.
    A stationary Bernoulli indicator has marginal variance p*(1-p). The
    Gaussian ML likelihood is *not* an exact Bernoulli likelihood; E2 uses
    the experimental semivariogram and OLS/WLS for indicator fitting.
    """
    if (categories is None) == (thresholds is None):
        raise ValueError('Provide exactly one of categories or thresholds.')
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError('values must be a nonempty one-dimensional array.')
    arr = raw.ravel()
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError('values must be a nonempty one-dimensional array.')
    good = pd.notna(arr)
    if not np.any(good):
        raise ValueError('No finite/nonmissing observations available.')
    if weights is None:
        w = np.ones(arr.size, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != arr.size or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError('weights must be nonnegative, finite and match values.')
    if w[good].sum() <= 0:
        raise ValueError('Declustering weights sum to zero on nonmissing data.')
    if categories is not None:
        requested = list(categories)
        if not requested or pd.isna(requested).any():
            raise ValueError('categories must be a nonempty set of nonmissing labels.')
        if not pd.Index(requested).is_unique:
            raise ValueError('Duplicate category labels are not allowed.')
        mode = 'categorical'
    else:
        requested = list(thresholds)
        if not requested or not np.all(np.isfinite(np.asarray(requested, dtype=float))):
            raise ValueError('thresholds must be nonempty and finite.')
        if len(set(map(float, requested))) != len(requested):
            raise ValueError('Duplicate thresholds are not allowed.')
        if threshold_operator not in ('le', 'gt'):
            raise ValueError("threshold_operator must be 'le' or 'gt'.")
        mode = 'threshold'
        try:
            numeric = np.asarray(arr[good], dtype=float)
        except (TypeError, ValueError) as e:
            raise ValueError('Threshold indicators require numeric values.') from e
        if not np.isfinite(numeric).all():
            raise ValueError('Threshold indicator values must be finite or missing.')

    out = {}
    rows = []
    for label in requested:
        if mode == 'categorical':
            indicator = np.asarray(arr[good] == label, dtype=float)
            name = f'I[{label}]'
        else:
            t = float(label)
            indicator = np.asarray(numeric <= t if threshold_operator == 'le'
                                   else numeric > t, dtype=float)
            name = f'I[{"<=" if threshold_operator == "le" else ">"}{t:g}]'
        p = float(np.average(indicator, weights=w[good]))
        sill = p * (1.0 - p)
        if normalize and sill <= 0:
            raise ValueError(f'Cannot normalize constant indicator {name}; p={p:g}.')
        col = np.full(arr.size, np.nan)
        col[good] = (indicator - p) / np.sqrt(sill) if normalize else indicator
        out[name] = col
        rows.append({'label': name, 'kind': mode, 'category_or_threshold': label,
                     'operator': threshold_operator if mode == 'threshold' else '==',
                     'n_valid': int(good.sum()), 'n_one': int(indicator.sum()),
                     'proportion': p, 'sill': sill, 'normalized': bool(normalize)})
    return pd.DataFrame(out, index=getattr(values, 'index', None)), pd.DataFrame(rows)


def indicator_variofit(values, coordinates, *, category=None, threshold=None,
                       threshold_operator='le', weights=None,
                       fixed_indicator_sill=True, **vario_kwargs):
    """Fit one indicator semivariogram via the existing :func:`variofit`.

    Raw 0/1 units are used throughout. With ``fixed_indicator_sill=True``
    (default), fix the *total* variance to p*(1-p), fitting an effective range
    and optionally a nugget using spherical or exponential models. The fitter
    uses the same lag pairs, binning and OLS/WLS weights as ``variofit``.
    With ``fixed_indicator_sill=False``, delegate entirely to ``variofit``
    including its plots, fitting controls and returned parameter convention.
    When the sill is constrained, ``plot=True`` retains the standard
    ``variofit`` counts/experimental/model layout and editable ``axes``.

    Exactly one of category/threshold is required. The result retains the
    standard ``(h, n, gamma, params, r2_wls, r2_ols)`` return contract.
    The indicator proportion and physical sill are in ``params['indicator']``.

    Gaussian ML/REML/composite likelihood are excluded from this convenience
    function because they do not constitute Bernoulli or categorical likelihoods.
    For categorical kriging and simulation, see ``ikrig.py``.
    """
    if (category is None) == (threshold is None):
        raise ValueError('Provide exactly one of category or threshold.')
    request = ({'categories': [category]} if category is not None
               else {'thresholds': [threshold], 'threshold_operator': threshold_operator})
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[0] != len(values):
        raise ValueError('Observation and coordinate lengths must match.')
    coord_good = np.isfinite(coords).all(axis=1)
    values_valid = np.asarray(values)[coord_good]
    weights_valid = None if weights is None else np.asarray(weights)[coord_good]
    indicators, metadata = indicator_transform(values_valid, weights=weights_valid, **request)
    info = metadata.iloc[0].to_dict()
    if info['sill'] <= 0:
        raise ValueError('Cannot fit a constant indicator (proportion 0 or 1).')
    y = indicators.iloc[:, 0].to_numpy(dtype=float)
    coords = coords[coord_good]
    good = np.isfinite(y)
    if int(good.sum()) < 3:
        raise ValueError('At least three valid indicator observations are needed.')
    options = dict(vario_kwargs)
    fit_method = options.get('fit_method', None)
    if fit_method is not None and str(fit_method).lower() not in ('ols', 'wls'):
        raise ValueError('Indicator fitting supports OLS/WLS, not Gaussian ML/REML/composite.')
    if options.get('estimator_type', 'Matheron') != 'Matheron' and fixed_indicator_sill:
        raise ValueError('Constrained indicator-sill fitting currently requires Matheron.')
    options.setdefault('estimator_type', 'Matheron')
    options.setdefault('model_type', 'exponential')
    options.setdefault('weight_fn', None)
    options.setdefault('weight_params', None)
    options.setdefault('fix_nugget', True)
    options.setdefault('fix_sill', False)
    if options.get('fix_sill'):
        raise ValueError('Use fixed_indicator_sill instead of fix_sill=True (which fixes sill to 1).')
    if not fixed_indicator_sill:
        result = list(variofit(y[good], coords[good], **options))
        result[3]['indicator'] = info
        return tuple(result)
    if options.get('model_type') not in ('spherical', 'exponential'):
        raise ValueError('Constrained indicator-sill fitting supports spherical or exponential models.')
    if options.get('bootstrap') is not None:
        raise ValueError('Constrained indicator fit does not yet implement resampled uncertainty.')

    # Reuse experimental pairs and lag definitions of variofit. Its unconstrained
    # preliminary fit supplies robust initialization; only the sill-constrained
    # one- or two-parameter optimization below is new.
    plot = bool(options.pop('plot', False))
    axes = options.pop('axes', None)
    plot_path = options.pop('plot_path', None)
    h,n,g,initial,_,_ = variofit(y[good], coords[good], plot=False, **options)
    h1, n1, g1 = (a[:, 0] for a in (h, n, g))
    weight_fn = options.get('weight_fn')
    if weight_fn is None or str(weight_fn).lower() == 'ols':
        fw = np.ones_like(h1)
    else:
        weight_params = options.get('weight_params')
        if weight_params is None:
            weight_params = [.25 * float(h1.max()), 1.]
        if isinstance(weight_params, dict):
            weight_params = [weight_params.get('b', .25*float(h1.max())),
                             weight_params.get('alpha', 1.)]
        fw = compute_distance_weights(h1, n1, weight_type=weight_fn,
                                      weight_params=weight_params)
    fw = np.asarray(fw, float)
    if not np.isfinite(fw).all() or np.any(fw < 0) or not np.any(fw > 0):
        raise ValueError('Invalid lag-bin fitting weights.')
    sill = float(info['sill'])
    nugget_fixed = bool(options['fix_nugget'])
    # Preserve variofit's xmax_factor=None meaning: do not impose the usual
    # domain-multiple range restriction (a generous finite solver bound remains).
    upper_factor = (100. if options.get('xmax_factor', 2.) is None
                    else float(options.get('xmax_factor', 2.)))
    rupper = float(options['max_distance']) * upper_factor
    rlower = max(1e-7, 0.05 * float(options['bin_size']))
    if rupper <= rlower:
        raise ValueError('Range bound is below the minimum effective range.')
    bmax = sill * .999999
    r_init = float(np.clip(initial['r'], rlower*1.001, rupper*.999))
    x0 = [r_init] if nugget_fixed else [r_init, float(np.clip(initial['b'], 0, bmax))]
    low = [rlower] if nugget_fixed else [rlower, 0.]
    high = [rupper] if nugget_fixed else [rupper, bmax]
    model = VARIOGRAM_MODELS[options['model_type']]
    def unpack(theta):
        nugget = 0. if nugget_fixed else float(theta[1])
        return float(theta[0]), sill - nugget, nugget
    def residual(theta):
        return (model(h1, *unpack(theta)) - g1) * np.sqrt(fw)
    from scipy.optimize import least_squares
    fitted = least_squares(residual, x0=x0, bounds=(low, high),
                           max_nfev=1500, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    if not fitted.success:
        raise RuntimeError(f'Constrained indicator fitting failed: {fitted.message}')
    r,c0,b = unpack(fitted.x)
    pfit = {'r':r, 'c0':c0, 'b':b, 'bootstrap':None,
            'indicator': info, 'model_type':options['model_type']}
    pred = model(h1, r,c0,b)
    r2w = r2_score_weighted(g1, pred, w=fw)
    r2o = r2_score_weighted(g1, pred, w=None)
    if plot:
        # Match the existing variofit two-panel presentation exactly: counts
        # above, experimental ordinates and the continuous fitted model below.
        # Only the optimization is indicator-specific; plotting is not.
        if axes is None:
            fig = plt.figure(figsize=(12, 7), dpi=200)
            gs_plot = gridspec.GridSpec(2, 1, height_ratios=[1, 3])
            ax0 = plt.subplot(gs_plot[0])
        else:
            if len(axes) != 2 or axes[0].figure is not axes[1].figure:
                raise ValueError('axes must be two axes belonging to one Matplotlib figure.')
            ax0, ax1 = axes
            fig = ax0.figure

        ax0.bar(h1, n1, edgecolor='black', align='center',
                width=float(options['bin_size']) / 2.0)
        ax0.grid(which='minor')
        if axes is None:
            ax1 = plt.subplot(gs_plot[1], sharex=ax0)
        ax1.plot(h1, g1, 'o', markeredgecolor='black', color='tab:blue',
                 label='Experimental', zorder=5)
        # Plot the theoretical model continuously, not by connecting lag-bin
        # predictions. Preserve the nugget/zero-distance convention of variofit.
        xlag_fit = np.linspace(0, float(options['max_distance']), 400)
        _plot_variogram_model_piecewise(
            ax1, xlag_fit, model(xlag_fit, r, c0, b), params=pfit,
            color='k', lw=2.0, ls='-',
            label=r'Model, $R^2$ (WLS|OLS) = %.2f|%.2f' % (r2w, r2o),
            zorder=4, show_zero_point=True,
        )
        # The Bernoulli variance is the constrained total sill. Keep it
        # visible as a separate reference, even when the fitted model and
        # experimental estimates differ at large lags.
        ax1.axhline(
            sill, color='0.45', ls='--', lw=1.1,
            label=r'Indicator sill, $p(1-p)$ = %.3f' % sill,
            zorder=2,
        )

        plt.setp(ax0.get_xticklabels(), visible=False)
        yticks = ax1.yaxis.get_major_ticks()
        if yticks:
            yticks[-1].label1.set_visible(False)
        ax0.set_ylabel('Number of Lags, N')
        ax0.set_ylim(0, max(n1))
        ax1.legend(loc='upper left')
        ax1.set_xticks(h1)
        n_ticks = len(h1)
        if n_ticks <= 30:
            step = 1
        elif n_ticks <= 50:
            step = 2
        elif n_ticks <= 70:
            step = 3
        elif n_ticks <= 90:
            step = 4
        else:
            step = max(1, n_ticks // 20)
        for i, label in enumerate(ax1.get_xticklabels()):
            if i % step != 0:
                label.set_visible(False)
        ax0.xaxis.grid(True, which='major', linestyle='--')
        ax1.xaxis.grid(True, which='major', linestyle='--')
        ax1.set_xlim(0, float(np.max(h1) + float(options['bin_size']) / 2.0))
        ymax = max(float(np.max(g1)), float(np.max(model(xlag_fit, r, c0, b))))
        ax1.set_ylim(0, ymax + 0.075)
        ax1.set_ylabel(r'Semivariance, $\gamma$ (%s)' % options['estimator_type'])
        ax1.set_xlabel('Lag distance')
        # Match the zero-gap, shared-x layout of the original variofit plot.
        # Leave caller-supplied axes under the caller's layout control.
        if axes is None:
            fig.subplots_adjust(hspace=0.0)
        if plot_path is not None:
            fig.savefig(plot_path, bbox_inches='tight')
        else:
            plt.show()
    return h,n,g,pfit,r2w,r2o
