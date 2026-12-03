"""
Utilities for estimating and fitting auto- and cross-correlograms.

The module supports geographic, linear, and angular lag metrics; chunked
BallTree pair construction; exact streamed Pearson accumulation; optional
bootstrap uncertainty; grouped fitting; and matrix-style auto/cross summaries.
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
from scipy import stats
from sklearn.neighbors import BallTree

# Geographical Distance Function
def haversine_oq(lon1, lat1, lon2, lat2, radians=False, earth_rad=6371.227):
    """
    Compute great-circle distance between two sets of longitude/latitude points.

    Parameters
    ----------
    lon1, lat1 : array-like or float
        Longitudes and latitudes for the first set of points.
    lon2, lat2 : array-like or float
        Longitudes and latitudes for the second set of points.
    radians : bool, default False
        If True, inputs are assumed to already be in radians.
    earth_rad : float, default 6371.227
        Earth radius in kilometres.

    Returns
    -------
    distance : ndarray
        Matrix of pairwise distances in kilometres with shape (n1, n2).

    Notes
    -----
    This function is used internally when `distance_type='geographic'`.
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

# Correlation Estimators
def pearsonr_uncen(value1, value2):
    """
    Compute uncentered Pearson correlation (cosine similarity).

    The coefficient is

        rho_u = sum(x_i y_i) / sqrt(sum(x_i^2) sum(y_i^2)),

    without subtracting either vector mean.

    Parameters
    ----------
    value1, value2 : array_like, shape (n,)
        Elementwise paired vectors. Non-finite pairs are removed internally.

    Returns
    -------
    rho : float
        Uncentered correlation in ``[-1, 1]``. Returns ``np.nan`` when fewer
        than three finite pairs remain or either filtered vector has zero
        Euclidean norm.

    Notes
    -----
    Unlike centered Pearson correlation, a nonzero constant vector is valid
    because cosine similarity depends on vector direction rather than variance.
    """
    x = np.asarray(value1, dtype=float).ravel()
    y = np.asarray(value2, dtype=float).ravel()

    if x.shape != y.shape:
        raise ValueError("value1 and value2 must have the same shape.")

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if x.size < 3:
        return np.nan

    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denominator) or denominator <= 0.0:
        return np.nan

    return float(np.clip(np.dot(x, y) / denominator, -1.0, 1.0))


def pearsonr_cen(value1, value2):
    """
    Compute the centered Pearson correlation coefficient.

    Parameters
    ----------
    value1, value2 : array_like, shape (n,)
        Elementwise paired vectors. Non-finite pairs are removed internally.

    Returns
    -------
    rho : float
        Pearson correlation in ``[-1, 1]``. Returns ``np.nan`` when fewer than
        three finite pairs remain or either filtered vector is constant.
    """
    x = np.asarray(value1, dtype=float).ravel()
    y = np.asarray(value2, dtype=float).ravel()

    if x.shape != y.shape:
        raise ValueError("value1 and value2 must have the same shape.")

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if x.size < 3:
        return np.nan
    if np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan

    return float(stats.pearsonr(x, y).statistic)


# Explicit opt-in estimators for undirected auto-correlograms. The legacy
# endpoint estimators and all cross-correlation interfaces remain unchanged.
_SYMMETRIC_PEARSON = ("pearsonr", "uncentered pearsonr")
_CORRELATION_TYPES = (*_SYMMETRIC_PEARSON, "spearman")


class _SymmetricPearsonBins:
    """Stable mergeable moments of the two endpoints of each unordered pair.

    n counts spatial pairs, not the 2*n oriented samples. m2 is the sum of
    squared deviations of the 2*n endpoints about their common mean; d2 is
    sum((x-y)**2). Thus rho = 1 - d2/m2 for centered Pearson, and the
    uncentered denominator is m2 + 2*n*mean**2. No reversed pairs are stored.
    """
    def __init__(self, n_bins):
        self.n = np.zeros(n_bins, dtype=np.int64)
        self.mean = np.zeros(n_bins)
        self.origin = np.zeros(n_bins)
        self.m2 = np.zeros(n_bins)
        self.d2 = np.zeros(n_bins)

    def _merge_bin(self, k, n, origin, mean, m2, d2):
        if not n:
            return
        old = self.n[k]
        if not old:
            self.n[k], self.origin[k], self.mean[k] = n, origin, mean
            self.m2[k], self.d2[k] = m2, d2
            return
        total = old + n
        delta = (origin - self.origin[k]) + (mean - self.mean[k])
        self.m2[k] += m2 + 2.0 * old * (n / total) * delta**2
        self.mean[k] += delta * (n / total)
        self.d2[k] += d2
        self.n[k] = total

    def add(self, bins, x, y):
        x, y, bins = np.asarray(x, float), np.asarray(y, float), np.asarray(bins)
        good = np.isfinite(x) & np.isfinite(y)
        x, y, bins = x[good], y[good], bins[good]
        for k in np.unique(bins):
            use = bins == k
            a, b = x[use], y[use]
            origin = a[0]
            a, b = a - origin, b - origin
            mean = 0.5 * (a.mean() + b.mean())
            self._merge_bin(k, len(a), origin, mean,
                            np.sum((a-mean)**2) + np.sum((b-mean)**2),
                            np.sum((a-b)**2))

    def merge(self, other):
        for k in np.flatnonzero(other.n):
            self._merge_bin(k, other.n[k], other.origin[k], other.mean[k],
                            other.m2[k], other.d2[k])
        return self

    def correlation(self, correlation_type):
        denominator = self.m2.copy()
        if correlation_type == "uncentered pearsonr":
            denominator += 2.0 * self.n * (self.origin + self.mean)**2
        valid = (self.n >= 3) & (denominator > 0) & np.isfinite(denominator)
        rho = np.full(self.n.shape, np.nan)
        rho[valid] = np.clip(1.0 - self.d2[valid]/denominator[valid], -1., 1.)
        return rho


def _symmetric_pearson(value1, value2, correlation_type):
    x, y = np.asarray(value1, float).ravel(), np.asarray(value2, float).ravel()
    if x.shape != y.shape:
        raise ValueError("value1 and value2 must have the same shape.")
    moments = _SymmetricPearsonBins(1)
    moments.add(np.zeros(x.size, dtype=int), x, y)
    return float(moments.correlation(correlation_type)[0])


def pearsonr_symmetric(value1, value2):
    """Centered Pearson of both orientations of finite unordered pairs.

    At least three spatial pairs and nonzero pooled endpoint variance are
    required. The two endpoint marginals have the same mean and variance.
    """
    return _symmetric_pearson(value1, value2, "pearsonr")


def pearsonr_uncen_symmetric(value1, value2):
    """Uncentered Pearson of both orientations of finite unordered pairs."""
    return _symmetric_pearson(value1, value2, "uncentered pearsonr")


def _symmetric_spearman(value1, value2):
    """Spearman on both orientations of unordered pairs, with common ranks."""
    x, y = np.asarray(value1, float).ravel(), np.asarray(value2, float).ravel()
    if x.shape != y.shape:
        raise ValueError("Endpoint arrays must have the same shape.")
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3:
        return np.nan
    ranks = stats.rankdata(np.r_[x, y])
    return pearsonr_symmetric(ranks[:len(x)], ranks[len(x):])


def _auto_correlation_function(correlation_type):
    return {"pearsonr": pearsonr_symmetric,
            "uncentered pearsonr": pearsonr_uncen_symmetric,
            "spearman": _symmetric_spearman}[correlation_type]


def spearmanr_bin(value1, value2):
    """
    Compute Spearman's rank correlation coefficient.

    Parameters
    ----------
    value1, value2 : array_like, shape (n,)
        Elementwise paired vectors. Non-finite pairs are removed internally.

    Returns
    -------
    rho : float
        Spearman correlation in ``[-1, 1]``. Returns ``np.nan`` when fewer than
        three finite pairs remain or either filtered vector is constant.

    Notes
    -----
    Ties are assigned average ranks by :func:`scipy.stats.spearmanr`.
    """
    x = np.asarray(value1, dtype=float).ravel()
    y = np.asarray(value2, dtype=float).ravel()

    if x.shape != y.shape:
        raise ValueError("value1 and value2 must have the same shape.")

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if x.size < 3:
        return np.nan
    if np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan

    return float(stats.spearmanr(x, y).statistic)

# Correlation Models
def _apply_alpha(h, R0, alpha):
    """Enforce rho(0)=1, scale R0(h) by alpha for h>0."""
    h = np.asarray(h, float)
    out = np.asarray(R0, float)
    # for h==0 set to 1 exactly; for h>0 multiply by alpha
    return np.where(h == 0.0, 1.0, alpha * out)

def spherical(h, r, alpha=1.0):
    """
    Correlation kernel: Spherical (compact support)

    Definition
    ----------
    Let a = r and x = h / a. The unscaled kernel R0(h) is
        R0(h) = 1 - [1.5 x - 0.5 x^3]    for 0 <= x <= 1
                0                         for x  >  1
    The returned correlation enforces rho(0) = 1 and applies an "alpha" scale
    away from zero-lag (nugget-like discontinuity):
        rho(h) = 1                   if h == 0
                 alpha * R0(h)       if h  > 0

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; equals the compact-support radius a.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for h > 0 while keeping rho(0) = 1.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `h`.

    Notes
    -----
    R0(0) = 1; R0 is nonnegative and vanishes for h >= r.
    """

    a = float(r)
    h = np.asarray(h, float)
    x = h / a
    R0 = np.where(h <= a, 1.0 - (1.5*x - 0.5*x**3), 0.0)
    return _apply_alpha(h, R0, alpha)

def exponential(h, r, alpha=1.0):
    """
    Correlation kernel: Exponential

    Definition
    ----------
    Effective range r corresponds to a = r / 3 (95% decorrelation).
    Unscaled kernel:
        R0(h) = exp(-h / a)
    Returned correlation:
        rho(h) = 1                   if h == 0
                 alpha * R0(h)       if h  > 0

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; mapped to a = r / 3.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for h > 0; rho(0) = 1 always.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `h`.

    Notes
    -----
    Monotone decreasing, long-tailed compared to Gaussian.
    """

    a = float(r) / 3.0
    h = np.asarray(h, float)
    R0 = np.exp(-h / a)
    return _apply_alpha(h, R0, alpha)

def gaussian(h, r, alpha=1.0):
    """
    Correlation kernel: Gaussian

    Definition
    ----------
    Range parameter r corresponds to a = r / 2, giving
    R0(r) = exp(-4) ≈ 0.018.
    Unscaled kernel:
        R0(h) = exp( - (h / a)^2 )
    Returned correlation:
        rho(h) = 1                   if h == 0
                 alpha * R0(h)       if h  > 0

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Range parameter mapped to a = r / 2; the correlation at h = r is
        approximately 0.018.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for h > 0; rho(0) = 1 always.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `h`.

    Notes
    -----
    Very smooth; decays faster than exponential.
    """

    a = float(r) / 2.0
    h = np.asarray(h, float)
    R0 = np.exp(- (h / a)**2)
    return _apply_alpha(h, R0, alpha)

def cubic(h, r, alpha=1.0):
    """
    Correlation kernel: Cubic (compact support)

    Definition
    ----------
    Let a = r and x = h / a. The unscaled kernel R0(h) is
        R0(h) = 1 - [ 7 x^2 - (35/4) x^3 + (7/2) x^5 - (3/4) x^7 ]  for 0 <= x <= 1
                0                                                   for x  >  1
    Returned correlation:
        rho(h) = 1                   if h == 0
                 alpha * R0(h)       if h  > 0

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; equals the compact-support radius a.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for h > 0; rho(0) = 1 always.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `h`.

    Notes
    -----
    Compact support like spherical but with a different interior shape.
    """

    a = float(r)
    h = np.asarray(h, float)
    x = h / a
    poly = 7.0*x**2 - (35.0/4.0)*x**3 + (7.0/2.0)*x**5 - (3.0/4.0)*x**7
    R0 = np.where(h <= a, 1.0 - poly, 0.0)
    return _apply_alpha(h, R0, alpha)

def powered_exponential(h, r, beta, alpha=1.0):
    """
    Correlation kernel: Powered exponential (a.k.a. Stable)

    Definition
    ----------
    Effective range r corresponds to a = r / (3)^(1/beta) (≈95% decorrelation).
    Unscaled kernel:
        R0(h) = exp( - (h / a)^beta ),   with 0 < beta <= 2
    Returned correlation:
        rho(h) = 1                   if h == 0
                 alpha * R0(h)       if h  > 0

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Effective range; mapped to a = r / (3)^(1/beta).
    beta : float
        Shape exponent, 0 < beta <= 2. beta=1 gives exponential; beta=2 gives Gaussian.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for h > 0; rho(0) = 1 always.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `h`.

    Notes
    -----
    Interpolates smoothly between exponential (beta=1) and Gaussian (beta=2).
    """

    a = float(r) / (3.0 ** (1.0 / float(beta)))
    h = np.asarray(h, float)
    R0 = np.exp(- (h / a)**beta)
    return _apply_alpha(h, R0, alpha)

def matern(h, r, s, alpha=1.0):
    """
    Correlation kernel: Matérn

    Definition
    ----------
    Uses the same parameterization as your earlier code: set a = r / 2 and
    u = 2 * (h * sqrt(s)) / a
    R0(h) = (2 / Gamma(s)) * ((h * sqrt(s)) / a)^s * K_s( 2 * (h * sqrt(s)) / a )
    where K_s is the modified Bessel function of the second kind.
    Returned correlation:
        rho(h) = 1                   if h == 0
                 alpha * R0(h)       if h  > 0

    Parameters
    ----------
    h : array-like or float
        Nonnegative lag distance(s).
    r : float
        Range-like parameter mapped to a = r / 2. Decay at h = r depends on
        the smoothness parameter `s`.
    s : float
        Smoothness parameter (ν > 0). Smaller ν → rougher field; large ν → approaches Gaussian.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for h > 0; rho(0) = 1 always.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `h`.

    Notes
    -----
    Implementation uses safe handling at h=0 (rho(0)=1) and relies on scipy.special.kv.
    This parameterization is equivalent to the standard Matérn up to a rescaling of 'a'.
    """

    a = float(r) / 2.0
    s = float(s)
    h = np.asarray(h, float)

    u = 2.0 * (h * np.sqrt(s)) / a
    with np.errstate(divide='ignore', invalid='ignore'):
        term = (2.0 / special.gamma(s)) * ((h * np.sqrt(s)) / a)**s * special.kv(s, u)

    if np.ndim(h) == 0:
        R0 = 1.0 if h == 0.0 else term
    else:
        R0 = np.where(h == 0.0, 1.0, term)

    return _apply_alpha(h, R0, alpha)

def damped_cosine_angle(theta_deg, c, alpha=1.0):
    """
    Correlation kernel: Damped cosine in angle (degrees)

    Definition
    ----------
    For angular separation θ (in degrees), the unscaled kernel is
        R0(θ) = cos(θ * π/180) * exp(-θ / c)
    Returned correlation:
        rho(θ) = 1                     if θ == 0
                 alpha * R0(θ)         if θ  > 0

    Parameters
    ----------
    theta_deg : array-like or float
        Angular separation(s) in degrees (0 <= θ <= 180 typically).
    c : float
        Damping angle in degrees; larger c → slower decay with angle.
    alpha : float, default 1.0
        0 <= alpha <= 1. Scales correlation for θ > 0; rho(0) = 1 always.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `theta_deg`.

    Notes
    -----
    Use only when lags represent angular distances, not linear distances.
    """

    theta_deg = np.asarray(theta_deg, float)
    th = np.radians(theta_deg)
    R0 = np.cos(th) * np.exp(-theta_deg / float(c))
    return _apply_alpha(theta_deg, R0, alpha)  # theta=0 -> 1; else alpha*R0

def angular_dissimilarity(theta_deg, c, alpha=1.0):
    """
    Padonou–Roustant (2016) angular correlation kernel (degrees).

    Unscaled kernel:
        R0(θ) = (1 + θ/c) * (1 - θ/180)^(180/c),  θ in [0, 180], c > 0.
    Returned correlation:
        ρ(θ) = 1                      if θ == 0
               α · R0(θ)              if θ  > 0

    Parameters
    ----------
    theta_deg : array-like or float
        Angular separation(s) in degrees. Values will be clamped to [0, 180].
    c : float
        Damping/length parameter in degrees (c > 0).
    alpha : float, default 1.0
        Scale for θ>0 (0 < alpha ≤ 1). Keeps ρ(0) = 1 exactly.

    Returns
    -------
    rho : ndarray or float
        Correlation values with the same shape as `theta_deg`.

    Notes
    -----
    - For small θ, R0(θ) ≈ (1 + θ/c) * exp(-θ/c) ≤ 1, so it is well-behaved around 0.
    - At θ = 180°, the base term is 0, hence R0=0.
    - If your angles can exceed 180° and you still want this kernel, fold to [0,180].
    """
    theta = np.asarray(theta_deg, float)
    # clamp to valid domain
    th = np.clip(theta, 0.0, 180.0)

    # base term in [0,1]; avoid negative base^fraction
    base = np.clip(1.0 - th / 180.0, 0.0, 1.0)

    # exponent and prefactor
    c = float(c)
    if c <= 0.0:
        raise ValueError("Parameter c must be > 0 for angular_dissimilarity.")

    exponent = 180.0 / c
    pref = 1.0 + (th / c)

    # safe power: base**exponent where base>0, else 0
    pow_term = np.where(base > 0.0, np.power(base, exponent), 0.0)
    R0 = pref * pow_term

    # Apply the zero-lag rule after clamping to the documented [0, 180] domain.
    return _apply_alpha(th, R0, alpha)


CORRELATION_MODELS = {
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
    Build per-bin weights for fitting.

    Parameters
    ----------
    h_lag : (k,) array_like of float
        Bin centres.
    n_j : (k,) array_like of float
        Pair counts per bin.
    weight_type : {'inverse-linear weighting', 'inverse-linear squared weighting',
                   'exponential weighting', 'powered weighting',
                   'linear weighting', None, 'ols'}
        Weighting scheme.
    weight_params : list[float] | tuple[float, ...] | None
        Parameters used by the weighting scheme.
        Expected order is [b, alpha]. For 'inverse-linear weighting' and
        'exponential weighting', only b is used. When calling from higher-level
        wrappers, dictionaries may be converted to this list form before being
        passed here.

    Returns
    -------
    weights : (k,) ndarray of float
        Weight per bin.

    Raises
    ------
    ValueError
        If `weight_type` is unknown or required parameters are missing.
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
def objective_func(params, h, rho, weights, correlation_fn):
    """
    Weighted SSE objective: minimize Σ w_i [rho_i - correlation_fn(h_i; θ)]^2.

    Parameters
    ----------
    params : sequence of float
        Parameter vector in the order expected by `correlation_fn`.
    h : (k,) array_like
        Bin centres.
    rho : (k,) array_like
        Empirical correlation values at the bin centres.
    weights : (k,) array_like
        Per-bin fitting weights.
    correlation_fn : callable
        Signature `correlation_fn(h, *params)` -> (k,) array.

    Returns
    -------
    float
        Weighted sum of squared residuals.
    """

    rho_pred = correlation_fn(h, *params)
    return np.sum(weights * (rho - rho_pred)**2)

def make_init_and_bounds(model, h, rho, xmax_factor=2.0, fix_alpha=True):
    """
    Build initial values and parameter bounds for a correlation-model fit.

    Parameters
    ----------
    model : str
        Name of the correlation kernel.
    h : array-like of float
        Lag-bin centres used in the fit.
    rho : array-like of float
        Empirical correlation values at the same lags.
    xmax_factor : float or None, default 2.0
        Upper multiplier used to cap range-like parameters relative to the
        largest observed lag. If None, no upper bound is imposed.
    fix_alpha : bool, default True
        If True, fix `alpha=1` and fit a model with no nugget jump. If False,
        estimate `alpha` in `(0, 1)`.

    Returns
    -------
    x0 : tuple
        Initial parameter values in the order expected by the chosen kernel.
    bounds : tuple
        Bounds for the optimizer in the same order as `x0`.

    Notes
    -----
    `alpha` controls the drop from `rho(0)=1` to the positive-lag branch.
    """

    h = np.asarray(h, float).ravel()
    r = np.asarray(rho, float).ravel()

    # positive lags only for scale calculations
    mask_pos = np.isfinite(h) & (h > 0)
    h_min = float(np.nanmin(h[mask_pos])) if np.any(mask_pos) else 1.0
    h_max = float(np.nanmax(h[mask_pos])) if np.any(mask_pos) else 1.0

    # initial guesses
    r0 = 0.5 * h_max if np.isfinite(h_max) and h_max > 0 else 1.0
    alpha0 = 1.0 if fix_alpha else np.clip(
        np.nanmedian(r[np.argsort(h[mask_pos])[:min(3, np.count_nonzero(mask_pos))]])
        if np.any(mask_pos) else np.nanmax(r) if np.any(np.isfinite(r)) else 1.0,
        1e-3, 1.0
    )

    # range bounds: lower > 0; optionally upper-capped by xmax_factor * h_max
    r_lo = max(1e-6, 0.5 * h_min)
    r_hi = (
        None if xmax_factor is None
        else xmax_factor * h_max if np.isfinite(h_max) and h_max > 0
        else None
    )
    r_bounds = (r_lo, r_hi)

    # alpha bounds
    alpha_bounds = (1.0, 1.0) if fix_alpha else (1e-6, 1.0)

    if model in ("spherical", "exponential", "gaussian", "cubic"):
        x0 = (r0, alpha0)
        bounds = (r_bounds, alpha_bounds)

    elif model == "powered_exponential":
        beta0 = 1.0
        x0 = (r0, beta0, alpha0)
        bounds = (
            r_bounds,          # r (capped at xmax_factor * max(h))
            (1e-2, 2.0),       # beta
            alpha_bounds       # alpha
        )

    elif model == "matern":
        nu0 = 0.5
        x0 = (r0, nu0, alpha0)
        bounds = (
            r_bounds,          # r (capped at xmax_factor * max(h))
            (1e-3, 5.0),       # nu
            alpha_bounds       # alpha
        )

    elif model in ("damped_cosine_angle", "angular_dissimilarity"):
        # theta is in degrees; valid separations are 0..180
        deg_cap = 180.0

        # positive, finite lags only for scale calculation
        mask_pos = np.isfinite(h) & (h > 0)
        h_min = float(np.nanmin(h[mask_pos])) if np.any(mask_pos) else 1.0
        h_max = float(np.nanmax(h[mask_pos])) if np.any(mask_pos) else 1.0

        # initial guess ~ half the max observed angle, but never < 1e-3
        c_init = max(1e-3, 0.5 * h_max if np.isfinite(h_max) and h_max > 0 else 1.0)
        # lower bound ~ half the smallest nonzero angle (keeps c > 0 and avoids overfitting tiny scales)
        c_lo = max(1e-3, 0.5 * h_min if np.isfinite(h_min) and h_min > 0 else 1e-3)

        # upper bound: different per kernel; xmax_factor=None removes it
        if xmax_factor is None:
            c_hi = None
        elif model == "angular_dissimilarity":
            # clamp at 180° when a finite factor is requested
            c_hi_raw = xmax_factor * h_max if np.isfinite(h_max) and h_max > 0 else deg_cap
            c_hi = min(deg_cap, c_hi_raw)
        else:  # damped_cosine_angle
            # no need to clamp at 180°; allow slow damping if needed
            c_hi = xmax_factor * h_max if np.isfinite(h_max) and h_max > 0 else None

        x0 = (c_init, alpha0)
        bounds = ((c_lo, c_hi), alpha_bounds)

    else:
        raise ValueError("Unknown model")

    return x0, bounds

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

def _alpha_from_c0_b(c0, b):
    """
    Convert structured and nugget variance components to `alpha`.

    Parameters
    ----------
    c0 : float
        Structured variance component.
    b : float
        Nugget variance component.

    Returns
    -------
    alpha : float
        Positive-lag correlation scale ``c0 / (c0 + b)``. Returns 0 when the
        supplied total variance is not positive.
    """
    c0 = float(c0)
    b = float(b)
    sigma2 = c0 + b
    if sigma2 <= 0.0:
        return 0.0
    return c0 / sigma2


def _c0_b_from_alpha(alpha, sigma2=1.0):
    """
    Convert `alpha` to structured and nugget variance components.

    Parameters
    ----------
    alpha : float
        Positive-lag correlation scale.
    sigma2 : float, default 1.0
        Total variance used for the public variance-style parameter summary.

    Returns
    -------
    c0 : float
        Structured component ``alpha * sigma2``.
    b : float
        Nugget component ``(1 - alpha) * sigma2``.
    sigma2 : float
        Total variance returned unchanged.
    """
    alpha = float(alpha)
    sigma2 = float(sigma2)
    c0 = alpha * sigma2
    b = (1.0 - alpha) * sigma2
    return c0, b, sigma2


def pack_params(model_type, theta, sigma2=1.0):
    """
    Convert fitted kernel parameters into a public parameter dictionary.

    Parameters
    ----------
    model_type : str
        Name of the fitted kernel.
    theta : sequence of float
        Parameter vector in the order expected by the kernel function.
    sigma2 : float, default 1.0
        Total variance used when mapping `alpha` to the variance-style summary
        terms `c0` and `b`.

    Returns
    -------
    params : dict
        Dictionary containing the kernel shape parameters together with:
        - `alpha`: positive-lag scaling
        - `c0`: structured variance component
        - `b`: nugget variance component
        - `sigma2`: total variance

    Notes
    -----
    Under the current parameterization, `alpha = c0 / (c0 + b)`.
    """

    theta = [float(v) for v in theta]

    if model_type in ("spherical", "exponential", "gaussian", "cubic"):
        names = ("r", "alpha")
    elif model_type == "powered_exponential":
        names = ("r", "beta", "alpha")
    elif model_type == "matern":
        names = ("r", "s", "alpha")
    elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
        names = ("c", "alpha")
    else:
        raise ValueError("Unknown model_type")

    params = {k: float(v) for k, v in zip(names, theta)}

    alpha = float(params.get("alpha", 1.0))
    c0, b, sigma2 = _c0_b_from_alpha(alpha, sigma2=sigma2)

    params["c0"] = c0
    params["b"] = b
    params["sigma2"] = sigma2

    return params

def theta_from_params(params, model_type):
    """
    Unpack parameters in the callable order expected by CORRELATION_MODELS.

    Accepts either:
      - explicit alpha in params, or
      - c0 and b, from which alpha is derived as c0 / (c0 + b).
    """
    params = dict(params)

    if "alpha" in params:
        alpha = float(params["alpha"])
    elif ("c0" in params) or ("b" in params):
        c0 = float(params.get("c0", 0.0))
        b = float(params.get("b", 0.0))
        alpha = _alpha_from_c0_b(c0, b)
    else:
        alpha = 1.0

    if model_type in ("spherical", "exponential", "gaussian", "cubic"):
        return [float(params["r"]), alpha]
    elif model_type == "powered_exponential":
        return [float(params["r"]), float(params["beta"]), alpha]
    elif model_type == "matern":
        return [float(params["r"]), float(params["s"]), alpha]
    elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
        return [float(params["c"]), alpha]
    else:
        raise ValueError("Unknown model_type")

# Main helpers and fitting functions
def _make_lag_axis(nmax, bin_size, lag_repr="center"):
    """
    Construct the representative lag value for each equal-width bin.

    Parameters
    ----------
    nmax : int
        Number of bins.
    bin_size : float
        Bin width.
    lag_repr : {"center", "edge", "upper"}, default "center"
        Representative lag attached to each bin:
        - "center": midpoint of [k*bin_size, (k+1)*bin_size)
        - "edge" / "upper": upper edge of [k*bin_size, (k+1)*bin_size)

    Returns
    -------
    h_full : ndarray, shape (nmax,)
        Representative lag values for bins 0..nmax-1.
    """
    lag_repr = str(lag_repr).lower().strip()

    if lag_repr == "center":
        return (bin_size / 2.0) + np.arange(nmax, dtype=float) * float(bin_size)
    elif lag_repr in ("edge", "upper"):
        return np.arange(1, nmax + 1, dtype=float) * float(bin_size)
    else:
        raise ValueError("lag_repr must be one of {'center', 'edge', 'upper'}.")

def _safe_bin_correlation(correlation_fn, x, y, min_pairs=3):
    """
    Evaluate one correlation estimator after pairwise finite filtering.

    Parameters
    ----------
    correlation_fn : callable
        Correlation estimator accepting two one-dimensional arrays.
    x, y : array_like
        Elementwise paired samples.
    min_pairs : int, default 3
        Minimum number of finite pairs required.

    Returns
    -------
    rho : float
        Finite correlation coefficient, or ``np.nan`` when the estimator is
        undefined or fewer than `min_pairs` finite pairs remain.

    Notes
    -----
    Constant-vector handling is delegated to `correlation_fn`. This is necessary
    because centered Pearson and Spearman correlations are undefined for a
    constant vector, whereas uncentered Pearson correlation remains defined for
    a nonzero constant vector.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if x.size < int(min_pairs):
        return np.nan

    try:
        value = correlation_fn(x, y)
    except Exception:
        return np.nan

    return float(value) if np.isfinite(value) else np.nan

def _prepare_balltree_lag_search(
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    balltree_leaf_size=40,
):
    """
    Prepare a BallTree and buffered radius for one supported lag metric.

    The neighbour query intentionally uses

        max_distance + 0.5 * bin_size

    as its candidate radius. Every returned distance is subsequently converted
    back to the public lag units and checked against `max_distance` using a
    small floating-point tolerance. The buffer therefore protects the outer
    boundary without materially expanding the formal maximum lag.

    Parameters
    ----------
    coordinates : array_like, shape (n, d) or (n,)
        Observation coordinates.

        - ``geographic`` or ``geographical``: latitude and longitude in degrees.
        - ``cartesian``: x and y coordinates.
        - ``euclidean``: one or more coordinates in a common linear system.
        - ``angular``: one angle in degrees per observation.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Metric used to define lag distance.
    max_distance : float
        Maximum lag retained by the empirical correlogram.
    bin_size : float
        Equal-width lag-bin size in the same units as `max_distance`.
    balltree_leaf_size : int, default 40
        Leaf size passed to :class:`sklearn.neighbors.BallTree`.

    Returns
    -------
    tree : sklearn.neighbors.BallTree
        Tree constructed in the metric space used for radius queries.
    points : ndarray, shape (n, q)
        Coordinates supplied to the tree. Geographic coordinates are in
        radians; angular coordinates are represented on the unit circle.
    search_radius : float
        Buffered radius in the BallTree metric.
    normalized_distance_type : str
        Normalized distance label used when converting returned distances.

    Notes
    -----
    Geographic searches use the haversine metric and an Earth radius of
    6371.227 km. Angular searches use Euclidean chord distance on
    ``(cos(theta), sin(theta))`` and are converted back to degrees afterwards.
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
    Convert BallTree distances to the lag units used by the public API.

    Parameters
    ----------
    distances : array_like
        Distances returned by ``BallTree.query_radius``.
    distance_type : {'geographic', 'cartesian', 'euclidean', 'angular'}
        Normalized metric label returned by `_prepare_balltree_lag_search`.

    Returns
    -------
    converted : ndarray
        Kilometres for geographic coordinates, degrees for angular coordinates,
        or unchanged coordinate units for Cartesian/Euclidean coordinates.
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

    Parameters
    ----------
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify neighbouring observations.
    max_distance : float
        Maximum lag ultimately retained. The BallTree candidate query uses
        ``max_distance + 0.5 * bin_size`` and final distances are checked against
        `max_distance`, with a small floating-point tolerance, after conversion
        to public lag units.
    bin_size : float
        Lag-bin width and outer-boundary search buffer scale.
    balltree_leaf_size : int, default 40
        Leaf size used to construct the BallTree.
    max_neighbors : int or None, default None
        Optional number of nearest forward neighbours retained for each source
        observation after enforcing ``j > i`` and `max_distance`. If None, every
        unique pair within `max_distance` is retained. A positive value is an
        approximation and can make results depend on dataframe row order.
    query_chunk_size : int, default 512
        Number of source observations submitted to each radius query. Reducing
        this value lowers temporary neighbour-query memory without removing any
        pairs when `max_neighbors=None`.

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
    Chunking changes only when pairs are processed. It does not subsample the
    retained pair set. `max_neighbors`, when specified, is the only deliberate
    pair-reduction control.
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
            sort_results=True,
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
            j_parts.append(js.astype(np.int64, copy=False))
            distance_parts.append(d_ij.astype(float, copy=False))

        if i_parts:
            yield (
                np.concatenate(i_parts),
                np.concatenate(j_parts),
                np.concatenate(distance_parts),
            )


def _prepare_crosscorrelation_geometry(
    coordinates,
    distance_type,
    bin_size,
    max_distance,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Materialize unique pair geometry for repeated cross-correlation fits.

    This compatibility helper uses the same chunked BallTree search as the
    streamed routines but concatenates all retained ``i < j`` pairs into memory.
    It is therefore suitable for moderate datasets or explicit geometry reuse,
    but it is not the memory-optimal path used by `multicrosscorrefit`.

    Parameters
    ----------
    coordinates : array_like
        Site coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric.
    bin_size : float
        Equal lag-bin width.
    max_distance : float
        Maximum retained lag.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag attached to each bin.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional approximate nearest-forward-neighbour cap.
    query_chunk_size : int, default 512
        Number of source observations queried at once.

    Returns
    -------
    pair_geometry : dict
        Dictionary containing ``i_idx``, ``j_idx``, ``distances``, ``bin_idx``
        and ``h_full``.
    """
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    i_parts = []
    j_parts = []
    distance_parts = []

    for i_idx, j_idx, distances in _iter_unique_balltree_pairs(
        coordinates,
        distance_type,
        max_distance,
        bin_size,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    ):
        i_parts.append(i_idx)
        j_parts.append(j_idx)
        distance_parts.append(distances)

    if not i_parts:
        raise ValueError(
            "No unique neighbour pairs were found within max_distance."
        )

    i_idx = np.concatenate(i_parts)
    j_idx = np.concatenate(j_parts)
    distances = np.concatenate(distance_parts)
    bin_idx = np.floor(distances / float(bin_size)).astype(np.int64)
    bin_idx = np.minimum(bin_idx, nmax - 1)

    return {
        "i_idx": i_idx,
        "j_idx": j_idx,
        "distances": distances,
        "bin_idx": bin_idx,
        "h_full": _make_lag_axis(nmax, bin_size, lag_repr=lag_repr),
    }


def _stream_correlation_matrix(
    values,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    correlation_type,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
    symmetric_auto=True,
):
    """
    Compute all auto- and cross-correlograms in one streamed neighbour pass.

    Let ``X_q = Z[i_q, :]`` and ``Y_q = Z[j_q, :]`` for each retained unique
    spatial pair ``q = (i_q, j_q)`` with ``i_q < j_q``. For every lag bin and
    ordered variable component ``(a, b)``, the empirical correlation is computed
    from the paired samples ``X_q[a]`` and ``Y_q[b]`` for which both values are
    finite.

    For centered Pearson correlation the streamed sufficient statistics are

        N, sum(X), sum(Y), sum(X^2), sum(Y^2), sum(XY),

    and the coefficient is evaluated as

        rho = [sum(XY) - sum(X)sum(Y)/N]
              / sqrt([sum(X^2) - sum(X)^2/N]
                     [sum(Y^2) - sum(Y)^2/N]).

    For uncentered Pearson correlation the coefficient is

        rho_u = sum(XY) / sqrt(sum(X^2)sum(Y^2)).

    These two estimators therefore require only ``O(B p^2)`` persistent memory
    for ``B`` bins and ``p`` variables, independent of the total pair count.

    Exact Spearman correlation requires the complete paired samples within each
    bin so that global ranks can be assigned. The neighbour search remains
    chunked, but paired source/target value matrices are retained by bin. Its
    persistent memory is therefore ``O(P p)`` for ``P`` retained pairs rather
    than ``O(B p^2)``. No approximation is introduced.

    Parameters
    ----------
    values : array_like, shape (n, p) or (n,)
        One or more variables observed at common coordinates.
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify unique spatial pairs.
    max_distance : float
        Maximum lag retained in the empirical correlograms.
    bin_size : float
        Equal lag-bin width. Candidate search uses
        ``max_distance + 0.5 * bin_size`` and final membership uses
        `max_distance`.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        Bin-level correlation estimator.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to each bin.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional approximate nearest-forward-neighbour cap. If None, every
        unique pair within `max_distance` is retained.
    query_chunk_size : int, default 512
        Number of source observations queried at a time. This is the principal
        temporary-memory control for Pearson estimators.

    Returns
    -------
    h_full : ndarray, shape (B,)
        Representative lag for every bin.
    counts : ndarray of int64, shape (B, p, p)
        Number of unique spatial pairs with finite values for both variables
        in every ordered component.
    rho : ndarray, shape (B, p, p)
        Empirical correlation matrix for every lag bin. Undefined components
        are NaN.

    Notes
    -----
    Auto-components use symmetric endpoints by default; off-diagonal cross-components
    retain their original orientation. For crosscorrefit alone, symmetric_auto=False.
    The unique-pair orientation for cross-components:
    source values come from the smaller row index and target values from the
    larger row index. The matrix is not forcibly symmetrized here;
    `multicrosscorrefit` fits the unique ``i <= j`` components and mirrors those
    fitted results in its returned dictionaries and matrices, preserving the
    historical public behaviour.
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

    correlation_type = str(correlation_type).lower().strip()
    if correlation_type not in _CORRELATION_TYPES:
        raise ValueError(
            "correlation_type must be 'pearsonr', "
            "'uncentered pearsonr' or 'spearman'."
        )

    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    n_variables = values.shape[1]
    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr)
    n_pair_chunks = 0

    if symmetric_auto and n_variables == 1 and correlation_type in _SYMMETRIC_PEARSON:
        moments = _SymmetricPearsonBins(nmax)
        for i, j, distances in _iter_unique_balltree_pairs(
            coords, distance_type, max_distance, bin_size,
            balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        ):
            n_pair_chunks += 1
            bins = np.minimum(np.floor(distances / bin_size).astype(np.intp), nmax-1)
            moments.add(bins, values[i, 0], values[j, 0])
        if not n_pair_chunks:
            raise ValueError("No unique neighbour pairs were found within max_distance.")
        return h_full, moments.n[:, None, None], moments.correlation(correlation_type)[:, None, None]

    if correlation_type in {"pearsonr", "uncentered pearsonr"}:
        shape = (nmax, n_variables, n_variables)
        counts = np.zeros(shape, dtype=np.int64)
        sum_x = np.zeros(shape, dtype=np.float64)
        sum_y = np.zeros(shape, dtype=np.float64)
        sum_x2 = np.zeros(shape, dtype=np.float64)
        sum_y2 = np.zeros(shape, dtype=np.float64)
        sum_xy = np.zeros(shape, dtype=np.float64)
        diagonal = [_SymmetricPearsonBins(nmax) for _ in range(n_variables)] if symmetric_auto else None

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

            source = values[i_idx, :]
            target = values[j_idx, :]

            if diagonal is not None:
                for a, moments in enumerate(diagonal):
                    moments.add(bin_idx, source[:, a], target[:, a])
            for k in np.unique(bin_idx):
                use = bin_idx == k
                x = source[use, :]
                y = target[use, :]

                valid_x = np.isfinite(x)
                valid_y = np.isfinite(y)
                if not np.any(valid_x) or not np.any(valid_y):
                    continue

                x0 = np.where(valid_x, x, 0.0)
                y0 = np.where(valid_y, y, 0.0)
                vx = valid_x.astype(np.int64, copy=False)
                vy = valid_y.astype(np.int64, copy=False)
                vx_f = vx.astype(np.float64, copy=False)
                vy_f = vy.astype(np.float64, copy=False)

                counts[k] += vx.T @ vy
                sum_x[k] += x0.T @ vy_f
                sum_y[k] += vx_f.T @ y0
                sum_x2[k] += (x0 * x0).T @ vy_f
                sum_y2[k] += vx_f.T @ (y0 * y0)
                sum_xy[k] += x0.T @ y0

        if n_pair_chunks == 0:
            raise ValueError(
                "No unique neighbour pairs were found within max_distance."
            )

        rho = np.full(shape, np.nan, dtype=float)
        valid_n = counts >= 3
        n_float = counts.astype(float)

        with np.errstate(divide="ignore", invalid="ignore"):
            centered_x = sum_x2 - (sum_x * sum_x) / n_float
            centered_y = sum_y2 - (sum_y * sum_y) / n_float

        if correlation_type == "pearsonr":
            scale_x = np.maximum(sum_x2, 1.0)
            scale_y = np.maximum(sum_y2, 1.0)
            tol_x = 64.0 * np.finfo(float).eps * scale_x
            tol_y = 64.0 * np.finfo(float).eps * scale_y
            nonconstant = (centered_x > tol_x) & (centered_y > tol_y)

            with np.errstate(divide="ignore", invalid="ignore"):
                numerator = sum_xy - (sum_x * sum_y) / n_float
                denominator = np.sqrt(centered_x * centered_y)
                valid = valid_n & nonconstant & (denominator > 0.0)
                rho[valid] = numerator[valid] / denominator[valid]

        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                denominator = np.sqrt(sum_x2 * sum_y2)
                valid = (
                    valid_n
                    & np.isfinite(denominator)
                    & (denominator > 0.0)
                )
                rho[valid] = sum_xy[valid] / denominator[valid]

        if diagonal is not None:
            for a, moments in enumerate(diagonal):
                rho[:, a, a] = moments.correlation(correlation_type)
        finite = np.isfinite(rho)
        rho[finite] = np.clip(rho[finite], -1.0, 1.0)
        return h_full, counts, rho

    source_chunks = [[] for _ in range(nmax)]
    target_chunks = [[] for _ in range(nmax)]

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

        source = values[i_idx, :]
        target = values[j_idx, :]

        for k in np.unique(bin_idx):
            use = bin_idx == k
            source_chunks[k].append(source[use, :].copy())
            target_chunks[k].append(target[use, :].copy())

    if n_pair_chunks == 0:
        raise ValueError(
            "No unique neighbour pairs were found within max_distance."
        )

    counts = np.zeros(
        (nmax, n_variables, n_variables), dtype=np.int64
    )
    rho = np.full(
        (nmax, n_variables, n_variables), np.nan, dtype=float
    )

    for k in range(nmax):
        if not source_chunks[k]:
            continue

        source = np.concatenate(source_chunks[k], axis=0)
        target = np.concatenate(target_chunks[k], axis=0)

        for a in range(n_variables):
            x = source[:, a]
            for b in range(n_variables):
                y = target[:, b]
                finite = np.isfinite(x) & np.isfinite(y)
                counts[k, a, b] = int(np.count_nonzero(finite))
                rho[k, a, b] = _safe_bin_correlation(
                    _symmetric_spearman if symmetric_auto and a == b else spearmanr_bin,
                    x[finite],
                    y[finite],
                    min_pairs=3,
                )

    return h_full, counts, rho

def _binned_correlogram_from_precomputed_pairs(values1, values2, pair_geometry, correlation_fn):
    """
    Build a binned correlogram using precomputed pair geometry.
    """
    values1 = np.asarray(values1, float)
    values2 = np.asarray(values2, float)

    i_idx = pair_geometry["i_idx"]
    j_idx = pair_geometry["j_idx"]
    bin_idx = pair_geometry["bin_idx"]
    h_full = pair_geometry["h_full"]

    x = values1[i_idx]
    y = values2[j_idx]

    finite_pair = np.isfinite(x) & np.isfinite(y)
    counts = np.bincount(bin_idx[finite_pair], minlength=h_full.size).astype(float)

    rho_full = np.full(h_full.size, np.nan, dtype=float)

    for k in range(h_full.size):
        if counts[k] == 0:
            continue
        mask_k = (bin_idx == k)
        rho_full[k] = _safe_bin_correlation(
            correlation_fn, x[mask_k], y[mask_k], min_pairs=3
        )

    keep = np.isfinite(rho_full)

    return (
        h_full.reshape(-1, 1),          # all bins
        counts.reshape(-1, 1),          # all counts
        rho_full.reshape(-1, 1),        # all rho
        h_full[keep].reshape(-1, 1),    # valid h
        counts[keep].reshape(-1, 1),    # valid counts
        rho_full[keep].reshape(-1, 1),  # valid rho
    )

def _build_correlation_pair_arrays(
    values,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Materialize retained unique auto-correlation pair arrays.

    This helper is primarily used by the pair bootstrap in `correfit`. The
    normal non-bootstrap estimator uses streamed sufficient statistics and does
    not retain the complete pair list.

    Parameters
    ----------
    values : array_like, shape (n,)
        Values observed at the sample locations.
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric.
    max_distance : float
        Maximum retained lag.
    bin_size : float
        Equal lag-bin width. The BallTree candidate radius is
        ``max_distance + 0.5 * bin_size`` and final membership uses
        `max_distance`.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional approximate nearest-forward-neighbour cap.
    query_chunk_size : int, default 512
        Number of source observations queried at once.

    Returns
    -------
    d : ndarray
        Distances of retained unique ``i < j`` pairs.
    x : ndarray
        Values at the source indices.
    y : ndarray
        Values at the target indices.

    Notes
    -----
    With `max_neighbors=None`, every unique pair within `max_distance` is
    retained. Unlike the streamed main estimator, this helper necessarily uses
    memory proportional to the retained pair count.
    """
    values = np.asarray(values, dtype=float).ravel()
    coords = np.asarray(coordinates, dtype=float)
    if values.shape[0] != coords.shape[0]:
        raise ValueError(
            "values and coordinates must contain the same number of rows."
        )

    distance_parts = []
    x_parts = []
    y_parts = []

    for i_idx, j_idx, distances in _iter_unique_balltree_pairs(
        coords,
        distance_type,
        max_distance,
        bin_size,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    ):
        distance_parts.append(distances)
        x_parts.append(values[i_idx])
        y_parts.append(values[j_idx])

    if not distance_parts:
        raise ValueError(
            "No unique neighbour pairs were found within max_distance."
        )

    return (
        np.concatenate(distance_parts),
        np.concatenate(x_parts),
        np.concatenate(y_parts),
    )

def _binned_correlogram_from_pairs(d, x, y, bin_size, max_distance, correlation_fn, lag_repr="center"):
    """
    Build full-bin and valid-bin correlogram arrays from materialized pairs.

    Pair membership is defined by equal-width interval binning:

        bin k contains distances in [k*bin_size, (k+1)*bin_size),

    with the final retained bin capped at `max_distance` using the same small
    floating-point tolerance as the BallTree pair search.

    Parameters
    ----------
    d : array_like, shape (P,)
        Pair distances.
    x, y : array_like, shape (P,)
        Elementwise source and target values for the same pairs.
    bin_size : float
        Equal lag-bin width.
    max_distance : float
        Maximum retained lag.
    correlation_fn : callable
        Bin-level correlation estimator.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to each bin.

    Returns
    -------
    h_full, n_full, rho_full : ndarray, shape (B, 1)
        Representative lag, finite-pair count, and empirical correlation for
        every configured bin.
    h_lag, n_obs, rho : ndarray, shape (k, 1)
        Corresponding arrays restricted to bins with defined correlations.
    """
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    d = np.asarray(d, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    if not (d.shape == x.shape == y.shape):
        raise ValueError("d, x, and y must have the same shape.")

    distance_limit = float(max_distance)
    distance_tolerance = (
        32.0 * np.finfo(float).eps * max(1.0, abs(distance_limit))
    )

    mask = (
        np.isfinite(d)
        & (d >= 0.0)
        & (d <= distance_limit + distance_tolerance)
    )

    if not np.any(mask):
        raise ValueError(
            "No pair distances fell within max_distance; "
            "check max_distance and bin_size."
        )

    d_use = d[mask]
    x_use = x[mask]
    y_use = y[mask]

    bin_idx = np.floor(d_use / float(bin_size)).astype(int)
    bin_idx = np.minimum(bin_idx, nmax - 1)

    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr)

    finite_pair = np.isfinite(x_use) & np.isfinite(y_use)
    counts = np.bincount(bin_idx[finite_pair], minlength=nmax).astype(float)

    rho_full = np.full(nmax, np.nan, dtype=float)

    for k in range(nmax):
        if counts[k] == 0:
            continue
        mask_k = (bin_idx == k)
        rho_full[k] = _safe_bin_correlation(
            correlation_fn, x_use[mask_k], y_use[mask_k], min_pairs=3
        )

    keep = np.isfinite(rho_full)

    return (
        h_full.reshape(-1, 1),
        counts.reshape(-1, 1),
        rho_full.reshape(-1, 1),
        h_full[keep].reshape(-1, 1),
        counts[keep].reshape(-1, 1),
        rho_full[keep].reshape(-1, 1),
    )


def _bootstrap_summary(arr, qlo=2.5, qhi=97.5):
    """
    Summarize bootstrap curves while ignoring failed replicates.

    Parameters
    ----------
    arr : array_like, shape (n_bootstrap, n_points)
        Bootstrap samples. Rows containing no finite values are treated as
        failed replicates and excluded from the summaries.
    qlo, qhi : float, default 2.5 and 97.5
        Lower and upper percentile levels.

    Returns
    -------
    mean : ndarray
        Pointwise finite-sample bootstrap mean.
    lower : ndarray
        Pointwise `qlo` percentile.
    upper : ndarray
        Pointwise `qhi` percentile.
    n_success : int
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

def _get_alpha_from_params(params):
    """
    Return alpha for the current correlation-model parameterization.

    Priority:
      1) use params['alpha'] if present
      2) else derive alpha = c0 / (c0 + b) from params['c0'], params['b']
      3) else return 1.0
    """
    params = {} if params is None else dict(params)

    if "alpha" in params and params["alpha"] is not None:
        alpha0 = float(params["alpha"])
        if np.isfinite(alpha0):
            return alpha0

    if ("c0" in params) or ("b" in params):
        c0 = float(params.get("c0", 0.0))
        b = float(params.get("b", 0.0))
        sigma2 = c0 + b
        if sigma2 > 0.0:
            return c0 / sigma2

    return 1.0


def _plot_correlation_model_piecewise(ax, x, y, params, color="k", lw=2.0, ls="-",
                                      label=None, zorder=4, alpha_plot=1.0,
                                      show_zero_point=True, jump_ls=":"):
    """
    Plot a correlation model with explicit nugget discontinuity.

    For correlation models with nugget:
        rho(0)  = 1
        rho(0+) = alpha = c0 / (c0 + b)

    The positive-lag branch is plotted for x > 0 only, and a vertical jump
    is drawn at x = 0 when alpha < 1.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    alpha0 = _get_alpha_from_params(params)
    has_nugget = np.isfinite(alpha0) and (not np.isclose(alpha0, 1.0, atol=1e-8, rtol=0.0))

    pos = x > 0

    if has_nugget:
        ax.plot(
            x[pos], y[pos],
            color=color, lw=lw, ls=ls, label=label,
            zorder=zorder, alpha=alpha_plot
        )

        ax.plot(
            [0.0, 0.0], [alpha0, 1.0],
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

def _fit_correlation_from_binned_data(
    h_full,
    n_full,
    rho_full,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_alpha=True,
    plot=False,
    bin_size=None,
    max_distance=None,
    correlation_type="pearsonr",
    experimental_label="Experimental",
    y_label=None,
    plot_path=None,
    bootstrap_payload=None,
):
    """
    Fit one correlation model from already-aggregated lag-bin ordinates.

    This helper separates model fitting from pair construction. It is used by
    `correfit`, `crosscorrefit`, and every component of
    `multicrosscorrefit`, allowing the multicross workflow to construct spatial
    pairs once and fit each component from its small binned arrays.

    Parameters
    ----------
    h_full : array_like, shape (B,)
        Representative lag for every bin.
    n_full : array_like, shape (B,)
        Number of unique spatial pairs with finite values for both variables
        in every bin.
    rho_full : array_like, shape (B,)
        Empirical correlation for every bin. Undefined bins should be NaN.
    model_type : str
        Correlation kernel name in `CORRELATION_MODELS`.
    weight_fn : str or None, default None
        Bin-level weighting scheme. None or ``'ols'`` gives equal weights.
    weight_params : sequence, dict, or None, default None
        Parameters passed to `compute_distance_weights`.
    xmax_factor : float or None, default 2.0
        Upper range-bound multiplier used by `make_init_and_bounds`.
    fix_alpha : bool, default True
        If True, fix ``alpha=1``. If False, estimate the positive-lag scale in
        ``(0, 1]``.
    plot : bool, default False
        If True, plot counts, empirical ordinates, and the fitted model.
    bin_size : float or None, default None
        Bin width used for bar width and the smooth-curve x limit.
    max_distance : float or None, default None
        Requested maximum plot lag. When supplied, the fitted curve reaches
        this limit rather than stopping at the final populated bin.
    correlation_type : str, default 'pearsonr'
        Estimator label used on the y axis.
    experimental_label : str, default 'Experimental'
        Legend label for the empirical points.
    y_label : str or None, default None
        Optional y-axis label. If None, use the standard auto-correlation label.
    plot_path : str or Path or None, default None
        Optional output image path when plot=True.

    Returns
    -------
    h_lag : ndarray, shape (k, 1)
        Representative lags of bins with defined correlations.
    n_obs : ndarray, shape (k, 1)
        Pair counts for the retained bins.
    rho : ndarray, shape (k, 1)
        Empirical correlations used in the fit.
    params : dict
        Fitted public parameter dictionary.
    r2_wls : float
        Weighted coefficient of determination.
    r2_ols : float
        Ordinary coefficient of determination.

    Notes
    -----
    No spatial pairs are constructed here. Consequently, fitting every
    auto/cross component after a streamed matrix aggregation requires memory
    proportional only to the number of lag bins.
    """
    if model_type not in CORRELATION_MODELS:
        raise ValueError(f"Invalid model_type: {model_type}")

    h_full = np.asarray(h_full, dtype=float).ravel()
    n_full = np.asarray(n_full, dtype=float).ravel()
    rho_full = np.asarray(rho_full, dtype=float).ravel()

    if not (h_full.shape == n_full.shape == rho_full.shape):
        raise ValueError(
            "h_full, n_full, and rho_full must have the same shape."
        )

    keep = np.isfinite(h_full) & np.isfinite(rho_full) & (n_full >= 3)
    if not np.any(keep):
        raise ValueError(
            "No valid lag bins with at least three finite pairs and a defined "
            "empirical correlation were found."
        )

    h_lag = h_full[keep].reshape(-1, 1)
    n_obs = n_full[keep].reshape(-1, 1)
    rho = rho_full[keep].reshape(-1, 1)

    h = h_lag.ravel()
    g = rho.ravel()
    m = n_obs.ravel()

    if weight_fn is None or str(weight_fn).lower() == "ols":
        weights = np.ones_like(h, dtype=float)
    else:
        if weight_params is None:
            weight_params_fit = [
                0.25 * float(h.max()) if h.size else 1.0,
                1.0,
            ]
        elif isinstance(weight_params, dict):
            b = weight_params.get(
                "b", 0.25 * float(h.max()) if h.size else 1.0
            )
            alpha = weight_params.get("alpha", 1.0)
            weight_params_fit = [b, alpha]
        else:
            weight_params_fit = weight_params

        weights = compute_distance_weights(
            h,
            m,
            weight_type=weight_fn,
            weight_params=weight_params_fit,
        )

    model_fn = CORRELATION_MODELS[model_type]
    x0, bounds = make_init_and_bounds(
        model_type,
        h,
        g,
        xmax_factor=xmax_factor,
        fix_alpha=fix_alpha,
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
            f"Correlation-model optimization failed: {result.message}"
        )

    theta_hat = np.asarray(result.x, dtype=float)
    if fix_alpha:
        theta_hat[-1] = 1.0

    fitted_bins = model_fn(h, *theta_hat)
    r2_wls = r2_score_weighted(g, fitted_bins, w=weights)
    r2_ols = r2_score_weighted(g, fitted_bins, w=None)
    params = pack_params(model_type, theta_hat)

    if plot:
        if bin_size is None:
            if h_full.size > 1:
                bin_size_plot = float(np.nanmedian(np.diff(h_full)))
            else:
                bin_size_plot = 1.0
        else:
            bin_size_plot = float(bin_size)

        x_plot_max = (float(max_distance) if max_distance is not None
                      else float(np.max(h_lag[:, 0]) + 0.5 * bin_size_plot))

        xlag_fit = np.linspace(0.0, x_plot_max, 1000)
        rho_pred = model_fn(xlag_fit, *theta_hat)

        fig = plt.figure(figsize=(12, 7), dpi=200)
        gs_plot = gridspec.GridSpec(2, 1, height_ratios=[1, 3])

        ax0 = plt.subplot(gs_plot[0])
        ax0.bar(
            h_lag[:, 0],
            n_obs[:, 0],
            edgecolor="black",
            align="center",
            width=0.5 * bin_size_plot,
        )
        ax0.grid(which="minor")
        yt = ax0.get_yticks()
        if yt.size > 1:
            ax0.set_yticks(yt[1:])

        ax1 = plt.subplot(gs_plot[1], sharex=ax0)
        ax1.plot(
            h_lag[:, 0],
            rho[:, 0],
            "o",
            markeredgecolor="black",
            color="tab:blue",
            label=experimental_label,
            zorder=5,
        )

        if bootstrap_payload is not None:
            boot = bootstrap_payload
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

        _plot_correlation_model_piecewise(
            ax1,
            xlag_fit,
            rho_pred,
            params=params,
            color="k",
            lw=2.0,
            ls="-",
            label=(
                r"Model, $R^2$ (WLS|OLS) = %.2f|%.2f"
                % (r2_wls, r2_ols)
            ),
            zorder=4,
        )

        ax1.axhline(0.0, color="k", lw=1.0, ls="--", alpha=0.7)
        plt.setp(ax0.get_xticklabels(), visible=False)
        ax0.set_ylabel("Number of Lags, N", labelpad=22)
        ax0.set_ylim(0, max(n_obs[:, 0]) if n_obs.size else 1)
        ax1.legend(loc="lower left")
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

        for tick_index, label in enumerate(ax1.get_xticklabels()):
            if tick_index % step != 0:
                label.set_visible(False)

        ax0.xaxis.grid(True, which="major", linestyle="--")
        ax1.xaxis.grid(True, which="major", linestyle="--")
        ax1.set_yticks(
            [-1.00, -0.75, -0.50, -0.25, 0.00,
             0.25, 0.50, 0.75, 1.00]
        )
        ax1.set_xlim(0.0, x_plot_max)
        ax1.set_ylim(-1.0, 1.0)
        if y_label is None:
            y_label = (
                rf"Correlation Coefficient, $\rho$ ({correlation_type})"
            )
        ax1.set_ylabel(y_label)
        ax1.set_xlabel("lag distance")
        plt.subplots_adjust(hspace=0.0)
        if plot_path is not None:
            fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)

    return h_lag, n_obs, rho, params, r2_wls, r2_ols


def correfit(
    values,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    correlation_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_alpha=True,
    plot=False,
    bootstrap=None,
    bootstrap_method="pair",
    bootstrap_ci=(2.5, 97.5),
    random_state=None,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
    fit_method=None,
    likelihood_options=None,
    axes=None,
):
    """
    Estimate an empirical correlogram and fit a parametric correlation model.

    Spatial pairs are generated with a chunked BallTree radius search rather
    than an ``n x n`` distance matrix. The candidate radius is

        max_distance + 0.5 * bin_size,

    followed by a floating-point-tolerant check against `max_distance`. With
    `max_neighbors=None`, every unique pair satisfying ``i < j`` and
    ``distance <= max_distance`` is retained. `query_chunk_size` changes only
    temporary query memory and does not change the result.

    Centered and uncentered Pearson correlations are accumulated from exact
    per-bin sufficient statistics, so their persistent pair-processing memory is
    ``O(B)`` for ``B`` bins. Exact Spearman correlation must retain paired values
    by bin to assign ranks and therefore uses memory proportional to the retained
    pair count, although the distance search itself remains chunked.

    Parameters
    ----------
    values : array_like, shape (n,)
        Values observed at the sample locations.
    coordinates : array_like
        Sample coordinates.

        - ``geographic`` or ``geographical``: ``(latitude, longitude)`` in degrees.
        - ``cartesian``: ``(x, y)``.
        - ``euclidean``: one or more coordinates in a common linear system.
        - ``angular``: one angle in degrees per observation.
    distance_type : {'geographic', 'geographical', 'euclidean',
                     'cartesian', 'angular'}
        Distance metric used to form lag bins.
    max_distance : float
        Maximum lag retained in the empirical correlogram.
    bin_size : float
        Width of the equal lag bins, in the same units as `max_distance`.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        Auto-correlation uses both orientations of each unordered spatial pair;
        Pearson uses common endpoint moments and Spearman common ranks.
    model_type : {'spherical', 'exponential', 'gaussian', 'cubic',
                  'powered_exponential', 'matern', 'damped_cosine_angle',
                  'angular_dissimilarity'}
        Correlation kernel fitted to the empirical ordinates.
    weight_fn : str or None, default None
        Weighting scheme used in the weighted least-squares fit. None or
        ``'ols'`` gives equal bin weights.
    weight_params : dict, sequence, or None, default None
        Parameters for `compute_distance_weights`. Sequence order is
        ``[b, alpha]``; dictionary keys are ``{'b', 'alpha'}``.
    xmax_factor : float or None, default 2.0
        Upper range-bound multiplier passed to `make_init_and_bounds`.
    fix_alpha : bool, default True
        If True, fix ``alpha=1``. If False, estimate the positive-lag scale in
        ``(0, 1]`` and allow a nugget-style jump from ``rho(0)=1``.
    plot : bool, default False
        If True, plot lag counts, empirical correlations, the fitted model, and
        bootstrap curves when requested.
    fit_method : {None, 'ols', 'wls', 'ml', 'reml', 'composite'}, default None
        None preserves the existing empirical correlation-model fit. ML, REML
        and pairwise composite likelihood instead fit a valid Gaussian
        covariance to the ORIGINAL measured values; they are available with
        centered Pearson correlation and projected Euclidean coordinates,
        not Spearman or uncentred Pearson estimators. The displayed empirical
        correlations and their fit R² remain descriptive, not the likelihood
        objective.
    likelihood_options : dict or None, default None
        Advanced mean, observation-error, parameter and composite-pair options
        passed to the shared Gaussian-likelihood estimator.
    axes : sequence of two Matplotlib axes or None, default None
        Optionally draw the original two-panel plot on supplied editable axes
        without adding plot-style or axis-limit keyword arguments.
    bootstrap : int or None, default None
        Number of bootstrap replicates. None disables bootstrapping.
    bootstrap_method : {'pair', 'point'}, default 'pair'
        Resampling scheme.

        - ``pair`` materializes and resamples the retained unique spatial pairs
          satisfying the maximum-lag criterion. This requires memory
          proportional to the retained pair count.

          This differs intentionally from the archived dense implementation,
          which resampled all possible spatial pairs before removing pairs beyond
          `max_distance`. The revised method bootstraps the actual pair dataset
          used by the correlogram and avoids materializing irrelevant long-lag
          pairs.
        - ``point`` resamples observations and recomputes each empirical
          correlogram with the streamed algorithm.
    bootstrap_ci : tuple(float, float), default (2.5, 97.5)
        Lower and upper percentile bounds for bootstrap summaries.
    random_state : int or None, default None
        Seed used by the bootstrap random-number generator.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag attached to each equal-width bin. This changes the
        x-axis used for fitting and plotting but not pair membership.
    balltree_leaf_size : int, default 40
        BallTree leaf size for every supported distance type.
    max_neighbors : int or None, default None
        Optional nearest-forward-neighbour cap per source observation. None
        retains all unique pairs within `max_distance`. A positive value gives an
        approximate, potentially row-order-dependent correlogram.
    query_chunk_size : int, default 512
        Number of source observations submitted to each radius query. Lower
        values reduce peak neighbour-query memory without losing pairs when
        `max_neighbors=None`.

    Returns
    -------
    h_lag : ndarray, shape (k, 1)
        Representative lags of bins with defined empirical correlations.
    n_obs : ndarray, shape (k, 1)
        Pairwise-finite pair counts for the retained bins.
    rho : ndarray, shape (k, 1)
        Empirical correlations used in the model fit.
    params : dict
        Fitted model parameters. When bootstrapping is requested, the dictionary
        also contains a ``'bootstrap'`` entry with samples and summaries.
    r2_wls : float
        Weighted coefficient of determination.
    r2_ols : float
        Ordinary coefficient of determination.

    Notes
    -----
    The fitted model satisfies ``rho(0)=1``. When ``alpha < 1``, its positive-lag
    limit is ``rho(0+) = alpha``.

    Each unordered pair contributes both endpoint orientations to the
    auto-correlation statistic, but counts as one pair. Pearson uses common
    endpoint moments; Spearman ranks the pooled endpoints. The estimates are
    invariant to row permutation up to roundoff when max_neighbors=None.
    A finite neighbour cap can change the retained pair set. Pair bootstrap
    resamples whole unordered pairs. Cross-variable estimators are unchanged.
    """

    values = np.asarray(values, dtype=float).ravel()
    coords = np.asarray(coordinates, dtype=float)
    correlation_type = str(correlation_type).lower().strip()

    if values.shape[0] != coords.shape[0]:
        raise ValueError(
            "values and coordinates must contain the same number of rows."
        )
    if values.size < 2:
        raise ValueError("Need at least two points to compute a correlogram.")
    if model_type not in CORRELATION_MODELS:
        raise ValueError(f"Invalid model_type: {model_type}")

    h_full, n_matrix, rho_matrix = _stream_correlation_matrix(
        values,
        coords,
        distance_type,
        max_distance,
        bin_size,
        correlation_type,
        lag_repr=lag_repr,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    )
    n_full = n_matrix[:, 0, 0]
    rho_full = rho_matrix[:, 0, 0]

    h_lag, n_obs, rho, params, r2_wls, r2_ols = (
        _fit_correlation_from_binned_data(
            h_full,
            n_full,
            rho_full,
            model_type=model_type,
            weight_fn=weight_fn,
            weight_params=weight_params,
            xmax_factor=xmax_factor,
            fix_alpha=fix_alpha,
            plot=False,
            bin_size=bin_size,
            max_distance=max_distance,
            correlation_type=correlation_type,
        )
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
    if str(fit_method).lower() in ('ml','reml','composite'):
        if distance_type not in ('cartesian','euclidean'):
            raise ValueError('Gaussian likelihood requires projected Euclidean coordinates.')
        if correlation_type not in ('pearsonr',):
            raise ValueError('Likelihood fits a Gaussian covariance, not the rank or uncentred '
                             'Pearson estimator. Use correlation_type=pearsonr.')
        if bootstrap is not None:
            raise ValueError('Pair bootstrap is not Gaussian-likelihood uncertainty.')
        from .anisofit import fit_isotropic_likelihood
        from .variofit import r2_score_weighted
        initial={'r':float(params['r']),
                 'c0':max(float(np.var(values))*float(params.get('alpha',1.)),1e-3),
                 'b':0. if fix_alpha else max(float(np.var(values))*float(1.-params.get('alpha',1.)),1e-3)}
        if 'beta' in params:initial['beta']=params['beta']
        if 's' in params:initial['s']=params['s']
        fitted,likelihood_diagnostics=fit_isotropic_likelihood(
            coords,values,model_type=model_type,method=str(fit_method).lower(),
            initial=initial,fix_nugget=fix_alpha,fix_sill=False,
            likelihood_options=likelihood_options)
        sigma2=float(fitted['c0']+fitted['b'])
        shape=[fitted['r']]
        if model_type=='powered_exponential':shape.append(fitted['beta'])
        if model_type=='matern':shape.append(fitted['s'])
        shape.append(float(fitted['c0']/sigma2))
        params=pack_params(model_type,shape,sigma2=sigma2)
        params['estimation']={'method':str(fit_method).lower(),
                              'nll':likelihood_diagnostics['nll'],
                              'diagnostics':likelihood_diagnostics}
        h=h_lag.ravel();g=rho.ravel();m=n_obs.ravel()
        if weight_fn is None or str(weight_fn).lower()=='ols':weights=np.ones_like(h)
        else:
            wpars=weight_params if weight_params is not None else [0.25*float(h.max()),1.]
            if isinstance(wpars,dict):wpars=[wpars.get('b',.25*float(h.max())),wpars.get('alpha',1.)]
            weights=compute_distance_weights(h,m,weight_type=weight_fn,weight_params=wpars)
        fitted_bins=CORRELATION_MODELS[model_type](h,*theta_from_params(params,model_type))
        r2_wls=r2_score_weighted(g,fitted_bins,w=weights)
        r2_ols=r2_score_weighted(g,fitted_bins,w=None)
    theta_hat = np.asarray(theta_from_params(params, model_type), dtype=float)
    xlag_fit = np.linspace(
        0.0,
        float(np.max(h_lag[:, 0]) + 0.5 * float(bin_size)),
        1000,
    )
    model_fn = CORRELATION_MODELS[model_type]
    rho_pred = model_fn(xlag_fit, *theta_hat)

    boot = None
    if bootstrap is not None:
        n_boot = int(bootstrap)
        if n_boot < 1:
            raise ValueError("bootstrap must be None or a positive integer.")

        method = str(bootstrap_method).lower().strip()
        if method not in {"pair", "point"}:
            raise ValueError("bootstrap_method must be 'pair' or 'point'.")

        qlo, qhi = map(float, bootstrap_ci)
        if not (0.0 <= qlo < qhi <= 100.0):
            raise ValueError(
                "bootstrap_ci must satisfy 0 <= low < high <= 100."
            )

        rng = np.random.default_rng(random_state)
        rho_boot = np.full((n_boot, h_full.size), np.nan, dtype=float)
        model_boot = np.full(
            (n_boot, xlag_fit.size), np.nan, dtype=float
        )

        param_keys = [
            key for key, value in params.items() if np.isscalar(value)
        ]
        param_boot = {
            key: np.full(n_boot, np.nan, dtype=float)
            for key in param_keys
        }
        r2_wls_boot = np.full(n_boot, np.nan, dtype=float)
        r2_ols_boot = np.full(n_boot, np.nan, dtype=float)

        if method == "pair":
            d_pair, x_pair, y_pair = _build_correlation_pair_arrays(
                values,
                coords,
                distance_type,
                max_distance,
                bin_size,
                balltree_leaf_size=balltree_leaf_size,
                max_neighbors=max_neighbors,
                query_chunk_size=query_chunk_size,
            )

        for bootstrap_index in range(n_boot):
            try:
                if method == "pair":
                    draw = rng.integers(
                        0, d_pair.size, size=d_pair.size
                    )
                    (
                        h_full_b,
                        n_full_b,
                        rho_full_b,
                        _,
                        _,
                        _,
                    ) = _binned_correlogram_from_pairs(
                        d_pair[draw],
                        x_pair[draw],
                        y_pair[draw],
                        bin_size,
                        max_distance,
                        _auto_correlation_function(correlation_type),
                        lag_repr=lag_repr,
                    )
                    n_full_b = n_full_b.ravel()
                    rho_full_b = rho_full_b.ravel()

                else:
                    point_draw = rng.integers(
                        0, values.size, size=values.size
                    )
                    h_full_b, n_matrix_b, rho_matrix_b = (
                        _stream_correlation_matrix(
                            values[point_draw],
                            coords[point_draw],
                            distance_type,
                            max_distance,
                            bin_size,
                            correlation_type,
                            lag_repr=lag_repr,
                            balltree_leaf_size=balltree_leaf_size,
                            max_neighbors=max_neighbors,
                            query_chunk_size=query_chunk_size,
                        )
                    )
                    n_full_b = n_matrix_b[:, 0, 0]
                    rho_full_b = rho_matrix_b[:, 0, 0]

                rho_boot[bootstrap_index, :] = rho_full_b

                fit_b = _fit_correlation_from_binned_data(
                    h_full_b,
                    n_full_b,
                    rho_full_b,
                    model_type=model_type,
                    weight_fn=weight_fn,
                    weight_params=weight_params,
                    xmax_factor=xmax_factor,
                    fix_alpha=fix_alpha,
                    plot=False,
                    bin_size=bin_size,
                    max_distance=max_distance,
                    correlation_type=correlation_type,
                )
                h_b, _, rho_b, params_b, r2w_b, r2o_b = fit_b

                theta_b = theta_from_params(params_b, model_type)
                model_boot[bootstrap_index, :] = model_fn(
                    xlag_fit, *theta_b
                )
                r2_wls_boot[bootstrap_index] = r2w_b
                r2_ols_boot[bootstrap_index] = r2o_b

                for key in param_keys:
                    param_boot[key][bootstrap_index] = params_b[key]

            except Exception:
                continue

        rho_mean, rho_q05, rho_q95, n_rho_success = _bootstrap_summary(
            rho_boot, qlo, qhi
        )
        (
            model_mean,
            model_q05,
            model_q95,
            n_model_success,
        ) = _bootstrap_summary(model_boot, qlo, qhi)

        boot = {
            "n_bootstrap": n_boot,
            "method": method,
            "ci": (qlo, qhi),
            "random_state": random_state,
            "successful_rho_bootstrap": n_rho_success,
            "successful_model_bootstrap": n_model_success,
            "h_lag_full": h_full.copy(),
            "n_obs_full": n_full.copy(),
            "rho_samples": rho_boot,
            "rho_mean": rho_mean,
            "rho_q05": rho_q05,
            "rho_q95": rho_q95,
            "xlag_fit": xlag_fit.copy(),
            "model_samples": model_boot,
            "model_mean": model_mean,
            "model_q05": model_q05,
            "model_q95": model_q95,
            "param_samples": param_boot,
            "r2_wls_samples": r2_wls_boot,
            "r2_ols_samples": r2_ols_boot,
        }
        params["bootstrap"] = boot

    if plot:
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
            width=0.5 * float(bin_size),
        )
        ax0.grid(which="minor")
        yt = ax0.get_yticks()
        if yt.size > 1:
            ax0.set_yticks(yt[1:])

        if axes is None:
            ax1 = plt.subplot(gs_plot[1], sharex=ax0)
        ax1.plot(
            h_lag[:, 0],
            rho[:, 0],
            "o",
            markeredgecolor="black",
            color="tab:blue",
            label="Experimental",
            zorder=5,
        )

        if boot is not None:
            first = True
            alpha_samples = np.asarray(
                boot["param_samples"].get("alpha", []), dtype=float
            )

            for sample_index, sample_curve in enumerate(
                boot["model_samples"]
            ):
                if not np.any(np.isfinite(sample_curve)):
                    continue

                alpha_i = 1.0
                if (
                    sample_index < alpha_samples.size
                    and np.isfinite(alpha_samples[sample_index])
                ):
                    alpha_i = float(alpha_samples[sample_index])

                _plot_correlation_model_piecewise(
                    ax1,
                    xlag_fit,
                    sample_curve,
                    params={"alpha": alpha_i},
                    color="0.7",
                    lw=0.8,
                    ls="-",
                    label="Bootstrap samples" if first else None,
                    zorder=1,
                    alpha_plot=0.20,
                    show_zero_point=False,
                )
                first = False

            alpha_band = (
                float(np.nanmean(alpha_samples))
                if np.any(np.isfinite(alpha_samples))
                else 1.0
            )
            has_nugget_band = alpha_band < (1.0 - 1e-12)

            if (
                np.any(np.isfinite(boot["model_q05"]))
                and np.any(np.isfinite(boot["model_q95"]))
            ):
                band_mask = xlag_fit > 0.0 if has_nugget_band else slice(None)
                ax1.fill_between(
                    xlag_fit[band_mask],
                    boot["model_q05"][band_mask],
                    boot["model_q95"][band_mask],
                    color="tab:orange",
                    alpha=0.20,
                    label=(
                        f"Bootstrap {boot['ci'][0]:g}-{boot['ci'][1]:g}% CI"
                    ),
                    zorder=2,
                )

            if np.any(np.isfinite(boot["model_mean"])):
                _plot_correlation_model_piecewise(
                    ax1,
                    xlag_fit,
                    boot["model_mean"],
                    params={"alpha": alpha_band},
                    color="tab:orange",
                    lw=2.0,
                    ls="-",
                    label="Bootstrap mean",
                    zorder=3,
                )

        if fit_method in ('ml', 'reml', 'composite'):
            fit_label = (f'{fit_method.upper()} model, descriptive '
                         rf'$R^2$ (lag bins) = {r2_ols:.2f}')
        else:
            fit_label = r"Model, $R^2$ (WLS|OLS) = %.2f|%.2f" % (r2_wls, r2_ols)
        _plot_correlation_model_piecewise(
            ax1,
            xlag_fit,
            rho_pred,
            params=params,
            color="k",
            lw=2.0,
            ls="-",
            label=fit_label,
            zorder=4,
        )

        ax1.axhline(0.0, color="k", lw=1.0, ls="--", alpha=0.7)
        plt.setp(ax0.get_xticklabels(), visible=False)
        ax0.set_ylabel("Number of Lags, N", labelpad=22)
        ax0.set_ylim(0, max(n_obs[:, 0]) if n_obs.size else 1)
        ax1.legend(loc="lower left")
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

        for tick_index, label in enumerate(ax1.get_xticklabels()):
            if tick_index % step != 0:
                label.set_visible(False)

        ax0.xaxis.grid(True, which="major", linestyle="--")
        ax1.xaxis.grid(True, which="major", linestyle="--")
        ax1.set_yticks(
            [-1.00, -0.75, -0.50, -0.25, 0.00,
             0.25, 0.50, 0.75, 1.00]
        )
        ax1.set_xlim(0.0, float(xlag_fit[-1]))
        ax1.set_ylim(-1.0, 1.0)
        ax1.set_ylabel(
            rf"Correlation coefficient, $\rho$ ({correlation_type})"
        )
        ax1.set_xlabel("lag distance")
        plt.subplots_adjust(hspace=0.0)
        if axes is None:
            plt.show()
            plt.close(fig)

    return h_lag, n_obs, rho, params, r2_wls, r2_ols

def correfitpool(
    df,
    values_col,
    index_col,
    coord_cols,
    distance_type,
    max_distance,
    bin_size,
    correlation_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_alpha=True,
    plot=False,
    plot_path=None,
    show_progress=True,
    balltree_leaf_size=40,
    max_neighbors=None,
    lag_repr="center",
    query_chunk_size=512,
    bootstrap=None, bootstrap_method="pair", bootstrap_ci=(2.5, 97.5), random_state=None,
):
    """Fit one correlogram to pairs pooled across independent spatial fields.

    Spatial pairs are formed within each group given by `index_col`, never
    between groups. Each eligible pair contributes once to its lag bin.
    The pooled correlation is computed from *all* paired values, not from
    an average of correlations estimated separately for each group. Both Pearson estimators use common endpoint moments across all groups;
    counts still refer to unordered pairs. With max_neighbors=None they are
    row-order invariant up to roundoff. Pair and point bootstrap and
    leave-one-index-out are supported.

    For centered and uncentered Pearson, each bin accumulates the moments
    N, sum(x), sum(y), sum(x**2), sum(y**2), sum(x*y). This requires memory
    proportional to the number of bins, even for large pooled datasets.
    Exact Spearman correlations instead retain pooled paired observations
    within each bin until ranks can be computed. Their memory requirement
    therefore scales with the total number of retained pairs.

    Parameters
    ----------
    df : pandas.DataFrame
        Observations from one or more independent spatial fields.
    values_col : str
        Column containing the scalar values whose spatial correlation is fitted.
    index_col : str
        Independent field identifier. Only observations with identical group IDs
        can form pairs; rows with missing group IDs are ignored.
    coord_cols : str or sequence of str
        Coordinate columns. For geographic use (latitude, longitude) in degrees;
        for Cartesian use (x, y); for Euclidean use one or more linear columns;
        and for angular use a single angle in degrees.
    distance_type : {'geographic', 'geographical', 'cartesian', 'euclidean', 'angular'}
        Spatial separation metric. Geographic lags are in kilometres.
    max_distance, bin_size : float
        Maximum retained separation and equal-width lag bin size.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        Symmetric auto-correlation estimator applied to combined within-group pairs.
    model_type : str
        Model name in `CORRELATION_MODELS`.
    weight_fn : str or None, default None
        Fit weighting as in `correfit`. None or 'ols' uses equal bin weights.
    weight_params : sequence, dict, or None, default None
        Optional parameters for the distance-weighting function.
    xmax_factor : float or None, default 2.0
        Upper bound on range-like parameters relative to the largest fitted lag.
        None leaves the upper bound open.
    fix_alpha : bool, default True
        True fixes the positive-lag scale to one; False estimates it in (0, 1].
    plot : bool, default False
        Display the familiar two-panel count/correlation fit.
    plot_path : str or None, default None
        Save that figure to this path when plotting, instead of displaying it.
    show_progress : bool, default True
        Display a group-level progress bar.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Nearest-forward-neighbour cap per observation; None retains all pairs.
        A finite cap is an approximation that depends on observation ordering.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag coordinate for each bin.
    query_chunk_size : int, default 512
        Source observations per neighbour-query chunk. Smaller values reduce
        temporary memory without changing the pair population.

    bootstrap : int, 'all', or None, default None
        Number of bootstrap replicates. None disables resampling. For
        bootstrap_method='index', use 'all' to omit each group exactly once,
        or an integer to select up to that many distinct omissions.
    bootstrap_method : {'pair', 'point', 'index'}, default 'pair'
        'pair' resamples all pooled within-group pairs with replacement;
        'point' resamples sites within each group independently (so repeated
        coordinates can occur);
        'index' omits each chosen group in turn (leave-one-index-out jackknife).
        Pearson moments are recomputed from each pooled replicate, not from
        averages of within-group correlations. Exact pair and Spearman
        resampling can require substantial memory.
    bootstrap_ci : tuple of float, default (2.5, 97.5)
        Pointwise percentile limits for fitted curves. For 'index' these are
        leave-one-out sensitivity envelopes, not confidence intervals.
    random_state : int or None, default None
        Reproducible seed for random resampling or selecting a group subset.

    Returns
    -------
    h_lag, n_obs, rho : ndarray, each shape (k, 1)
        Lag centres, counts and pooled empirical correlation for valid bins.
    params : dict
        Fitted model parameters, using the same convention as `correfit`.
        Resampling metadata is added under params["bootstrap"] when requested.
    r2_wls, r2_ols : float
        Weighted and ordinary coefficients of determination.

    Notes
    -----
    The unique-pair orientation is the same as `correfit`: source values use
    the smaller row index within their field and target values the larger.
    Correlations are not generally invariant to reversing the orientation
    of only some pairs, so preserve a stable row ordering within fields.

    This is *pair-pooled* estimation, not an average of field correlograms;
    groups with more pairs contribute more to each pooled bin. No cross-group
    pairs are constructed.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame.")
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive.")
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be finite and positive.")

    dt = str(distance_type).lower().strip()
    if dt == "geographical":
        dt = "geographic"
    if dt not in ("geographic", "cartesian", "euclidean", "angular"):
        raise ValueError("Unknown distance_type.")

    correlation_type = str(correlation_type).lower().strip()
    if correlation_type not in _CORRELATION_TYPES:
        raise ValueError("Unknown correlation_type.")
    if model_type not in CORRELATION_MODELS:
        raise ValueError(f"Invalid model_type: {model_type}")

    columns = [coord_cols] if isinstance(coord_cols, str) else list(coord_cols)
    if dt in ("geographic", "cartesian") and len(columns) != 2:
        raise ValueError("Geographic and Cartesian coordinates require two columns.")
    if dt == "angular" and len(columns) != 1:
        raise ValueError("Angular coordinates require one column.")
    if not columns:
        raise ValueError("At least one coordinate column is required.")

    missing = [c for c in [values_col, index_col, *columns] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in df: {missing}")

    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr)
    counts = np.zeros(nmax, dtype=np.int64)
    if correlation_type in _SYMMETRIC_PEARSON:
        symmetric = _SymmetricPearsonBins(nmax)
    elif correlation_type == "spearman":
        source_parts = [[] for _ in range(nmax)]
        target_parts = [[] for _ in range(nmax)]

    groups = df.groupby(index_col, sort=False, observed=True, dropna=True)
    group_iter = tqdm(groups, total=groups.ngroups, desc="Pooling within-group pairs") if show_progress else groups

    for _, group in group_iter:
        vals = group[values_col].to_numpy(dtype=float)
        coords = group[columns].to_numpy(dtype=float)
        valid_coordinates = np.all(np.isfinite(coords), axis=1)
        vals = vals[valid_coordinates]
        coords = coords[valid_coordinates]
        if vals.size < 2:
            continue
        if dt == "geographic" and (np.any(np.abs(coords[:, 0]) > 90) or np.any(np.abs(coords[:, 1]) > 180)):
            raise ValueError("Geographic coordinates must be (latitude, longitude) in degrees.")

        for i, j, distance in _iter_unique_balltree_pairs(
            coords, dt, max_distance, bin_size,
            balltree_leaf_size=balltree_leaf_size,
            max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        ):
            x, y = vals[i], vals[j]
            finite = np.isfinite(x) & np.isfinite(y)
            if not np.any(finite):
                continue
            x, y = x[finite], y[finite]
            bin_idx = np.minimum(
                np.floor(distance[finite] / bin_size).astype(np.intp), nmax - 1
            )
            counts += np.bincount(bin_idx, minlength=nmax)

            if correlation_type in _SYMMETRIC_PEARSON:
                symmetric.add(bin_idx, x, y)
            elif correlation_type == "spearman":
                for k in np.unique(bin_idx):
                    mask = bin_idx == k
                    source_parts[k].append(x[mask])
                    target_parts[k].append(y[mask])

    if not np.any(counts):
        raise ValueError("No valid within-group spatial pairs were found within max_distance.")

    rho_full = np.full(nmax, np.nan, dtype=np.float64)
    if correlation_type in _SYMMETRIC_PEARSON:
        rho_full = symmetric.correlation(correlation_type)
    elif correlation_type == "spearman":
        for k in np.flatnonzero(counts >= 3):
            x = np.concatenate(source_parts[k])
            y = np.concatenate(target_parts[k])
            rho_full[k] = _symmetric_spearman(x, y)

    fit = _fit_correlation_from_binned_data(
        h_full, counts, rho_full,
        model_type=model_type, weight_fn=weight_fn,
        weight_params=weight_params, xmax_factor=xmax_factor,
        fix_alpha=fix_alpha, plot=False if bootstrap is not None else plot,
        plot_path=plot_path, bin_size=bin_size, max_distance=max_distance,
        correlation_type=correlation_type,
    )
    if bootstrap is None:
        return fit

    h_lag, n_obs, rho, params, r2_wls, r2_ols = fit
    xlag_fit = np.linspace(0.0, float(max_distance), 1000)
    boot = _bootstrap_correfitpool(
        df=df, values_col=values_col, index_col=index_col, coord_cols=columns,
        distance_type=dt, max_distance=max_distance, bin_size=bin_size,
        correlation_type=correlation_type, model_type=model_type, weight_fn=weight_fn,
        weight_params=weight_params, xmax_factor=xmax_factor, fix_alpha=fix_alpha,
        lag_repr=lag_repr, balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors, query_chunk_size=query_chunk_size,
        bootstrap=bootstrap, bootstrap_method=bootstrap_method,
        bootstrap_ci=bootstrap_ci, random_state=random_state,
        xlag_fit=xlag_fit, params=params, h_lag=h_lag, n_obs=n_obs,
    )
    params["bootstrap"] = boot
    if plot:
        _fit_correlation_from_binned_data(
            h_full, counts, rho_full, model_type=model_type,
            weight_fn=weight_fn, weight_params=weight_params,
            xmax_factor=xmax_factor, fix_alpha=fix_alpha, plot=True,
            bin_size=bin_size, max_distance=max_distance,
            correlation_type=correlation_type, plot_path=plot_path,
            bootstrap_payload=boot,
        )
    return h_lag, n_obs, rho, params, r2_wls, r2_ols


# Main Function: correfitmulti

def _bootstrap_correfitpool(
    df, values_col, index_col, coord_cols, distance_type, max_distance, bin_size,
    correlation_type, model_type, weight_fn, weight_params, xmax_factor,
    fix_alpha, lag_repr, balltree_leaf_size, max_neighbors, query_chunk_size,
    bootstrap, bootstrap_method, bootstrap_ci, random_state,
    xlag_fit, params, h_lag, n_obs,
):
    """Resample within-field pairs, within-field sites, or leave one field out.

    The index method is deterministic when all fields are omitted in turn.
    Its replicate envelope is a group sensitivity diagnostic, not a bootstrap CI.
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
    labels = [name for name, _ in groups]
    omitted = None
    if method == "index":
        picks = (np.arange(len(groups)) if n_boot == len(groups)
                 else rng.choice(len(groups), size=n_boot, replace=False))
        omitted = [labels[int(i)] for i in picks]

    nmax = int(np.ceil(max_distance / bin_size))
    h_full = _make_lag_axis(nmax, bin_size, lag_repr=lag_repr)
    counts_full = np.zeros(nmax, dtype=float)
    counts_full[np.searchsorted(h_full, np.asarray(h_lag).ravel())] = np.asarray(n_obs).ravel()
    rho_boot = np.full((n_boot, nmax), np.nan)
    model_boot = np.full((n_boot, xlag_fit.size), np.nan)
    param_keys = [key for key, value in params.items() if np.isscalar(value)]
    param_boot = {key: np.full(n_boot, np.nan) for key in param_keys}
    r2w_boot, r2o_boot = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    failure_messages = {}

    if method == "pair":
        distances, sources, targets = [], [], []
        for _, part in groups:
            coords = part[list(coord_cols)].to_numpy(float)
            vals = part[values_col].to_numpy(float)
            valid = np.isfinite(coords).all(axis=1)
            if valid.sum() < 2:
                continue
            try:
                d, x, y = _build_correlation_pair_arrays(
                    vals[valid], coords[valid], distance_type, max_distance, bin_size,
                    balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
                    query_chunk_size=query_chunk_size,
                )
            except ValueError as exc:
                if "No unique neighbour pairs" in str(exc):
                    continue
                raise
            finite = np.isfinite(x) & np.isfinite(y)
            if np.any(finite):
                distances.append(d[finite])
                sources.append(x[finite])
                targets.append(y[finite])
        if not distances:
            raise ValueError("No pairs are available for pooled pair bootstrap.")
        d_all = np.concatenate(distances)
        x_all = np.concatenate(sources)
        y_all = np.concatenate(targets)
        corr_fn = _auto_correlation_function(correlation_type)

    # Stream pooled Pearson moments once. For leave-one-index-out we subtract
    # each group's moments, avoiding O(n_groups**2) neighbour searches.
    if method == "index" and correlation_type in _SYMMETRIC_PEARSON:
        import copy
        group_moments = []
        for _, part in groups:
            moments = _SymmetricPearsonBins(nmax)
            vals = part[values_col].to_numpy(float)
            coords = part[list(coord_cols)].to_numpy(float)
            good = np.isfinite(coords).all(axis=1)
            if np.count_nonzero(good) >= 2:
                vals, coords = vals[good], coords[good]
                for i, j, dist in _iter_unique_balltree_pairs(
                    coords, distance_type, max_distance, bin_size,
                    balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
                    query_chunk_size=query_chunk_size,
                ):
                    idx = np.minimum(np.floor(dist/bin_size).astype(np.intp), nmax-1)
                    moments.add(idx, vals[i], vals[j])
            group_moments.append(moments)
        prefix = [_SymmetricPearsonBins(nmax)]
        for moments in group_moments:
            prefix.append(copy.deepcopy(prefix[-1]).merge(moments))
        suffix = [_SymmetricPearsonBins(nmax)]
        for moments in reversed(group_moments):
            suffix.append(copy.deepcopy(suffix[-1]).merge(moments))
        suffix.reverse()

    common_kwargs = dict(
        values_col=values_col, index_col=index_col, coord_cols=coord_cols,
        distance_type=distance_type, max_distance=max_distance, bin_size=bin_size,
        correlation_type=correlation_type, model_type=model_type,
        weight_fn=weight_fn, weight_params=weight_params,
        xmax_factor=xmax_factor, fix_alpha=fix_alpha, plot=False,
        show_progress=False, balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors, lag_repr=lag_repr,
        query_chunk_size=query_chunk_size, bootstrap=None,
    )
    model_fn = CORRELATION_MODELS[model_type]
    for k in range(n_boot):
        try:
            if method == "pair":
                draw = rng.integers(d_all.size, size=d_all.size)
                h_b, counts_b, rho_full_b, _, _, _ = _binned_correlogram_from_pairs(
                    d_all[draw], x_all[draw], y_all[draw], bin_size,
                    max_distance, corr_fn, lag_repr=lag_repr,
                )
                rho_boot[k] = rho_full_b.ravel()
                fit = _fit_correlation_from_binned_data(
                    h_b, counts_b, rho_full_b, model_type=model_type,
                    weight_fn=weight_fn, weight_params=weight_params,
                    xmax_factor=xmax_factor, fix_alpha=fix_alpha, plot=False,
                    bin_size=bin_size, max_distance=max_distance,
                    correlation_type=correlation_type,
                )
                _, _, _, pfit, r2w, r2o = fit
            elif method == "index" and correlation_type in _SYMMETRIC_PEARSON:
                omitted_idx = int(picks[k])
                moments = copy.deepcopy(prefix[omitted_idx]).merge(suffix[omitted_idx+1])
                raw = moments.correlation(correlation_type)
                rho_boot[k] = raw
                _, _, _, pfit, r2w, r2o = _fit_correlation_from_binned_data(
                    h_full, moments.n, raw, model_type=model_type, weight_fn=weight_fn,
                    weight_params=weight_params, xmax_factor=xmax_factor, fix_alpha=fix_alpha,
                    plot=False, bin_size=bin_size, max_distance=max_distance,
                    correlation_type=correlation_type,
                )
            else:
                if method == "point":
                    pieces = [part.iloc[rng.integers(len(part), size=len(part))]
                              for _, part in groups]
                    resampled = pd.concat(pieces, ignore_index=True)
                else:
                    resampled = pd.concat([part for name, part in groups
                                           if name != omitted[k]], ignore_index=True)
                hb, _, rb, pfit, r2w, r2o = correfitpool(df=resampled, **common_kwargs)
                rho_boot[k, np.searchsorted(h_full, hb.ravel())] = rb.ravel()
            model_boot[k] = model_fn(xlag_fit, *theta_from_params(pfit, model_type))
            r2w_boot[k], r2o_boot[k] = r2w, r2o
            for key in param_keys:
                param_boot[key][k] = float(pfit[key])
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            failure_messages[k] = str(exc)

    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            r_mean, r_lo, r_hi, nr = _bootstrap_summary(rho_boot, qlo, qhi)
            m_mean, m_lo, m_hi, nm = _bootstrap_summary(model_boot, qlo, qhi)
    if nm == 0:
        warnings.warn("No pooled correlation resampling fits succeeded; inspect failure_messages.", RuntimeWarning)
    return dict(
        n_bootstrap=n_boot, method=method, ci=(qlo, qhi), random_state=random_state,
        resampling="leave_one_index_out" if method == "index" else "bootstrap",
        omitted_indices=omitted, successful_rho_bootstrap=nr,
        successful_model_bootstrap=nm, failure_messages=failure_messages,
        h_lag_full=h_full, n_obs_full=counts_full, rho_samples=rho_boot,
        rho_mean=r_mean, rho_q05=r_lo, rho_q95=r_hi, xlag_fit=xlag_fit.copy(),
        model_samples=model_boot, model_mean=m_mean, model_q05=m_lo,
        model_q95=m_hi, param_samples=param_boot,
        r2_wls_samples=r2w_boot, r2_ols_samples=r2o_boot,
    )

def correfitmulti(
    df,
    values_col,
    index_col,
    coord_cols,
    distance_type,
    max_distance,
    bin_size,
    correlation_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_alpha=True,
    plot_single=False,
    plot_summary=False,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Fit one correlogram for every group in a dataframe.

    Each group is passed to `correfit`, which uses the same chunked BallTree
    unique-pair algorithm as the single-fit workflow. All groups share one
    equal-width lag grid, allowing empirical correlations and pair counts to be
    returned as aligned wide tables.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table containing values, group identifiers, and coordinates.
    values_col : str
        Column containing the values to correlate.
    index_col : str
        Column defining independent groups.
    coord_cols : sequence of str or str
        Coordinate columns interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric passed to `correfit`.
    max_distance : float
        Maximum lag retained within every group.
    bin_size : float
        Equal lag-bin width.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        Bin-level correlation estimator.
    model_type : str
        Correlation model fitted in every group.
    weight_fn : str or None, default None
        Bin weighting scheme.
    weight_params : dict, sequence, or None, default None
        Parameters passed to `compute_distance_weights`.
    xmax_factor : float or None, default 2.0
        Upper range-bound multiplier.
    fix_alpha : bool, default True
        If True, fix ``alpha=1`` in every group.
    plot_single : bool, default False
        If True, display each group fit while processing the groups.
    plot_summary : bool, default False
        If True, display all empirical group correlations together with mean,
        median, and parameter-percentile model curves.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to the common equal-width bins.
    balltree_leaf_size : int, default 40
        BallTree leaf size passed to `correfit`.
    max_neighbors : int or None, default None
        Optional approximate nearest-forward-neighbour cap passed to
        `correfit`. None retains all unique pairs within `max_distance`.
    query_chunk_size : int, default 512
        Number of source observations queried at once within each group. This
        controls temporary neighbour-query memory and does not change pair
        membership when `max_neighbors=None`.

    Returns
    -------
    summary : pandas.DataFrame
        One row per group with sample summaries, fit statistics, and fitted
        model parameters.
    df_n_obs : pandas.DataFrame
        Wide table of pair counts, indexed by the common representative lag.
    df_rho : pandas.DataFrame
        Wide table of empirical correlations, indexed by the common
        representative lag.
    results : dict
        Raw six-element `correfit` result tuple for each group.

    Notes
    -----
    Centered and uncentered Pearson fits inherit the streamed sufficient-
    statistic memory behaviour of `correfit`. Exact Spearman fits retain paired
    values within each group because global within-bin ranking is required.
    """

    required = [values_col, index_col]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in df: {missing}")

    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    if nmax <= 0:
        raise ValueError("max_distance / bin_size must be > 0.")

    full_h = np.round(
        _make_lag_axis(nmax, bin_size, lag_repr=lag_repr), 12
    )
    df_n_obs = pd.DataFrame({"h_lag": full_h})
    df_rho = pd.DataFrame({"h_lag": full_h})

    group_labels = df[index_col].astype(str).str.strip()
    grouped = df.groupby(group_labels, sort=False, observed=False)

    results = {}
    summary_rows = []
    param_keys = None

    iterator = tqdm(
        grouped,
        total=grouped.ngroups,
        desc="Fitting groups",
    )

    dt = str(distance_type).lower().strip()
    if dt == "geographical":
        dt = "geographic"

    for group_id, group_df in iterator:
        values_group = group_df[values_col].to_numpy(dtype=float)
        mean_group = float(np.mean(values_group))
        std_group = float(np.std(values_group, ddof=1))

        if dt == "geographic":
            if not isinstance(coord_cols, (list, tuple)) or len(coord_cols) != 2:
                raise ValueError(
                    "For geographic distance, coord_cols must contain "
                    "[latitude_column, longitude_column]."
                )
            coords_group = group_df[
                [coord_cols[0], coord_cols[1]]
            ].to_numpy(dtype=float)

        elif dt == "cartesian":
            if not isinstance(coord_cols, (list, tuple)) or len(coord_cols) != 2:
                raise ValueError(
                    "For cartesian distance, coord_cols must contain "
                    "[x_column, y_column]."
                )
            coords_group = group_df[
                [coord_cols[0], coord_cols[1]]
            ].to_numpy(dtype=float)

        elif dt == "euclidean":
            coord_names = (
                [coord_cols] if isinstance(coord_cols, str)
                else list(coord_cols)
            )
            if not coord_names:
                raise ValueError(
                    "For euclidean distance, coord_cols must contain at least one column."
                )
            coords_group = group_df[coord_names].to_numpy(dtype=float)

        elif dt == "angular":
            if isinstance(coord_cols, str):
                angle_column = coord_cols
            elif isinstance(coord_cols, (list, tuple)) and len(coord_cols) == 1:
                angle_column = coord_cols[0]
            else:
                raise ValueError(
                    "For angular distance, provide exactly one coordinate column."
                )
            coords_group = group_df[[angle_column]].to_numpy(dtype=float)

        else:
            raise ValueError(
                "distance_type must be 'geographic', 'cartesian', "
                "'euclidean', or 'angular'."
            )

        result = correfit(
            values=values_group,
            coordinates=coords_group,
            distance_type=dt,
            max_distance=max_distance,
            bin_size=bin_size,
            correlation_type=correlation_type,
            model_type=model_type,
            weight_fn=weight_fn,
            weight_params=weight_params,
            xmax_factor=xmax_factor,
            fix_alpha=fix_alpha,
            plot=plot_single,
            lag_repr=lag_repr,
            balltree_leaf_size=balltree_leaf_size,
            max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        )

        h_lag, n_obs, rho, params, r2_wls, r2_ols = result
        results[group_id] = result

        if param_keys is None:
            param_keys = [
                key for key, value in params.items() if np.isscalar(value)
            ]

        h_group = np.round(h_lag.ravel(), 12)
        df_n_obs[group_id] = pd.Series(
            n_obs.ravel(), index=h_group
        ).reindex(full_h).to_numpy()
        df_rho[group_id] = pd.Series(
            rho.ravel(), index=h_group
        ).reindex(full_h).to_numpy()

        summary_rows.append(
            {
                "values_index": group_id,
                "n_samples": int(values_group.size),
                "mean": mean_group,
                "std": std_group,
                "n_bins": int(h_lag.shape[0]),
                "r2_wls": float(r2_wls),
                "r2_ols": float(r2_ols),
                **{
                    key: float(params.get(key, np.nan))
                    for key in (param_keys or [])
                },
            }
        )

    summary = pd.DataFrame(
        summary_rows,
        columns=[
            "values_index",
            "n_samples",
            "mean",
            "std",
            "n_bins",
            "r2_wls",
            "r2_ols",
            *(param_keys or []),
        ],
    )

    if plot_summary and results:
        rho_long = df_rho.melt(
            id_vars="h_lag", var_name="group", value_name="rho"
        )
        count_long = df_n_obs.melt(
            id_vars="h_lag", var_name="group", value_name="n_obs"
        )
        plot_data = rho_long.merge(
            count_long, on=["h_lag", "group"]
        )
        plot_data = plot_data[np.isfinite(plot_data["rho"])]

        fig, ax = plt.subplots(figsize=(12, 7), dpi=200)
        scatter = ax.scatter(
            plot_data["h_lag"].to_numpy(),
            plot_data["rho"].to_numpy(),
            c=plot_data["n_obs"].to_numpy(),
            s=12,
            cmap=plt.get_cmap("coolwarm"),
            norm=mpl.colors.LogNorm(vmin=1),
            alpha=0.8,
            edgecolor="k",
            linewidths=0.1,
            zorder=1,
        )

        x_plot_max = float(
            np.max(full_h) + 0.5 * float(bin_size)
        )
        xlag_fit = np.linspace(0.0, x_plot_max, 1000)
        model_fn = CORRELATION_MODELS[model_type]
        theta_values = np.array(
            [
                theta_from_params(result[3], model_type)
                for result in results.values()
            ],
            dtype=float,
        )

        theta_median = np.nanmedian(theta_values, axis=0)
        theta_mean = np.nanmean(theta_values, axis=0)
        theta_5 = np.nanpercentile(theta_values, 5, axis=0)
        theta_95 = np.nanpercentile(theta_values, 95, axis=0)

        y_median = model_fn(xlag_fit, *theta_median)
        y_mean = model_fn(xlag_fit, *theta_mean)
        y_5 = model_fn(xlag_fit, *theta_5)
        y_95 = model_fn(xlag_fit, *theta_95)

        alpha_mean = float(np.nanmean(summary["alpha"]))
        alpha_median = float(np.nanmedian(summary["alpha"]))
        has_nugget_band = alpha_mean < (1.0 - 1e-12)
        band_mask = xlag_fit > 0.0 if has_nugget_band else slice(None)

        ax.fill_between(
            xlag_fit[band_mask],
            y_5[band_mask],
            y_95[band_mask],
            color="forestgreen",
            alpha=0.15,
            label="5–95% CI fit",
            zorder=0,
        )

        _plot_correlation_model_piecewise(
            ax,
            xlag_fit,
            y_mean,
            {"alpha": alpha_mean},
            color="k",
            lw=1.5,
            ls="-",
            label="mean fit",
            zorder=1000,
        )
        _plot_correlation_model_piecewise(
            ax,
            xlag_fit,
            y_median,
            {"alpha": alpha_median},
            color="k",
            lw=1.5,
            ls="--",
            label="median fit",
            zorder=1000,
        )

        for result in results.values():
            params_group = result[3]
            theta_group = theta_from_params(params_group, model_type)
            y_group = model_fn(xlag_fit, *theta_group)
            _plot_correlation_model_piecewise(
                ax,
                xlag_fit,
                y_group,
                params_group,
                color="k",
                lw=0.2,
                ls="-",
                zorder=2,
                alpha_plot=0.8,
                show_zero_point=False,
            )

        colorbar = plt.colorbar(
            scatter, ax=ax, pad=0.02, fraction=0.04, aspect=40
        )
        colorbar.set_label("Observations per bin, n")
        ax.legend(loc="lower left", frameon=False)
        ax.set_xlabel("lag distance")
        ax.set_ylabel(
            rf"Correlation coefficient, $\rho$ ({correlation_type})"
        )
        ax.set_xlim(0.0, x_plot_max)
        ax.set_ylim(-1.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.3)
        plt.show()
        plt.close(fig)

    return summary, df_n_obs, df_rho, results

# Main function: single cross-correlation fit
def _build_crosscorrelation_pair_arrays(
    values1,
    values2,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Materialize retained unique cross-correlation pair arrays.

    For each retained unique spatial pair ``i < j``, the returned samples are
    ``x = values1[i]`` and ``y = values2[j]``. This preserves the historical
    orientation used by `crosscorrefit` while replacing the full ``n x n``
    distance matrix with a chunked BallTree radius search.

    Parameters
    ----------
    values1, values2 : array_like, shape (n,)
        Two variables observed at the same coordinates.
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric.
    max_distance : float
        Maximum retained lag.
    bin_size : float
        Equal lag-bin width. Candidate search uses
        ``max_distance + 0.5 * bin_size`` and final membership uses
        `max_distance`.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional approximate nearest-forward-neighbour cap.
    query_chunk_size : int, default 512
        Number of source observations queried at once.

    Returns
    -------
    d, x, y : ndarray
        Retained pair distances, `values1` source samples, and `values2` target
        samples.
    """
    values1 = np.asarray(values1, dtype=float).ravel()
    values2 = np.asarray(values2, dtype=float).ravel()
    coords = np.asarray(coordinates, dtype=float)

    if values1.shape != values2.shape:
        raise ValueError("values1 and values2 must have the same shape.")
    if values1.shape[0] != coords.shape[0]:
        raise ValueError(
            "values and coordinates must contain the same number of rows."
        )

    distance_parts = []
    x_parts = []
    y_parts = []

    for i_idx, j_idx, distances in _iter_unique_balltree_pairs(
        coords,
        distance_type,
        max_distance,
        bin_size,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    ):
        distance_parts.append(distances)
        x_parts.append(values1[i_idx])
        y_parts.append(values2[j_idx])

    if not distance_parts:
        raise ValueError(
            "No unique neighbour pairs were found within max_distance."
        )

    return (
        np.concatenate(distance_parts),
        np.concatenate(x_parts),
        np.concatenate(y_parts),
    )

def crosscorrefit(
    values1,
    values2,
    coordinates,
    distance_type,
    max_distance,
    bin_size,
    correlation_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_alpha=True,
    plot=False,
    pair_geometry=None,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Estimate and fit one empirical spatial cross-correlogram.

    For every retained unique spatial pair ``i < j``, the empirical samples are

        x_q = values1[i],
        y_q = values2[j].

    This is the same unique-pair orientation used by the auto-correlogram and by
    the finalized variogram implementation. When `pair_geometry` is None, pairs
    are generated with the chunked BallTree algorithm and aggregated directly
    into lag bins. A supplied geometry dictionary remains supported for
    compatibility and repeated moderate-size fits.

    Parameters
    ----------
    values1, values2 : array_like, shape (n,)
        Two variables observed at the same locations.
    coordinates : array_like
        Coordinates interpreted according to `distance_type`.
    distance_type : {'geographic', 'geographical', 'euclidean',
                     'cartesian', 'angular'}
        Lag metric.
    max_distance : float
        Maximum lag retained in the empirical cross-correlogram.
    bin_size : float
        Equal lag-bin width.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        Correlation estimator applied within each lag bin.
    model_type : str
        Correlation kernel fitted to the empirical ordinates.
    weight_fn : str or None, default None
        Bin-level weighting scheme.
    weight_params : dict, sequence, or None, default None
        Parameters passed to `compute_distance_weights`.
    xmax_factor : float or None, default 2.0
        Upper range-bound multiplier.
    fix_alpha : bool, default True
        If True, fix ``alpha=1``. If False, estimate the positive-lag scale.
    plot : bool, default False
        If True, plot the empirical cross-correlogram and fitted model.
    pair_geometry : dict or None, default None
        Optional geometry returned by `_prepare_crosscorrelation_geometry`.
        Supplying it avoids rebuilding pairs but stores the complete retained
        pair geometry in memory. `multicrosscorrefit` does not use this path.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag attached to each equal-width bin.
    balltree_leaf_size : int, default 40
        BallTree leaf size used when `pair_geometry` is None.
    max_neighbors : int or None, default None
        Optional approximate nearest-forward-neighbour cap. None retains every
        unique pair within `max_distance`.
    query_chunk_size : int, default 512
        Number of source observations queried at once. This changes temporary
        query memory only when `max_neighbors=None`.

    Returns
    -------
    h_lag : ndarray, shape (k, 1)
        Representative lags of bins with defined cross-correlations.
    n_obs : ndarray, shape (k, 1)
        Pairwise-finite pair counts.
    rho : ndarray, shape (k, 1)
        Empirical cross-correlations.
    params : dict
        Fitted correlation-model parameters.
    r2_wls : float
        Weighted coefficient of determination.
    r2_ols : float
        Ordinary coefficient of determination.

    Notes
    -----
    This preserves the existing model parameterization: the same correlation
    kernel family used by `correfit` is fitted independently to the cross
    component, without introducing a separate colocated cross-correlation
    amplitude. Consequently, the fitted curve is constrained to ``rho12(0)=1``
    and should be interpreted as a spatial-shape fit rather than a general
    cross-correlation model.

    Independently fitted auto- and cross-components are not guaranteed to form
    a jointly positive-semidefinite multivariate correlation model.
    """

    values1 = np.asarray(values1, dtype=float).ravel()
    values2 = np.asarray(values2, dtype=float).ravel()
    coords = np.asarray(coordinates, dtype=float)
    correlation_type = str(correlation_type).lower().strip()
    if correlation_type not in _CORRELATION_TYPES:
        raise ValueError("Unknown correlation_type.")

    if values1.shape != values2.shape:
        raise ValueError("values1 and values2 must have the same shape.")
    if values1.shape[0] != coords.shape[0]:
        raise ValueError(
            "values and coordinates must contain the same number of rows."
        )
    if model_type not in CORRELATION_MODELS:
        raise ValueError(f"Invalid model_type: {model_type}")

    if pair_geometry is None:
        values_matrix = np.column_stack([values1, values2])
        h_full, n_matrix, rho_matrix = _stream_correlation_matrix(
            values_matrix,
            coords,
            distance_type,
            max_distance,
            bin_size,
            correlation_type,
            lag_repr=lag_repr,
            balltree_leaf_size=balltree_leaf_size,
            max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
            symmetric_auto=False,
        )
        n_full = n_matrix[:, 0, 1]
        rho_full = rho_matrix[:, 0, 1]

    else:
        expected_h = _make_lag_axis(
            int(np.ceil(float(max_distance) / float(bin_size))),
            bin_size,
            lag_repr=lag_repr,
        )
        geometry_h = np.asarray(
            pair_geometry["h_full"], dtype=float
        ).ravel()
        if (
            geometry_h.shape != expected_h.shape
            or not np.allclose(geometry_h, expected_h)
        ):
            raise ValueError(
                "pair_geometry is inconsistent with max_distance, bin_size, "
                "or lag_repr. Rebuild it using the requested bin grid."
            )

        if correlation_type == "uncentered pearsonr":
            correlation_fn = pearsonr_uncen
        elif correlation_type == "pearsonr":
            correlation_fn = pearsonr_cen
        elif correlation_type == "spearman":
            correlation_fn = spearmanr_bin
        else:
            raise ValueError(
                "correlation_type must be 'pearsonr', "
                "'uncentered pearsonr', or 'spearman'."
            )

        (
            h_full_matrix,
            n_full_matrix,
            rho_full_matrix,
            _,
            _,
            _,
        ) = _binned_correlogram_from_precomputed_pairs(
            values1,
            values2,
            pair_geometry,
            correlation_fn,
        )
        h_full = h_full_matrix.ravel()
        n_full = n_full_matrix.ravel()
        rho_full = rho_full_matrix.ravel()

    return _fit_correlation_from_binned_data(
        h_full,
        n_full,
        rho_full,
        model_type=model_type,
        weight_fn=weight_fn,
        weight_params=weight_params,
        xmax_factor=xmax_factor,
        fix_alpha=fix_alpha,
        plot=plot,
        bin_size=bin_size,
        max_distance=max_distance,
        correlation_type=correlation_type,
        experimental_label="Cross experimental",
        y_label=(
            rf"Cross-correlation, $\rho_{{12}}$ ({correlation_type})"
        ),
    )

# main function: multicross-fit
def multicrosscorrefit(
    df,
    values_cols,
    coord_cols,
    distance_type,
    max_distance,
    bin_size,
    correlation_type,
    model_type,
    weight_fn=None,
    weight_params=None,
    xmax_factor=2.0,
    fix_alpha=True,
    plot_single=False,
    plot_matrix=False,
    lag_repr="center",
    balltree_leaf_size=40,
    max_neighbors=None,
    query_chunk_size=512,
):
    """
    Fit a full auto/cross-correlogram matrix using one neighbour traversal.

    The function constructs the BallTree once and visits each retained unique
    spatial pair once. For a pair ``q = (i, j)`` with ``i < j``, it forms the
    source and target vectors

        X_q = Z[i, :],
        Y_q = Z[j, :].

    Every auto/cross component ``(a, b)`` is then estimated from
    ``X_q[a]`` and ``Y_q[b]`` using only pairs for which both values are finite.
    Component models are fitted independently after the empirical lag-bin
    matrices have been accumulated.

    For centered Pearson correlation, each bin/component stores the exact
    sufficient statistics

        N, sum(X), sum(Y), sum(X^2), sum(Y^2), sum(XY),

    and evaluates the usual centered Pearson coefficient. Uncentered Pearson
    uses ``sum(XY) / sqrt(sum(X^2)sum(Y^2))``. Persistent aggregation memory for
    these estimators scales as ``O(B p^2)`` for ``B`` bins and ``p`` variables,
    rather than with the number of spatial pairs.

    Exact Spearman correlation cannot be recovered from fixed-size sufficient
    statistics because ranks depend on all paired samples in a bin. For
    ``correlation_type='spearman'``, the BallTree query is still chunked, but
    source and target value matrices are retained by bin and ranked afterwards.
    This remains exact but uses ``O(P p)`` memory for ``P`` retained pairs.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table containing all value and coordinate columns.
    values_cols : sequence of str
        Variables included in the auto/cross-correlation matrix.
    coord_cols : sequence of str or str
        Coordinate columns interpreted according to `distance_type`.

        - ``geographic`` or ``geographical``: latitude and longitude in degrees.
        - ``cartesian``: x and y coordinates.
        - ``euclidean``: one or more coordinates in a common linear system.
        - ``angular``: one angle column in degrees.
    distance_type : {'geographic', 'geographical', 'cartesian',
                     'euclidean', 'angular'}
        Lag metric used to identify unique spatial pairs.
    max_distance : float
        Maximum lag retained in every empirical component.
    bin_size : float
        Equal lag-bin width. Candidate neighbour search uses
        ``max_distance + 0.5 * bin_size`` and final pair membership uses
        `max_distance`.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        Bin-level correlation estimator.
    model_type : str
        Correlation kernel fitted independently to every unique matrix component.
    weight_fn : str or None, default None
        Bin weighting rule used in every component fit.
    weight_params : dict, sequence, or None, default None
        Parameters passed to `compute_distance_weights`.
    xmax_factor : float or None, default 2.0
        Upper range-bound multiplier used by each component fit.
    fix_alpha : bool, default True
        If True, constrain ``alpha=1`` in every component. If False, estimate
        the positive-lag scale independently for each component.
    plot_single : bool, default False
        If True, plot every independently fitted component.
    plot_matrix : bool, default False
        If True, plot the fitted lower-triangular matrix after all fits complete.
    lag_repr : {'center', 'edge', 'upper'}, default 'center'
        Representative lag assigned to each equal-width bin.
    balltree_leaf_size : int, default 40
        BallTree leaf size.
    max_neighbors : int or None, default None
        Optional nearest-forward-neighbour cap per source observation. None
        retains every unique pair within `max_distance`. A positive value
        deliberately produces an approximate, potentially row-order-dependent
        empirical matrix.
    query_chunk_size : int, default 512
        Number of source observations submitted to each radius query. For
        Pearson estimators this is the principal peak-memory control; lowering
        it does not change the retained pair set when `max_neighbors=None`.

    Returns
    -------
    summary : pandas.DataFrame
        One row per unique variable component. Rows contain all diagonal
        auto-correlograms in `values_cols` order, followed by the unique
        ``i < j`` cross-correlograms in lexicographic index order.
    results : dict
        Raw six-element fit tuples keyed by ``(var_i, var_j)``. Symmetric keys
        refer to the same fitted result tuple, preserving historical behaviour.
    param_mats : dict[str, pandas.DataFrame]
        Square parameter matrices indexed by `values_cols`.
    r2_mats : dict[str, pandas.DataFrame]
        Weighted and ordinary coefficient-of-determination matrices.

    Notes
    -----
    The empirical ordered component ``(a, b)`` uses variable ``a`` at the
    smaller row index and variable ``b`` at the larger row index. Only unique
    ``i <= j`` variable components are fitted, and the fitted result is mirrored
    into both matrix orientations. Therefore, cross-component estimates depend
    on the ordering of both dataframe rows and `values_cols`; the implementation
    does not average the two endpoint orientations.

    Independent component fitting does not impose a joint positive-semidefinite
    multivariate correlation model; this function preserves the established
    pairwise fitting design and changes only pair construction and aggregation.
    """

    values_cols = list(values_cols)
    if not values_cols:
        raise ValueError("values_cols must contain at least one column name.")

    missing_values = [
        column for column in values_cols if column not in df.columns
    ]
    if missing_values:
        raise ValueError(f"Missing value columns in df: {missing_values}")
    if model_type not in CORRELATION_MODELS:
        raise ValueError(f"Invalid model_type: {model_type}")

    dt = str(distance_type).lower().strip()
    if dt == "geographical":
        dt = "geographic"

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
        coord_names = (
            [coord_cols] if isinstance(coord_cols, str)
            else list(coord_cols)
        )
        if not coord_names:
            raise ValueError(
                "For euclidean distance, coord_cols must contain at least one column."
            )
        coords = df[coord_names].to_numpy(dtype=float)

    elif dt == "angular":
        if isinstance(coord_cols, str):
            angle_column = coord_cols
        elif isinstance(coord_cols, (list, tuple)) and len(coord_cols) == 1:
            angle_column = coord_cols[0]
        else:
            raise ValueError(
                "For angular distance, provide exactly one column in coord_cols."
            )
        coords = df[[angle_column]].to_numpy(dtype=float)

    else:
        raise ValueError(
            "distance_type must be 'geographic', 'cartesian', "
            "'euclidean', or 'angular'."
        )

    if str(correlation_type).lower().strip() not in _CORRELATION_TYPES:
        raise ValueError("Unknown correlation_type.")
    values = df[values_cols].to_numpy(dtype=float)
    h_full, count_matrices, rho_matrices = _stream_correlation_matrix(
        values,
        coords,
        dt,
        max_distance,
        bin_size,
        correlation_type,
        lag_repr=lag_repr,
        balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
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

            result = _fit_correlation_from_binned_data(
                h_full,
                count_matrices[:, i, j],
                rho_matrices[:, i, j],
                model_type=model_type,
                weight_fn=weight_fn,
                weight_params=weight_params,
                xmax_factor=xmax_factor,
                fix_alpha=fix_alpha,
                plot=plot_single,
                bin_size=bin_size,
                max_distance=max_distance,
                correlation_type=correlation_type,
                experimental_label=(
                    "Cross experimental" if is_cross else "Experimental"
                ),
                y_label=(
                    rf"Cross-correlation, $\rho_{{12}}$ ({correlation_type})"
                    if is_cross
                    else rf"Correlation coefficient, $\rho$ ({correlation_type})"
                ),
            )

            results[(var_i, var_j)] = result
            results[(var_j, var_i)] = result

            h_lag, n_obs, rho, params, r2_wls, r2_ols = result
            if param_keys is None:
                param_keys = [
                    key for key, value in params.items() if np.isscalar(value)
                ]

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
                        for key in (param_keys or [])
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

    component_order = [
        (variable, variable) for variable in values_cols
    ] + [
        (values_cols[i], values_cols[j])
        for i in range(n_variables)
        for j in range(i + 1, n_variables)
    ]
    component_rank = {
        pair: rank for rank, pair in enumerate(component_order)
    }
    summary["_component_rank"] = [
        component_rank[(var_i, var_j)]
        for var_i, var_j in zip(summary["var_i"], summary["var_j"])
    ]
    summary = (
        summary.sort_values("_component_rank")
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
        nmax = int(np.ceil(float(max_distance) / float(bin_size)))
        x_plot_max = float(
            np.max(_make_lag_axis(nmax, bin_size, lag_repr=lag_repr))
            + 0.5 * float(bin_size)
        )
        xfit = np.linspace(0.0, x_plot_max, 600)
        model_fn = CORRELATION_MODELS[model_type]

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

                result = results[(var_i, var_j)]
                h_lag, _, rho, params, _, _ = result
                theta = theta_from_params(params, model_type)
                fitted = model_fn(xfit, *theta)

                ax.plot(
                    h_lag.ravel(),
                    rho.ravel(),
                    "o",
                    ms=2.5,
                    markeredgecolor="black",
                )
                _plot_correlation_model_piecewise(
                    ax,
                    xfit,
                    fitted,
                    params,
                    color="k",
                    lw=0.8,
                    ls="-",
                    zorder=2,
                    show_zero_point=True,
                )

                ax.set_title(
                    f"{var_i} × {var_j}" if i != j else var_i,
                    fontsize=8,
                )
                ax.set_xlim(0.0, x_plot_max)
                ax.set_ylim(-1.0, 1.0)
                ax.grid(True, linestyle="--", alpha=0.2)

                if i == n_variables - 1:
                    ax.set_xlabel("lag", fontsize=8)
                if j == 0:
                    ax.set_ylabel(r"$\rho$", fontsize=8)

        plt.tight_layout()
        plt.show()
        plt.close(fig)

    return summary, results, param_mats, r2_mats


# Directional correlograms keep a symmetric public entry point beside correfit.
def correfitdirect(
    df=None, values_col=None, index_col=None, coord_cols=None,
    distance_type="cartesian", max_distance=None, bin_size=None,
    correlation_type="pearsonr", model_type="exponential",
    weight_fn=None, weight_params=None, xmax_factor=2.0, fix_alpha=True,
    azimuth=0.0, tolerance=22.5, bandwidth=None, dip=0.0,
    mode="index", plot=False, plot_path=None, show_progress=False,
    balltree_leaf_size=40, max_neighbors=None,
    lag_repr="center", query_chunk_size=64, on_error="raise",
    values=None, coordinates=None, vertical_scale=1.0,
    dip_tolerance=None, horizontal_bandwidth=None, vertical_bandwidth=None,
):
    """Fit 2D/3D directional correlograms using correfit's estimators.

    The ``index`` and ``pool`` modes never create cross-field pairs. Pearson
    and uncentred Pearson use exact streamed pair moments; pooled Spearman
    retains all within-bin values for exact global ranking. Both Pearson estimators use common endpoint moments for undirected axes.
    ``fix_alpha=False``
    fits a positive-lag correlation scale; the same-observation correlation
    remains one. ``xmax_factor=None`` leaves the upper range bound open.

    ``azimuth`` is clockwise from north; in 3D, ``dip`` and depth are positive
    downward. The experimental statistics are separate direction-wise fits,
    not a jointly valid anisotropic covariance model. The output is
    ``summary, n_obs, rho, results``. Directional bootstrapping is deliberately
    not included. See ``aniso_utils.correfitdirect`` for full parameter
    definitions and special cases.
    """
    if __package__:
        from .aniso_utils import correfitdirect as _directional
    else:
        from aniso_utils import correfitdirect as _directional
    return _directional(
        df=df, values_col=values_col, index_col=index_col, coord_cols=coord_cols,
        distance_type=distance_type, max_distance=max_distance, bin_size=bin_size,
        correlation_type=correlation_type, model_type=model_type, weight_fn=weight_fn,
        weight_params=weight_params, xmax_factor=xmax_factor,
        fix_alpha=fix_alpha, azimuth=azimuth, tolerance=tolerance,
        bandwidth=bandwidth, dip=dip, mode=mode, plot=plot, plot_path=plot_path,
        show_progress=show_progress, balltree_leaf_size=balltree_leaf_size,
        max_neighbors=max_neighbors, lag_repr=lag_repr,
        query_chunk_size=query_chunk_size, on_error=on_error,
        values=values, coordinates=coordinates, vertical_scale=vertical_scale,
        dip_tolerance=dip_tolerance, horizontal_bandwidth=horizontal_bandwidth,
        vertical_bandwidth=vertical_bandwidth,
    )


def symmetric_cross_covariance(coordinates, values_primary, values_secondary, *,
                               max_distance, bin_size, center_primary=None,
                               center_secondary=None, min_pairs=1):
    """Row-order invariant even cross-covariance on identical spatial supports.

    At each positive-lag site pair i<j, use BOTH endpoint assignments:
    0.5*((z1[i]-m1)*(z2[j]-m2)+(z2[i]-m2)*(z1[j]-m1)).
    This is a centered second moment, not a Pearson correlation estimator.
    It applies to stationary symmetric/even cross-covariances. Directionally
    asymmetric cross-covariance models require signed lags instead.

    Inputs are projected Cartesian 2D/3D coordinates with one value from each
    variable at each identical station/site. Valid complete-case pairs only.
    The return is a long-form DataFrame including counts and physical lag bins.
    Existing ``crosscorrefit`` behaviour is preserved for legacy analyses.
    """
    from scipy.spatial import cKDTree
    import pandas as pd
    x=np.asarray(coordinates,float)
    a=np.asarray(values_primary,float).ravel()
    b=np.asarray(values_secondary,float).ravel()
    if x.ndim!=2 or x.shape[1] not in (2,3) or len(x)!=len(a) or len(a)!=len(b):
        raise ValueError('Use same-support 2D/3D values and projected coordinates.')
    if not np.isfinite(x).all() or max_distance<=0 or bin_size<=0:
        raise ValueError('Invalid coordinates or lag configuration.')
    valid=np.isfinite(a)&np.isfinite(b)
    x,a,b=x[valid],a[valid],b[valid]
    if len(x)<2:raise ValueError('Need two complete colocated observations.')
    m1=float(np.mean(a) if center_primary is None else center_primary)
    m2=float(np.mean(b) if center_secondary is None else center_secondary)
    edges=cKDTree(x).query_pairs(max_distance,output_type='ndarray')
    nbin=int(np.ceil(max_distance/bin_size))
    if not len(edges):
        raise ValueError('No pair separations within maximum distance.')
    i,j=edges.T
    d=np.linalg.norm(x[i]-x[j],axis=1)
    good=(d>0)&(d<=max_distance)
    i,j,d=i[good],j[good],d[good]
    index=np.minimum(np.floor(d/bin_size).astype(int),nbin-1)
    moments=.5*((a[i]-m1)*(b[j]-m2)+(b[i]-m2)*(a[j]-m1))
    cnt=np.bincount(index,minlength=nbin)
    sums=np.bincount(index,weights=moments,minlength=nbin)
    h=(np.arange(nbin)+.5)*bin_size
    keep=cnt>=min_pairs
    return pd.DataFrame({'h_lag':h[keep], 'n_pairs':cnt[keep],
                         'cross_covariance':sums[keep]/cnt[keep]})


# -----------------------------------------------------------------------------
# Indicator correlograms (E2): keep the established correlation fit and plots
# -----------------------------------------------------------------------------
def indicator_correfit(values, coordinates, *, category=None, threshold=None,
                      threshold_operator='le', weights=None, **corr_kwargs):
    """Estimate a binary indicator correlogram with the existing ``correfit``.

    Specify exactly one category or threshold (``<=`` or ``>``). The symmetric endpoint
    Pearson estimator, covariance models, two-panel figure and six-value
    return structure are preserved. The binary proportion and natural sill
    ``p*(1-p)`` are attached to ``params['indicator']``.

    The reported lagwise *Pearson* statistic uses pair-specific sample moments
    and need not equal ``1 - gamma(h)/[p*(1-p)]`` computed from Matheron's
    experimental indicator variogram. These differ in finite samples.
    Uncentred and rank-based estimators are not used in this indicator helper.
    Gaussian ML/REML/composite are deliberately excluded: Bernoulli indicators
    require a binary-response likelihood, not an ordinary Gaussian likelihood.
    """
    if (category is None) == (threshold is None):
        raise ValueError('Provide exactly one of category or threshold.')
    from .variofit import indicator_transform
    request = ({'categories': [category]} if category is not None
               else {'thresholds': [threshold], 'threshold_operator': threshold_operator})
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[0] != len(values):
        raise ValueError('Coordinate and indicator lengths must match.')
    coord_good = np.isfinite(coords).all(axis=1)
    values_valid = np.asarray(values)[coord_good]
    weights_valid = None if weights is None else np.asarray(weights)[coord_good]
    indicators, metadata = indicator_transform(values_valid, weights=weights_valid, **request)
    info = metadata.iloc[0].to_dict()
    if info['sill'] <= 0:
        raise ValueError('Cannot estimate a correlogram for a constant indicator.')
    y = indicators.iloc[:, 0].to_numpy(float)
    coords = coords[coord_good]
    good = np.isfinite(y)
    options = dict(corr_kwargs)
    if options.get('fit_method') not in (None, 'ols', 'wls'):
        raise ValueError('Gaussian likelihood is not an exact indicator likelihood.')
    if options.get('correlation_type', 'pearsonr') not in ('pearsonr',):
        raise ValueError('Indicator correlograms use centred Pearson correlation.')
    options.setdefault('correlation_type', 'pearsonr')
    options.setdefault('model_type', 'exponential')
    options.setdefault('weight_fn', None)
    options.setdefault('weight_params', None)
    result = list(correfit(y[good], coords[good], **options))
    result[3]['indicator'] = info
    return tuple(result)
