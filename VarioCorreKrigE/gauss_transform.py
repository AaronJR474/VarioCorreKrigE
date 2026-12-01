"""Empirical Gaussian (normal-score) transforms for geostatistical workflows.

The fitted mapping is independent of kriging, simulation and covariance models.
The user must apply the same mapping when fitting Gaussian-scale covariance
models and when conditioning/simulating on that scale.

References
----------
Deutsch & Journel (1998), GSLIB, Chapter on transformation.
Geostatistics Lessons, "Normal Score Transformation".
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


class NormalScoreTransform:
    """Reusable, monotone empirical normal-score transform.

    Parameters
    ----------
    tail : {'clip', 'linear', 'power'}, default 'clip'
        Inverse transformation beyond fitted scores: use observed extremes
        ('clip') or linearly extrapolate using the two outermost knots
        ('linear'). ``power`` uses bounded power-law extrapolation in CDF
        probability between specified physical ``lower_bound`` / ``upper_bound``
        and the extreme observations; it is a model assumption, not a statistical
        inference of the true tail distribution.
    lower_bound, upper_bound : float or None
        Required for tail='power'; must lie strictly outside fitted extrema.
    tail_power : float, default 1.0
        Positive power exponent for the bounded tail probability ratio.
    eps : float, default 1e-10
        Restrict fitted empirical probabilities to [eps, 1-eps].

    Notes
    -----
    Ties receive one weighted midpoint probability. ``sample_weight`` may
    contain declustering weights. Observations with zero weight do not affect
    the transform. The empirical distribution, not spatial covariance, is
    represented by this class. A normal-score marginal transformation does
    *not* by itself guarantee multivariate joint Gaussianity.
    """
    def __init__(self, *, tail="clip", eps=1e-10,
                 lower_bound=None, upper_bound=None, tail_power=1.0):
        if tail not in ("clip", "linear", "power"):
            raise ValueError("tail must be 'clip', 'linear' or 'power'.")
        if not (0 < float(eps) < 0.5):
            raise ValueError("eps must be in (0, 0.5).")
        if not np.isfinite(tail_power) or tail_power<=0:
            raise ValueError("tail_power must be finite and positive.")
        if tail=='power' and (lower_bound is None or upper_bound is None or
                not np.isfinite(lower_bound) or not np.isfinite(upper_bound)):
            raise ValueError("Power tails require finite lower_bound and upper_bound.")
        self.tail = tail
        self.eps = float(eps)
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.tail_power = float(tail_power)
        self.values_ = None
        self.scores_ = None
        self.probabilities_ = None

    def fit(self, values, *, sample_weight=None):
        """Fit weighted empirical plotting positions; return self."""
        x = np.asarray(values, dtype=float).ravel()
        if not x.size or not np.all(np.isfinite(x)):
            raise ValueError("values must be a nonempty finite one-dimensional array.")
        w = (np.ones(x.size, dtype=float) if sample_weight is None
             else np.asarray(sample_weight, dtype=float).ravel())
        if w.shape != x.shape or np.any(w < 0) or not np.all(np.isfinite(w)) or not np.any(w > 0):
            raise ValueError("sample_weight must be a nonnegative finite array with positive sum.")
        x, w = x[w > 0], w[w > 0]
        perm = np.argsort(x, kind="mergesort")
        x, w = x[perm], w[perm]
        unique, start = np.unique(x, return_index=True)
        weights = np.add.reduceat(w, start)
        positions = (np.cumsum(weights) - weights / 2.0) / weights.sum()
        positions = np.clip(positions, self.eps, 1 - self.eps)
        if self.tail == 'power' and not (self.lower_bound < unique[0] <= unique[-1] < self.upper_bound):
            raise ValueError("Power-tail bounds must strictly contain the observed range.")
        self.values_ = unique
        self.probabilities_ = positions
        self.scores_ = norm.ppf(positions)
        return self

    @staticmethod
    def _interp(values, knots_x, knots_y, tail):
        arr = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Transformation input must be finite.")
        out = np.interp(arr.ravel(), knots_x, knots_y)
        if tail == "linear" and len(knots_x) > 1:
            slo = (knots_y[1] - knots_y[0]) / (knots_x[1] - knots_x[0])
            shi = (knots_y[-1] - knots_y[-2]) / (knots_x[-1] - knots_x[-2])
            lo, hi = arr.ravel() < knots_x[0], arr.ravel() > knots_x[-1]
            out[lo] = knots_y[0] + slo * (arr.ravel()[lo] - knots_x[0])
            out[hi] = knots_y[-1] + shi * (arr.ravel()[hi] - knots_x[-1])
        return out.reshape(arr.shape)

    def transform(self, values):
        """Map values to Gaussian scores, preserving input shape."""
        if self.values_ is None:
            raise RuntimeError("Call fit() before transform().")
        if len(self.values_) == 1:
            return np.zeros_like(np.asarray(values, float))
        out=self._interp(values, self.values_, self.scores_, 'clip' if self.tail=='power' else self.tail)
        if self.tail == 'power' and len(self.values_)>1:
            raw=np.asarray(values,float)
            lo, hi=raw<self.values_[0],raw>self.values_[-1]
            if np.any(lo):
                f=np.clip((raw[lo]-self.lower_bound)/(self.values_[0]-self.lower_bound),0.,1.)
                out[lo]=norm.ppf(np.clip(self.probabilities_[0]*f**self.tail_power,self.eps,1-self.eps))
            if np.any(hi):
                f=np.clip((self.upper_bound-raw[hi])/(self.upper_bound-self.values_[-1]),0.,1.)
                out[hi]=norm.ppf(np.clip(1-(1-self.probabilities_[-1])*f**self.tail_power,self.eps,1-self.eps))
        return out

    def inverse_transform(self, scores):
        """Map Gaussian scores back to original units, preserving shape."""
        if self.values_ is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        if len(self.values_) == 1:
            return np.full_like(np.asarray(scores, float), self.values_[0])
        out=self._interp(scores, self.scores_, self.values_, 'clip' if self.tail=='power' else self.tail)
        if self.tail=='power' and len(self.values_)>1:
            z=np.asarray(scores,float)
            lo,hi=z<self.scores_[0],z>self.scores_[-1]
            if np.any(lo):
                r=np.clip(norm.cdf(z[lo])/self.probabilities_[0],0.,1.)
                out[lo]=self.lower_bound+(self.values_[0]-self.lower_bound)*r**(1/self.tail_power)
            if np.any(hi):
                r=np.clip(norm.sf(z[hi])/(1-self.probabilities_[-1]),0.,1.)
                out[hi]=self.upper_bound-(self.upper_bound-self.values_[-1])*r**(1/self.tail_power)
        return out

    def fit_transform(self, values, *, sample_weight=None):
        """Fit the weighted empirical CDF and return normal scores."""
        return self.fit(values, sample_weight=sample_weight).transform(values)

    def to_dict(self):
        """Serialize an editable fitted mapping to a plain dictionary."""
        if self.values_ is None:
            raise RuntimeError("No fitted transformation to serialize.")
        return dict(values=self.values_.tolist(), scores=self.scores_.tolist(),
                    probabilities=self.probabilities_.tolist(), tail=self.tail,
                    eps=self.eps,lower_bound=self.lower_bound,
                    upper_bound=self.upper_bound,tail_power=self.tail_power)

    @classmethod
    def from_dict(cls, mapping):
        """Reconstruct a transformation without refitting the distribution."""
        obj = cls(tail=mapping['tail'], eps=mapping['eps'],
                  lower_bound=mapping.get('lower_bound'),upper_bound=mapping.get('upper_bound'),
                  tail_power=mapping.get('tail_power',1.0))
        obj.values_ = np.asarray(mapping['values'], float)
        obj.scores_ = np.asarray(mapping['scores'], float)
        obj.probabilities_ = np.asarray(mapping['probabilities'], float)
        if not (obj.values_.ndim == 1 and np.all(np.diff(obj.values_) > 0)
                and len(obj.values_) == len(obj.scores_)
                and np.all(np.diff(obj.scores_) > 0)):
            if len(obj.values_) != 1:
                raise ValueError("Invalid or nonmonotone saved transformation.")
        return obj


def normal_score_transform(values, *, sample_weight=None, tail="clip", return_transform=False):
    """Convenience normal-score transform returning scores and inverse function.

    Set ``return_transform=True`` to obtain the fitted :class:`NormalScoreTransform`
    instead of the inverse bound method, for reuse and diagnostics.
    """
    tr = NormalScoreTransform(tail=tail).fit(values, sample_weight=sample_weight)
    return tr.transform(values), tr if return_transform else tr.inverse_transform


def original_scale_moments(gaussian_mean, gaussian_variance, transform, *, n_nodes=48):
    """Compute marginal original-scale means/variances by Gauss-Hermite quadrature.

    Parameters
    ----------
    gaussian_mean, gaussian_variance : array_like
        Marginal conditional normal mean and nonnegative variance.
    transform : fitted NormalScoreTransform
        Reusable inverse normal-score transformation.
    n_nodes : int, default 48
        Gaussian quadrature order. Tail extrapolation affects these moments.

    Returns
    -------
    original_mean, original_var : ndarray
        ``E[T^{-1}(Z)]`` and its variance, not merely inverse-transformed means.
    """
    from numpy.polynomial.hermite import hermgauss
    mu, var = np.broadcast_arrays(np.asarray(gaussian_mean, float),
                                  np.asarray(gaussian_variance, float))
    if np.any(var < -1e-12) or not np.all(np.isfinite(var)):
        raise ValueError("gaussian_variance must be finite and nonnegative.")
    x,w = hermgauss(n_nodes)
    z = mu[...,None] + np.sqrt(2*np.maximum(var,0))[...,None]*x
    y = transform.inverse_transform(z)
    m = np.sum(y*w, axis=-1)/np.sqrt(np.pi)
    v = np.maximum(np.sum(y*y*w,axis=-1)/np.sqrt(np.pi)-m*m,0.)
    return m,v


def legacy_normal_score_transform(values, *, method="hazen", eps=1e-6, nquantiles=None):
    """Compatibility mapping for historical SK-SGS and OK-SGS results.

    The legacy methods are consolidated here solely to avoid silently changing
    existing SGS numerical output. The new NormalScoreTransform class should
    be preferred for analyses requiring weighted mapping, stable tied values,
    saved state and explicit tail treatment.
    """
    x=np.asarray(values,float).ravel()
    if len(x)==0:
        raise ValueError("values must be nonempty.")
    if method=="hazen":
        xs=np.sort(x)
        scores=norm.ppf(np.clip((np.arange(len(xs))+.5)/len(xs),eps,1-eps))
        return np.interp(x,xs,scores), lambda z: np.interp(z,scores,xs)
    if method=="quantile":
        nquantiles = min(1000,len(x)) if nquantiles is None else nquantiles
        q=np.linspace(0.,1.,nquantiles)
        xs=np.quantile(x,q)
        scores=norm.ppf(np.clip(q,1e-6,1-1e-6))
        return np.interp(x,xs,scores), lambda z: np.interp(z,scores,xs)
    raise ValueError("method must be 'hazen' or 'quantile'.")
