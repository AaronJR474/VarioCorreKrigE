"""Unconditional finite-dimensional Gaussian simulation.

A specified mean and a valid covariance define the distribution. Kriging mean
constraints are not unconditional probability models: unknown drift coefficients
must be specified (or assigned a proper distribution) before simulation.
"""
from __future__ import annotations

import numpy as np
from .krig_utils import (build_covariance_nn_nt, _gaussian_error_covariance,
                         _observation_error_variances)


def _psd_factor(cov, *, name="covariance", reference_scale=0.):
    """Factor a symmetric PSD matrix; never silently repair indefinite models."""
    A = np.asarray(cov, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not A.size or not np.isfinite(A).all():
        raise ValueError(f"{name} must be a nonempty finite square matrix.")
    scale = max(np.max(np.abs(A)), reference_scale, np.finfo(float).tiny)
    if not np.allclose(A, A.T, rtol=1e-12, atol=1e-12*scale):
        raise ValueError(f"{name} must be symmetric.")
    A = (A + A.T)*0.5
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(A)
        if w[0] < -1e-9*scale:
            raise np.linalg.LinAlgError(f"{name} is not positive semidefinite (min eigenvalue {w[0]:g}).")
        return V * np.sqrt(np.maximum(w, 0.0))[None, :]


def _as_offset(mean, count, *, name):
    x = np.asarray(mean, dtype=float)
    if x.ndim == 0:
        x = np.full(count, float(x))
    if x.shape != (count,) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite and scalar or shape ({count},).")
    return x.copy()


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _draw_gaussian_batch(factor, rng, size):
    # Realization-major RNG order makes batching independent of stream layout.
    return rng.standard_normal((size, factor.shape[1])) @ factor.T


class GaussianSampler:
    """Reusable dense Gaussian factorization; ``sample`` returns (R, n).

    Factorization is float64. ``dtype`` controls output storage only.
    A proper Gaussian random drift can be represented by adding F V F.T to
    the covariance and F beta_mean to the mean before constructing the sampler.
    """
    def __init__(self, covariance, mean=0.0):
        self.factor = _psd_factor(covariance)
        self.mean = _as_offset(mean, self.factor.shape[0], name="mean")

    def sample(self, n_realizations=1, *, batch_size=256, random_state=None,
               dtype=np.float64):
        R = _positive_int(n_realizations, "n_realizations")
        B = _positive_int(batch_size, "batch_size")
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError("dtype must be float32 or float64.")
        rng = np.random.default_rng(random_state)
        out = np.empty((R, self.mean.size), dtype=dtype)
        for i in range(0, R, B):
            out[i:i+B] = self.mean + _draw_gaussian_batch(self.factor, rng, min(B, R-i))
        return out


def field_covariance(coordinates, *, model_family="variogram", model_type="exponential",
                     params=None, theta=None, sigma2=None, distance_type="euclidean",
                     projection="WGS84", target_type="new", future_error_var=None):
    """Full scalar field covariance using the existing kriging model conventions."""
    X = np.asarray(coordinates, float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all():
        raise ValueError("coordinates must be a nonempty finite (n,d) array.")
    if target_type not in ('new', 'smooth', 'future'):
        raise ValueError("Unconditional target_type must be 'new', 'smooth' or 'future'.")
    if future_error_var is not None and target_type != 'future':
        raise ValueError("future_error_var requires target_type='future'.")
    common = dict(model_family=model_family, model_type=model_type, params=params,
                  theta=theta, sigma2=sigma2, distance_type=distance_type,
                  projection=projection, jitter=0.)
    K, cross, total = build_covariance_nn_nt(X, X[:1], **common)
    if target_type == 'smooth':
        nugget = total - cross[0, 0]
        if nugget < -1e-10*max(abs(total), np.finfo(float).tiny):
            raise ValueError("Negative process nugget.")
        K.flat[::len(X)+1] -= max(0., nugget)
    if target_type == 'future':
        K.flat[::len(X)+1] += _observation_error_variances(future_error_var, len(X), name='future_error_var')
    return K


def rmvns(coordinates=None, *, model_family="variogram", model_type="exponential",
          params=None, theta=None, sigma2=None, distance_type="euclidean",
          projection="WGS84", covariance=None, correlation=None, std=None,
          mean=0.0, target_type="new", future_error_var=None,
          drift_design=None, coefficient_mean=None, coefficient_covariance=None,
          n_realizations=1, batch_size=256, random_state=None, dtype=np.float64,
          return_cov=False, gaussian_transform=None):
    """Generate unconditional Gaussian fields, with no kriging assumptions.

    Supply coordinates and a VarioCorreKrigE model, or an explicit covariance
    or correlation matrix. ``std`` is allowed only with a correlation model
    or matrix and specifies TOTAL marginal SD (or structured SD if smooth
    predictions are requested from an explicit smooth correlation matrix).
    For built-in correlation models, the supplied SD scales the full model
    before removing the nugget for smooth targets. ``sigma2`` and ``std`` are
    mutually exclusive. Explicit matrices already define the process; use
    target_type='new' and add any measurement error to the matrix explicitly.
    A proper random Gaussian drift is optional: beta ~ N(coefficient_mean,V),
    independent of the residual field; specified coefficients correspond to V=0.

    Returns a dict with realizations (R,n), mean and variance (n,), and optional
    covariance (n,n). Transform, if supplied, must already be fitted; the
    covariance and returned Gaussian statistics remain on the Gaussian scale.
    Dense reference implementation: O(n**2) covariance memory, O(n**3) factor.
    """
    if covariance is not None and correlation is not None:
        raise ValueError("Supply covariance or correlation, not both.")
    explicit = covariance is not None or correlation is not None
    if explicit:
        if params is not None or theta is not None or sigma2 is not None or target_type != 'new' or future_error_var is not None:
            raise ValueError("Explicit matrices already specify the process; do not supply model or target options.")
        C = np.array(covariance if covariance is not None else correlation, dtype=float, copy=True)
        if C.ndim != 2 or C.shape[0] != C.shape[1] or not C.size:
            raise ValueError("Explicit matrix must be nonempty and square.")
        if coordinates is not None and len(coordinates) != len(C):
            raise ValueError("coordinates and explicit matrix size differ.")
        if covariance is not None and std is not None:
            raise ValueError("std is only meaningful for correlation input.")
        if correlation is not None:
            if not np.allclose(np.diag(C), 1.) or np.any(np.abs(C)>1.+1e-12):
                raise ValueError("Correlation requires unit diagonal and coefficients in [-1,1].")
            _psd_factor(C, name='correlation')
            s = _as_offset(1. if std is None else std, len(C), name='std')
            if np.any(s<0): raise ValueError('std must be nonnegative.')
            C *= s[:,None]*s[None,:]
    else:
        if coordinates is None:
            raise ValueError("Supply coordinates or an explicit matrix.")
        if std is not None and (model_family != 'correlation' or sigma2 is not None):
            raise ValueError("std requires a correlation model and no sigma2.")
        C = field_covariance(coordinates, model_family=model_family, model_type=model_type,
                             params=params, theta=theta, sigma2=1. if std is not None else sigma2,
                             distance_type=distance_type, projection=projection,
                             target_type='new' if target_type=='future' else target_type)
        if std is not None:
            s = _as_offset(std, len(C), name='std')
            if np.any(s<0): raise ValueError('std must be nonnegative.')
            _psd_factor(C, name='field correlation covariance')
            C *= s[:,None]*s[None,:]
        if target_type=='future':
            C.flat[::len(C)+1] += _observation_error_variances(future_error_var, len(C), name='future_error_var')
        elif future_error_var is not None:
            raise ValueError("future_error_var requires target_type='future'.")
    mu = _as_offset(mean, len(C), name='mean')
    if drift_design is not None:
        F = np.asarray(drift_design, float)
        if F.ndim != 2 or F.shape[0]!=len(C) or not F.shape[1] or not np.isfinite(F).all():
            raise ValueError('drift_design must be finite (n,p).')
        if coefficient_mean is None:
            raise ValueError('Specify coefficient_mean for a known or proper random drift.')
        mu += F @ _as_offset(coefficient_mean, F.shape[1], name='coefficient_mean')
        if coefficient_covariance is not None:
            V = np.asarray(coefficient_covariance,float)
            if V.shape != (F.shape[1],)*2: raise ValueError('Invalid coefficient covariance shape.')
            _psd_factor(V, name='coefficient covariance')
            _psd_factor(C, name='residual covariance')
            C += F @ V @ F.T
    elif coefficient_mean is not None or coefficient_covariance is not None:
        raise ValueError('Coefficient parameters require drift_design.')
    sampler = GaussianSampler(C, mu)
    draws = sampler.sample(n_realizations, batch_size=batch_size, random_state=random_state, dtype=dtype)
    result = dict(realizations=draws, mean=mu, variance=np.diag(C).copy())
    if return_cov: result['covariance'] = C
    if gaussian_transform is not None:
        result['original_realizations'] = gaussian_transform.inverse_transform(draws)
    return result


def rmvns_lmc(fields, structures, *, means=0.0, distance_type='euclidean',
              projection='WGS84', target_type='new', n_realizations=1,
              batch_size=256, random_state=None, dtype=np.float64, return_cov=False,
              max_observations=2000):
    """Simulate a joint LMC on possibly unequal supports, in variable-major order.

    ``fields`` is a sequence of coordinate arrays (or dictionaries with coords).
    ``means`` is a scalar or a sequence of scalar/array means, one per variable.
    Supports fitted multivariate projected LMC structures and the bivariate
    structure specifications used by cckrig/markov_lmc_structures. Explicit
    cross-nuggets share collocated cross-variable support, as in the LMC builder.
    Smooth targets exclude explicit nuggets; legacy scalar component nuggets
    require an explicit nugget structure for smooth simulation.
    Returns the rmvns dict plus ``field_slices`` identifying each variable.
    """
    fs = [dict(coords=np.asarray(f['coords'] if isinstance(f,dict) else f,float)) for f in fields]
    structures = list(structures)
    if len(fs)<2 or not structures or any(not len(f['coords']) for f in fs):
        raise ValueError('At least two nonempty fields and one LMC structure required.')
    n = sum(len(f['coords']) for f in fs)
    if n>max_observations: raise ValueError('Dense LMC exceeds max_observations.')
    if target_type not in ('new','smooth'): raise ValueError('LMC target_type must be new or smooth.')
    if any(np.shape(s['B'])!=(len(fs),len(fs)) for s in structures):
        raise ValueError('LMC B dimensions must match number of fields.')
    use = [s for s in structures if target_type=='new' or s['model_type']!='nugget']
    if not use:
        C = np.zeros((n,n))
    elif all('model_family' not in s for s in structures):
        if distance_type not in ('euclidean','cartesian'):
            raise ValueError('Fitted multivariate LMC requires projected Cartesian coordinates.')
        from .lmcfit import lmc_observation_covariance
        C = lmc_observation_covariance(fs,use,include_observation_error=False,max_observations=max_observations)
    elif len(fs)==2 and all('model_family' in s for s in structures):
        from .cckrig import _assemble_lmc_sck_conditioning_matrix
        if target_type=='smooth':
            # Only explicit pure nuggets have a well-defined removable contribution
            # in this legacy builder. Verify remaining scalar shapes have no nugget.
            for s in use:
                p = s.get('params') or {}
                if p.get('b',0.) != 0 or (s['model_family']=='correlation' and p.get('alpha',1.)!=1.) or s.get('theta') is not None:
                    raise ValueError('For smooth legacy LMC use explicit nugget structures and nugget-free params.')
        C,_ = _assemble_lmc_sck_conditioning_matrix(fs[0]['coords'],fs[1]['coords'],structures=use,
                                                  distance_type=distance_type,projection=projection,jitter=0.)
    else:
        raise ValueError('Use a consistent fitted LMC or bivariate cckrig structure specification.')
    ms = [means]*len(fs) if np.isscalar(means) else list(means)
    if len(ms)!=len(fs): raise ValueError('Provide one mean per field.')
    mu = np.concatenate([_as_offset(m,len(f['coords']),name='field mean') for f,m in zip(fs,ms)])
    ans = rmvns(covariance=C,mean=mu,n_realizations=n_realizations,batch_size=batch_size,
                random_state=random_state,dtype=dtype,return_cov=return_cov)
    ends=np.cumsum([0]+[len(f['coords']) for f in fs])
    ans['field_slices']=[slice(a,b) for a,b in zip(ends[:-1],ends[1:])]
    return ans
