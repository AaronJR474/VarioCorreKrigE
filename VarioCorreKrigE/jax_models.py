"""JAX covariance kernels and optional NumPyro Bayesian model fitting.

The covariance kernels can be evaluated with JAX alone. Bayesian fitting
requires the bayesmcmc extra, including the legacy ArviZ InferenceData API.
"""
from typing import Optional
import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.special import logsumexp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def _require_numpyro():
    try:
        import numpyro
        import numpyro.distributions as dist
    except ImportError as exc:
        raise ImportError("Bayesian fitting requires VarioCorreKrigE[bayesmcmc].") from exc
    return numpyro, dist


def _require_arviz():
    try:
        import arviz as az
    except ImportError as exc:
        raise ImportError("Bayesian diagnostics require VarioCorreKrigE[bayesmcmc].") from exc
    if int(az.__version__.split(".")[0]) >= 1 or not all(
        hasattr(az, name) for name in ("from_numpyro", "loo", "compare")
    ):
        raise ImportError("Bayesian diagnostics require ArviZ < 1.0 (InferenceData API).")
    return az


def _geodesic_numpy(X_src, X_dst, *, ellps="WGS84", return_az=False, chunk_cols=None):
    """
    Geodesic pairwise distances between two sets of [lat, lon] points in degrees.

    Parameters
    ----------
    X_src : ndarray, shape (n, 2)
        Source coordinates with columns [lat, lon] in degrees.
    X_dst : ndarray, shape (m, 2)
        Destination coordinates with columns [lat, lon] in degrees.
    ellps : str, default "WGS84"
        Ellipsoid name passed to pyproj.Geod.
    return_az : bool, default False
        If True, also return forward and back azimuth arrays.
    chunk_cols : int or None, default None
        Number of destination columns processed per chunk.

    Returns
    -------
    D_km : ndarray, shape (n, m)
        Pairwise geodesic distances in kilometres.
    az : tuple[ndarray, ndarray] or None
        Forward and back azimuth arrays if requested.
    """
    X_src = np.asarray(X_src, dtype=float)
    X_dst = np.asarray(X_dst, dtype=float)

    if X_src.ndim != 2 or X_src.shape[1] != 2:
        raise ValueError("X_src must have shape (n, 2) with columns [lat, lon].")
    if X_dst.ndim != 2 or X_dst.shape[1] != 2:
        raise ValueError("X_dst must have shape (m, 2) with columns [lat, lon].")

    n = X_src.shape[0]
    m = X_dst.shape[0]

    lat1 = X_src[:, 0]
    lon1 = X_src[:, 1]
    lat2 = X_dst[:, 0]
    lon2 = X_dst[:, 1]

    geod = Geod(ellps=ellps)

    if chunk_cols is None or chunk_cols <= 0:
        chunk_cols = max(1, m)

    D_m = np.empty((n, m), dtype=float)
    if return_az:
        fwd = np.empty((n, m), dtype=float)
        back = np.empty((n, m), dtype=float)

    for j0 in range(0, m, chunk_cols):
        j1 = min(m, j0 + chunk_cols)
        k = j1 - j0

        lon1M = np.broadcast_to(lon1[:, None], (n, k))
        lat1M = np.broadcast_to(lat1[:, None], (n, k))
        lon2M = np.broadcast_to(lon2[None, j0:j1], (n, k))
        lat2M = np.broadcast_to(lat2[None, j0:j1], (n, k))

        fwd_az, back_az, dist_m = geod.inv(lon1M, lat1M, lon2M, lat2M)
        D_m[:, j0:j1] = dist_m

        if return_az:
            fwd[:, j0:j1] = fwd_az
            back[:, j0:j1] = back_az

    D_km = D_m / 1000.0
    if return_az:
        return D_km, (fwd, back)
    return D_km, None


def geodesic_pairwise(X_src, X_dst, *, ellps="WGS84", return_az=False, chunk_cols=None):
    """Host-computed ellipsoidal distance (km), optionally forward/back azimuths."""
    D, az = _geodesic_numpy(X_src, X_dst, ellps=ellps, return_az=return_az, chunk_cols=chunk_cols)
    return jnp.asarray(D), None if az is None else tuple(jnp.asarray(a) for a in az)

def pairwise_distances(
    coords: jnp.ndarray,
    *,
    distance_type: str = "cartesian",
    projection: str = "WGS84",
    chunk_cols: Optional[int] = None,
) -> jnp.ndarray:
    """
    Build the pairwise distance matrix D_nn for a single coordinate set.

    Parameters
    ----------
    coords : (n, d) array_like
        Observation locations.
        - 'geographic': columns [lat, lon] in degrees
        - 'euclidean'/'cartesian': linear coordinates
        - 'angular': 1D angles in degrees, shape (n,) or (n,1)
    distance_type : {'geographic', 'euclidean', 'cartesian', 'angular'}
        Distance metric.
    projection : str, default 'WGS84'
        Ellipsoid name used when `distance_type='geographic'`.
    chunk_cols : int or None, default None
        Only used by the geographic path.

    Returns
    -------
    D_nn : jax.Array, shape (n, n)
        Pairwise distances.
        - geographic: kilometres
        - euclidean/cartesian: same units as input
        - angular: degrees
    """
    dt = str(distance_type).lower().strip()
    X = jnp.asarray(coords, dtype=float)

    if dt == "geographic":
        if X.ndim != 2 or X.shape[1] != 2 or not X.shape[0]:
            raise ValueError("Geographic coordinates must have shape (n, 2), n > 0.")
        # Geod is a host-side ellipsoidal calculation. Coordinates are fixed
        # data in covariance inference; no derivatives with respect to them
        # are supported. Preserve the exact metric under JIT rather than
        # replacing it by a spherical approximation.
        def _host_distance(x):
            return _geodesic_numpy(x, x, ellps=projection,
                                   chunk_cols=chunk_cols)[0].astype(x.dtype, copy=False)
        if isinstance(X, jax.core.Tracer):
            return jax.pure_callback(_host_distance,
                jax.ShapeDtypeStruct((X.shape[0], X.shape[0]), X.dtype),
                jax.lax.stop_gradient(X), vmap_method="sequential")
        return jnp.asarray(_host_distance(np.asarray(X)), dtype=X.dtype)

    elif dt == "euclidean":
        diff = X[:, None, :] - X[None, :, :]
        return jnp.linalg.norm(diff, axis=-1)

    elif dt == "cartesian":
        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("For distance_type='cartesian', coords must have shape (n, 2).")
        dx = X[:, None, 0] - X[None, :, 0]
        dy = X[:, None, 1] - X[None, :, 1]
        return jnp.hypot(dx, dy)

    elif dt == "angular":
        if X.ndim == 2 and X.shape[1] != 1:
            raise ValueError("For distance_type='angular', coords must be 1D or shape (n, 1).")
        if X.ndim not in (1, 2):
            raise ValueError("Angular coordinates must be 1D or shape (n, 1).")
        theta_deg = X.ravel()
        theta_deg = jnp.mod(theta_deg, 360.0)
        delta = jnp.abs(theta_deg[:, None] - theta_deg[None, :])
        return jnp.minimum(delta, 360.0 - delta)

    else:
        raise ValueError("distance_type must be 'geographic', 'euclidean', 'cartesian', or 'angular'.")



# correlation models
# Model Exponential
def rhoExp(X, r, distance_type, projection="WGS84", chunk_cols=None, nugget=1e-6):
    distE = pairwise_distances(
        X,
        distance_type=distance_type,
        projection=projection,
        chunk_cols=chunk_cols,
    )
    K = jnp.exp(-3.0 * distE / r)
    K = K.at[jnp.diag_indices(K.shape[0])].add(nugget)
    return K

def rhoPxp(X, r, beta, distance_type, projection="WGS84", chunk_cols=None, nugget=1e-6):
    distE = pairwise_distances(
        X,
        distance_type=distance_type,
        projection=projection,
        chunk_cols=chunk_cols,
    )
    positive = distE > 0
    scaled = jnp.where(positive, distE / r, 1.0)
    K = jnp.exp(-3.0 * jnp.where(positive, scaled ** beta, 0.0))
    K = K.at[jnp.diag_indices(K.shape[0])].add(nugget)
    return K

def modelPXP(train_data, prior=None, distance_type="euclidean",
             projection="WGS84", chunk_cols=None, nugget=1e-6, name="PXP"):
    """
    Powered-exponential model preserving the old modelE prior structure.

    This model intentionally does not use the generic `_build_model_spec(...)`
    helper because the exponent is parameterized through an auxiliary variable:

        LE ~ InverseGamma(...)
        gamma2 ~ Beta(...)
        beta = 2 * gamma2
        r = LE * 3**(1 / beta)

    This keeps the current powered-exponential kernel exactly consistent with
    the old rhoE/modelE formulation.
    """
    numpyro, dist = _require_numpyro()
    data = _normalize_train_data(train_data)
    prior_dict = {} if prior is None else dict(prior)

    def _model(X, idx, z):
        LE = numpyro.sample(
            "LE",
            _make_prior_distribution(
                prior_dict.get("LE"),
                dist.InverseGamma(concentration=2.0, rate=30.0),
            ),
        )

        gamma2 = numpyro.sample(
            "gamma2",
            _make_prior_distribution(
                prior_dict.get("gamma2"),
                dist.Beta(2.0, 2.0),
            ),
        )

        beta = numpyro.deterministic("beta", 2.0 * gamma2)
        r = numpyro.deterministic("r", LE * jnp.power(3.0, 1.0 / beta))

        _event_mvnormal_model(
            X,
            idx,
            z,
            lambda Xi: rhoPxp(
                Xi,
                r,
                beta,
                distance_type=distance_type,
                projection=projection,
                chunk_cols=chunk_cols,
                nugget=nugget,
            ),
        )

    return {
        "name": str(name),
        "model_fn": _model,
        "train_data": data,
        "prior": prior_dict,
    }


def rhoSph(X, r, distance_type, projection="WGS84", chunk_cols=None, nugget=1e-6):
    distE = pairwise_distances(
        X,
        distance_type=distance_type,
        projection=projection,
        chunk_cols=chunk_cols,
    )
    x = distE / r
    K = jnp.where(distE <= r, 1.0 - (1.5 * x - 0.5 * x**3), 0.0)
    K = K.at[jnp.diag_indices(K.shape[0])].add(nugget)
    return K


def rhoGau(X, r, distance_type, projection="WGS84", chunk_cols=None, nugget=1e-6):
    distE = pairwise_distances(
        X,
        distance_type=distance_type,
        projection=projection,
        chunk_cols=chunk_cols,
    )
    K = jnp.exp(-4.0 * (distE / r) ** 2)
    K = K.at[jnp.diag_indices(K.shape[0])].add(nugget)
    return K


def rhoCub(X, r, distance_type, projection="WGS84", chunk_cols=None, nugget=1e-6):
    distE = pairwise_distances(
        X,
        distance_type=distance_type,
        projection=projection,
        chunk_cols=chunk_cols,
    )
    x = distE / r
    poly = (
        7.0 * x**2
        - (35.0 / 4.0) * x**3
        + (7.0 / 2.0) * x**5
        - (3.0 / 4.0) * x**7
    )
    K = jnp.where(distE <= r, 1.0 - poly, 0.0)
    K = K.at[jnp.diag_indices(K.shape[0])].add(nugget)
    return K

# Numpyro models
# ---------------------------------------------------------------------
# Model-spec helpers
# ---------------------------------------------------------------------
def _normalize_train_data(train_data):
    """
    Normalize train_data into event-block form.

    Accepted inputs
    ---------------
    Single sample:
        train_data = {"X": ndarray(n, d), "idx": None or scalar, "z": ndarray(n,)}

    Multiple samples/events:
        train_data = {"X": [ndarray(n_i, d), ...],
                      "idx": [id_1, id_2, ...] or None,
                      "z": [ndarray(n_i,), ...]}
    """
    if not isinstance(train_data, dict):
        raise TypeError("train_data must be a dictionary.")

    if "X" not in train_data or "z" not in train_data:
        raise ValueError("train_data must contain keys 'X' and 'z'.")

    X = train_data["X"]
    z = train_data["z"]
    idx = train_data.get("idx", None)

    is_multi_X = isinstance(X, (list, tuple))
    is_multi_z = isinstance(z, (list, tuple))

    if is_multi_X != is_multi_z:
        raise ValueError(
            "train_data['X'] and train_data['z'] must either both be single arrays "
            "or both be lists/tuples of arrays."
        )

    if is_multi_X:
        X_list = [jnp.asarray(xi, dtype=float) for xi in X]
        z_list = [jnp.asarray(zi, dtype=float).ravel() for zi in z]

        if len(X_list) != len(z_list):
            raise ValueError("train_data['X'] and train_data['z'] must have the same number of blocks.")

        for i, (Xi, zi) in enumerate(zip(X_list, z_list)):
            if Xi.ndim != 2:
                raise ValueError(f"X[{i}] must be a 2D array.")
            if zi.ndim != 1:
                raise ValueError(f"z[{i}] must be a 1D array.")
            if Xi.shape[0] != zi.shape[0]:
                raise ValueError(f"X[{i}] and z[{i}] must have matching first dimension.")

        if idx is None:
            idx_list = [f"sample_{i}" for i in range(len(X_list))]
        else:
            idx_list = list(idx)
            if len(idx_list) != len(X_list):
                raise ValueError("train_data['idx'] must have the same number of entries as train_data['X'].")

    else:
        Xi = jnp.asarray(X, dtype=float)
        zi = jnp.asarray(z, dtype=float).ravel()

        if Xi.ndim != 2:
            raise ValueError("For a single sample, train_data['X'] must be a 2D array.")
        if zi.ndim != 1:
            raise ValueError("For a single sample, train_data['z'] must be a 1D array.")
        if Xi.shape[0] != zi.shape[0]:
            raise ValueError("For a single sample, X and z must have matching first dimension.")

        X_list = [Xi]
        z_list = [zi]

        if idx is None:
            idx_list = ["sample_0"]
        elif isinstance(idx, (list, tuple, np.ndarray, pd.Index)):
            if len(idx) != 1:
                raise ValueError("For a single sample, idx must be None, a scalar, or a length-1 sequence.")
            idx_list = [list(idx)[0]]
        else:
            idx_list = [idx]

    idx_list = [str(v) for v in idx_list]
    if not idx_list or len(set(idx_list)) != len(idx_list):
        raise ValueError("Provide at least one block and unique block IDs.")
    if any(not len(xi) or not np.isfinite(np.asarray(xi)).all() or
           not np.isfinite(np.asarray(zi)).all() for xi, zi in zip(X_list, z_list)):
        raise ValueError("Training blocks must be nonempty and finite.")

    return {"X": X_list, "idx": idx_list, "z": z_list}


def _coerce_prior_dict(prior, param_names):
    """
    Normalize user prior input.

    Examples
    --------
    Single-parameter model:
        prior={"concentration": 2.0, "rate": 30.0}

    Multi-parameter model examples:

        For simple models such as EXP / GAU / SPH / CUB:
        prior={
            "r": {"concentration": 2.0, "rate": 30.0}
        }

        For PXP using the old modelE prior structure:
        prior={
            "LE": {"concentration": 2.0, "rate": 30.0},
            "gamma2": {"alpha": 2.0, "beta": 2.0}
        }
    """
    numpyro, dist = _require_numpyro()
    if prior is None:
        return {p: None for p in param_names}

    if isinstance(prior, dist.Distribution):
        if len(param_names) != 1:
            raise ValueError("For multi-parameter models, prior must be a dict keyed by parameter name.")
        return {param_names[0]: prior}

    if not isinstance(prior, dict):
        raise TypeError("prior must be None, a numpyro Distribution, or a dict.")

    # keyed form
    if any(p in prior for p in param_names):
        return {p: prior.get(p, None) for p in param_names}

    # shorthand form: apply to the first parameter
    out = {p: None for p in param_names}
    out[param_names[0]] = prior
    return out


def _make_prior_distribution(prior_cfg, default_dist):
    """
    Build a numpyro prior distribution from a user config dictionary.

    Supported forms
    ---------------
    Inverse-gamma:
        {"concentration": a, "rate": b}
        {"distribution": "inversegamma", "concentration": a, "rate": b}

    Uniform:
        {"low": a, "high": b}
        {"distribution": "uniform", "low": a, "high": b}

    Beta:
        {"alpha": a, "beta": b}
        {"concentration1": a, "concentration0": b}
        {"distribution": "beta", "alpha": a, "beta": b}
    """
    numpyro, dist = _require_numpyro()
    if prior_cfg is None:
        return default_dist

    if isinstance(prior_cfg, dist.Distribution):
        return prior_cfg

    if not isinstance(prior_cfg, dict):
        raise TypeError("Prior configuration must be a dict or a numpyro Distribution.")

    kind = str(
        prior_cfg.get("distribution", prior_cfg.get("dist", ""))
    ).lower().replace("_", "").replace("-", "")

    keys = set(prior_cfg.keys())

    # infer distribution family from keys when not explicitly given
    if kind == "":
        if {"concentration", "rate"}.issubset(keys):
            kind = "inversegamma"
        elif {"low", "high"}.issubset(keys):
            kind = "uniform"
        elif {"alpha", "beta"}.issubset(keys):
            kind = "beta"
        elif {"concentration1", "concentration0"}.issubset(keys):
            kind = "beta"

    if kind == "inversegamma":
        if {"concentration", "rate"}.issubset(keys):
            return dist.InverseGamma(
                concentration=float(prior_cfg["concentration"]),
                rate=float(prior_cfg["rate"]),
            )
        raise ValueError(
            "InverseGamma prior requires keys {'concentration', 'rate'}."
        )

    if kind == "uniform":
        if {"low", "high"}.issubset(keys):
            return dist.Uniform(
                low=float(prior_cfg["low"]),
                high=float(prior_cfg["high"]),
            )
        raise ValueError(
            "Uniform prior requires keys {'low', 'high'}."
        )

    if kind == "beta":
        if {"alpha", "beta"}.issubset(keys):
            return dist.Beta(
                concentration1=float(prior_cfg["alpha"]),
                concentration0=float(prior_cfg["beta"]),
            )
        if {"concentration1", "concentration0"}.issubset(keys):
            return dist.Beta(
                concentration1=float(prior_cfg["concentration1"]),
                concentration0=float(prior_cfg["concentration0"]),
            )
        raise ValueError(
            "Beta prior requires either {'alpha', 'beta'} or "
            "{'concentration1', 'concentration0'}."
        )

    raise ValueError(
        "Unsupported prior configuration. Use either a numpyro Distribution, "
        "an inverse-gamma dict {'concentration', 'rate'}, "
        "a uniform dict {'low', 'high'}, or a beta dict."
    )

def _event_mvnormal_model(X, idx, z, kernel_fn):
    """
    Event/sample-wise multivariate normal likelihood.
    """
    numpyro, dist = _require_numpyro()
    for Xi, zi, sid in zip(X, z, idx):
        Xi = jnp.asarray(Xi, dtype=float)
        zi = jnp.asarray(zi, dtype=float).ravel()

        K = kernel_fn(Xi)
        numpyro.sample(
            f"z_{sid}",
            dist.MultivariateNormal(
                loc=jnp.zeros(zi.shape[0], dtype=zi.dtype),
                covariance_matrix=K,
            ),
            obs=zi,
        )


def _default_prior_for_param(param_name):
    """
    Default prior used only by the simple generic model constructors.

    In the current file, EXP / SPH / GAU / CUB use this helper.
    PXP does not use this helper; it preserves an old modelE-style
    prior structure:
        LE ~ InverseGamma(2, 30)
        gamma2 ~ Beta(2, 2)
        beta = 2 * gamma2
    """
    numpyro, dist = _require_numpyro()
    if param_name == "r":
        return dist.InverseGamma(concentration=2.0, rate=30.0)
    elif param_name == "beta":
        raise ValueError(
            "No generic default prior is defined for 'beta'. "
            "Use modelPXP(...), which preserves the old modelE prior structure."
        )
    else:
        raise ValueError(f"No default prior is defined for parameter '{param_name}'.")


def _build_model_spec(
    *,
    name,
    train_data,
    param_names,
    kernel_builder,
    prior=None,
):
    """
    Internal helper returning a configured model spec for simple models.

    Parameters
    ----------
    name : str
        User-facing model name.
    train_data : dict
        Training data passed through `_normalize_train_data`.
    param_names : sequence of str
        Names of stochastic model parameters to sample.
    kernel_builder : callable
        Function with signature `kernel_builder(Xi, params) -> covariance_matrix`.
    prior : dict, numpyro distribution, or None, default None
        User-supplied prior specification.
    """
    numpyro, dist = _require_numpyro()
    data = _normalize_train_data(train_data)
    param_names = tuple(param_names)
    prior_dict = _coerce_prior_dict(prior, param_names)

    def _model(X, idx, z):
        params = {}

        for pname in param_names:
            params[pname] = numpyro.sample(
                pname,
                _make_prior_distribution(
                    prior_dict.get(pname),
                    _default_prior_for_param(pname),
                ),
            )

        _event_mvnormal_model(
            X,
            idx,
            z,
            lambda Xi: kernel_builder(Xi, params),
        )

    return {
        "name": str(name),
        "model_fn": _model,
        "train_data": data,
        "prior": prior_dict,
    }


# ---------------------------------------------------------------------
# Public model constructors
# ---------------------------------------------------------------------
def modelEXP(train_data, prior=None, distance_type="euclidean",
             projection="WGS84", chunk_cols=None, nugget=1e-6, name="EXP"):
    return _build_model_spec(
        name=name,
        train_data=train_data,
        param_names=("r",),
        prior=prior,
        kernel_builder=lambda Xi, p: rhoExp(
            Xi,
            p["r"],
            distance_type=distance_type,
            projection=projection,
            chunk_cols=chunk_cols,
            nugget=nugget,
        ),
    )

def modelSPH(train_data, prior=None, distance_type="euclidean",
             projection="WGS84", chunk_cols=None, nugget=1e-6, name="SPH"):
    return _build_model_spec(
        name=name,
        train_data=train_data,
        param_names=("r",),
        prior=prior,
        kernel_builder=lambda Xi, p: rhoSph(
            Xi,
            p["r"],
            distance_type=distance_type,
            projection=projection,
            chunk_cols=chunk_cols,
            nugget=nugget,
        ),
    )


def modelGAU(train_data, prior=None, distance_type="euclidean",
             projection="WGS84", chunk_cols=None, nugget=1e-6, name="GAU"):
    return _build_model_spec(
        name=name,
        train_data=train_data,
        param_names=("r",),
        prior=prior,
        kernel_builder=lambda Xi, p: rhoGau(
            Xi,
            p["r"],
            distance_type=distance_type,
            projection=projection,
            chunk_cols=chunk_cols,
            nugget=nugget,
        ),
    )


def modelCUB(train_data, prior=None, distance_type="euclidean",
             projection="WGS84", chunk_cols=None, nugget=1e-6, name="CUB"):
    return _build_model_spec(
        name=name,
        train_data=train_data,
        param_names=("r",),
        prior=prior,
        kernel_builder=lambda Xi, p: rhoCub(
            Xi,
            p["r"],
            distance_type=distance_type,
            projection=projection,
            chunk_cols=chunk_cols,
            nugget=nugget,
        ),
    )


# PSIS-LOO-CV
def _blockwise_loglik_dataframe(loglik_dict):
    """
    Convert numpyro.infer.log_likelihood output to the same blockwise structure
    used in the original implementation:

        rows    = posterior draws
        columns = events / blocks

    This routine is intentionally strict: it expects one scalar joint
    log-likelihood per block/event and per posterior draw.
    """
    cols = {}

    for name, arr in loglik_dict.items():
        arr = np.asarray(arr)

        if arr.ndim == 1:
            cols[str(name)] = arr
        elif arr.ndim == 2 and arr.shape[1] == 1:
            cols[str(name)] = arr[:, 0]
        else:
            raise ValueError(
                f"log_likelihood for '{name}' has shape {arr.shape}. "
                "Expected one scalar joint log-likelihood per block/event "
                "and posterior draw, exactly as in the original code."
            )

    return pd.DataFrame(cols)


def _pooled_lppd(loglik_dict):
    """
    Exact pooled LPPD using the same algorithm as the original code.
    """
    ll_df = _blockwise_loglik_dataframe(loglik_dict)
    loglik_tot = ll_df.to_numpy().sum(axis=1)
    return float(logsumexp(loglik_tot) - np.log(ll_df.shape[0]))


def _blockwise_loo_idata(loglik_dict, chain_samples):
    """
    Build an ArviZ object for block/event-wise LOO.
    Returns None when there is only one block/event.
    """
    ll_df = _blockwise_loglik_dataframe(loglik_dict)

    if ll_df.shape[1] < 2:
        return None

    az = _require_arviz()
    posterior = {name: np.asarray(values) for name, values in chain_samples.items()}
    n_chain, n_draw = next(iter(posterior.values())).shape[:2]
    ll = ll_df.to_numpy().reshape(n_chain, n_draw, ll_df.shape[1])
    return az.from_dict(posterior=posterior, log_likelihood={"log_lik": ll},
                        coords={"block": ll_df.columns.tolist()}, dims={"log_lik": ["block"]})


# main function for numpyro Bayesian MCMC estimation
def _samples_to_dataframe(samples):
    out = {}
    for name, arr in samples.items():
        arr = np.asarray(arr)
        if arr.ndim == 1:
            out[name] = arr
        else:
            flat = arr.reshape(arr.shape[0], -1)
            for j in range(flat.shape[1]):
                out[f"{name}[{j}]"] = flat[:, j]
    return pd.DataFrame(out)


def _flatten_z_blocks(z):
    """
    Flatten one or more response blocks into a single 1D numpy array.
    """
    if isinstance(z, (list, tuple)):
        return np.hstack([np.asarray(zi, dtype=float).ravel() for zi in z])
    return np.asarray(z, dtype=float).ravel()


def run_model(
    models,
    test_data=None,
    n_warmup=1000,
    n_samples=1000,
    n_chains=4,
    target_accept_prob=0.80,
    seeds=None,
    chain_method=None,
):
    """
    Run one configured model spec or a list of configured model specs.

    Parameters
    ----------
    models : dict or list[dict]
        Output of modelEXP(...), modelGAU(...), etc., or a list of such outputs.
    test_data : dict or None, default None
        Optional evaluation dataset. If provided, it is normalized in the same way
        as the training data and used for joint LPPD evaluation for every model.
        Blockwise PSIS-LOO always uses training blocks, not test_data.
    n_warmup : int, default 1000
        Number of warmup draws.
    n_samples : int, default 1000
        Number of posterior samples per chain.
    n_chains : int, default 4
        Number of MCMC chains.
    target_accept_prob : float, default 0.80
        NUTS target acceptance probability.
    seeds : sequence[int] or None, default None
        Optional RNG seeds, one per model.

    Returns
    -------
    results : dict
        Dictionary containing posterior samples, parameter tables, ArviZ objects,
        LPPD summary, and LOO-based ranking.
    """

    numpyro, _ = _require_numpyro()
    az = _require_arviz()
    from numpyro.infer import MCMC, NUTS, Predictive, log_likelihood
    numpyro.enable_validation(True)
    numpyro.set_host_device_count(n_chains)

    if isinstance(models, dict):
        model_specs = [models]
    elif isinstance(models, (list, tuple)):
        model_specs = list(models)
    else:
        raise TypeError("models must be a model spec dict or a list of model spec dicts.")

    if len(model_specs) == 0:
        raise ValueError("At least one model spec must be provided.")

    model_names_seen = [str(spec.get("name", "")) for spec in model_specs]
    if len(set(model_names_seen)) != len(model_names_seen):
        raise ValueError("All model spec names must be unique.")

    if seeds is None:
        seeds = np.random.default_rng(31).integers(0, 1_000_000, size=len(model_specs))

    if len(seeds) < len(model_specs):
        raise ValueError("Not enough seeds were provided for the number of models.")

    posterior_samples = {}
    parameter_samples = {}
    predictions = {}
    pooled_idatas = {}
    loo_objects = {}
    lppd_rows = []

    eval_data_global = None if test_data is None else _normalize_train_data(test_data)

    for spec, seed in zip(model_specs, seeds):
        if "name" not in spec or "model_fn" not in spec or "train_data" not in spec:
            raise ValueError("Each model spec must contain 'name', 'model_fn', and 'train_data'.")

        model_name = str(spec["name"])
        model_fn = spec["model_fn"]
        train_data = _normalize_train_data(spec["train_data"])
        eval_data = eval_data_global if eval_data_global is not None else train_data

        if chain_method is None:
            effective_chain_method = (
                "parallel" if jax.local_device_count() >= n_chains else "sequential"
            )
        else:
            effective_chain_method = str(chain_method).lower().strip()
            if effective_chain_method not in {"parallel", "sequential", "vectorized"}:
                raise ValueError("chain_method must be one of {'parallel', 'sequential', 'vectorized'}.")

        mcmc = MCMC(
            NUTS(model_fn, target_accept_prob=target_accept_prob),
            num_warmup=n_warmup,
            num_samples=n_samples,
            num_chains=n_chains,
            chain_method=effective_chain_method,
        )

        mcmc.run(jax.random.PRNGKey(int(seed)), **train_data)

        samples = mcmc.get_samples()
        posterior_samples[model_name] = samples
        parameter_samples[model_name] = _samples_to_dataframe(samples)

        # Replicated observations, not the observed values copied into each draw.
        predictive = Predictive(numpyro.handlers.uncondition(model_fn),
                                posterior_samples=mcmc.get_samples(group_by_chain=True),
                                batch_ndims=2)
        post_pred_samples = predictive(
            jax.random.PRNGKey(int(seed) + 1),
            **train_data,
        )

        idata = az.from_numpyro(
            mcmc,
            posterior_predictive=post_pred_samples,
            log_likelihood=True,
        )
        predictions[model_name] = idata

        # Use the same blockwise log-likelihood object as the original code
        ll_dict = log_likelihood(model_fn, samples, **eval_data)
        lppd_val = _pooled_lppd(ll_dict)

        # PSIS-LOO must use the data that conditioned the posterior. Holdout
        # likelihoods are appropriate for LPPD, not for importance-weighted LOO.
        train_ll = ll_dict if eval_data is train_data else log_likelihood(model_fn, samples, **train_data)
        loo_idata = _blockwise_loo_idata(train_ll, mcmc.get_samples(group_by_chain=True))
        if loo_idata is None:
            loo_objects[model_name] = None
        else:
            pooled_idatas[model_name] = loo_idata
            loo_objects[model_name] = az.loo(loo_idata, var_name="log_lik", pointwise=True)

        ztot = _flatten_z_blocks(eval_data["z"])
        baseline_lppd = float(
            -0.5 * (
                len(ztot) * np.log(2.0 * np.pi)
                + np.sum(np.asarray(ztot, dtype=float) ** 2)
            )
        )

        lppd_rows.append(
            {
                "model": model_name,
                "LPPD": lppd_val,
                "baseline_LPPD": baseline_lppd,
                "rel_diff": (1.0 - lppd_val / baseline_lppd) * 100.0,
            }
        )

    if len(pooled_idatas) > 1:
        # Comparing different sets of held-out training blocks is meaningless.
        block_ids = [tuple(idata.log_likelihood.coords["block"].values) for idata in pooled_idatas.values()]
        if any(ids != block_ids[0] for ids in block_ids[1:]):
            raise ValueError("LOO model comparison requires identical training blocks in identical order.")
        compare_df = az.compare(pooled_idatas, ic="loo")
    elif len(pooled_idatas) == 1:
        only_name = next(iter(pooled_idatas))
        loo_obj = loo_objects[only_name]
        compare_df = pd.DataFrame(
            {
                "rank": [0],
                "elpd_loo": [float(loo_obj.elpd_loo)],
                "p_loo": [float(loo_obj.p_loo)],
            },
            index=[only_name],
        )
    else:
        compare_df = None

    lppd_df = pd.DataFrame(lppd_rows)
    lppd_df = lppd_df.sort_values("LPPD", ascending=False).reset_index(drop=True)

    return {
        "predictions": predictions,
        "posterior_samples": posterior_samples,
        "parameter_samples": parameter_samples,
        "LOO": loo_objects,
        "LPPD": lppd_df,
        "Model Rank": compare_df,
    }