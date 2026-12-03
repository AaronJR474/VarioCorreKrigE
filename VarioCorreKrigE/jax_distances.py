"""JAX distance utilities, independent of the optional NumPyro backend."""
from typing import Optional
import numpy as np
from pyproj import Geod
import jax
import jax.numpy as jnp

# geographic pairwise distance and pairwise distance functions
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
    D_km : jax.Array, shape (n, m)
        Pairwise geodesic distances in kilometres.
    az : tuple[jax.Array, jax.Array] or None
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
        chunk_cols = m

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
        theta_deg = X.ravel()
        theta_deg = jnp.mod(theta_deg, 360.0)
        delta = jnp.abs(theta_deg[:, None] - theta_deg[None, :])
        return jnp.minimum(delta, 360.0 - delta)

    else:
        raise ValueError("distance_type must be 'geographic', 'euclidean', 'cartesian', or 'angular'.")

