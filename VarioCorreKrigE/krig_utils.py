"""
Utilities for kriging
"""

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from pyproj import Geod, Transformer
from sklearn.neighbors import BallTree

from VarioCorreKrigE.variofit import VARIOGRAM_MODELS
from VarioCorreKrigE.correfit import CORRELATION_MODELS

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

# geographic pairwise distance and pairwise distance functions
def geodesic_pairwise(X_src, X_dst, *, ellps="WGS84", return_az=False, chunk_cols=None):
    """
    Great-circle pairwise distances between two sets of [lat, lon] points (deg).
    Returns distances in km with the correct shapes:
      - X_src: (n,2), X_dst: (m,2)  ->  D: (n,m)

    Parameters
    ----------
    X_src : ndarray, shape (n, 2)   columns [lat, lon] in degrees
    X_dst : ndarray, shape (m, 2)   columns [lat, lon] in degrees
    ellps : str                     pyproj ellipsoid name (e.g. 'WGS84')
    return_az : bool                if True, also return (fwd_az, back_az) arrays
    chunk_cols : int or None        process destination columns in chunks to reduce memory

    Returns
    -------
    D_km : ndarray, shape (n, m)    distances in kilometers
    az   : tuple or None            (fwd_az, back_az) if return_az=True, else None
    """
    X_src = np.asarray(X_src, float)
    X_dst = np.asarray(X_dst, float)
    n = X_src.shape[0]
    m = X_dst.shape[0]

    lat1 = X_src[:, 0]
    lon1 = X_src[:, 1]
    lat2 = X_dst[:, 0]
    lon2 = X_dst[:, 1]

    geod = Geod(ellps=ellps)

    # allocate outputs
    D_m = np.empty((n, m), dtype=float)
    if return_az:
        fwd = np.empty((n, m), dtype=float)
        back = np.empty((n, m), dtype=float)

    # optionally chunk by destination columns to control memory
    if chunk_cols is None or chunk_cols <= 0:
        chunk_cols = m  # single block

    for j0 in range(0, m, chunk_cols):
        j1 = min(m, j0 + chunk_cols)
        k = j1 - j0

        # broadcast to (n,k)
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
    return (D_km, (fwd, back)) if return_az else (D_km, None)

def _geographic_xyz_km(locations, *, projection="WGS84"):
    """Map [latitude, longitude, depth_km] to WGS84 geocentric XYZ in km.

    Depth is positive downward relative to the WGS84 ellipsoid (not local ground
    level). The 3-D Euclidean chord metric is an exact Euclidean embedding and
    therefore preserves validity of Euclidean positive-definite covariance kernels.
    For local shallow geotechnical models use projected East/North/Depth with a
    common vertical datum instead.
    """
    X = np.asarray(locations, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or not np.isfinite(X).all():
        raise ValueError("3D geographic coordinates must have shape (n,3) with finite [lat,lon,depth_km].")
    if np.any(np.abs(X[:, 0]) > 90) or np.any(np.abs(X[:, 1]) > 180):
        raise ValueError("Geographic lat/lon coordinates are outside [-90,90]/[-180,180].")
    if str(projection).upper() != "WGS84":
        raise ValueError("3D geographic conversion currently supports projection='WGS84' only; use projected coordinates otherwise.")
    xyz = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True).transform(
        X[:, 1], X[:, 0], -X[:, 2] * 1000.0
    )
    return np.column_stack(xyz) / 1000.0


def pairwise_distances(
    coords: np.ndarray,
    targets: np.ndarray,
    *,
    distance_type: str = "euclidean",
    projection: str = "WGS84",
    chunk_cols: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build pairwise distance matrices D_nn (n×n) and D_nt (n×m).

    Parameters
    ----------
    coords : (n,d) float array
        Observation locations.
        - 'geographic': [lat, lon] degrees or [lat, lon, depth_km], depth positive down.
        - 'euclidean'/'cartesian': 1D, 2D or 3D coordinates with consistent linear units.
        - 'angular': 1D angles in degrees, shape (n,) or (n,1).
          Internally these are converted to radians for circular separation
          calculations, and the returned angular distances are in degrees.
    targets : (m,d) float array
        Target locations, matching the format of `coords`.
    distance_type : {'geographic','euclidean','cartesian','angular'}
    projection : str, default 'WGS84'
        Ellipsoid name for `pyproj.Geod` when `distance_type='geographic'`.

    Returns
    -------
    D_nn : (n,n) float array
        Distances among observations.
        - geographic: kilometers
        - euclidean/cartesian: same linear units as input
        - angular: **degrees**
    D_nt : (n,m) float array
        Distances from observations to targets (same units as above).
    """

    X = np.asarray(coords, float)
    XT = np.asarray(targets, float)

    if distance_type == "angular":
        if X.ndim == 1:
            X = X[:, None]
        if XT.ndim == 1:
            XT = XT[:, None]
    if (X.ndim != 2 or XT.ndim != 2 or X.shape[1] != XT.shape[1]
            or X.shape[1] == 0 or not len(X) or not len(XT)
            or not np.isfinite(X).all() or not np.isfinite(XT).all()):
        raise ValueError("coords and targets must be finite nonempty arrays with matching coordinate dimensions.")
    n = X.shape[0]
    m = XT.shape[0]

    def _cc(ncols):
        if chunk_cols is None or chunk_cols <= 0:
            return ncols
        return int(chunk_cols)

    if distance_type == "geographic":
        if X.ndim != 2 or XT.ndim != 2 or X.shape[1] != XT.shape[1] or X.shape[1] not in (2,3):
            raise ValueError("Geographic arrays must both have 2 or 3 columns: [lat,lon,(depth_km)].")
        if X.shape[1] == 3:
            return pairwise_distances(_geographic_xyz_km(X, projection=projection),
                                      _geographic_xyz_km(XT, projection=projection),
                                      distance_type="euclidean", chunk_cols=chunk_cols)
        D_nn, _ = geodesic_pairwise(X, X, ellps=projection, return_az=False, chunk_cols=_cc(n))
        D_nt, _ = geodesic_pairwise(X, XT, ellps=projection, return_az=False, chunk_cols=_cc(m))
        return D_nn, D_nt

    elif distance_type == "euclidean":
        D_nn = np.empty((n, n), dtype=float)
        D_nt = np.empty((n, m), dtype=float)

        cc_n = _cc(n)
        cc_m = _cc(m)

        for j0 in range(0, n, cc_n):
            j1 = min(n, j0 + cc_n)
            diff = X[:, None, :] - X[None, j0:j1, :]
            D_nn[:, j0:j1] = np.linalg.norm(diff, axis=-1)

        for j0 in range(0, m, cc_m):
            j1 = min(m, j0 + cc_m)
            diff = X[:, None, :] - XT[None, j0:j1, :]
            D_nt[:, j0:j1] = np.linalg.norm(diff, axis=-1)

        return D_nn, D_nt

    elif distance_type == "cartesian":
        if X.ndim != 2 or XT.ndim != 2 or X.shape[1] != XT.shape[1] or X.shape[1] not in (1, 2, 3):
            raise ValueError("Cartesian coords and targets must have 1, 2 or 3 matching columns, with consistent units.")
        if X.shape[1] != 2:
            return pairwise_distances(X, XT, distance_type="euclidean", chunk_cols=chunk_cols)

        x, y = X[:, 0], X[:, 1]
        xT, yT = XT[:, 0], XT[:, 1]

        D_nn = np.empty((n, n), dtype=float)
        D_nt = np.empty((n, m), dtype=float)

        cc_n = _cc(n)
        cc_m = _cc(m)

        for j0 in range(0, n, cc_n):
            j1 = min(n, j0 + cc_n)
            D_nn[:, j0:j1] = np.hypot(x[:, None] - x[None, j0:j1],
                                      y[:, None] - y[None, j0:j1])

        for j0 in range(0, m, cc_m):
            j1 = min(m, j0 + cc_m)
            D_nt[:, j0:j1] = np.hypot(x[:, None] - xT[None, j0:j1],
                                      y[:, None] - yT[None, j0:j1])

        return D_nn, D_nt

    elif distance_type == "angular":
        if X.ndim == 2 and X.shape[1] != 1:
            raise ValueError("For distance_type='angular', coords must be 1D angles in degrees or shape (n,1).")
        if XT.ndim == 2 and XT.shape[1] != 1:
            raise ValueError("For distance_type='angular', targets must be 1D angles in degrees or shape (m,1).")

        theta_obs = np.mod(X.ravel(), 360.0)
        theta_tar = np.mod(XT.ravel(), 360.0)

        D_nn = np.empty((n, n), dtype=float)
        D_nt = np.empty((n, m), dtype=float)

        cc_n = _cc(n)
        cc_m = _cc(m)

        for j0 in range(0, n, cc_n):
            j1 = min(n, j0 + cc_n)
            delta = np.abs(theta_obs[:, None] - theta_obs[None, j0:j1])
            D_nn[:, j0:j1] = np.minimum(delta, 360.0 - delta)

        for j0 in range(0, m, cc_m):
            j1 = min(m, j0 + cc_m)
            delta = np.abs(theta_obs[:, None] - theta_tar[None, j0:j1])
            D_nt[:, j0:j1] = np.minimum(delta, 360.0 - delta)

        return D_nn, D_nt

    else:
        raise ValueError("distance_type must be 'geographic', 'euclidean', 'angular', or 'cartesian'")

def _covariance_neighbour_indices(coords, targets, params, max_neighbors,
                                   chunk_cols=64):
    """Rank potential neighbours using the complete nested covariance function.

    No single ellipsoidal distance represents a mixture with different axes.
    This computes each structure's covariance for small target batches and
    retains the exact top-k covariance neighbours, without a pair cap.
    """
    from VarioCorreKrigE.anisofit import nested_covariance
    X=np.asarray(coords,float)
    T=np.asarray(targets,float)
    k=min(len(X), int(max_neighbors))
    indices=np.empty((len(T),k),dtype=np.intp)
    for start in range(0,len(T),chunk_cols):
        stop=min(len(T),start+chunk_cols)
        offsets=X[:,None,:]-T[None,start:stop,:]
        ranks=nested_covariance(offsets,params,same_observation=False)
        for j in range(stop-start):
            indices[start+j]=np.argsort(-ranks[:,j],kind='stable')[:k]
    return indices


def _anisotropic_covariance_nn_nt(coords, targets, *, model_type, params,
                                  model_family, sigma2=None, jitter=1e-10,
                                  chunk_cols=None):
    """Construct stationary anisotropic covariance blocks from physical offsets.

    Unlike a distance-only kernel, this retains signed 2D/3D separations until
    they have been projected onto the principal axes. Nugget variance is added
    only on the observation covariance diagonal. A target at the same coordinates
    is interpreted as a separate latent/independent-nugget observation.
    """
    from VarioCorreKrigE.anisofit import covariance, nested_covariance, nested_variance

    if model_family not in ('variogram', 'correlation'):
        raise ValueError("model_family must be 'variogram' or 'correlation'.")
    X = np.asarray(coords, dtype=float)
    XT = np.asarray(targets, dtype=float)
    if X.ndim != 2 or XT.ndim != 2 or X.shape[1] != XT.shape[1]:
        raise ValueError('Coordinate and target arrays must have matching 2D shapes.')
    dim = int(params.get('spatial_dim',
                  params['structures'][0]['params']['spatial_dim'] if 'structures' in params else -1))
    if X.shape[1] != dim:
        raise ValueError('Coordinate dimension differs from anisotropic model.')
    effective = dict(params)
    if model_type == 'nested':
        total = nested_variance(params)
        kernel = lambda h, same: nested_covariance(h, effective, same_observation=same)
    else:
        total = float(effective['c0']) + float(effective['b'])
        kernel = lambda h, same: covariance(h, effective, model_type, same_observation=same)
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Anisotropic total variance must be positive and finite.')
    if model_family == 'correlation' and sigma2 is not None:
        if float(sigma2) <= 0 or not np.isfinite(sigma2):
            raise ValueError('sigma2 must be positive and finite.')
        factor = float(sigma2) / total
        if model_type == 'nested':
            effective['structures'] = [dict(s, params={**s['params'],
                  'c0':s['params']['c0']*factor,
                  'b':s['params'].get('b',0.)*factor}) for s in params['structures']]
            effective['b'] = effective.get('b',0.)*factor
        else:
            effective['c0'] *= factor
            effective['b'] *= factor
        total = float(sigma2)

    n, m = len(X), len(XT)
    Cnn = np.empty((n, n), dtype=float)
    Cnt = np.empty((n, m), dtype=float)
    step = max(1, int(chunk_cols)) if chunk_cols is not None else max(1, min(256, n, m))
    for j0 in range(0, n, step):
        j1 = min(n, j0 + step)
        h = X[:, None, :] - X[None, j0:j1, :]
        Cnn[:, j0:j1] = kernel(h, False)
    # Diagonal is the observation's own covariance, with nugget.
    np.fill_diagonal(Cnn, total * (1.0 + jitter))
    for j0 in range(0, m, step):
        j1 = min(m, j0 + step)
        h = X[:, None, :] - XT[None, j0:j1, :]
        Cnt[:, j0:j1] = kernel(h, False)
    return Cnn, Cnt, total


# balltree/max neighbour search helpers
def _prepare_balltree_coordinates(
    X: np.ndarray,
    distance_type: str,
) -> Tuple[np.ndarray, str]:
    """
    Convert coordinates into a BallTree-ready feature space.

    Parameters
    ----------
    X : ndarray
        Input coordinates.
    distance_type : {'geographic', 'euclidean', 'cartesian', 'angular'}
        Distance type used elsewhere in the kriging workflow.

    Returns
    -------
    X_tree : ndarray
        Coordinates transformed into the feature space used by BallTree.
    metric : str
        BallTree metric name.

    Notes
    -----
    - geographic:
        Inputs [lat,lon] use haversine angles in radians. [lat,lon,depth_km]
        use a Euclidean WGS84 geocentric embedding (kilometres).
    - euclidean / cartesian:
        Coordinates are passed through unchanged and queried with Euclidean distance.
    - angular:
        Input is assumed to be angles in degrees. Internally they are converted
        to radians, embedded on the unit circle as [cos(theta), sin(theta)], and
        queried with Euclidean distance. This preserves nearest-neighbor ordering
        with respect to angular separation.
    """
    X = np.asarray(X, float)

    if distance_type == "geographic":
        if X.ndim != 2 or X.shape[1] not in (2, 3):
            raise ValueError("Geographic coordinates must have columns [lat,lon] or [lat,lon,depth_km].")
        if X.shape[1] == 3:
            return _geographic_xyz_km(X), "euclidean"
        return np.deg2rad(X), "haversine"

    elif distance_type in ("euclidean", "cartesian"):
        if X.ndim != 2:
            raise ValueError(
                f"For distance_type='{distance_type}', coordinates must be a 2D array."
            )
        return X, "euclidean"

    elif distance_type == "angular":
        if X.ndim == 2:
            if X.shape[1] != 1:
                raise ValueError(
                    "For distance_type='angular', coordinates must be 1D angles in degrees or shape (n, 1)."
                )
            theta_deg = X[:, 0]
            theta = np.deg2rad(theta_deg)
        else:
            theta_deg = X.ravel()
            theta = np.deg2rad(theta_deg)

        X_tree = np.column_stack([np.cos(theta), np.sin(theta)])
        return X_tree, "euclidean"

    else:
        raise ValueError(
            "distance_type must be 'geographic', 'euclidean', 'angular', or 'cartesian'"
        )

def query_nearest_neighbors_balltree(
    coords: np.ndarray,
    targets: np.ndarray,
    *,
    distance_type: str = "euclidean",
    max_neighbors: Optional[int] = None,
    balltree_leaf_size: int = 40,
    params: Optional[dict] = None,
) -> np.ndarray:
    """
    Query nearest observation indices for each target using BallTree.

    Parameters
    ----------
    coords : ndarray, shape (n, d)
        Observation coordinates.
    targets : ndarray, shape (m, d)
        Target coordinates.
    distance_type : {'geographic', 'euclidean', 'cartesian', 'angular'}
        Distance type used for neighbor selection.
    max_neighbors : int or None, default None
        Number of nearest observations to return per target.
        If None, all observations are returned in nearest-neighbor order.
    balltree_leaf_size : int, default 40
        Leaf size passed to BallTree.

    Returns
    -------
    ind : ndarray, shape (m, k)
        Observation indices for the k nearest neighbors of each target.

    Notes
    -----
    For `distance_type='geographic'`, neighbour ranking uses haversine distance.
    When ``params`` is a single anisofit model, neighbours are ranked by the
    fitted principal-axis metric. For a nested model, neighbours are ranked
    by their *total* covariance across structures. No anisotropic geographic
    distances are silently constructed: supply projected Cartesian coordinates.
    """
    if isinstance(params, dict) and 'structures' in params:
        if distance_type not in ('cartesian','euclidean'):
            raise ValueError('Nested covariance neighbourhoods require projected coordinates.')
        X = np.asarray(coords, float)
        if max_neighbors is None:
            k = len(X)
        else:
            k = int(max_neighbors)
            if k < 1:
                raise ValueError('max_neighbors must be positive.')
        return _covariance_neighbour_indices(coords, targets, params, k)
    if isinstance(params, dict) and 'spatial_dim' in params:
        if distance_type not in ('cartesian', 'euclidean'):
            raise ValueError('Anisotropic neighbourhood searches require projected Cartesian coordinates.')
        from VarioCorreKrigE.anisofit import transform_coordinates
        X_tree = transform_coordinates(coords, params)
        XT_tree = transform_coordinates(targets, params)
        metric = 'euclidean'
    else:
        X_tree, metric = _prepare_balltree_coordinates(coords, distance_type)
        XT_tree, _ = _prepare_balltree_coordinates(targets, distance_type)

    n = X_tree.shape[0]
    if n == 0:
        raise ValueError("coords must contain at least one observation.")

    if max_neighbors is None:
        k = n
    else:
        k = int(max_neighbors)
        if k < 1:
            raise ValueError("max_neighbors must be None or a positive integer.")
        k = min(k, n)

    tree = BallTree(X_tree, leaf_size=balltree_leaf_size, metric=metric)
    _, ind = tree.query(XT_tree, k=k, return_distance=True, sort_results=True)
    return ind


# Build Covariance Matrices from Variogram or Correlation Models
def _resolve_model_theta(theta, params, model_type, model_family):
    """
    Resolve the callable parameter vector for built-in models.

    Priority:
      1) if params is provided, derive theta from params
      2) else if theta is provided, use theta
      3) else raise
    """
    if params is not None:
        from VarioCorreKrigE.utils import theta_from_params
        return theta_from_params(params, model_type, family=model_family)

    if theta is not None:
        return list(np.asarray(theta, float).ravel())

    raise ValueError(
        f"For model_family='{model_family}', provide either params or theta."
    )

def _resolve_correlation_components(params=None, sigma2=None):
    """
    Resolve c0, b, sigma2_used, and alpha for correlation models.

    Rules
    -----
    1) If sigma2 is provided, it sets the total variance scale.
    2) params['alpha'] or the ratio c0 / (c0 + b) controls only the
       structured-vs-nugget split.
    3) If neither alpha nor c0/b are provided, assume alpha = 1 and b = 0.
    """
    params = {} if params is None else dict(params)

    # First resolve the structural fraction alpha.
    if "alpha" in params:
        alpha = float(params["alpha"])

    elif ("c0" in params) or ("b" in params):
        c0_in = float(params.get("c0", 0.0))
        b_in = float(params.get("b", 0.0))
        s_in = c0_in + b_in

        if not np.isfinite(s_in) or s_in <= 0.0:
            raise ValueError(
                "For correlation models, params must satisfy c0 + b > 0 "
                "when alpha is inferred from c0 and b."
            )

        alpha = c0_in / s_in

    else:
        alpha = 1.0

    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError("alpha must be finite and lie in [0, 1].")

    # Then resolve the total variance scale.
    if sigma2 is not None:
        sigma2_used = float(sigma2)
    elif ("c0" in params) or ("b" in params):
        sigma2_used = float(params.get("c0", 0.0)) + float(params.get("b", 0.0))
    else:
        sigma2_used = 1.0

    if not np.isfinite(sigma2_used) or sigma2_used < 0.0:
        raise ValueError("sigma2 must be finite and nonnegative.")

    c0 = alpha * sigma2_used
    b = (1.0 - alpha) * sigma2_used

    return c0, b, sigma2_used, alpha

def _resolve_variogram_components(theta=None, params=None, model_type=None):
    """
    Resolve theta_eff, c0, b, and sigma2_used for variogram models.

    Priority:
      1) if params is provided, derive theta from params and use params['c0'], params['b']
      2) else if theta is provided, infer c0 and b from theta by model_type
      3) else raise
    """
    if params is not None:
        theta_eff = _resolve_model_theta(theta, params, model_type, "variogram")
        c0 = float(params.get("c0", 0.0))
        b = float(params.get("b", 0.0))
        return theta_eff, c0, b, c0 + b

    if theta is None:
        raise ValueError(
            "For model_family='variogram', provide either params or theta."
        )

    theta_eff = list(np.asarray(theta, float).ravel())

    if model_type in ("spherical", "exponential", "gaussian", "cubic"):
        # (r, c0, b)
        c0 = float(theta_eff[1])
        b = float(theta_eff[2])

    elif model_type == "powered_exponential":
        # (r, c0, beta, b)
        c0 = float(theta_eff[1])
        b = float(theta_eff[3])

    elif model_type == "matern":
        # (r, c0, s, b)
        c0 = float(theta_eff[1])
        b = float(theta_eff[3])

    elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
        # (c, c0, b)
        c0 = float(theta_eff[1])
        b = float(theta_eff[2])

    else:
        raise ValueError(f"Unknown variogram model_type: {model_type}")

    return theta_eff, c0, b, c0 + b

def _resolve_custom_variogram_components(theta):
    """
    Resolve theta, c0, b, and sigma2 for custom variogram models.

    Convention
    ----------
    The last two entries of theta are assumed to be:
        theta[-2] = c0   (partial sill)
        theta[-1] = b    (nugget)

    Returns
    -------
    theta_eff : list[float]
        Full theta vector passed unchanged to the custom variogram kernel.
    c0 : float
        Partial sill.
    b : float
        Nugget.
    sigma2 : float
        Total sill = c0 + b.
    """
    theta_eff = list(np.asarray(theta, float).ravel())

    if len(theta_eff) < 3:
        raise ValueError(
            "Custom variogram theta must contain at least two parameters, "
            "with theta[-2]=c0 and theta[-1]=b."
        )

    c0 = float(theta_eff[-2])
    b = float(theta_eff[-1])
    sigma2 = c0 + b

    if not np.isfinite(c0) or c0 < 0.0:
        raise ValueError("Custom variogram c0 must be finite and nonnegative.")
    if not np.isfinite(b) or b < 0.0:
        raise ValueError("Custom variogram b must be finite and nonnegative.")
    if not np.isfinite(sigma2) or sigma2 < 0.0:
        raise ValueError("Custom variogram sigma2 = c0 + b must be finite and nonnegative.")

    return theta_eff, c0, b, sigma2

def _observation_error_variances(error_var, n, *, name="obs_error_var"):
    """Return n nonnegative observation-error variances (not standard deviations).

    The errors are independent of one another and of the latent spatial field.
    Scalar values apply equally to all observations; None means exact measurements.
    The spatial model nugget is separate and must not be added again here.
    """
    if error_var is None:
        return np.zeros(n, dtype=float)
    arr = np.asarray(error_var, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n, float(arr))
    if arr.ndim != 1 or arr.size != n or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be a finite nonnegative scalar or a length-{n} array of variances.")
    return arr


def _validate_isotropic_covariance_theta(theta, model_type, model_family):
    """Reject invalid covariance parameters before evaluating prediction kernels."""
    t = np.asarray(theta, dtype=float)
    shaped = model_type in ("powered_exponential", "matern")
    expected = (4 if shaped else 3) if model_family == "variogram" else (3 if shaped else 2)
    if t.shape != (expected,) or not np.isfinite(t).all():
        raise ValueError(f"{model_type} requires {expected} finite {model_family} parameters.")
    if t[0] <= 0:
        raise ValueError("Covariance range or angular scale must be positive.")
    if model_family == "variogram":
        if t[1] < 0 or t[-1] < 0:
            raise ValueError("Partial sill and nugget must be nonnegative.")
        shape = t[2] if shaped else None
    else:
        if not 0 <= t[-1] <= 1:
            raise ValueError("Correlation alpha must lie in [0, 1].")
        shape = t[1] if shaped else None
    if model_type == "powered_exponential" and not 0 < shape <= 2:
        raise ValueError("Powered-exponential beta must lie in (0, 2].")
    if model_type == "matern" and shape <= 0:
        raise ValueError("Matern smoothness must be positive.")


def _validate_kriging_inputs(values, coords, targets, distance_type, max_neighbors,
                             target_type, same_observation_indices, future_error_var,
                             obs_error_cov):
    """Validate full inputs before any local subsetting."""
    y = np.asarray(values, float).ravel()
    X, T = np.asarray(coords, float), np.asarray(targets, float)
    if distance_type == "angular":
        X = X[:, None] if X.ndim == 1 else X
        T = T[:, None] if T.ndim == 1 else T
    if (X.ndim != 2 or T.ndim != 2 or X.shape[1] != T.shape[1]
            or not len(y) or not len(T) or len(X) != len(y)
            or not np.isfinite(y).all() or not np.isfinite(X).all()
            or not np.isfinite(T).all()):
        raise ValueError("values, coords and targets must have compatible finite nonempty shapes.")
    if max_neighbors is not None and (int(max_neighbors) != max_neighbors or int(max_neighbors) < 1):
        raise ValueError("max_neighbors must be a positive integer or None.")
    typ = str(target_type).lower()
    if typ not in ("new", "same", "smooth", "future"):
        raise ValueError("target_type must be 'new', 'same', 'smooth' or 'future'.")
    if typ == "same":
        ii = np.asarray(same_observation_indices)
        if (ii.shape != (len(T),) or not np.issubdtype(ii.dtype, np.integer)
                or np.any(ii < 0) or np.any(ii >= len(X))):
            raise ValueError("same_observation_indices must contain one valid integer index per target.")
        if not np.array_equal(X[ii], T):
            raise ValueError("Identity targets must have exactly the corresponding observation coordinates.")
    elif same_observation_indices is not None:
        raise ValueError("same_observation_indices is only meaningful for target_type='same'.")
    if future_error_var is not None:
        if typ != "future":
            raise ValueError("future_error_var applies only to target_type='future'.")
        _observation_error_variances(future_error_var, len(T), name="future_error_var")
    if obs_error_cov is not None:
        _gaussian_error_covariance(None, len(X), error_cov=obs_error_cov)
    return y, X, T, typ


def _checked_prediction_variance(variance, marginal_variance):
    """Clip roundoff only; materially negative prediction variance is invalid."""
    v = np.asarray(variance, dtype=float)
    scale = np.maximum(np.abs(np.asarray(marginal_variance, dtype=float)),
                       np.finfo(float).tiny)
    if not np.isfinite(v).all() or np.any(v < -1.e-8 * scale):
        raise np.linalg.LinAlgError(
            "Invalid prediction variance; check covariance admissibility, "
            "kernel parameters, observation error and numerical conditioning."
        )
    return np.maximum(v, 0.0)


def build_covariance_nn_nt(
    coords: np.ndarray,
    targets: np.ndarray,
    *,
    model_family: str,
    model_type: str,
    theta: Optional[Sequence[float]] = None,
    params: Optional[Dict[str, float]] = None,
    sigma2: Optional[float] = None,
    distance_type: str = "euclidean",
    projection: str = "WGS84",
    jitter: float = 1e-10,
    chunk_cols: Optional[int] = None,
    obs_error_var=None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Build (C_nn, C_nt) from either a variogram or correlation kernel.

    Parameters
    ----------
    model_family : {'variogram', 'correlation'}
    model_type : str
        Name of the built-in model.
    theta : sequence of float, optional
        Callable-order parameter vector. Used only when `params` is not given.
    params : dict, optional
        Preferred editable parameter dictionary.
        - Isotropic variogram: c0, b and model shape parameters (r, beta, s).
        - Isotropic correlation: alpha or c0 and b, plus the shape parameters.
        - Single anisotropic structure: spatial_dim, ordered principal ranges,
          azimuth, dip/roll where relevant, c0 and b from anisofit.
        - Nested anisotropy: model_type='nested' with params['structures'] as
          a list of {'model_type': kernel, 'params': anisotropy_dict}, and an
          optional independent top-level nugget b. Each component is valid.
        In anisotropic modes, coordinates must be projected Cartesian East,
        North[, Depth] with positive Depth downward; no 3D geographic fallback.
    sigma2 : float, optional
        Optional total variance scale for correlation models. If supplied,
        rescale the structured and nugget components proportionally; the
        relative correlation shape is unchanged.

    Returns
    -------
    C_nn : (n, n) ndarray
    C_nt : (n, m) ndarray
    sigma2_used : float
        Marginal variance of the prediction field, excluding measurement error.
        Nugget variance is treated as an independent field component and is not
        shared by distinct colocated observations.

    Notes
    -----
    ``obs_error_var`` is an additional nonnegative observation error variance
    (scalar or one per input observation), not a standard deviation. It is added
    only to ``diag(C_nn)``. The kriging target remains a separate realization of
    the model nugget at coincident coordinates; ``C_nt`` does not include the
    measurement error or the independent nugget. Hence the returned prediction
    variance concerns the spatial field, not a future noisy measurement.
    """

    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and nonnegative.")
    if model_family not in ("variogram", "correlation"):
        raise ValueError("model_family must be 'variogram' or 'correlation'")
    if isinstance(params, dict) and ('spatial_dim' in params or 'structures' in params):
        if theta is not None:
            raise ValueError('For anisotropic models supply params, not theta.')
        if distance_type not in ('cartesian', 'euclidean'):
            raise ValueError('Anisotropic covariance requires projected Cartesian coordinates.')
        if ('structures' in params) != (model_type == 'nested'):
            raise ValueError("Use model_type='nested' with params['structures'], "
                             'or a standard model_type for single anisotropy.')
        C_nn, C_nt, total = _anisotropic_covariance_nn_nt(
            coords, targets, model_type=model_type, params=params,
            model_family=model_family, sigma2=sigma2, jitter=jitter,
            chunk_cols=chunk_cols,
        )
        C_nn[np.diag_indices_from(C_nn)] += _observation_error_variances(
            obs_error_var, len(coords))
        return C_nn, C_nt, total

    D_nn, D_nt = pairwise_distances(
        coords, targets,
        distance_type=distance_type,
        projection=projection,
        chunk_cols=chunk_cols
    )

    if model_family == "variogram":
        if model_type not in VARIOGRAM_MODELS:
            raise ValueError(f"Unknown variogram model_type: {model_type}")
        model_fn = VARIOGRAM_MODELS[model_type]

        if params is None and theta is not None:
            _validate_isotropic_covariance_theta(np.asarray(theta, float).ravel(), model_type, model_family)
        theta_eff, c0, b, sigma2_used = _resolve_variogram_components(
            theta=theta, params=params, model_type=model_type
        )

        _validate_isotropic_covariance_theta(theta_eff, model_type, model_family)
        G_nn = model_fn(D_nn, *theta_eff)
        G_nt = model_fn(D_nt, *theta_eff)

        C_nn = sigma2_used - G_nn
        C_nt = sigma2_used - G_nt
        np.fill_diagonal(C_nn, sigma2_used)

    elif model_family == "correlation":
        if model_type not in CORRELATION_MODELS:
            raise ValueError(f"Unknown correlation model_type: {model_type}")
        model_fn = CORRELATION_MODELS[model_type]

        theta_eff = _resolve_model_theta(theta, params, model_type, "correlation")

        if params is not None:
            c0, b, sigma2_used, alpha = _resolve_correlation_components(
                params=params, sigma2=sigma2
            )
        else:
            _validate_isotropic_covariance_theta(theta_eff, model_type, model_family)
            if model_type in ("spherical", "exponential", "gaussian", "cubic"):
                alpha = float(theta_eff[1])
            elif model_type == "powered_exponential":
                alpha = float(theta_eff[2])
            elif model_type == "matern":
                alpha = float(theta_eff[2])
            elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
                alpha = float(theta_eff[1])
            else:
                raise ValueError(f"Unknown correlation model_type: {model_type}")

            if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
                raise ValueError("alpha must be finite and lie in [0, 1].")

            sigma2_used = 1.0 if sigma2 is None else float(sigma2)
            if not np.isfinite(sigma2_used) or sigma2_used < 0.0:
                raise ValueError("sigma2 must be finite and nonnegative.")

            c0 = alpha * sigma2_used
            b = (1.0 - alpha) * sigma2_used

        # overwrite alpha in the callable theta vector so the resolved alpha is used
        if model_type in ("spherical", "exponential", "gaussian", "cubic"):
            theta_eff = [theta_eff[0], alpha]
        elif model_type == "powered_exponential":
            theta_eff = [theta_eff[0], theta_eff[1], alpha]
        elif model_type == "matern":
            theta_eff = [theta_eff[0], theta_eff[1], alpha]
        elif model_type in ("damped_cosine_angle", "angular_dissimilarity"):
            theta_eff = [theta_eff[0], alpha]
        else:
            raise ValueError(f"Unknown correlation model_type: {model_type}")

        _validate_isotropic_covariance_theta(theta_eff, model_type, model_family)
        R_nn = model_fn(D_nn, *theta_eff)
        R_nt = model_fn(D_nt, *theta_eff)

        C_nn = sigma2_used * R_nn
        C_nt = sigma2_used * R_nt
        if alpha < 1.0:
            # Distinct co-located observations share structured variance only.
            # Target locations are separate from observation identities.
            C_nn = np.where(D_nn == 0.0, c0, C_nn)
            C_nt = np.where(D_nt == 0.0, c0, C_nt)
        np.fill_diagonal(C_nn, sigma2_used)

    else:
        raise ValueError("model_family must be 'variogram' or 'correlation'")

    C_nn[np.diag_indices_from(C_nn)] += (
        jitter * sigma2_used + _observation_error_variances(obs_error_var, len(coords))
    )
    return C_nn, C_nt, sigma2_used


# Build Covariance Matrices from Custom Variogram or Correlation Models
def build_covariance_custom_correlation(
    blocks_nn: dict, blocks_nt: dict,
    custom_kernel, theta, sigma2: float = 1.0, jitter: float = 1e-10
):
    """
    From custom distance blocks and a custom correlation kernel, build C_nn, C_nt.

    custom_kernel(blocks_nn, blocks_nt, theta) -> (R_nn, R_nt)
      - blocks_nn: dict of {name: D_nn}, each D_nn is (n,n)
      - blocks_nt: dict of {name: D_nt}, each D_nt is (n,m)
      - theta: parameter vector for the kernel

    Returns
    -------
    C_nn, C_nt, sigma2
    """
    R_nn, R_nt = custom_kernel(blocks_nn, blocks_nt, theta)  # correlation
    C_nn = sigma2 * R_nn
    C_nt = sigma2 * R_nt
    # ensure exact variance on the diagonal + tiny jitter
    n = C_nn.shape[0]
    diag_idx = np.diag_indices(n)
    C_nn[diag_idx] = sigma2
    C_nn[diag_idx] += jitter * sigma2
    return C_nn, C_nt, sigma2

def build_covariance_custom_variogram(
    blocks_nn: dict,
    blocks_nt: dict,
    custom_kernel,
    theta,
    jitter: float = 1e-10,
):
    """
    From custom distance blocks and a custom variogram kernel, build C_nn, C_nt.

    custom_kernel(blocks_nn, blocks_nt, theta) -> (G_nn, G_nt)
      - G = gamma(h) semivariogram values

    Convention
    ----------
    theta[-2] = c0   (partial sill)
    theta[-1] = b    (nugget)

    Covariance is formed as
        C(h) = (c0 + b) - gamma(h)

    Returns
    -------
    C_nn, C_nt, sigma2
    """
    theta_eff, c0, b, sigma2 = _resolve_custom_variogram_components(theta)

    G_nn, G_nt = custom_kernel(blocks_nn, blocks_nt, theta_eff)

    C_nn = sigma2 - G_nn
    C_nt = sigma2 - G_nt

    n = C_nn.shape[0]
    diag_idx = np.diag_indices(n)
    C_nn[diag_idx] = sigma2
    C_nn[diag_idx] += jitter * sigma2

    return C_nn, C_nt, sigma2

def merge_blocks(blocks_nn_list, blocks_nt_list):
    """Merge multiple {name: matrix} dicts into single dicts."""
    blocks_nn = {}
    blocks_nt = {}
    for dnn in blocks_nn_list:
        blocks_nn.update(dnn)
    for dnt in blocks_nt_list:
        blocks_nt.update(dnt)
    return blocks_nn, blocks_nt

# build covariance matrices for custom simulation
def build_blocks_all(blocks_nn, blocks_nt, blocks_tt):
    """
    Assemble full observation/target block matrices for custom SGS workflows.

    For each metric key, this stacks the observation-observation, observation-
    target, target-observation, and target-target blocks into a single full
    symmetric matrix

        [ OO  OT ]
        [ TO  TT ]

    where `TO = OT.T`.

    Parameters
    ----------
    blocks_nn : dict[str, ndarray]
        Observation-observation blocks, one array per metric.
    blocks_nt : dict[str, ndarray]
        Observation-target blocks, one array per metric.
    blocks_tt : dict[str, ndarray]
        Target-target blocks, one array per metric.

    Returns
    -------
    out : dict[str, ndarray]
        Full `(n_obs + n_targets, n_obs + n_targets)` block matrix for each
        metric key.

    Raises
    ------
    TypeError
        If any supplied block for a metric is itself a dictionary rather than
        a numeric array.
    """
    out = {}
    for k in blocks_nn:
        OO = blocks_nn[k]; OT = blocks_nt[k]; TT = blocks_tt[k]
        if any(isinstance(x, dict) for x in (OO, OT, TT)):
            raise TypeError(
                f"blocks_*['{k}'] must be numeric ndarrays, not dicts. "
                "Pass arrays like D_nn, D_nt, D_tt for each metric key."
            )
        OO = np.asarray(OO, float); OT = np.asarray(OT, float); TT = np.asarray(TT, float)
        TO = OT.T
        out[k] = np.block([[OO, OT], [TO, TT]])
    return out
# -----------------------------------------------------------------------------
# Shared Gaussian observation and prediction conventions (v1.8)
# -----------------------------------------------------------------------------

def gaussian_mean_design(n_primary, n_secondary=0, n_targets=1,
                         *, constraints="known"):
    """Construct mean-design matrices for primary-variable prediction.

    Parameters
    ----------
    n_primary, n_secondary, n_targets : int
        Numbers of primary observations, secondary observations and primary
        prediction targets. All observations must be ordered primary first.
    constraints : {'known', 'ordinary', 'common', 'separate', 'primary_unknown'}
        ``known``: no unknown intercepts (simple kriging/cokriging).
        ``ordinary``/``common``: one common intercept across all variables.
        ``separate``: independently unknown primary and secondary intercepts.
        ``primary_unknown``: one unknown primary intercept; secondary mean
        must be supplied separately as a known offset.

    Returns
    -------
    F_observation : ndarray, shape (n_primary+n_secondary, p)
    F_target : ndarray, shape (n_targets, p)

    Notes
    -----
    The default here is 'known' as befits a low-level utility. The public
    ordinary-cokriging default remains 'common' on its standardized scale.
    With one secondary observation and separate unknown means its weight must
    be zero. The 'primary_unknown' case permits nonzero secondary weights.
    """
    nz, ny, nt = (int(n_primary), int(n_secondary), int(n_targets))
    if nz < 0 or ny < 0 or nt < 0:
        raise ValueError("Observation and target counts must be nonnegative.")
    key = str(constraints).lower().strip()
    if key == "known":
        return np.zeros((nz+ny, 0)), np.zeros((nt, 0))
    if key in ("ordinary", "common"):
        return np.ones((nz+ny, 1)), np.ones((nt, 1))
    if key == "primary_unknown":
        F = np.zeros((nz+ny, 1))
        F[:nz, 0] = 1.0
        return F, np.ones((nt, 1))
    if key == "separate":
        if not nz or not ny:
            raise ValueError("Separate unknown means require both variables.")
        F = np.zeros((nz+ny, 2))
        F[:nz, 0] = 1.0
        F[nz:, 1] = 1.0
        T = np.zeros((nt, 2))
        T[:, 0] = 1.0
        return F, T
    raise ValueError("constraints must be 'known', 'common', 'separate', or 'primary_unknown'.")


def _gaussian_error_covariance(error_var, n, *, error_cov=None):
    """Validate known Gaussian observation-error covariance.

    Independent variances (scalar/array) and an optional full covariance are
    *additive*: both must describe different error components if both used.
    Error covariance is required to be symmetric and positive semidefinite.
    """
    E = np.diag(_observation_error_variances(error_var, n))
    if error_cov is None:
        return E
    C = np.asarray(error_cov, dtype=float)
    if C.shape != (n, n) or not np.all(np.isfinite(C)):
        raise ValueError(f"error_cov must be a finite ({n}, {n}) covariance matrix.")
    scale = max(1., np.max(np.abs(C))) if C.size else 1.
    if not np.allclose(C, C.T, atol=1.e-12*scale, rtol=1.e-12):
        raise ValueError("error_cov must be symmetric.")
    C = 0.5 * (C + C.T)
    if np.linalg.eigvalsh(C).min(initial=0.) < -1.e-10*scale:
        raise ValueError("error_cov must be positive semidefinite.")
    return E + C


def build_gaussian_covariance_blocks(coords, targets, *, model_family, model_type,
                                     params=None, theta=None, sigma2=None,
                                     distance_type="euclidean", projection="WGS84",
                                     obs_error_var=None, obs_error_cov=None,
                                     target_type="new", same_observation_indices=None,
                                     future_error_var=None, jitter=0.0):
    """Build covariance blocks for *identified* Gaussian prediction targets.

    The model field is ``Z = S + eta`` (structured field plus microscale
    nugget); observations are ``Y = Z + epsilon``. Error covariance belongs
    only in the observed block unless predicting a new noisy measurement.

    target_type : {'new', 'same', 'smooth', 'future'}
        'new' predicts a separate spatial-process value (independent nugget)
        even when a target shares an observation coordinate. This preserves the
        historical VarioCorreKrigE convention.
        'same' predicts the *identical* underlying process values indexed by
        ``same_observation_indices``; their nugget is shared with observations.
        'smooth' predicts only the spatially correlated component S.
        'future' predicts a future noisy observation (new nugget + new error).

    Returns
    -------
    K_oo, C_ot, C_tt : ndarray
        Observation covariance, observation-to-target covariance, and target
        covariance. No random draws or mean assumptions are made here.
    """
    X = np.asarray(coords, float)
    XT = np.asarray(targets, float)
    if distance_type == "angular":
        X = X[:, None] if X.ndim == 1 else X
        XT = XT[:, None] if XT.ndim == 1 else XT
    if X.ndim != 2 or XT.ndim != 2 or X.shape[1] != XT.shape[1]:
        raise ValueError("coords and targets must be 2D arrays of matching spatial dimension.")
    n, m = len(X), len(XT)
    if not n or not m:
        raise ValueError("At least one conditioning observation and target are required.")
    typ = str(target_type).lower()
    if typ not in ("new", "same", "smooth", "future"):
        raise ValueError("target_type must be 'new', 'same', 'smooth' or 'future'.")
    kwargs = dict(model_family=model_family, model_type=model_type,
                  theta=theta, params=params, sigma2=sigma2,
                  distance_type=distance_type, projection=projection,
                  jitter=0.0)
    Coo, Cot, total = build_covariance_nn_nt(X, XT, **kwargs)
    Ctt, _, _ = build_covariance_nn_nt(XT, XT, **kwargs)
    # Numerically isolate nugget variance by contrasting covariance of an
    # identified process value with an independent colocated process value.
    _, C_self_new, _ = build_covariance_nn_nt(XT[:1], XT[:1], **kwargs)
    nugget = float(total - C_self_new[0, 0])
    tol = 1.e-10 * max(1.0, abs(total))
    if nugget < -tol:
        raise ValueError("The model implies a negative nugget variance.")
    nugget = max(0., nugget)
    if typ == "smooth":
        Ctt[np.diag_indices_from(Ctt)] -= nugget
    elif typ == "same":
        if same_observation_indices is None:
            raise ValueError("target_type='same' requires same_observation_indices.")
        ii = np.asarray(same_observation_indices)
        if (ii.shape != (m,) or not np.issubdtype(ii.dtype, np.integer)
                or np.any(ii < 0) or np.any(ii >= n)):
            raise ValueError("same_observation_indices must contain one valid observation index per target.")
        if not np.allclose(X[ii], XT, rtol=0, atol=0):
            raise ValueError("Identity targets must have exactly the corresponding observation coordinates.")
        Cot[ii, np.arange(m)] += nugget
        Ctt += nugget * (ii[:, None] == ii[None, :]) * (1.0 - np.eye(m))
    elif same_observation_indices is not None:
        raise ValueError("same_observation_indices is only meaningful for target_type='same'.")
    if typ == "future":
        Ctt[np.diag_indices_from(Ctt)] += _observation_error_variances(
            future_error_var, m, name="future_error_var")
    elif future_error_var is not None:
        raise ValueError("future_error_var applies only to target_type='future'.")
    K = Coo + _gaussian_error_covariance(obs_error_var, n, error_cov=obs_error_cov)
    if jitter:
        if jitter < 0:
            raise ValueError("jitter must be nonnegative.")
        K[np.diag_indices_from(K)] += float(jitter)*max(total,1.)
    return K, Cot, 0.5*(Ctt+Ctt.T)


def _build_kriging_matrices(coords, targets, *, model_family, model_type,
                            theta=None, params=None, sigma2=None,
                            distance_type="euclidean", projection="WGS84",
                            jitter=1e-10, chunk_cols=None,
                            obs_error_var=None, obs_error_cov=None,
                            target_type="new", same_observation_indices=None,
                            future_error_var=None):
    """Shared SK/OK covariance dispatch, retaining the original default path.

    Returns (K, C_ot, target_marginal_variances). The exact legacy covariance
    calculations are preserved when the new observation/target controls are not
    requested.
    """
    if target_type == "new" and obs_error_cov is None and future_error_var is None and same_observation_indices is None:
        K,C,variance = build_covariance_nn_nt(
            coords,targets,model_family=model_family,model_type=model_type,
            theta=theta,params=params,sigma2=sigma2,distance_type=distance_type,
            projection=projection,jitter=jitter,chunk_cols=chunk_cols,
            obs_error_var=obs_error_var)
        return K,C,np.full(len(targets),variance)
    X, XT = np.asarray(coords, float), np.asarray(targets, float)
    if distance_type == "angular":
        X, XT = X.reshape(-1, 1) if X.ndim == 1 else X, XT.reshape(-1, 1) if XT.ndim == 1 else XT
    typ = str(target_type).lower()
    if typ not in ("new", "same", "smooth", "future"):
        raise ValueError("target_type must be 'new', 'same', 'smooth' or 'future'.")
    common = dict(model_family=model_family, model_type=model_type, theta=theta,
                  params=params, sigma2=sigma2, distance_type=distance_type,
                  projection=projection, jitter=0.0, chunk_cols=chunk_cols)
    K, C, total = build_covariance_nn_nt(X, XT, **common)
    n, m = len(X), len(XT)
    _, independent, _ = build_covariance_nn_nt(XT[:1], XT[:1], **common)
    nugget = total - independent[0, 0]
    if nugget < -1.e-10 * max(1.0, abs(total)):
        raise ValueError("The model implies a negative nugget variance.")
    nugget = max(0., nugget)
    variance = np.full(m, total, dtype=float)
    if typ == "smooth":
        variance -= nugget
    if typ == "same":
        if same_observation_indices is None:
            raise ValueError("target_type='same' requires same_observation_indices.")
        raw = np.asarray(same_observation_indices)
        if (raw.shape != (m,) or not np.issubdtype(raw.dtype, np.integer)
                or np.any(raw < 0) or np.any(raw >= n)):
            raise ValueError("same_observation_indices must contain one valid integer observation index per target.")
        ii = raw.astype(int)
        if not np.array_equal(X[ii], XT):
            raise ValueError("Identity targets must have exactly the corresponding observation coordinates.")
        C[ii, np.arange(m)] += nugget
    elif same_observation_indices is not None:
        raise ValueError("same_observation_indices is only meaningful for target_type='same'.")
    if typ == "future":
        variance += _observation_error_variances(future_error_var, m, name="future_error_var")
    elif future_error_var is not None:
        raise ValueError("future_error_var applies only to target_type='future'.")
    K += _gaussian_error_covariance(obs_error_var, n, error_cov=obs_error_cov)
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and nonnegative.")
    K[np.diag_indices_from(K)] += float(jitter) * max(total, 1.)
    return K, C, variance


# -----------------------------------------------------------------------------
# Linear spatial supports (block/change-of-support covariance)
# -----------------------------------------------------------------------------

def _support_coordinates(coordinates, name):
    X = np.asarray(coordinates, float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all():
        raise ValueError(f'{name} must be nonempty finite (n,d) coordinates.')
    return X


def _support_weights(weights, n, *, name):
    """Rows are normalized quadrature or discrete averaging weights."""
    if weights is None:
        return np.eye(n)
    W = np.asarray(weights, float)
    if W.ndim == 1:
        W = W[None, :]
    if (W.ndim != 2 or W.shape[1]!=n or not len(W) or not np.isfinite(W).all()
            or np.any(W<0) or not np.allclose(W.sum(axis=1),1.,rtol=0,atol=1e-10)):
        raise ValueError(f'{name} must have nonnegative finite rows of length {n} summing to one.')
    return W


def _support_process_mask(kind, n, *, name):
    """Independent point nugget is retained on nodes marked 'new'."""
    k = np.asarray(kind)
    if k.ndim == 0:
        k = np.full(n, str(k))
    if k.shape != (n,) or not np.isin(k, ['new','smooth']).all():
        raise ValueError(f'{name} must be new/smooth or one such label per node.')
    return k == 'new'


def _support_model_covariance(X, T, common):
    K, C, total = build_covariance_nn_nt(X,T,**common)
    _, probe, _ = build_covariance_nn_nt(X[:1],X[:1],**common)
    b = total - probe[0,0]
    if b < -1e-10*max(abs(total),np.finfo(float).tiny):
        raise ValueError('The model implies a negative nugget.')
    return K,C,max(0.,b)


def support_covariance(coordinates, *, weights=None, target_type='smooth',
                       model_family='variogram', model_type='exponential', params=None,
                       theta=None, sigma2=None, distance_type='euclidean', projection='WGS84',
                       error_var=None, error_cov=None):
    """Covariance of specified weighted supports, excluding point nugget by default.

    Coordinate nodes are distinct process identities, even if colocated. Rows
    sharing a node index share that same process value. For a continuous
    spatial average use 'smooth'; for an average of discrete point values use
    'new'. Per-node labels allow mixed smooth/discrete supports. Error is on
    the support (row) scale and not added to each quadrature node.
    """
    X = _support_coordinates(coordinates,'coordinates')
    W = _support_weights(weights,len(X),name='weights')
    mask = _support_process_mask(target_type,len(X),name='target_type')
    common = dict(model_family=model_family,model_type=model_type,params=params,
                  theta=theta,sigma2=sigma2,distance_type=distance_type,projection=projection,jitter=0.)
    K,_,b = _support_model_covariance(X,X[:1],common)
    K.flat[::len(X)+1] -= b*(~mask)
    C = W @ K @ W.T
    C += _gaussian_error_covariance(error_var,len(W),error_cov=error_cov)
    return 0.5*(C+C.T)


def build_support_covariance_blocks(coords, targets, *, observation_weights=None,
                                    target_weights=None, observation_type='new',
                                    target_type='smooth', same_observation_indices=None,
                                    model_family='variogram', model_type='exponential',
                                    params=None, theta=None, sigma2=None,
                                    distance_type='euclidean', projection='WGS84',
                                    obs_error_var=None, obs_error_cov=None,
                                    future_error_var=None, future_error_cov=None,
                                    jitter=0., full_target_cov=False):
    """Aggregate the point covariance to observation and prediction supports.

    A and W have one row per support and one column per discretization node.
    Observations default to discrete values, targets to smooth averages.
    For a discrete identity target, same_observation_indices has one integer
    per target node: -1 = new identity, otherwise an observation node index.
    This permits shared process nuggets without inferring identity from location.
    Error variances/covariances are on the aggregated support scale. Providing
    future_error_* explicitly predicts a noisy support measurement.
    Returns K, C_ot, target variances (or full covariance if requested).
    Pointwise mode avoids constructing the full target-node covariance matrix.
    """
    X = _support_coordinates(coords,'coords'); T = _support_coordinates(targets,'targets')
    if X.shape[1]!=T.shape[1]: raise ValueError('Support dimensions differ.')
    A = _support_weights(observation_weights,len(X),name='observation_weights')
    W = _support_weights(target_weights,len(T),name='target_weights')
    mo = _support_process_mask(observation_type,len(X),name='observation_type')
    mt = _support_process_mask(target_type,len(T),name='target_type')
    common = dict(model_family=model_family,model_type=model_type,params=params,
                  theta=theta,sigma2=sigma2,distance_type=distance_type,projection=projection,jitter=0.)
    K, C, b = _support_model_covariance(X,T,common)
    K.flat[::len(X)+1] -= b*(~mo)
    ids = np.full(len(T),-1,dtype=int)
    if same_observation_indices is not None:
        ids = np.asarray(same_observation_indices)
        if ids.shape!=(len(T),) or not np.issubdtype(ids.dtype,np.integer) or np.any(ids < -1) or np.any(ids>=len(X)):
            raise ValueError('same_observation_indices must contain -1 or a valid observation-node index per target node.')
        j = np.flatnonzero(ids>=0)
        if not np.array_equal(X[ids[j]],T[j]) or not mo[ids[j]].all() or not mt[j].all():
            raise ValueError('Identities require matching coordinates and discrete process nodes.')
        C[ids[j],j] += b
    K = A @ K @ A.T
    K += _gaussian_error_covariance(obs_error_var,len(A),error_cov=obs_error_cov)
    if not np.isfinite(jitter) or jitter<0: raise ValueError('jitter must be finite and nonnegative.')
    K.flat[::len(A)+1] += jitter*max(1.,np.max(np.diag(K)))
    Cot = A @ C @ W.T

    def target_nodes(j):
        M,_,_ = build_covariance_nn_nt(T[j],T[j[:1]],**common)
        M.flat[::len(j)+1] -= b*(~mt[j])
        ii = ids[j]
        same = (ii[:,None]>=0) & (ii[:,None]==ii[None,:])
        np.fill_diagonal(same,False)
        M += b*same
        return M

    if full_target_cov:
        Ctt = W @ target_nodes(np.arange(len(T))) @ W.T
        Ctt += _gaussian_error_covariance(future_error_var,len(W),error_cov=future_error_cov)
        return K,Cot,0.5*(Ctt+Ctt.T)
    v = np.empty(len(W))
    for i,w in enumerate(W):
        j = np.flatnonzero(w)
        v[i] = w[j] @ target_nodes(j) @ w[j]
    v += _observation_error_variances(future_error_var,len(W),name='future_error_var')
    if future_error_cov is not None:
        v += np.diag(_gaussian_error_covariance(None,len(W),error_cov=future_error_cov))
    return K,Cot,v
