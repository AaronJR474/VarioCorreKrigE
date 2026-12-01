"""Shared 2D/3D directional geometry and experimental estimators.

The public fitters live in ``variofit`` and ``correfit``. This module keeps
spatial selection, automatic repeated-geometry reuse and directional plotting
in one place. Cartesian coordinates use East, North, Depth (positive down).

Directions are *undirected axes*: azimuth is clockwise from north (+y),
with 0 degrees north-south and 90 degrees east-west. A 3D dip is positive
below the horizontal (z is positive DOWN; negative z is upward). The
legacy selector uses a 3D circular double cone and perpendicular bandwidth;
optional dip tolerance and transverse bandwidths enable split 3D selection.

References
----------
Kim, J. and Deutsch, C. V. (2022). Calculation and Modeling of Variogram
Anisotropy. Geostatistics Lessons.
https://geostatisticslessons.com/lessons/variogramanisotropy

SciKit-GStat documentation, Directional Variograms.
https://scikit-gstat.readthedocs.io/en/latest/technical/direction.html

Geostatistics Lessons companion notebook, variogramanisotropy.ipynb.
"""

import warnings
from scipy.spatial import cKDTree
import hashlib
from itertools import chain
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import importlib
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

if __package__:
    _vf = importlib.import_module(".variofit", package=__package__)
else:
    _vf = importlib.import_module("variofit")


def _direction_specs(azimuth, dip, ndim):
    azs = np.atleast_1d(np.asarray(azimuth, dtype=float))
    dips = np.atleast_1d(np.asarray(dip, dtype=float))
    if dips.size == 1:
        dips = np.repeat(dips, azs.size)
    if dips.size != azs.size or azs.size == 0:
        raise ValueError("dip must be scalar or have the same length as azimuth.")
    if not np.isfinite(azs).all() or not np.isfinite(dips).all():
        raise ValueError("azimuth and dip must be finite.")
    if np.any((dips < -90) | (dips > 90)):
        raise ValueError("dip must lie within [-90, 90] degrees.")
    if ndim == 2 and np.any(dips != 0):
        raise ValueError("dip is only meaningful with 3D coordinates.")

    specs = []
    for az, dp in zip(azs, dips):
        az = float(az % 180.0) if ndim == 2 else float(az % 360.0)
        # Make (az,dip) and the reversed axis (-axis) equivalent in 3D.
        if ndim == 3 and dp < 0:
            az = (az + 180.0) % 360.0
            dp = -dp
        # For vertical axes azimuth is immaterial.
        if ndim == 3 and np.isclose(dp, 0.0):
            az = az % 180.0
        if ndim == 3 and np.isclose(dp, 90.0):
            az = 0.0
        key = (round(az, 10), round(float(dp), 10))
        if any(s['key'] == key for s in specs):
            raise ValueError(f"Duplicate directional axis: azimuth={az}, dip={dp}.")
        a, p = np.radians([az, dp])
        axis = np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p)])
        if ndim == 3:
            axis = np.r_[axis, np.sin(p)]
        label = f"Az {az:g}°" if ndim == 2 else f"Az {az:g}°, dip {float(dp):g}°"
        specs.append(dict(key=key, label=label, azimuth=az, dip=float(dp), axis=axis))
    return specs


def _direction_filter(delta, distance, axis, tolerance, bandwidth):
    """Undirected double-cone/sector membership with optional cylindrical bandwidth."""
    projection = np.abs(delta @ axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = projection / distance
    mask = (distance > 0) & (cosine >= np.cos(np.deg2rad(tolerance)) - 1e-12)
    if bandwidth is not None:
        perpendicular = np.sqrt(np.maximum(distance**2 - projection**2, 0.0))
        mask &= perpendicular <= bandwidth + 1e-10
    return mask


def _direction_filter_split(delta, distance, spec, tolerance, dip_tolerance,
                            horizontal_bandwidth, vertical_bandwidth):
    """3D rectangular-pyramid directional selection (undirected axis).

    Azimuth tolerance is measured in plan view. Dip tolerance is measured in
    the vertical plane through the target azimuth. Bandwidths constrain the
    two transverse components in that same axis-attached orthogonal frame.
    A vertical target has no identifiable azimuth: only dip tolerance applies.

    This is a GSLIB-style *separable* selection, not the original circular
    cone. It deliberately retains the package's total 3D lag-distance bins.
    """
    a = np.deg2rad(spec['azimuth'])
    p = np.deg2rad(spec['dip'])
    # Horizontal direction of target axis, horizontal transverse, and
    # perpendicular within its vertical plane. z is positive DOWN.
    along_h = delta[:, 0] * np.sin(a) + delta[:, 1] * np.cos(a)
    cross_h = delta[:, 0] * np.cos(a) - delta[:, 1] * np.sin(a)
    dz = delta[:, 2]
    horizontal_dist = np.hypot(along_h, cross_h)
    is_vertical = np.isclose(abs(spec['dip']), 90.0, atol=1e-10)
    eps = 1e-12

    if is_vertical:
        # At the pole, azimuth is undefined. Apply one polar dip window.
        dip_error = np.rad2deg(np.arctan2(horizontal_dist, np.abs(dz)))
        good = (distance > 0) & (dip_error <= dip_tolerance + 1e-10)
    else:
        az_error = np.rad2deg(np.arctan2(np.abs(cross_h), np.abs(along_h)))
        # For zero horizontal distance the azimuth is undefined. It can only
        # be retained by the dip window when that window includes vertical.
        az_ok = (az_error <= tolerance + 1e-10) | (horizontal_dist <= eps)
        sign_h = np.where(along_h >= 0, 1.0, -1.0)
        pair_dip = np.rad2deg(np.arctan2(sign_h * dz, np.abs(along_h)))
        # For exactly vertical separation, both h and -h describe one axis.
        pair_dip = np.where(horizontal_dist <= eps, 90.0, pair_dip)
        dip_difference = np.abs(pair_dip - spec['dip'])
        # Directed dip angles are equivalent under a 180-degree axis reversal.
        # This is essential near a vertical dip and for 90-degree tolerances.
        dip_error = np.minimum(dip_difference, 180.0 - dip_difference)
        good = (distance > 0) & az_ok & (dip_error <= dip_tolerance + 1e-10)

    # Component perpendicular to target horizontal azimuth.
    if horizontal_bandwidth is not None:
        # Vertical axes have no preferred horizontal azimuth.
        transverse = horizontal_dist if is_vertical else np.abs(cross_h)
        good &= transverse <= horizontal_bandwidth + 1e-10
    # Component perpendicular to target axis in its vertical (dip) plane.
    if vertical_bandwidth is not None:
        cross_v = dz * np.cos(p) - along_h * np.sin(p)
        transverse = horizontal_dist if is_vertical else np.abs(cross_v)
        good &= transverse <= vertical_bandwidth + 1e-10
    return good


def _geo_bearing_components(coords, i, j, horizontal_distance):
    """Great-circle bearing at pair midpoint, invariant to site ordering.

    Use the spherical chord tangent projected onto the local east/north plane
    at the great-circle midpoint. This avoids choosing an endpoint's local
    north as the reference frame, which would change the selected direction
    when the two sites are swapped. Distances remain variofit haversine km.
    """
    lat1, lon1 = np.deg2rad(coords[i, 0]), np.deg2rad(coords[i, 1])
    lat2, lon2 = np.deg2rad(coords[j, 0]), np.deg2rad(coords[j, 1])
    v1 = np.column_stack((np.cos(lat1) * np.cos(lon1),
                          np.cos(lat1) * np.sin(lon1), np.sin(lat1)))
    v2 = np.column_stack((np.cos(lat2) * np.cos(lon2),
                          np.cos(lat2) * np.sin(lon2), np.sin(lat2)))
    mid = v1 + v2
    norm_mid = np.linalg.norm(mid, axis=1)
    if np.any(norm_mid < 1e-12):
        raise ValueError('Antipodal points have no unique great-circle midpoint bearing.')
    mid /= norm_mid[:, None]
    horiz = np.hypot(mid[:, 0], mid[:, 1])
    if np.any(horiz < 1e-12):
        raise ValueError('A pair midpoint lies on a pole; azimuth is undefined.')
    east = np.column_stack((-mid[:, 1] / horiz, mid[:, 0] / horiz,
                             np.zeros_like(horiz)))
    north = np.cross(mid, east)
    tangent = v2 - v1
    e = np.sum(tangent * east, axis=1)
    n = np.sum(tangent * north, axis=1)
    angle = np.arctan2(e, n)
    return horizontal_distance * np.sin(angle), horizontal_distance * np.cos(angle)


def _input_groups(df, values, coordinates, values_col, coord_cols, index_col, mode):
    if mode not in ("index", "pool", "normal", "single"):
        raise ValueError("mode must be 'index' or 'pool'.")
    if df is None:
        if mode == 'pool':
            raise ValueError("mode='pool' requires df and index_col to prevent cross-group pairs.")
        if values is None or coordinates is None:
            raise ValueError("Supply (values, coordinates) or (df, values_col, coord_cols).")
        yield np.asarray(values, float).ravel(), np.asarray(coordinates, float)
        return
    if values_col is None or coord_cols is None:
        raise ValueError("DataFrame input requires values_col and coord_cols.")
    if mode in ('index', 'normal', 'single') and index_col is not None:
        if index_col not in df.columns:
            raise ValueError(f"index_col {index_col!r} is missing from df.")
        if df[index_col].nunique(dropna=True) > 1:
            raise ValueError("Multiple field IDs detected in index mode; use mode='pool' "
                             "to avoid constructing cross-realization pairs.")
    columns = [coord_cols] if isinstance(coord_cols, str) else list(coord_cols)
    if mode == 'pool':
        if index_col is None or index_col not in df:
            raise ValueError("mode='pool' requires an existing index_col (field/realization ID).")
        for _, part in df.groupby(index_col, sort=False, observed=True, dropna=True):
            yield part[values_col].to_numpy(float), part[columns].to_numpy(float)
    else:
        yield df[values_col].to_numpy(float), df[columns].to_numpy(float)


def _geometry_signature(coords):
    """Fingerprint an unordered 2D/3D site set without rounding coordinates.

    Invalid coordinates are excluded, as in the existing pair calculation.
    Duplicate coordinates are handled by the original per-field path, since a
    coordinate alone cannot distinguish repeated observations at one site.
    The digest is only a grouping hint; aligned coordinates are compared
    explicitly before geometry is reused.
    """
    good = np.all(np.isfinite(coords), axis=1)
    sites = np.asarray(coords[good], dtype=np.float64)
    if len(sites) < 2:
        return None
    order = np.lexsort(tuple(sites[:, j] for j in range(sites.shape[1] - 1, -1, -1)))
    sites = np.ascontiguousarray(sites[order])
    if np.any(np.all(sites[1:] == sites[:-1], axis=1)):
        return None
    # Normalize signed zero; +0 and -0 have equal spatial coordinates.
    sites[sites == 0.0] = 0.0
    return (sites.shape, hashlib.blake2b(sites.tobytes(), digest_size=16).digest())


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
    """Fit directional semivariograms for one field or pooled independent fields.

    All distances are computed before directional filtering. Only pairs within
    the *same* field are ever formed with mode='pool'. For Matheron, squared
    increments are accumulated directly into each lag bin; therefore the pool
    is weighted by pair counts, exactly as in ``variofitpool``.

    Parameters
    ----------
    df, values_col, coord_cols : DataFrame, str, sequence of str
        DataFrame input, analogous to ``variofitpool``. For geographic coords,
        ``coord_cols=(latitude, longitude)`` or ``(lat, lon, z)``. For Cartesian
        and Euclidean, use ``(x, y)`` or ``(x, y, z)``. At least 2 spatial
        coordinate dimensions are required. An alternative for mode='index'
        is ``values=...`` and ``coordinates=...`` as in ``variofit``.
    index_col : str or None
        Independent field/realization identifier; required for mode='pool'.
        Give each independent field a distinct ID. Geometry is detected from
        coord_cols, not from a separate rupture or geometry column.
    distance_type : {'geographic', 'geographical', 'cartesian', 'euclidean'}
        Geographic horizontal distances use the same haversine Earth radius
        (6371.227 km) as ``variofit``; other distances follow input units.
        In geographic 3D, z must be in km, or set vertical_scale=0.001 for m.
        z is positive DOWN; negative z denotes upward elevation.
    max_distance, bin_size : float
        Distance cutoff and equal-width experimental lag interval.
    estimator_type : {'Matheron', 'CressieHawkins', 'Dowd'}
        Same estimators as ``variofit``. Robust estimators retain individual
        increments in memory; Matheron accumulates streamed pair contributions.
    model_type : str or None
        Model from ``variofit.VARIOGRAM_MODELS``. None returns experimental
        variograms without fitting. Angular-lag models are not appropriate here.
    weight_fn, weight_params, xmax_factor, fix_nugget, fix_sill : optional
        Fitting options passed unchanged to ``variofit``'s binned-data fitter.
        ``weight_fn=None`` is ordinary least squares on non-empty lag bins.
        ``xmax_factor=None`` removes the upper range bound.
    azimuth : float or array_like
        Direction(s) clockwise from north, in degrees. The axes are undirected
        (0 and 180 equivalent in 2D), following geostatistical convention.
    dip : float or array_like, default 0
        3D axis inclination (positive downward). With dip_tolerance=None,
        ``tolerance`` retains its original 3D circular-cone meaning. For 2D,
        dip must be zero.
    tolerance : float, default 22.5
        Angular half-width in degrees, between 0 and 90. In legacy/cone mode
        this is the full 3D cone half-angle. In split mode it is the horizontal
        azimuth half-tolerance. A vertical 3D axis has no unique azimuth.
    bandwidth : float or None
        Legacy circular perpendicular bandwidth (in lag units); remains
        available in 2D and in 3D cone mode. Do not combine it with separate
        horizontal_bandwidth or vertical_bandwidth.
    dip_tolerance : float or None, default None
        Optional 3D dip half-tolerance (degrees). When provided, selection
        uses independent azimuth and dip windows instead of the legacy cone.
        With only separate bandwidths, the dip half-tolerance defaults to 90.
    horizontal_bandwidth, vertical_bandwidth : float or None
        Optional 3D transverse half-widths, in coordinate distance units.
        Horizontal is across the target azimuth in plan view; vertical is
        transverse to the target axis in its dip plane (not always dz).
        Both are maximum ABSOLUTE offsets, not full widths. For a vertical
        target axis both transverse bands reduce to radial horizontal offset,
        since azimuth is physically undefined at the vertical pole.
        mode : {'index', 'pool'}, default 'index'
        'index': one spatial field (optionally identified by index_col).
        'pool': combine within-group pairs across independent fields.
        The old 'normal' and 'single' values remain supported as aliases.
    plot, plot_path : bool, str or None
        Plot counts above experimental/fitted directional curves; save if path
        is given. Stacked count bars show memberships per direction, so the
        total may double-count pairs when direction tolerances overlap.
    balltree_leaf_size, max_neighbors, query_chunk_size : int or None
        Retain current ``variofit`` neighbourhood-search semantics. A finite
        ``max_neighbors`` produces an order-dependent approximation and disables
        automatic geometry reuse. ``query_chunk_size`` defaults to 64 to limit
        temporary pair arrays without removing pairs. It is safe to reduce it
        further for dense spatial networks. A finite ``max_neighbors`` is not
        supported for geographic 3D in this first test version.
    transform : {None, 'correlation'}
        Fits in semivariogram space, optionally returning correlation-form
        ordinates/parameters using the fitted sill, like ``variofit``.
    lag_repr : {'center', 'edge', 'upper'}
        Lag axis representation; truncated last bin is treated consistently
        with the current ``variofitpool`` lag-axis helper.
    on_error : {'raise', 'skip'}
        On a model optimization error, raise or keep experimental ordinates
        with NaN parameters and a warning. Empty directions are always kept.
    vertical_scale : float, default 1
        Multiply third geographic coordinate by this factor to obtain km.
        For example, 0.001 for borehole depths originally supplied in metres.

    Returns
    -------
    summary : pandas.DataFrame
        One row per direction with azimuth, dip, pair count, status, model
        parameters and R2 diagnostics.
    df_n_obs, df_gamma : pandas.DataFrame
        Wide lag-by-direction matrices, with first column 'h_lag'.
    results : dict
        Direction label -> (h_lag, n_obs, gamma, params, r2_wls, r2_ols),
        matching ``variofit``'s six-item per-fit result structure. For an
        empty/failed direction, params=None and R2 values are NaN.

    Notes
    -----
    This is *directional experimental estimation plus an independent isotropic
    model fit in each direction*. It is not yet a joint geometric-anisotropy
    covariance model, an anisotropic kriging model, or a 3D rotation/ellipsoid
    fitting routine. Outputs must not be treated as a jointly PSD model.

    The directional pair test uses a double cone/sector around each given
    axis. scikit-gstat uses a different Cartesian azimuth reference (east=0),
    so convert angles before comparing to its raw azimuth inputs.

    See Kim and Deutsch (2022), 'Calculation and Modeling of Variogram
    Anisotropy'; SciKit-GStat, 'Directional Variograms' (links in module header).
    """
    if max_distance is None or bin_size is None or not np.isfinite(max_distance) or not np.isfinite(bin_size) or max_distance <= 0 or bin_size <= 0:
        raise ValueError('max_distance and bin_size must be finite positive values.')
    if not (np.isscalar(tolerance) and np.isfinite(tolerance) and 0 <= tolerance <= 90):
        raise ValueError('tolerance must be in [0, 90] degrees.')
    if bandwidth is not None and (not np.isfinite(bandwidth) or bandwidth < 0):
        raise ValueError('bandwidth must be nonnegative or None.')
    if not np.isfinite(vertical_scale) or vertical_scale <= 0:
        raise ValueError('vertical_scale must be finite and positive.')
    for name, value in (('horizontal_bandwidth', horizontal_bandwidth),
                        ('vertical_bandwidth', vertical_bandwidth)):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be nonnegative or None.')
    if dip_tolerance is not None and (not np.isscalar(dip_tolerance)
                                      or not np.isfinite(dip_tolerance)
                                      or not 0 <= dip_tolerance <= 90):
        raise ValueError('dip_tolerance must be in [0, 90] or None.')
    if bandwidth is not None and (horizontal_bandwidth is not None or vertical_bandwidth is not None):
        raise ValueError('Use bandwidth (circular) OR the separate horizontal/vertical bandwidths.')
    if on_error not in ('raise', 'skip'):
        raise ValueError("on_error must be 'raise' or 'skip'.")
    dt = str(distance_type).lower().strip()
    if dt == 'geographical':
        dt = 'geographic'
    if dt not in ('geographic', 'cartesian', 'euclidean'):
        raise ValueError('Directional variograms require geographic or 2D/3D Cartesian coordinates, not 1D/angular lags.')
    if model_type is not None and (model_type not in _vf.VARIOGRAM_MODELS or model_type in ('damped_cosine_angle', 'angular_dissimilarity')):
        raise ValueError('model_type must be a distance-based variofit model or None.')
    if estimator_type not in ('Matheron', 'CressieHawkins', 'Dowd'):
        raise ValueError('Unknown estimator_type.')
    if transform not in (None, 'correlation'):
        raise ValueError("transform must be None or 'correlation'.")
    if transform == 'correlation' and model_type is None:
        raise ValueError("transform='correlation' requires a fitted model (model_type).")

    # Get the first group's coordinate dimensionality without materializing all groups.
    group_iter = _input_groups(df, values, coordinates, values_col, coord_cols, index_col, mode)
    first = next(group_iter, None)
    if first is None:
        raise ValueError('No fields were available for directional estimation.')
    first_values, first_coords = first
    if first_coords.ndim != 2 or first_coords.shape[1] not in (2, 3):
        raise ValueError('coordinates must have shape (n,2) or (n,3).')
    ndim = first_coords.shape[1]
    split_mode = (dip_tolerance is not None or horizontal_bandwidth is not None
                  or vertical_bandwidth is not None)
    if ndim == 2 and split_mode:
        raise ValueError('dip_tolerance and split bandwidths require 3D coordinates.')
    effective_dip_tolerance = 90.0 if dip_tolerance is None else float(dip_tolerance)
    specs = _direction_specs(azimuth, dip, ndim)

    def select_direction(delta, d, spec):
        if ndim == 3 and split_mode:
            return _direction_filter_split(delta, d, spec, tolerance, effective_dip_tolerance,
                                           horizontal_bandwidth, vertical_bandwidth)
        return _direction_filter(delta, d, spec['axis'], tolerance, bandwidth)
    if dt == 'geographic' and ndim == 3 and max_neighbors is not None:
        raise ValueError('max_neighbors is not supported for 3D geographic data; neighbour ordering would use only horizontal distances.')
    nmax = int(np.ceil(float(max_distance) / float(bin_size)))
    full_h = _vf._make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)
    direction_sum = {s['label']: np.zeros(nmax, float) for s in specs}
    direction_n = {s['label']: np.zeros(nmax, dtype=np.int64) for s in specs}
    robust_bins = None
    if estimator_type != 'Matheron':
        robust_bins = {s['label']: [[] for _ in range(nmax)] for s in specs}
    n_groups = 0

    def pairs_for_one_group(vals, coords):
        if coords.ndim != 2 or coords.shape[1] != ndim or coords.shape[0] != vals.size:
            raise ValueError('All fields must share the same coordinate dimension and values length.')
        valid = np.isfinite(vals) & np.all(np.isfinite(coords), axis=1)
        vals, coords = vals[valid], coords[valid]
        if vals.size < 2:
            return
        if dt == 'geographic':
            if np.any(np.abs(coords[:, 0]) > 90) or np.any(np.abs(coords[:, 1]) > 180):
                raise ValueError('Geographic coordinates must be (latitude, longitude) in degrees.')
            coords_h = coords[:, :2]
            pair_dt = 'geographic'
        else:
            coords_h = coords
            pair_dt = 'euclidean' if ndim == 3 else dt

        for i, j, d_h in _vf._iter_unique_balltree_pairs(
            coords_h, pair_dt, max_distance, bin_size,
            balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
            query_chunk_size=query_chunk_size,
        ):
            if dt == 'geographic':
                east, north = _geo_bearing_components(coords, i, j, d_h)
                delta = np.column_stack((east, north))
                if ndim == 3:
                    down = (coords[j, 2] - coords[i, 2]) * vertical_scale
                    delta = np.column_stack((east, north, down))
                    d = np.hypot(d_h, down)
                else:
                    d = d_h
            else:
                delta = coords[j] - coords[i]  # x=E, y=N, z=DOWN
                d = np.linalg.norm(delta, axis=1)

            keep = (d > 0) & (d <= max_distance + 32 * np.finfo(float).eps * max(1.0, max_distance))
            if not np.any(keep):
                continue
            i, j, d, delta = i[keep], j[keep], d[keep], delta[keep]
            bidx = np.minimum(np.floor(d / bin_size).astype(np.intp), nmax - 1)
            sq = 0.5 * (vals[i] - vals[j])**2
            abs_dz = None if estimator_type == 'Matheron' else np.abs(vals[i] - vals[j])
            for s in specs:
                mask = select_direction(delta, d, s)
                if not np.any(mask):
                    continue
                key = s['label']
                nb = np.bincount(bidx[mask], minlength=nmax)
                direction_n[key] += nb
                if estimator_type == 'Matheron':
                    direction_sum[key] += np.bincount(bidx[mask], weights=sq[mask], minlength=nmax)
                else:
                    for k in np.unique(bidx[mask]):
                        robust_bins[key][k].append(abs_dz[mask & (bidx == k)])

    n_reused_fields = 0
    n_geometry_searches = 0

    # Automatic reuse for the additive Matheron estimator. A finite neighbour
    # cap is excluded because its selected neighbours depend on row ordering
    # and which observations have finite values.
    if mode == 'pool' and df is not None and estimator_type == 'Matheron' and max_neighbors is None:
        if index_col is None or index_col not in df.columns:
            raise ValueError("mode='pool' requires an existing index_col (field/realization ID).")
        columns = [coord_cols] if isinstance(coord_cols, str) else list(coord_cols)
        gb = df.groupby(index_col, sort=False, observed=True, dropna=True)
        buckets = {}
        independent = []

        # Only small group IDs and geometry fingerprints are retained here,
        # not pair indices, distance matrices, or complete site/value arrays.
        for gid, part in gb:
            coords = part[columns].to_numpy(dtype=float)
            if coords.ndim != 2 or coords.shape[1] != ndim:
                raise ValueError('All fields must share the same coordinate dimension.')
            sig = _geometry_signature(coords)
            if sig is None:
                independent.append(gid)
            else:
                buckets.setdefault(sig, []).append(gid)
        del part, coords, first, group_iter

        def canonical_field(gid):
            """Load one field ordered by its exact finite site coordinates."""
            part = gb.get_group(gid)
            coords = part[columns].to_numpy(dtype=float)
            vals = part[values_col].to_numpy(dtype=float)
            good = np.all(np.isfinite(coords), axis=1)
            coords, vals = coords[good], vals[good]
            order = np.lexsort(tuple(coords[:, j] for j in range(ndim - 1, -1, -1)))
            return np.ascontiguousarray(coords[order]), vals[order]

        def reuse_fields(coords, fields):
            """Accumulate exact directional Matheron sums one pair chunk at a time."""
            if dt == 'geographic':
                if np.any(np.abs(coords[:, 0]) > 90) or np.any(np.abs(coords[:, 1]) > 180):
                    raise ValueError('Geographic coordinates must be (latitude, longitude) in degrees.')
                coords_h, pair_dt = coords[:, :2], 'geographic'
            else:
                coords_h, pair_dt = coords, ('euclidean' if ndim == 3 else dt)

            for i, j, d_h in _vf._iter_unique_balltree_pairs(
                coords_h, pair_dt, max_distance, bin_size,
                balltree_leaf_size=balltree_leaf_size, max_neighbors=None,
                query_chunk_size=query_chunk_size,
            ):
                if dt == 'geographic':
                    east, north = _geo_bearing_components(coords, i, j, d_h)
                    delta = np.column_stack((east, north))
                    if ndim == 3:
                        down = (coords[j, 2] - coords[i, 2]) * vertical_scale
                        delta = np.column_stack((east, north, down))
                        d = np.hypot(d_h, down)
                    else:
                        d = d_h
                else:
                    delta = coords[j] - coords[i]
                    d = np.linalg.norm(delta, axis=1)

                keep = (d > 0) & (d <= max_distance + 32 * np.finfo(float).eps * max(1.0, max_distance))
                if not np.any(keep):
                    continue
                i, j, d, delta = i[keep], j[keep], d[keep], delta[keep]
                bidx = np.minimum(np.floor(d / bin_size).astype(np.intp), nmax - 1)
                for s in specs:
                    mask = select_direction(delta, d, s)
                    if not np.any(mask):
                        continue
                    ia, ja, ba = i[mask], j[mask], bidx[mask]
                    key = s['label']
                    for vals in fields:
                        good = np.isfinite(vals[ia]) & np.isfinite(vals[ja])
                        if not np.any(good):
                            continue
                        ii, jj, bb = ia[good], ja[good], ba[good]
                        direction_n[key] += np.bincount(bb, minlength=nmax)
                        direction_sum[key] += np.bincount(
                            bb, weights=0.5 * (vals[ii] - vals[jj])**2, minlength=nmax
                        )

        total_groups = gb.ngroups
        progress = tqdm(total=total_groups, desc='Directional within-field pairs') if show_progress else None
        try:
            # The internal cap limits temporary value memory for very large
            # repeated-geometry ensembles. It does not omit any realization.
            max_fields_per_batch = 64
            for ids in buckets.values():
                for start in range(0, len(ids), max_fields_per_batch):
                    subset = ids[start:start + max_fields_per_batch]
                    if len(subset) == 1:
                        vals, coords = next(_input_groups(gb.get_group(subset[0]), None, None,
                                                          values_col, coord_cols, None, 'index'))
                        pairs_for_one_group(vals, coords)
                        n_geometry_searches += int(np.count_nonzero(
                            np.isfinite(vals) & np.all(np.isfinite(coords), axis=1)
                        ) >= 2)
                    else:
                        base, first_vals = canonical_field(subset[0])
                        fields = [first_vals]
                        equal = True
                        for gid in subset[1:]:
                            sites, vals = canonical_field(gid)
                            if not np.array_equal(sites, base):
                                equal = False
                                break
                            fields.append(vals)
                        if equal:
                            reuse_fields(base, fields)
                            n_geometry_searches += 1
                            n_reused_fields += len(subset)
                        else:
                            # A digest match alone is never sufficient to reuse geometry.
                            for gid in subset:
                                vals, coords = next(_input_groups(gb.get_group(gid), None, None,
                                                                  values_col, coord_cols, None, 'index'))
                                pairs_for_one_group(vals, coords)
                                n_geometry_searches += int(np.count_nonzero(
                                    np.isfinite(vals) & np.all(np.isfinite(coords), axis=1)
                                ) >= 2)
                        del base, first_vals, fields
                    n_groups += len(subset)
                    if progress is not None:
                        progress.update(len(subset))
            for gid in independent:
                vals, coords = next(_input_groups(gb.get_group(gid), None, None,
                                                  values_col, coord_cols, None, 'index'))
                pairs_for_one_group(vals, coords)
                n_geometry_searches += int(np.count_nonzero(
                    np.isfinite(vals) & np.all(np.isfinite(coords), axis=1)
                ) >= 2)
                n_groups += 1
                if progress is not None:
                    progress.update()
        finally:
            if progress is not None:
                progress.close()
    else:
        total_groups = df[index_col].nunique(dropna=True) if (df is not None and mode == 'pool') else 1
        all_groups = chain((first,), group_iter)
        if show_progress:
            all_groups = tqdm(all_groups, total=total_groups, desc='Directional within-field pairs')
        for vals, coords in all_groups:
            pairs_for_one_group(vals, coords)
            n_groups += 1
            n_geometry_searches += int(np.count_nonzero(
                np.isfinite(vals) & np.all(np.isfinite(coords), axis=1)
            ) >= 2)

    summary_rows = []
    df_n_obs = pd.DataFrame({'h_lag': full_h})
    df_gamma = pd.DataFrame({'h_lag': full_h})
    results = {}
    for s in specs:
        key = s['label']
        counts = direction_n[key]
        all_gamma = np.full(nmax, np.nan)
        populated = counts > 0
        if estimator_type == 'Matheron':
            all_gamma[populated] = direction_sum[key][populated] / counts[populated]
        else:
            fn = {'CressieHawkins': _vf.cressie_hawkins, 'Dowd': _vf.dowd}[estimator_type]
            for k in np.flatnonzero(populated):
                all_gamma[k] = float(fn(np.concatenate(robust_bins[key][k])))
        h_valid = full_h[populated].reshape(-1, 1)
        n_valid = counts[populated].astype(float).reshape(-1, 1)
        g_valid = all_gamma[populated].reshape(-1, 1)
        status = 'experimental_only' if model_type is None else 'ok'
        params, r2w, r2o = None, np.nan, np.nan
        g_out = g_valid
        if not np.any(populated):
            status = 'no_pairs'
        elif model_type is not None:
            try:
                h_valid, n_valid, g_out, params, r2w, r2o = _vf._fit_variogram_from_binned_data(
                    h_valid, n_valid, g_valid, model_type=model_type,
                    weight_fn=weight_fn, weight_params=weight_params,
                    xmax_factor=xmax_factor, fix_nugget=fix_nugget, fix_sill=fix_sill,
                    transform=transform, max_distance=max_distance, bin_size=bin_size,
                )
            except (RuntimeError, ValueError) as exc:
                if on_error == 'raise':
                    raise RuntimeError(f'Directional fit {key} failed: {exc}') from exc
                warnings.warn(f'Directional fit {key} failed: {exc}', RuntimeWarning)
                status = 'fit_failed'
        if transform == 'correlation' and status == 'fit_failed':
            # Keep experimental semivariance on failure; do not silently relabel it correlation.
            g_out = np.full_like(g_valid, np.nan)
        df_n_obs[key] = counts
        if transform is None or model_type is None:
            df_gamma[key] = all_gamma
        else:
            gfull = np.full(nmax, np.nan)
            if status == 'ok':
                gfull[populated] = np.asarray(g_out).ravel()
            df_gamma[key] = gfull
        results[key] = (h_valid, n_valid, g_out, params, float(r2w), float(r2o))
        summary_rows.append({
            'direction': key, 'azimuth': s['azimuth'], 'dip': s['dip'],
            'n_groups': n_groups, 'n_pairs': int(counts.sum()),
            'n_bins': int(populated.sum()), 'status': status,
            'r2_wls': r2w, 'r2_ols': r2o,
            **(params or {}),
        })

    summary = pd.DataFrame(summary_rows)
    summary.attrs['geometry_reused_fields'] = n_reused_fields
    summary.attrs['geometry_searches'] = n_geometry_searches
    if plot:
        plot_directional_variograms(
            df_n_obs, df_gamma, summary, model_type=model_type,
            transform=transform, bin_size=bin_size, max_distance=max_distance,
            estimator_type=estimator_type, plot_path=plot_path, distance_type=dt,
        )
    return summary, df_n_obs, df_gamma, results


def plot_directional_variograms(
    df_n_obs, df_gamma, summary, model_type="exponential",
    transform=None, bin_size=None, plot_path=None, title=None,
    distance_type=None, max_distance=None, estimator_type="Matheron",
):
    """Plot directional counts and fitted variograms using variofit's two-panel style.

    The upper panel stacks the number of pair memberships in each direction.
    A pair may be counted more than once if the directional windows overlap.
    The lower panel shows experimental ordinates and a fitted model per
    direction, with WLS and OLS R-squared values from the fitting summary.

    The model is drawn to max_distance, not the final nonempty lag bin.
    If max_distance is omitted, the upper edge of the regular bin grid is used.
    Bootstrap curves and uncertainty bands can be added to this plot later.

    Parameters
    ----------
    df_n_obs, df_gamma : pandas.DataFrame
        Wide tables returned by variofitdirect, with the 'h_lag' first column.
    summary : pandas.DataFrame
        Per-direction parameters, status, and fit statistics.
    model_type : str or None
        Model evaluated using the existing variofit parameter definitions.
    transform : {None, 'correlation'}
        Representation of experimental and fitted ordinates.
    bin_size, max_distance : float or None
        Bin width and requested maximum lag. Pass max_distance to ensure the
        fitted curves extend to the exact plot limit.
    estimator_type : str
        Semivariogram estimator (e.g., 'Matheron', 'CressieHawkins', 'Dowd').
    plot_path : str or Path or None
        Optional output figure path.
    title : str or None
        Optional title on the count panel.
    distance_type : str or None
        Geographic inputs label lag distance in kilometres.

    Returns
    -------
    fig, (ax_top, ax) : tuple
        Matplotlib figure and the top/bottom axes.
    """
    full_h = df_n_obs["h_lag"].to_numpy(dtype=float)
    dirs = [c for c in df_n_obs.columns if c != "h_lag"]
    if not len(full_h):
        raise ValueError("Cannot plot an empty lag grid.")

    if bin_size is None:
        bin_size = float(np.median(np.diff(full_h))) if len(full_h) > 1 else 1.0
    x_max = float(max_distance) if max_distance is not None else float(full_h[-1] + bin_size / 2.0)
    xfit = np.linspace(0.0, x_max, 1000)

    fig, (ax_top, ax) = plt.subplots(
        2, 1, figsize=(12, 7), dpi=200, sharex=True,
        gridspec_kw={"height_ratios": [1, 3], "hspace": 0.0},
    )
    colors = plt.get_cmap("tab10").colors
    bottom = np.zeros_like(full_h, dtype=float)
    legend_handles = []
    has_experimental = False

    for k, name in enumerate(dirs):
        color = colors[k % len(colors)]
        counts = df_n_obs[name].to_numpy(dtype=float)
        ax_top.bar(
            full_h, counts, bottom=bottom, width=bin_size / 2.0,
            color=color, edgecolor="black", linewidth=0.3, alpha=0.75,
            align="center",
        )
        bottom += counts

        gamma = df_gamma[name].to_numpy(dtype=float)
        shown = np.isfinite(gamma)
        if np.any(shown):
            has_experimental = True
            ax.plot(
                full_h[shown], gamma[shown], "o", color=color,
                markersize=5.5, markeredgecolor="black",
                markeredgewidth=0.45, zorder=5,
            )

        match = summary.loc[summary["direction"] == name]
        if model_type is not None and not match.empty and match["status"].iloc[0] == "ok":
            pars = match.iloc[0].to_dict()
            yfit = _vf._evaluate_model_from_params(model_type, xfit, pars, transform=transform)
            label = (f"{name}: Model, $R^2$ (WLS|OLS) = "
                     f"{float(pars['r2_wls']):.2f}|{float(pars['r2_ols']):.2f}")
            if transform is None:
                _vf._plot_variogram_model_piecewise(
                    ax, xfit, yfit, pars, color=color, lw=2.0, label=label,
                    zorder=4, show_zero_point=True,
                )
            else:
                _vf._plot_correlation_model_piecewise(
                    ax, xfit, yfit, pars, color=color, lw=2.0, label=label,
                    zorder=4, show_zero_point=True,
                )
        elif np.any(shown):
            legend_handles.append(Line2D(
                [0], [0], color=color, marker="o", linestyle="None",
                markeredgecolor="black", markersize=5.5,
                label=f"{name}: Experimental" if model_type is None else f"{name}: Fit unavailable",
            ))

    ax_top.set_ylabel("Number of Lags, N")
    ax_top.set_ylim(bottom=0)
    ax.set_ylabel(r"Correlation, $\rho$" if transform == "correlation"
                  else rf"Semivariance, $\gamma$ ({estimator_type})")
    lag_unit = " (km)" if distance_type in ("geographic", "geographical") else ""
    ax.set_xlabel("Lag distance" + lag_unit)
    ax.set_xlim(0, x_max)
    ax.set_ylim((-1.0, 1.0) if transform == "correlation" else (0, None))

    # Match variofit: major vertical dashed gridlines at representative lags.
    if full_h.size <= 200:
        ax.set_xticks(full_h)
        num_ticks = len(full_h)
        step = 1 if num_ticks <= 20 else (2 if num_ticks <= 50 else max(3, int(np.ceil(num_ticks / 20))))
        for j, tick in enumerate(ax.get_xticklabels()):
            if j % step:
                tick.set_visible(False)
    for a in (ax_top, ax):
        a.grid(False)
        a.xaxis.grid(True, which="major", linestyle="--", alpha=0.35)
    ax_top.tick_params(axis="x", which="both", labelbottom=False)

    # Keep one experimental key and one model/R2 entry per direction.
    handles, labels = ax.get_legend_handles_labels()
    if has_experimental and handles:
        legend_handles.insert(0, Line2D(
            [0], [0], color="black", marker="o", linestyle="None",
            markerfacecolor="white", markeredgecolor="black", markersize=5.5,
            label="Experimental",
        ))
    legend_handles.extend(handles)
    if legend_handles:
        ax.legend(handles=legend_handles, loc="best", fontsize=9, frameon=True)

    if title is not None:
        ax_top.set_title(title)
    fig.subplots_adjust(hspace=0.0)
    if plot_path is not None:
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    return fig, (ax_top, ax)


# ---------------------------------------------------------------------------
# Shared directional pair geometry for correlation estimation and joint models.
# ---------------------------------------------------------------------------
def _directional_pairs(coords, distance_type, max_distance, bin_size,
                       balltree_leaf_size=40, max_neighbors=None,
                       query_chunk_size=64, vertical_scale=1.0):
    """Yield ``(i, j, displacement, distance)`` in bounded BallTree chunks.

    Displacements use (East, North[, Depth]), with depth positive down.
    Geographic horizontal components use the same great-circle midpoint
    bearing and haversine distance as ``variofitdirect``. No neighbour pairs
    are removed except the existing distance and zero-separation rules.
    """
    coords = np.asarray(coords, dtype=float)
    ndim = coords.shape[1]
    dt = 'geographic' if distance_type == 'geographical' else distance_type
    if dt == 'geographic':
        coords_search, pair_dt = coords[:, :2], 'geographic'
        if ndim == 3 and max_neighbors is not None:
            raise ValueError('max_neighbors is unsupported in geographic 3D.')
    else:
        coords_search = coords
        pair_dt = 'euclidean' if ndim == 3 else dt
    eps = 32 * np.finfo(float).eps * max(1., float(max_distance))
    for i, j, dh in _vf._iter_unique_balltree_pairs(
        coords_search, pair_dt, max_distance, bin_size,
        balltree_leaf_size=balltree_leaf_size, max_neighbors=max_neighbors,
        query_chunk_size=query_chunk_size,
    ):
        if dt == 'geographic':
            east, north = _geo_bearing_components(coords, i, j, dh)
            delta = np.column_stack((east, north))
            if ndim == 3:
                depth = (coords[j, 2] - coords[i, 2]) * vertical_scale
                delta = np.column_stack((east, north, depth))
                d = np.hypot(dh, depth)
            else:
                d = dh
        else:
            delta = coords[j] - coords[i]
            d = np.linalg.norm(delta, axis=1)
        keep = (d > 0) & (d <= max_distance + eps)
        if np.any(keep):
            yield i[keep], j[keep], delta[keep], d[keep]


def _direction_selector(spec, ndim, tolerance, dip_tolerance, bandwidth,
                        horizontal_bandwidth, vertical_bandwidth):
    split = (dip_tolerance is not None or horizontal_bandwidth is not None
             or vertical_bandwidth is not None)
    if ndim == 2 and split:
        raise ValueError('Split dip/bandwidth selection requires 3D coordinates.')
    if bandwidth is not None and (horizontal_bandwidth is not None or vertical_bandwidth is not None):
        raise ValueError('Use circular bandwidth OR separate transverse bandwidths.')
    if split:
        if ndim == 3 and abs(spec['dip']) < 1.e-8 and dip_tolerance is None:
            warnings.warn(
                "Horizontal 3D directional selection uses a 90-degree dip tolerance "
                "when dip_tolerance=None. Vertical within-borehole pairs may enter "
                "horizontal bins even if a transverse bandwidth is specified. "
                "Set an explicit small dip_tolerance (e.g. 5 degrees), and an "
                "appropriate vertical_bandwidth for stratified deposits.",
                UserWarning, stacklevel=2)
        dtol = 90.0 if dip_tolerance is None else dip_tolerance
        return lambda delta, d: _direction_filter_split(
            delta, d, spec, tolerance, dtol,
            horizontal_bandwidth, vertical_bandwidth)
    return lambda delta, d: _direction_filter(delta, d, spec['axis'], tolerance, bandwidth)


def correfitdirect(
    df=None, values_col=None, index_col=None, coord_cols=None,
    distance_type='cartesian', max_distance=None, bin_size=None,
    correlation_type='pearsonr', model_type='exponential',
    weight_fn=None, weight_params=None, xmax_factor=2.0, fix_alpha=True,
    azimuth=0.0, tolerance=22.5, bandwidth=None, dip=0.0,
    mode='index', plot=False, plot_path=None, show_progress=False,
    balltree_leaf_size=40, max_neighbors=None,
    lag_repr='center', query_chunk_size=64, on_error='raise',
    values=None, coordinates=None, vertical_scale=1.0,
    dip_tolerance=None, horizontal_bandwidth=None, vertical_bandwidth=None,
):
    """Estimate and optionally fit directional auto-correlograms in 2D or 3D.

    Parameters
    ----------
    df, values_col, index_col, coord_cols : optional
        DataFrame input as for :func:`variofitdirect`. In ``mode='pool'``,
        ``index_col`` must identify *independent fields*. Pair observations
        across different fields are never combined before correlation moments.
    distance_type : {'cartesian', 'euclidean', 'geographic'}
        2D/3D coordinates, using East, North, Depth with positive depth down.
    correlation_type : {'pearsonr', 'uncentered pearsonr', 'spearman'}
        The exact existing ``correfit`` estimators. Pearson/uncentered Pearson
        accumulate pooled pair moments without storing the complete pair list.
        Spearman retains pair values for exact pooled ranking and may require
        large amounts of memory. At least three pairs are needed per lag bin.
    azimuth, dip : float or sequence
        Undirected target axes, clockwise from north and positive downward.
    tolerance, bandwidth : float or None
        The legacy 2D sector / 3D double-cone half-angle and perpendicular
        bandwidth. With ``dip_tolerance`` or split bandwidths, 3D selection
        uses independent azimuth/dip tolerances instead.
    dip_tolerance, horizontal_bandwidth, vertical_bandwidth : float or None
        Optional GSLIB-style split directional search controls (3D only).
    xmax_factor : float or None
        Upper range bound multiplier; ``None`` means no upper bound.
    fix_alpha : bool
        ``True`` forces a continuous correlation with alpha=1. ``False`` fits
        the positive-lag scale; the fitted model remains rho(0)=1.
    mode : {'index', 'pool'}
        Fit one field or pool within-field pair statistics across many fields.
    max_neighbors : int or None
        ``None`` retains all neighbours; a finite cap is approximate and may
        depend on the input row order.

    Returns
    -------
    summary, counts, correlations, results : tuple
        Same four-part structure as :func:`variofitdirect`. ``results`` maps
        directions to (h_lag, n_obs, rho, params, r2_wls, r2_ols). Each fitted
        ``params`` dictionary uses ``correfit``'s original parameter convention.

    Notes
    -----
    Ordered-endpoint Pearson and Spearman estimators are *not invariant* under
    row permutations. Pair orientation is kept exactly as in ``correfit``
    (lower input row index first); we deliberately do not reorder/reuse
    geometries across fields for these estimators. The resulting directional
    curves are diagnostics, not jointly valid covariance structures.
    """
    _cf = importlib.import_module('.correfit', package=__package__) if __package__ else importlib.import_module('correfit')
    dt = str(distance_type).lower().strip()
    if dt == 'geographical':
        dt = 'geographic'
    if dt not in ('cartesian', 'euclidean', 'geographic'):
        raise ValueError('Directional correlations require 2D/3D spatial coordinates.')
    if max_distance is None or bin_size is None or not np.isfinite(max_distance) or not np.isfinite(bin_size) or max_distance <= 0 or bin_size <= 0:
        raise ValueError('max_distance and bin_size must be finite and positive.')
    if correlation_type not in ('pearsonr', 'uncentered pearsonr', 'spearman'):
        raise ValueError('Unsupported correlation_type.')
    if model_type is not None and (model_type not in _cf.CORRELATION_MODELS or model_type in ('damped_cosine_angle', 'angular_dissimilarity')):
        raise ValueError('model_type must be a distance-based correlation kernel or None.')
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or not 0 <= tolerance <= 90:
        raise ValueError('tolerance must be within [0, 90] degrees.')
    if dip_tolerance is not None and (not np.isscalar(dip_tolerance) or not np.isfinite(dip_tolerance) or not 0 <= dip_tolerance <= 90):
        raise ValueError('dip_tolerance must be within [0, 90] degrees.')
    for key, value in [('bandwidth', bandwidth), ('horizontal_bandwidth', horizontal_bandwidth), ('vertical_bandwidth', vertical_bandwidth)]:
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f'{key} must be nonnegative or None.')
    if not np.isfinite(vertical_scale) or vertical_scale <= 0:
        raise ValueError('vertical_scale must be positive.')
    if on_error not in ('raise', 'skip'):
        raise ValueError("on_error must be 'raise' or 'skip'.")
    group_iter = _input_groups(df, values, coordinates, values_col, coord_cols, index_col, mode)
    first = next(group_iter, None)
    if first is None:
        raise ValueError('No input fields.')
    if first[1].ndim != 2 or first[1].shape[1] not in (2, 3):
        raise ValueError('Coordinates must have 2 or 3 columns.')
    ndim = first[1].shape[1]
    specs = _direction_specs(azimuth, dip, ndim)
    selectors = {s['label']: _direction_selector(s, ndim, tolerance, dip_tolerance, bandwidth,
                 horizontal_bandwidth, vertical_bandwidth) for s in specs}
    nmax = int(np.ceil(max_distance / bin_size))
    full_h = _vf._make_lag_axis(nmax, bin_size, lag_repr=lag_repr, max_distance=max_distance)
    fields = chain((first,), group_iter)
    if show_progress:
        ngrp = df[index_col].nunique(dropna=True) if df is not None and mode == 'pool' else 1
        fields = tqdm(fields, total=ngrp, desc='Directional within-field correlations')

    # [N, sum_x, sum_y, sum_x2, sum_y2, sum_xy] per direction and lag.
    moments = {s['label']: np.zeros((6, nmax), dtype=float) for s in specs}
    rank_samples = {s['label']: ([[] for _ in range(nmax)], [[] for _ in range(nmax)]) for s in specs} if correlation_type == 'spearman' else None
    n_groups = 0
    for vals, coords in fields:
        n_groups += 1
        if coords.shape[0] != vals.size or coords.shape[1] != ndim:
            raise ValueError('Different dimensionality or length in a field.')
        valid = np.isfinite(vals) & np.all(np.isfinite(coords), axis=1)
        vals, coords = vals[valid], coords[valid]
        if vals.size < 2:
            continue
        if dt == 'geographic' and (np.any(np.abs(coords[:, 0]) > 90) or np.any(np.abs(coords[:, 1]) > 180)):
            raise ValueError('Geographic coordinates must be latitude/longitude in degrees.')
        for i, j, delta, distance in _directional_pairs(coords, dt, max_distance, bin_size,
                balltree_leaf_size, max_neighbors, query_chunk_size, vertical_scale):
            bidx = np.minimum(np.floor(distance / bin_size).astype(np.intp), nmax-1)
            for spec in specs:
                name = spec['label']
                keep = selectors[name](delta, distance)
                if not np.any(keep):
                    continue
                bins = bidx[keep]
                x, y = vals[i[keep]], vals[j[keep]]
                m = moments[name]
                m[0] += np.bincount(bins, minlength=nmax)
                if rank_samples is None:
                    m[1] += np.bincount(bins, weights=x, minlength=nmax)
                    m[2] += np.bincount(bins, weights=y, minlength=nmax)
                    m[3] += np.bincount(bins, weights=x*x, minlength=nmax)
                    m[4] += np.bincount(bins, weights=y*y, minlength=nmax)
                    m[5] += np.bincount(bins, weights=x*y, minlength=nmax)
                else:
                    a, b = rank_samples[name]
                    for k in np.unique(bins):
                        use = bins == k
                        a[k].append(x[use]); b[k].append(y[use])
    df_n_obs = pd.DataFrame({'h_lag': full_h})
    df_rho = pd.DataFrame({'h_lag': full_h})
    rows, results = [], {}
    for spec in specs:
        name = spec['label']
        n, sx, sy, sx2, sy2, sxy = moments[name]
        result_rho = np.full(nmax, np.nan)
        if rank_samples is not None:
            aa, bb = rank_samples[name]
            for k in np.flatnonzero(n >= 3):
                x = np.concatenate(aa[k]); y = np.concatenate(bb[k])
                result_rho[k] = _cf.spearmanr_bin(x, y)
        else:
            valid = n >= 3
            if correlation_type == 'pearsonr':
                with np.errstate(divide='ignore', invalid='ignore'):
                    sxx = sx2 - sx*sx / n
                    syy = sy2 - sy*sy / n
                    num = sxy - sx*sy / n
                    tolx = 64 * np.finfo(float).eps * np.maximum(sx2, 1.0)
                    toly = 64 * np.finfo(float).eps * np.maximum(sy2, 1.0)
                    valid &= (sxx > tolx) & (syy > toly)
                    result_rho[valid] = num[valid] / np.sqrt(sxx[valid]*syy[valid])
            else:
                den = np.sqrt(sx2 * sy2)
                valid &= den > 0
                result_rho[valid] = sxy[valid] / den[valid]
        finite = np.isfinite(result_rho)
        result_rho[finite] = np.clip(result_rho[finite], -1., 1.)
        df_n_obs[name] = n.astype(np.int64)
        df_rho[name] = result_rho
        status = 'experimental_only' if model_type is None else 'ok'
        params, r2w, r2o = None, np.nan, np.nan
        keep = (n >= 3) & finite
        if not np.any(keep):
            status = 'no_pairs'
        elif model_type is not None:
            try:
                _, _, _, params, r2w, r2o = _cf._fit_correlation_from_binned_data(
                    full_h, n, result_rho, model_type=model_type,
                    weight_fn=weight_fn, weight_params=weight_params,
                    xmax_factor=xmax_factor, fix_alpha=fix_alpha)
            except (RuntimeError, ValueError) as exc:
                if on_error == 'raise':
                    raise RuntimeError(f'Directional correlation fit {name} failed: {exc}') from exc
                warnings.warn(f'Directional correlation fit {name} failed: {exc}', RuntimeWarning)
                status = 'fit_failed'
        results[name] = (full_h[keep].reshape(-1,1), n[keep].reshape(-1,1),
                         result_rho[keep].reshape(-1,1), params, float(r2w), float(r2o))
        rows.append({'direction': name, 'azimuth': spec['azimuth'], 'dip': spec['dip'],
                    'n_groups': n_groups, 'n_pairs': int(n.sum()), 'n_bins': int(np.count_nonzero(keep)),
                    'status': status, 'r2_wls': r2w, 'r2_ols': r2o, **(params or {})})
    summary = pd.DataFrame(rows)
    if plot:
        plot_directional_correlograms(df_n_obs, df_rho, summary, model_type=model_type,
                bin_size=bin_size, max_distance=max_distance, correlation_type=correlation_type,
                distance_type=dt, plot_path=plot_path)
    return summary, df_n_obs, df_rho, results


def plot_directional_correlograms(df_n_obs, df_rho, summary, model_type,
                                  bin_size, max_distance, correlation_type,
                                  distance_type, plot_path=None):
    """Plot directional correlograms in the established two-panel style."""
    _cf = importlib.import_module('.correfit', package=__package__) if __package__ else importlib.import_module('correfit')
    h = df_n_obs['h_lag'].to_numpy(float)
    fig, (top, ax) = plt.subplots(2, 1, figsize=(12,7), dpi=200,
        sharex=True, gridspec_kw={'height_ratios':[1,3], 'hspace':0.})
    colors = plt.get_cmap('tab10').colors
    bottom = np.zeros_like(h)
    shown = False
    for k, name in enumerate([c for c in df_n_obs if c != 'h_lag']):
        color = colors[k % len(colors)]
        counts = df_n_obs[name].to_numpy(float)
        top.bar(h, counts, width=bin_size/2, bottom=bottom, color=color,
                edgecolor='black', linewidth=0.3, alpha=0.75)
        bottom += counts
        rho = df_rho[name].to_numpy(float)
        valid = np.isfinite(rho)
        if np.any(valid):
            shown = True
            ax.plot(h[valid], rho[valid], 'o', ms=5.5, color=color,
                    mec='black', mew=0.45, zorder=5)
        match = summary.loc[summary['direction'] == name]
        if model_type is not None and not match.empty and match['status'].iloc[0] == 'ok':
            params = match.iloc[0].to_dict()
            theta = _cf.theta_from_params(params, model_type)
            x = np.linspace(0., max_distance, 1000)
            y = _cf.CORRELATION_MODELS[model_type](x, *theta)
            _cf._plot_correlation_model_piecewise(ax, x, y, params, color=color, lw=2,
                label=f"{name}: Model, $R^2$ (WLS|OLS) = {params['r2_wls']:.2f}|{params['r2_ols']:.2f}")
        elif np.any(valid):
            ax.plot([],[],color=color, marker='o', ls='None',label=f'{name}: Fit unavailable')
    handles, labels = ax.get_legend_handles_labels()
    if shown and handles:
        handles.insert(0, Line2D([0],[0], color='black', marker='o', linestyle='None',
            markerfacecolor='white', markeredgecolor='black', markersize=5.5,
            label='Experimental'))
    if handles:
        ax.legend(handles=handles, loc='best', fontsize=9)
    top.set_ylabel('Number of Lags, N')
    ax.set_ylabel(r'Correlation, $\rho$ (' + correlation_type + ')')
    ax.set_xlabel('Lag distance' + (' (km)' if distance_type=='geographic' else ''))
    ax.set_xlim(0., max_distance)
    ax.set_ylim(-1., 1.)
    ticks = h if len(h)<=200 else ax.get_xticks()
    if len(h)<=200:
        ax.set_xticks(ticks)
        step = 1 if len(h)<=20 else (2 if len(h)<=50 else max(3,int(np.ceil(len(h)/20))))
        for j,t in enumerate(ax.get_xticklabels()):
            if j % step: t.set_visible(False)
    for a in (top,ax):
        a.grid(False)
        a.xaxis.grid(True, which='major', ls='--', alpha=.35)
    top.tick_params(axis='x', labelbottom=False)
    fig.subplots_adjust(hspace=0.)
    if plot_path is not None:
        fig.savefig(plot_path, dpi=200, bbox_inches='tight')
    return fig, (top,ax)


# -----------------------------------------------------------------------------
# Geometry-conditioned fitting utilities (shared by anisofit and lmcfit).
#
# These retain EXACT selected-pair offsets and within-field memberships. The
# directional selector is authoritative here; no second geometry implementation.
# Kept private to the package; no additional fitting-geometry module needed.
# -----------------------------------------------------------------------------
def _fit_configs(directions, d, max_distance=None, bin_size=None):
    af = importlib.import_module(".anisofit", package=__package__) if __package__ else importlib.import_module("anisofit")  # delayed import avoids cycles
    return af._normalize_directions(directions, 0., 0., max_distance, bin_size,
        22.5, None, None, None, None, d, 'center')


def _fit_accumulate(offsets, data, kinds, start_bin, cfg, delta, dist, value, limit):
    mask=(dist <= cfg['max_distance']) & cfg['selector'](delta,dist)
    if not np.any(mask): return
    lag=np.minimum((dist[mask]/cfg['bin_size']).astype(int), cfg['nmax']-1)
    if sum(len(x) for x in offsets)+int(mask.sum()) > limit:
        raise MemoryError('Selected-pair limit exceeded: increase max_pair_records explicitly or narrow the search windows.')
    offsets.append(delta[mask]); data.append(value[mask]); kinds.append(lag+start_bin)


def fit_auto_pairs(coords, values, directions, *, max_pair_records=3_000_000):
    x=np.asarray(coords,float); z=np.asarray(values,float).ravel()
    if x.ndim!=2 or x.shape[1] not in (2,3) or len(z)!=len(x):
        raise ValueError('Coordinate/value dimensions do not agree.')
    if not (np.isfinite(x).all() and np.isfinite(z).all()):
        raise ValueError('Coordinates and values must be finite; filter missing data first.')
    cf=_fit_configs(directions,x.shape[1]); starts=np.cumsum([0]+[c['nmax'] for c in cf[:-1]])
    out_delta=[]; out_g=[]; out_bin=[]
    for i,j,dh,dist in _directional_pairs(x,'euclidean',max(c['max_distance'] for c in cf),
                    min(c['bin_size'] for c in cf),query_chunk_size=128):
        v=.5*(z[i]-z[j])**2
        for start,c in zip(starts,cf):
            _fit_accumulate(out_delta,out_g,out_bin,start,c,dh,dist,v,max_pair_records)
    if not out_delta:
        raise ValueError('No accepted within-variable pairs: inspect direction tolerances and lag windows.')
    offsets=np.concatenate(out_delta)
    empirical=np.concatenate(out_g)
    bin_idx=np.concatenate(out_bin)
    sizes=np.array([c['nmax'] for c in cf]); cnt=np.bincount(bin_idx,minlength=sizes.sum())
    observed=np.bincount(bin_idx,weights=empirical,minlength=sizes.sum())/np.maximum(cnt,1)
    h=np.concatenate([c['h'] for c in cf]); di=np.concatenate([np.full(c['nmax'],i) for i,c in enumerate(cf)])
    keep=cnt>0
    table=pd.DataFrame(dict(direction=di[keep].astype(int),label=[cf[i]['spec'].get('label',f'Direction {i}') for i in di[keep]],
            h_lag=h[keep],n_pairs=cnt[keep],value=observed[keep],bin=np.flatnonzero(keep)))
    return dict(delta=offsets, bin=bin_idx, counts=cnt, values=observed,
                table=table, keep=keep, directions=cf)


def fit_cross_pairs(primary_coords, primary_values, secondary_coords, secondary_values, directions,
                *, max_pair_records=3_000_000, center_primary=None, center_secondary=None):
    """Non-collocated C_12(h) = E[(Z1-m1)(Z2-m2)] with actual cross pairs.

    Cross covariance, *not* a cross-Matheron variogram: the latter would need
    both variables recorded at both endpoints and is not available on distinct
    spatial sampling supports. Means must be fixed/estimated intentionally.
    """
    xp=np.asarray(primary_coords,float); xs=np.asarray(secondary_coords,float)
    z=np.asarray(primary_values,float).ravel(); y=np.asarray(secondary_values,float).ravel()
    if xp.shape[1]!=xs.shape[1] or xp.shape[1] not in (2,3) or len(xp)!=len(z) or len(xs)!=len(y):
        raise ValueError('Incompatible cross-covariance data geometry.')
    if not (np.isfinite(xp).all() and np.isfinite(xs).all() and np.isfinite(z).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite data in cross covariance; screen first.')
    cf=_fit_configs(directions,xp.shape[1]); starts=np.cumsum([0]+[c['nmax'] for c in cf[:-1]])
    out_delta=[];out_val=[];out_bin=[]
    m1=float(np.mean(z) if center_primary is None else center_primary)
    m2=float(np.mean(y) if center_secondary is None else center_secondary)
    tree=cKDTree(xs)
    radius=max(c['max_distance'] for c in cf)
    for a in range(0,len(xp),64):
        neighbours=tree.query_ball_point(xp[a:a+64],radius)
        i=np.repeat(np.arange(a,a+len(neighbours)),[len(t) for t in neighbours])
        if not len(i):continue
        j=np.concatenate([np.asarray(t,dtype=int) for t in neighbours])
        delta=xs[j]-xp[i]
        dist=np.linalg.norm(delta,axis=1)
        good=dist>0
        delta,dist,i,j=delta[good],dist[good],i[good],j[good]
        v=(z[i]-m1)*(y[j]-m2)
        for start,c in zip(starts,cf):
            _fit_accumulate(out_delta,out_val,out_bin,start,c,delta,dist,v,max_pair_records)
    if not out_delta:raise ValueError('No cross-variable pairs in the requested directional windows.')
    delta=np.concatenate(out_delta);binidx=np.concatenate(out_bin);values=np.concatenate(out_val)
    cnt=np.bincount(binidx,minlength=sum(c['nmax'] for c in cf))
    moments=np.bincount(binidx,weights=values,minlength=len(cnt))/np.maximum(cnt,1)
    h=np.concatenate([c['h'] for c in cf]); dire=np.concatenate([np.full(c['nmax'],i) for i,c in enumerate(cf)])
    keep=cnt>0
    table=pd.DataFrame(dict(direction=dire[keep].astype(int),h_lag=h[keep],n_pairs=cnt[keep],
                            value=moments[keep],bin=np.flatnonzero(keep)))
    return dict(delta=delta,bin=binidx,counts=cnt,values=moments,
                keep=keep,table=table,directions=cf,means=(m1,m2))


def fit_bin_predict(predictions, group):
    counts=group['counts']
    means=np.bincount(group['bin'],weights=predictions,minlength=len(counts))/np.maximum(counts,1)
    return means[group['keep']]


def fit_weights(counts, method='ols'):
    n=np.asarray(counts,float)
    if method in ('ols',None):w=np.ones(len(n))
    elif method=='pairs':w=n.copy()
    elif method=='sqrt_pairs':w=np.sqrt(n)
    else:raise ValueError('weight_fn must be None/ols, pairs, or sqrt_pairs')
    return w/np.maximum(np.mean(w),1e-12)

# -----------------------------------------------------------------------------
# Stage D: reusable, value-independent geometry for Gaussian pair likelihood.
# Deliberately distinct from directional empirical variogram pair membership:
# a likelihood pair is included ONCE, not once per overlapping direction.
# -----------------------------------------------------------------------------
def select_likelihood_pairs(coordinates, *, labels=None, max_distance=np.inf,
                            max_neighbors=48, max_pairs=60000, random_state=42,
                            anchor_indices=None, pair_types=None):
    """Select unique unordered observation pairs on projected 2D/3D support.

    The pair graph is fixed before optimization and never depends on the values
    or fitted parameters. The optional ``labels`` are variable indices for an
    LMC, used to balance the *selection* across auto and cross-variable types;
    every type is allocated up to ``max_pairs // number_of_types`` pairs.
    Neighbours are queried *within each variable* so dense secondary samples
    cannot suppress scarce primary-secondary pairs. ``max_neighbors`` is per
    variable and per anchor; if it is None, all neighbours within max_distance
    are visited, which can be expensive and is intentionally opt-in.

    Returns a (n_pairs, 2) int array. Custom pair arrays may be supplied to the
    likelihood functions when a project requires a particular sampling design.
    No claim that a randomly sampled composite likelihood is identical to an
    all-pairs likelihood is made; inspect selection counts in diagnostics.
    """
    from scipy.spatial import cKDTree
    xx = np.asarray(coordinates, float)
    if xx.ndim != 2 or xx.shape[1] not in (2, 3) or not np.isfinite(xx).all():
        raise ValueError('Projected finite 2D or 3D coordinates are required.')
    n = len(xx)
    lab = np.zeros(n, dtype=int) if labels is None else np.asarray(labels, int)
    if lab.shape != (n,) or np.any(lab < 0):
        raise ValueError('labels must be nonnegative integers for every observation.')
    if max_neighbors is not None and int(max_neighbors) < 1:
        raise ValueError('max_neighbors must be positive or None.')
    if max_pairs < 1 or not np.isfinite(max_distance) and max_distance != np.inf:
        raise ValueError('Invalid pair limit or maximum distance.')
    if max_distance <= 0:
        raise ValueError('max_distance must be strictly positive.')
    anchors = np.arange(n) if anchor_indices is None else np.asarray(anchor_indices, int)
    if anchors.ndim != 1 or np.any(anchors < 0) or np.any(anchors >= n):
        raise ValueError('Invalid anchor_indices.')
    types = [(int(a), int(b)) for a in np.unique(lab)
             for b in np.unique(lab) if a <= b]
    if pair_types is not None:
        types = [tuple(sorted(map(int, p))) for p in pair_types]
        if len(types) != len(set(types)):
            raise ValueError('pair_types must be distinct.')
    rng = np.random.default_rng(random_state)
    buckets = []
    for a, b in types:
        ia = np.flatnonzero(lab == a)
        ib = np.flatnonzero(lab == b)
        if not len(ia) or not len(ib):
            continue
        tree = cKDTree(xx[ib])
        source = np.intersect1d(anchors, ia, assume_unique=False)
        # With restricted anchors, for cross types also query the opposite
        # direction so target variables with few anchors remain represented.
        candidates = []
        def query(src, dest, dest_tree):
            if not len(src): return
            if max_neighbors is None:
                for idx in src:
                    for jj in dest_tree.query_ball_point(xx[idx], max_distance):
                        j = int(dest[jj])
                        if idx != j: candidates.append((min(int(idx), j), max(int(idx), j)))
            else:
                kk = min(len(dest), int(max_neighbors) + (a == b))
                dd, js = dest_tree.query(xx[src], k=kk,
                                         distance_upper_bound=max_distance)
                js = np.atleast_2d(js) if len(src) > 1 else np.asarray(js).reshape(1, -1)
                for idx, row in zip(src, js):
                    for jj in row:
                        if jj < len(dest):
                            j = int(dest[jj])
                            if idx != j: candidates.append((min(int(idx), j), max(int(idx), j)))
        query(source, ib, tree)
        if a != b:
            opposite = np.intersect1d(anchors, ib, assume_unique=False)
            query(opposite, ia, cKDTree(xx[ia]))
        if not candidates:
            continue
        edges = np.unique(np.asarray(candidates, dtype=np.int64), axis=0)
        buckets.append((a, b, edges))
    if not buckets:
        raise ValueError('No eligible pairs; widen max_distance or selection.')
    # Deterministic approximate equal type allocations, no silent loss of a
    # scarce auto/cross component behind the exhaustive component's density.
    quota = max(1, int(max_pairs) // len(buckets))
    chosen = []
    for a, b, edges in buckets:
        if len(edges) > quota:
            edges = edges[rng.choice(len(edges), quota, replace=False)]
        chosen.append(edges)
    edges = np.vstack(chosen)
    if len(edges) > max_pairs:
        edges = edges[:max_pairs]
    return edges[np.lexsort((edges[:, 1], edges[:, 0]))]
