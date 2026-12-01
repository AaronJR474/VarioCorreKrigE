"""Joint 2D/3D geometric-anisotropy models and geometry-conditioned OLS/WLS.

This module fits valid single and nested anisotropic covariance models.
Directional OLS/WLS averages theoretical semivariances over the *actual*
contributing pairs, without replacing finite directional windows by nominal
lag axes. ML/REML and pairwise Gaussian composite likelihood evaluate those
same covariance kernels on the original observations. The estimators remain
separate statistical objectives and share an editable model representation.

Coordinates are (East, North[, Depth]); positive Depth and positive dip are
DOWN. For geographic input, geographic directional fitting is available through ``variofitdirect``.
For a positive-semidefinite anisotropic covariance model, fit in a projected
Cartesian system with consistent metric units (e.g. NZTM2000 for New Zealand).

References
----------
Kim, J., & Deutsch, C. V. (2022). Calculation and Modeling of Variogram
Anisotropy. https://geostatisticslessons.com/lessons/variogramanisotropy
Deutsch, J. L. (2015). Experimental Variogram Tolerance Parameters.
https://geostatisticslessons.com/lessons/variogramparameters
Müller et al. (2022). GSTools v1.3: a toolbox for geostatistical modelling in
Python. Geoscientific Model Development, 15, 3161–3182.
https://doi.org/10.5194/gmd-15-3161-2022
"""

from __future__ import annotations

import importlib
import tempfile
import hashlib
import warnings
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from tqdm.auto import tqdm

if __package__:
    _vf = importlib.import_module('.variofit', package=__package__)
    _du = importlib.import_module('.aniso_utils', package=__package__)
else:
    _vf = importlib.import_module('variofit')
    _du = importlib.import_module('aniso_utils')

_VALID_MODELS = ('spherical', 'exponential', 'gaussian', 'cubic',
                 'powered_exponential', 'matern')


def principal_frame(azimuth, dip=0.0, roll=0.0, spatial_dim=2):
    """Return the columns of an orthonormal anisotropy frame.

    Azimuth is clockwise from north. Dip is positive downward; roll rotates
    the intermediate and tertiary axes around the major axis. ``(azimuth,
    dip, roll)`` describes the orientation, not an additional covariance term.
    The 2D frame is (major, minor); the 3D frame is
    (major, intermediate, tertiary). Equivalent signed/rotated frames produce
    the same covariance ellipsoid.
    """
    a, p, w = np.deg2rad([azimuth, dip, roll])
    if spatial_dim == 2:
        if dip != 0 or roll != 0:
            raise ValueError('dip and roll must be zero in 2D.')
        return np.array([[np.sin(a), np.cos(a)],
                         [np.cos(a), -np.sin(a)]])
    if spatial_dim != 3:
        raise ValueError('spatial_dim must be 2 or 3.')
    major = np.array([np.sin(a)*np.cos(p), np.cos(a)*np.cos(p), np.sin(p)])
    intermediate0 = np.array([np.cos(a), -np.sin(a), 0.0])
    tertiary0 = np.cross(major, intermediate0)
    intermediate = np.cos(w)*intermediate0 + np.sin(w)*tertiary0
    tertiary = np.cross(major, intermediate)
    return np.column_stack([major, intermediate, tertiary])


def _check_params(params, model_type):
    if model_type not in _VALID_MODELS:
        raise ValueError(f'Unknown or unsupported covariance kernel: {model_type!r}.')
    d = int(params['spatial_dim'])
    if d not in (2, 3):
        raise ValueError('spatial_dim must be 2 or 3.')
    rkeys = ['r_major', 'r_minor'] if d == 2 else ['r_major', 'r_intermediate', 'r_tertiary']
    ranges = np.array([params[k] for k in rkeys], float)
    if not np.all(np.isfinite(ranges)) or np.any(ranges <= 0) or np.any(np.diff(ranges) > 1.e-10):
        raise ValueError('Principal ranges must be positive and ordered major >= intermediate >= tertiary.')
    c0, b = float(params['c0']), float(params['b'])
    if not np.isfinite(c0) or not np.isfinite(b) or c0 <= 0 or b < 0:
        raise ValueError('c0 must be positive and b nonnegative.')
    return d, ranges


def _structural_correlation(q, model_type, params):
    """Unit-variance isotropic kernel at normalized anisotropic lag q."""
    if model_type == 'powered_exponential':
        beta = float(params.get('beta', 1.0))
        if not 0 < beta <= 2:
            raise ValueError('beta must satisfy 0 < beta <= 2.')
        gamma = _vf.powered_exponential(q, r=1.0, c0=1.0, beta=beta, b=0.0)
    elif model_type == 'matern':
        smooth = float(params.get('s', 0.5))
        if smooth <= 0:
            raise ValueError('Matérn s must be positive.')
        gamma = _vf.matern(q, r=1.0, c0=1.0, s=smooth, b=0.0)
    else:
        gamma = _vf.VARIOGRAM_MODELS[model_type](q, r=1.0, c0=1.0, b=0.0)
    return 1.0 - np.asarray(gamma, dtype=float)


def normalized_lag(displacements, params):
    """Anisotropic normalized distance for 2D/3D physical separation vectors.

    The shape of the last axis must equal ``params['spatial_dim']``. This metric
    can be used for anisotropic neighbour searches in later kriging integration.
    """
    d, ranges = _check_params(params, 'exponential')
    delta = np.asarray(displacements, dtype=float)
    if delta.shape[-1] != d:
        raise ValueError('Displacements have an incompatible spatial dimension.')
    frame = principal_frame(params['azimuth'], params.get('dip', 0.0),
                            params.get('roll', 0.0), d)
    return np.linalg.norm((delta @ frame) / ranges, axis=-1)


def transform_coordinates(coordinates, params):
    """Map projected 2D/3D coordinates into the unit-range anisotropy frame.

    The Euclidean distance between transformed locations equals the normalized
    anisotropic separation used by ``covariance``. Coordinates must be (East,
    North[, Depth]), using one common linear unit and positive depth downward.
    The transform is suitable for BallTree neighbourhood searches. Geographic
    latitude/longitude must first be projected into a Cartesian coordinate system.
    """
    d, ranges = _check_params(params, 'exponential')
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != d:
        raise ValueError(f'coordinates must have shape (n, {d}).')
    frame = principal_frame(params['azimuth'], params.get('dip', 0.0),
                            params.get('roll', 0.0), d)
    return (coords @ frame) / ranges


def covariance(displacements, params, model_type, same_observation=None):
    """Evaluate a valid stationary anisotropic covariance for an offset array.

    ``same_observation`` identifies diagonal/self covariance. With None, an
    exact zero offset is treated as a self-pair, matching the original
    ``correfit`` model convention. For a covariance matrix, ALWAYS pass an
    explicit diagonal identity mask: distinct co-located observations share
    only the structured covariance and never the independent nugget.
    """
    _check_params(params, model_type)
    delta = np.asarray(displacements, dtype=float)
    if same_observation is None:
        same_observation = np.all(delta == 0, axis=-1)
    q = normalized_lag(delta, params)
    structured = float(params['c0']) * _structural_correlation(q, model_type, params)
    return structured + np.asarray(same_observation, dtype=float) * float(params['b'])


def semivariogram(displacements, params, model_type, same_observation=None):
    """Evaluate an anisotropic semivariogram at physical separation vectors.

    By default an exact zero separation has gamma=0, matching ``variofit``'s
    convention. To represent two *distinct* colocated observations with an
    independent nugget, pass ``same_observation=False``; that yields gamma=b
    at zero spatial separation. Nonzero offsets always include the nugget.
    """
    _check_params(params, model_type)
    delta = np.asarray(displacements, dtype=float)
    q = normalized_lag(delta, params)
    base = float(params['c0']) * (1.0 - _structural_correlation(q, model_type, params))
    if same_observation is None:
        independent = np.any(delta != 0, axis=-1)
    else:
        independent = ~np.asarray(same_observation, dtype=bool)
    return base + np.asarray(independent, dtype=float)*float(params['b'])


def correlation(displacements, params, model_type, same_observation=None):
    """Stationary correlation from the structured and nugget variance.

    The zero-lag/self value is 1 when ``same_observation`` is omitted or
    True. Correlation between *distinct* colocated observations is
    ``c0/(c0+b)``, not 1; pass ``same_observation=False`` in that case.
    For covariance matrices provide the explicit diagonal mask.
    """
    variance = float(params['c0']) + float(params['b'])
    return covariance(displacements, params, model_type, same_observation) / variance


def nested_covariance(displacements, params, same_observation=None):
    """Covariance of a nonnegative sum of valid 2D/3D spatial structures.

    ``params`` has a list ``structures`` of dictionaries with ``model_type``
    and an ordinary editable ``params`` dictionary from anisofit. Distinct
    structures may have different families, orientations, ranges, partial
    sills and nugget contributions. Optional outer ``b`` adds independent
    nugget variance. The result is positive semidefinite whenever the
    component correlation kernels are valid and each variance is nonnegative.
    """
    specs = params.get('structures') if isinstance(params,dict) else None
    if not isinstance(specs, (list, tuple)) or not specs:
        raise ValueError('Nested models require a nonempty structures list.')
    delta = np.asarray(displacements, float)
    dim = int(params.get('spatial_dim', specs[0]['params']['spatial_dim']))
    if dim not in (2,3) or delta.shape[-1] != dim:
        raise ValueError('Nested displacement coordinates have incompatible dimension.')
    if same_observation is None:
        same_observation = np.all(delta == 0, axis=-1)
    result = np.zeros(delta.shape[:-1], dtype=float)
    for item in specs:
        model_type = item['model_type']
        component = item['params']
        if int(component['spatial_dim']) != dim:
            raise ValueError('All nested structures must use the same dimension.')
        # A nested partial sill may be exactly zero. Validate its geometry
        # using a positive unit amplitude, then omit the inactive component.
        if float(component['c0']) < 0 or float(component.get('b', 0.0)) < 0:
            raise ValueError('Nested partial sills and nugget contributions must be nonnegative.')
        if float(component['c0']) == 0 and float(component.get('b', 0.0)) == 0:
            _check_params({**component, 'c0': 1.0}, model_type)
            continue
        if float(component['c0']) == 0:
            _check_params({**component, 'c0': 1.0}, model_type)
            result += np.asarray(same_observation, dtype=float) * float(component['b'])
            continue
        result += covariance(delta, component, model_type,
                             same_observation=same_observation)
    b = float(params.get('b', 0.0))
    if not np.isfinite(b) or b < 0:
        raise ValueError('The optional nested nugget b must be nonnegative.')
    return result + np.asarray(same_observation, float)*b


def nested_variance(params):
    """Total marginal variance of a nested model, including nugget."""
    specs = params['structures']
    return float(params.get('b',0.0)) + sum(
        float(s['params']['c0']) + float(s['params'].get('b',0.0))
        for s in specs)


def _normalize_directions(directions, azimuth, dip, max_distance, bin_size,
                          tolerance, dip_tolerance, bandwidth,
                          horizontal_bandwidth, vertical_bandwidth,
                          spatial_dim, lag_repr):
    """Create per-direction search specifications, including separate lag grids."""
    if directions is None:
        if max_distance is None or bin_size is None:
            raise ValueError('Specify max_distance and bin_size, or supply directions.')
        base = _du._direction_specs(azimuth, dip, spatial_dim)
        configs = [dict(azimuth=s['azimuth'], dip=s['dip'], max_distance=max_distance,
                        bin_size=bin_size, tolerance=tolerance, dip_tolerance=dip_tolerance,
                        bandwidth=bandwidth, horizontal_bandwidth=horizontal_bandwidth,
                        vertical_bandwidth=vertical_bandwidth) for s in base]
    else:
        configs = [dict(v) for v in directions]
        if not configs:
            raise ValueError('directions must not be empty.')
    out = []
    for k, cfg in enumerate(configs):
        for key, default in (('dip', 0.0), ('tolerance', tolerance),
                             ('dip_tolerance', dip_tolerance), ('bandwidth', bandwidth),
                             ('horizontal_bandwidth', horizontal_bandwidth),
                             ('vertical_bandwidth', vertical_bandwidth),
                             ('max_distance', max_distance), ('bin_size', bin_size)):
            cfg.setdefault(key, default)
        if cfg.get('azimuth') is None:
            raise ValueError('Every direction needs azimuth.')
        if cfg['max_distance'] is None or cfg['bin_size'] is None or not np.isfinite(cfg['max_distance']) or not np.isfinite(cfg['bin_size']) or cfg['max_distance'] <= 0 or cfg['bin_size'] <= 0:
            raise ValueError('Each direction needs finite positive max_distance and bin_size.')
        if not 0 <= cfg['tolerance'] <= 90:
            raise ValueError('tolerance must be in [0,90].')
        if cfg['dip_tolerance'] is not None and not 0 <= cfg['dip_tolerance'] <= 90:
            raise ValueError('dip_tolerance must be in [0,90].')
        for key in ('bandwidth','horizontal_bandwidth','vertical_bandwidth'):
            value=cfg[key]
            if value is not None and (not np.isfinite(value) or value<0):
                raise ValueError(f'{key} must be nonnegative or None.')
        spec = _du._direction_specs(cfg['azimuth'], cfg['dip'], spatial_dim)[0]
        cfg.update(spec=spec, key=f'dir_{k}', nmax=int(np.ceil(cfg['max_distance']/cfg['bin_size'])))
        cfg['selector'] = _du._direction_selector(spec, spatial_dim, cfg['tolerance'],
            cfg['dip_tolerance'], cfg['bandwidth'], cfg['horizontal_bandwidth'],
            cfg['vertical_bandwidth'])
        cfg['h'] = _vf._make_lag_axis(cfg['nmax'], cfg['bin_size'],
                                     lag_repr=lag_repr, max_distance=cfg['max_distance'])
        cfg['count'] = np.zeros(cfg['nmax'], np.int64)
        cfg['sumsq'] = np.zeros(cfg['nmax'], np.float64)
        out.append(cfg)
    return out


def _parameter_seed(initial, spatial_dim, max_distance, empirical_variance,
                    fix_sill, fix_nugget, fit_orientation):
    """Construct bounded optimizer starts while enforcing ordered ranges."""
    maxr = max(max_distance, 1.e-6)
    initial = {} if initial is None else dict(initial)
    initial.setdefault('r_major', maxr * 0.7)
    if spatial_dim == 2:
        initial.setdefault('r_minor', initial['r_major'] * 0.4)
        rkeys = ('r_major', 'r_minor')
        angle_names = ('azimuth',)
    else:
        initial.setdefault('r_intermediate', initial['r_major'] * 0.6)
        initial.setdefault('r_tertiary', initial['r_intermediate'] * 0.5)
        rkeys = ('r_major', 'r_intermediate', 'r_tertiary')
        angle_names = ('azimuth', 'dip', 'roll')
    initial.setdefault('azimuth', 0.0)
    initial.setdefault('dip', 0.0)
    initial.setdefault('roll', 0.0)
    initial.setdefault('c0', 1.0 if fix_sill else max(empirical_variance,1.e-5))
    initial.setdefault('b', 0.0)
    r = [float(initial[k]) for k in rkeys]
    if any(not np.isfinite(x) or x<=0 for x in r):
        raise ValueError('Initial ranges must be positive.')
    if any(r[i]<r[i+1] for i in range(len(r)-1)):
        raise ValueError('Initial principal ranges must be ordered.')
    x = [np.log(r[0])] + [np.log(max(r[i]/r[i-1],1.e-8)) for i in range(1,len(r))]
    lb = [np.log(maxr*1e-7)]+[-18.]*(len(r)-1)
    ub = [np.log(maxr*1e5)]+[0.]*(len(r)-1)
    if not fix_sill:
        x.append(np.log(max(float(initial['c0']),1e-9))); lb.append(-22.); ub.append(22.)
    if not fix_nugget:
        if fix_sill:
            x.append(float(np.clip(initial['b'],0.,1.-1.e-7)))
            lb.append(0.); ub.append(1.-1.e-8)
        else:
            x.append(max(float(initial['b']),0.)); lb.append(0.); ub.append(1e6)
    if fit_orientation:
        for key in angle_names:
            lo,hi = ((0,180) if key=='azimuth' and spatial_dim==2 else
                     ((0,360) if key=='azimuth' else ((-89.999,89.999) if key=='dip' else (-180,180))))
            x.append(np.clip(float(initial[key]),lo+1e-8,hi-1e-8))
            lb.append(lo); ub.append(hi)
    return np.asarray(x,float), (np.asarray(lb,float),np.asarray(ub,float)), initial, rkeys, angle_names


def _unpack(x, seed, range_keys, angle_names, fit_orientation, fix_sill, fix_nugget, spatial_dim):
    p = dict(seed)
    n=len(range_keys)
    ranges = [float(np.exp(x[0]))]
    for v in x[1:n]:
        ranges.append(ranges[-1]*float(np.exp(v)))
    for key,v in zip(range_keys,ranges): p[key]=v
    i=n
    if not fix_sill:
        p['c0']=float(np.exp(x[i])); i+=1
    if not fix_nugget:
        p['b']=float(x[i]); i+=1
    else:
        p['b']=0.
    if fix_sill:
        p['c0']=1.-p['b']
    if fit_orientation:
        for key in angle_names:
            p[key]=float(x[i]);i+=1
    p['spatial_dim']=int(spatial_dim)
    # Do not include model_type in params; this is a separate downstream input.
    return {k:p[k] for k in ('spatial_dim',*range_keys,'azimuth','dip','roll','c0','b',
                              *[k for k in ('beta','s') if k in p])}



def plot_anisofit(params, diagnostics, *, axes=None):
    """Plot joint anisotropy using the familiar directional-variogram layout.

    The top panel shows accepted pair counts for each direction; the lower
    panel shows Matheron experimental ordinates and continuous *nominal-axis*
    model curves. Unlike the fitting objective, those curves are not averages
    over the physical pair offsets contributing to the bins. Different
    directions can have different lag spacings and maximum lags. Independent
    fields contribute within-field pairs only. No new fitting is performed.

    Parameters
    ----------
    params : dict
        Joint single-structure covariance parameters returned by ``anisofit``.
    diagnostics : dict
        ``anisofit`` diagnostics, containing experimental counts and the
        nominal directional search specifications.
    axes : pair of matplotlib Axes, optional
        Existing top and bottom axes to draw on. If omitted, a matching pair
        is created. All other styling can be edited on the returned axes.

    Returns
    -------
    fig, (ax_counts, ax_variogram) : tuple
        Editable Matplotlib figure and its two axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if 'directions' not in diagnostics:
        raise ValueError('Expected anisofit diagnostics with directional specifications.')
    dirs=diagnostics['directions']
    empirical=diagnostics['experimental']
    if axes is None:
        fig,(top,ax)=plt.subplots(2,1,figsize=(11,7),dpi=160,sharex=True,
                                  gridspec_kw={'height_ratios':(1,3),'hspace':0.0})
    else:
        top,ax=axes
        fig=top.figure
        if ax.figure is not fig:raise ValueError('Plot axes must belong to the same figure.')
    d=int(params['spatial_dim'])
    model_type=diagnostics['model_type']
    colors=plt.get_cmap('tab10').colors
    h_max=max(float(spec['max_distance']) for spec in dirs)
    # When the lag grids differ, separate overlapping count bars rather than
    # fabricating a common binning. With a common grid, stack exactly as in
    # the original directional variogram plot.
    common_grid=all(np.isclose(spec['bin_size'],dirs[0]['bin_size']) and
                    np.isclose(spec['max_distance'],dirs[0]['max_distance'])
                    for spec in dirs)
    accum={}
    y_max=max(float(params['c0']+params['b']),1e-8)
    for k,spec in enumerate(dirs):
        group=empirical.loc[empirical.direction==k]
        color=colors[k%len(colors)]
        lag=group.h_lag.to_numpy(float)
        count=group.n_obs.to_numpy(float)
        if common_grid:
            bottoms=np.asarray([accum.get(round(float(t),9),0.) for t in lag])
            top.bar(lag,count,bottom=bottoms,width=.52*float(spec['bin_size']),
                    align='center',color=color,edgecolor='black',linewidth=.25,alpha=.75)
            for t,n,b in zip(lag,count,bottoms):accum[round(float(t),9)]=n+b
        else:
            top.bar(lag,count,width=.42*float(spec['bin_size']),
                    align='center',color=color,edgecolor='black',linewidth=.3,alpha=.42)
        az=np.deg2rad(float(spec['azimuth']))
        dip=np.deg2rad(float(spec['dip']))
        u=np.array([np.sin(az)*np.cos(dip),np.cos(az)*np.cos(dip)] +
                   ([np.sin(dip)] if d==3 else []),float)
        hh=np.linspace(0.,float(spec['max_distance']),450)
        yy=semivariogram(hh[:,None]*u,params,model_type,same_observation=None)
        ax.plot(hh[1:],yy[1:],color=color,lw=1.9,
                label=f"Az {spec['azimuth']:g}°"+ (f", dip {spec['dip']:g}°" if d==3 else ''))
        ax.plot(lag,group.gamma.to_numpy(float),'o',color=color,
                markersize=5.2,markeredgecolor='black',markeredgewidth=.5,zorder=3)
        if len(group):y_max=max(y_max,float(np.nanmax(group.gamma)))
        y_max=max(y_max,float(np.nanmax(yy)))
    from matplotlib.lines import Line2D
    exp_key=Line2D([],[],linestyle='None',marker='o',color='0.3',
                   markerfacecolor='white',markeredgecolor='black',
                   markersize=5.5,label='Experimental (Matheron)')
    handles,labels=ax.get_legend_handles_labels()
    ax.legend([exp_key]+handles,['Experimental (Matheron)']+labels,
              fontsize=9,frameon=False,ncol=2)
    ax.set_ylabel(r'Semivariance, $\gamma$ (Matheron)')
    ax.set_xlabel('Lag distance (coordinate units)')
    ax.set_ylim(0.,y_max*1.06)
    ax.set_xlim(0.,h_max)
    r2=diagnostics.get('r2_ols',float('nan'))
    top.set_title(f'Joint {model_type.replace("_"," ")} model ($R^2_{{\\mathrm{{bin}}}}$={r2:.2f})',fontsize=11)
    top.set_ylabel('Number of pairs, N')
    top.set_ylim(bottom=0.)
    for a in (top,ax):
        a.grid(False)
        a.xaxis.grid(True,which='major',linestyle='--',alpha=.26)
    top.tick_params(axis='x',labelbottom=False)
    return fig,(top,ax)


def anisofit(
    df, values_col, coord_cols, distance_type='cartesian', index_col=None,
    mode='index', directions=None, azimuth=(0,45,90,135), dip=0.0,
    max_distance=None, bin_size=None, tolerance=22.5, bandwidth=None,
    dip_tolerance=None, horizontal_bandwidth=None, vertical_bandwidth=None,
    model_type='exponential', weight_fn=None, weight_params=None,
    fix_nugget=True, fix_sill=False, initial=None, fit_orientation=True,
    n_starts=3, random_state=1234, max_nfev=350,
    lag_repr='center', query_chunk_size=64, vertical_scale=1.0,
    show_progress=False, plot=False,
):
    """Fit one valid single-structure 2D/3D anisotropic model using joint LS.

    The *geometry-conditioned* prediction for every populated bin is the
    pair-weighted average of model semivariances at its actual separation
    vectors. It is not the model evaluated at the bin's nominal axis/centre.
    Both experimental and expected-bin averages use exactly the same pairs.

    Parameters
    ----------
    df, values_col, coord_cols : DataFrame, str, tuple
        Scalar observations at 2D or 3D Cartesian/projection coordinates
        (East, North[, Depth]) in consistent linear units. A true Euclidean
        anisotropic covariance is guaranteed positive semidefinite; arbitrary
        great-circle midpoint bearings do not define a global Euclidean
        embedding and are therefore intentionally excluded. First project
        geographic coordinates to an appropriate local CRS. No cross-field
        pairs are formed.
    index_col : str or None
        Independent spatial-field ID required for ``mode='pool'``.
    mode : {'index', 'pool'}
        One field or pooled independent fields. Repeated site geometries are
        automatically aligned and reused; missing values are excluded per
        realization without dropping pairs from other realizations.
    directions : list of dict, optional
        Search specifications, one per direction. Each dictionary may contain
        azimuth, dip, max_distance, bin_size, tolerance, dip_tolerance,
        bandwidth, horizontal_bandwidth and vertical_bandwidth. This permits
        e.g. 2 m vertical versus 250 m horizontal bins without a new public
        lag-axis return type. If omitted, use the common scalar arguments and
        the supplied arrays of azimuth and dip.
    model_type : {'exponential','spherical','gaussian','cubic',
                  'powered_exponential','matern'}
        An isotropic covariance family evaluated at a normalized anisotropic
        distance. Existing ``variofit`` effective-range conventions are kept.
        For powered exponential, ``initial['beta']`` sets a *fixed* exponent;
        for Matérn, ``initial['s']`` sets fixed smoothness (not estimated here).
    weight_fn : None, 'pairs', 'sqrt_pairs', or variofit weight name
        None or 'ols' gives equal weight to every populated directional bin.
        Other options use pair counts or the existing ``variofit`` distance
        weight functions. Pair counts are correlated and are NOT likelihood
        information or a confidence interval.
    fix_nugget, fix_sill : bool
        If ``fix_sill=True``, fix the TOTAL variance ``c0+b=1`` even if nugget
        is free. With a fixed nugget (zero), this reduces to ``c0=1``.
    initial : dict or None
        Editable initial model parameters; includes ordered principal ranges,
        azimuth, dip, roll, c0, b and optional fixed beta/s. Units must match
        the selected coordinate system. Input order is major >= intermediate
        >= tertiary. No model name is added to the returned parameters.
    fit_orientation : bool
        Estimate azimuth (2D) or azimuth/dip/roll (3D). With False, retain
        values in ``initial`` (or their default zeros).
    n_starts : int
        Deterministic multistart optimization for orientation/scale ambiguity.
    query_chunk_size : int
        BallTree query chunk size. Does not change the retained pair population.
    plot : bool, default False
        Display the directional pair-counts and joint fitted covariance model
        in the same two-panel style as ``variofitdirect``. Model curves
        follow the nominal axes; experimental estimates are unconnected
        points. The fit itself uses actual pair geometry.

    Returns
    -------
    params : dict
        Editable, covariance-valid model parameters: spatial_dim, principal
        ranges, azimuth, dip, roll, c0 and b. Does NOT contain model_type.
    diagnostics : dict
        SciPy least-squares status, model type, R2 and weighted SSE,
        populated experimental bins, pair-conditioned predicted bin means,
        and geometry-reuse counters. Optimizer failure raises RuntimeError.

    Notes
    -----
    This routine fits one covariance structure. Nested covariance evaluation
    is available through ``fit_nested_anisotropy`` and ``nested_covariance``;
    multivariate coregionalization estimation is available in ``lmcfit``.

    Pair offsets and their within-field multiplicities are written to a
    temporary, disk-backed float64 binary array. The fitting loop reads
    bounded chunks, so memory does not scale with the *total* pair count.
    Each stored offset represents one geometry selection with the exact
    number of contributing fields; no subsampling, distance aggregation or
    rounding is performed. The temporary files are removed on return.

    The Gaussian model may be weakly identified with broad directional
    windows or insufficient independent axes. Fit diagnostics are descriptive,
    not likelihood-based parameter uncertainty. A single-structure fit is
    neither an LMC nor a nested fit; both are implemented separately.
    """
    if model_type not in _VALID_MODELS:
        raise ValueError(f'Unsupported joint covariance model {model_type!r}.')
    dt=str(distance_type).lower().strip()
    if dt=='geographical': dt='geographic'
    if dt == 'geographic':
        raise ValueError('For a covariance-valid joint anisotropic model, project '
            'latitude/longitude to a Cartesian CRS first (e.g. EPSG:2193). '
            'Geographic directional statistics remain supported by variofitdirect.')
    if dt not in ('cartesian','euclidean'):
        raise ValueError('Joint anisotropy needs 2D/3D Cartesian coordinates.')
    if mode not in ('index','pool'):
        raise ValueError("mode must be 'index' or 'pool'.")
    if not isinstance(df,pd.DataFrame) or not len(df):
        raise ValueError('df must be a nonempty DataFrame.')
    cols = [coord_cols] if isinstance(coord_cols,str) else list(coord_cols)
    spatial_dim=len(cols)
    if spatial_dim not in (2,3):
        raise ValueError('coord_cols must contain 2 or 3 columns.')
    if not np.isfinite(vertical_scale) or vertical_scale <= 0:
        raise ValueError('vertical_scale must be positive.')
    if mode=='pool' and (index_col is None or index_col not in df):
        raise ValueError("mode='pool' requires index_col identifying independent fields.")
    if mode=='index' and index_col is not None and df[index_col].nunique(dropna=True)>1:
        raise ValueError("Multiple fields in index mode; use mode='pool'.")
    if not isinstance(n_starts,int) or n_starts<1:
        raise ValueError('n_starts must be a positive integer.')
    configs=_normalize_directions(directions, azimuth, dip, max_distance, bin_size,
        tolerance, dip_tolerance, bandwidth, horizontal_bandwidth,
        vertical_bandwidth, spatial_dim, lag_repr)
    if fit_orientation:
        min_dirs=3 if spatial_dim==2 else 6
        if len(configs)<min_dirs:
            raise ValueError(f'Fit orientation requires at least {min_dirs} directions.')
        axes = np.vstack([cfg['spec']['axis'] for cfg in configs])
        if np.linalg.matrix_rank(axes, tol=1e-9) < spatial_dim:
            raise ValueError('Directional axes do not span the spatial dimension; '
                             'anisotropy orientation cannot be identified.')
    max_range = max(cfg['max_distance'] for cfg in configs)
    min_bin = min(cfg['bin_size'] for cfg in configs)
    pair_dtype = np.dtype([('delta', np.float64, (spatial_dim,)),
                           ('bin',np.int32), ('multiplicity',np.int64)])

    # Reuse only identical, nonduplicated spatial sets, and align values by
    # exact coordinate tuples. Sorting is safe for Matheron's squared differences.
    if mode=='pool':
        gb = df.groupby(index_col,sort=False,observed=True,dropna=True)
        grouped = {}
        for gid,part in gb:
            sig = _du._geometry_signature(part[cols].to_numpy(float))
            # Duplicates cannot be uniquely aligned, but retain exact pairs:
            if sig is None:
                sig = ('single', gid)
            grouped.setdefault(sig,[]).append(gid)
        batches = []
        for ids in grouped.values():
            batches.extend([ids[i:i+32] for i in range(0,len(ids),32)])
    else:
        gb = None
        batches = [[None]]
    geo_searches=0
    reused_fields=0

    with tempfile.TemporaryDirectory(prefix='vck_anisofit_') as td:
        paths=[Path(td)/f'direction_{k}.bin' for k in range(len(configs))]
        streams=[open(path,'wb') for path in paths]
        try:
            items=tqdm(batches,desc='Anisotropy pair geometries') if show_progress else batches
            for ids in items:
                fields=[]
                base=None
                for gid in ids:
                    part = gb.get_group(gid) if gb is not None else df
                    coords=part[cols].to_numpy(float)
                    vals=part[values_col].to_numpy(float)
                    valid_coords = np.all(np.isfinite(coords),axis=1)
                    coords, vals = coords[valid_coords], vals[valid_coords]
                    # Sorting gives consistent orientation for Matheron but
                    # does not create cross-field pairs.
                    order = np.lexsort(tuple(coords[:,j] for j in range(spatial_dim-1,-1,-1)))
                    coords, vals = coords[order], vals[order]
                    if base is None:
                        base=coords
                    elif not np.array_equal(base,coords):
                        raise RuntimeError('Geometry signature collision or mismatched aligned coordinates.')
                    fields.append(vals)
                if base is None or len(base)<2:
                    continue
                if dt=='geographic' and (np.any(np.abs(base[:,0])>90) or np.any(np.abs(base[:,1])>180)):
                    raise ValueError('Geographic coordinates must be (latitude, longitude).')
                geo_searches+=1
                if len(fields)>1: reused_fields+=len(fields)
                for i,j,delta,distance in _du._directional_pairs(
                        base,dt,max_range,min_bin,query_chunk_size=query_chunk_size,
                        vertical_scale=vertical_scale):
                    for k,cfg in enumerate(configs):
                        choose = (distance <= cfg['max_distance']) & cfg['selector'](delta,distance)
                        if not np.any(choose):
                            continue
                        pair_i, pair_j = i[choose], j[choose]
                        bidx=np.minimum(np.floor(distance[choose]/cfg['bin_size']).astype(np.intp),cfg['nmax']-1)
                        active=np.zeros(len(pair_i),dtype=np.int64)
                        ss=np.zeros(len(pair_i),dtype=float)
                        for vals in fields:
                            mask=np.isfinite(vals[pair_i]) & np.isfinite(vals[pair_j])
                            active += mask
                            if np.any(mask):
                                dz=vals[pair_i[mask]]-vals[pair_j[mask]]
                                ss[mask] += 0.5*dz*dz
                        good=active>0
                        if not np.any(good):
                            continue
                        bins=bidx[good]
                        cfg['count'] += np.bincount(bins,weights=active[good],minlength=cfg['nmax']).astype(np.int64)
                        cfg['sumsq'] += np.bincount(bins,weights=ss[good],minlength=cfg['nmax'])
                        records=np.empty(np.count_nonzero(good),dtype=pair_dtype)
                        records['delta']=delta[choose][good]
                        records['bin']=bins
                        records['multiplicity']=active[good]
                        records.tofile(streams[k])
                del fields
        finally:
            for f in streams: f.close()
        valid_bins=[]
        for k,cfg in enumerate(configs):
            use=cfg['count']>0
            cfg['gamma']=np.divide(cfg['sumsq'],cfg['count'],out=np.full(cfg['nmax'],np.nan),where=use)
            cfg['goodbins']=np.flatnonzero(use)
            cfg['n_records']=paths[k].stat().st_size // pair_dtype.itemsize
            valid_bins.extend([(k,int(b)) for b in cfg['goodbins']])
        if len(valid_bins)<5:
            raise ValueError('At least five populated directional lag bins are needed.')
        empirical=pd.DataFrame([dict(direction=k, label=cfg['spec']['label'], azimuth=cfg['spec']['azimuth'],
            dip=cfg['spec']['dip'], h_lag=cfg['h'][b], bin=int(b), n_obs=int(cfg['count'][b]),
            gamma=float(cfg['gamma'][b])) for k,cfg in enumerate(configs) for b in cfg['goodbins']])
        g=empirical['gamma'].to_numpy(float)
        weights = np.ones(len(empirical),float)
        if weight_fn in (None,'ols'):
            pass
        elif weight_fn=='pairs':
            weights=empirical['n_obs'].to_numpy(float)
        elif weight_fn=='sqrt_pairs':
            weights=np.sqrt(empirical['n_obs'].to_numpy(float))
        else:
            h=empirical['h_lag'].to_numpy(float)
            n=empirical['n_obs'].to_numpy(float)
            wp=weight_params
            if wp is None: wp=[0.25*float(h.max()),1.0]
            elif isinstance(wp,dict): wp=[wp.get('b',0.25*float(h.max())),wp.get('alpha',1.0)]
            weights=_vf.compute_distance_weights(h,n,weight_type=weight_fn,weight_params=wp)
        if not np.all(np.isfinite(weights)) or np.any(weights<0) or not np.any(weights>0):
            raise ValueError('Invalid fit weights.')
        weights=weights/np.mean(weights)
        starts,bounds,seed,rkeys,akeys=_parameter_seed(initial,spatial_dim,max_range,
            max(float(np.nanmax(g)),1e-6),fix_sill,fix_nugget,fit_orientation)
        if model_type=='powered_exponential': seed.setdefault('beta',1.0)
        if model_type=='matern': seed.setdefault('s',0.5)
        offsets=[]
        for cfg,path in zip(configs,paths):
            if cfg['n_records']:
                offsets.append(np.memmap(path,dtype=pair_dtype,mode='r',shape=(cfg['n_records'],)))
            else:
                offsets.append(None)
        # Stage A: independent physical-orientation diagnostics, calculated
        # from the EXACT same accepted pair offsets/multiplicities as the fit.
        # Axis error is undirected, from 0 (aligned) to 90 degrees.
        support_rows=[]
        orientation_hist=[]
        err_edges=np.arange(0.,95.,5.)
        dip_edges=np.arange(0.,100.,10.)
        az_edges=np.arange(0.,390.,30.)
        for k,(cfg,rec) in enumerate(zip(configs,offsets)):
            err_hist=np.zeros(len(err_edges)-1,float)
            dip_hist=np.zeros(len(dip_edges)-1,float)
            az_hist=np.zeros(len(az_edges)-1,float)
            horizontal=vertical=oblique=0.
            if rec is not None:
                for start in range(0,len(rec),100000):
                    chunk=rec[start:start+100000]
                    delta=chunk['delta'];w=chunk['multiplicity'].astype(float)
                    dist=np.linalg.norm(delta,axis=1)
                    cosine=np.clip(np.abs(delta @ cfg['spec']['axis'])/dist,0.,1.)
                    error=np.rad2deg(np.arccos(cosine))
                    err_hist+=np.histogram(error,bins=err_edges,weights=w)[0]
                    if spatial_dim==3:
                        inc=np.rad2deg(np.arctan2(np.abs(delta[:,2]),np.linalg.norm(delta[:,:2],axis=1)))
                        dip_hist+=np.histogram(inc,bins=dip_edges,weights=w)[0]
                        # For oblique 3D axes choose the positive-downward
                        # representative; pure-horizontal axes are modulo 180.
                        dx=np.where(delta[:,2]<0.,-delta[:,0],delta[:,0])
                        dy=np.where(delta[:,2]<0.,-delta[:,1],delta[:,1])
                        az=(np.rad2deg(np.arctan2(dx,dy))%360.)
                        az=np.where(np.abs(delta[:,2])<1e-10,az%180.,az)
                        valid_h=np.hypot(delta[:,0],delta[:,1])>1e-10
                        az_hist+=np.histogram(az[valid_h],bins=az_edges,weights=w[valid_h])[0]
                        horizontal+=float(w[inc <= 10.].sum())
                        vertical+=float(w[inc >= 80.].sum())
                        oblique+=float(w[(inc > 10.) & (inc < 80.)].sum())
            n=float(np.sum(cfg['count']))
            cdf=np.cumsum(err_hist)
            err_median=(float(err_edges[min(np.searchsorted(cdf,.5*n,side='left'),len(err_hist)-1)]+2.5)
                        if n>0 else np.nan)
            support_rows.append(dict(direction=k,label=cfg['spec']['label'],
                nominal_azimuth=cfg['spec']['azimuth'],nominal_dip=cfg['spec']['dip'],
                n_pairs=int(n),n_bins=int(len(cfg['goodbins'])),
                median_axis_error_deg_approx=err_median,
                frac_horizontal=horizontal/n if n else np.nan,
                frac_vertical=vertical/n if n else np.nan,
                frac_oblique=oblique/n if n else np.nan))
            orientation_hist.append(dict(direction=k,label=cfg['spec']['label'],
                axis_error_edges_deg=err_edges.copy(),axis_error_counts=err_hist,
                inclination_edges_deg=dip_edges.copy(),inclination_counts=dip_hist,
                azimuth_edges_deg=az_edges.copy(),azimuth_counts=az_hist))
        directional_support=pd.DataFrame(support_rows)
        bidx_lookup=[{int(bin_id):n for n,bin_id in enumerate(cfg['goodbins'])} for cfg in configs]
        output_slices=[]
        offset=0
        for cfg in configs:
            output_slices.append(slice(offset,offset+len(cfg['goodbins'])))
            offset+=len(cfg['goodbins'])

        def predict(p):
            """Exact pair-weighted expected semivariance for each directional bin."""
            y=np.zeros(len(empirical),dtype=float)
            for k,(cfg,rec) in enumerate(zip(configs,offsets)):
                if rec is None:continue
                pred_sum=np.zeros(cfg['nmax'],float)
                for start in range(0,len(rec),100000):
                    chunk=rec[start:start+100000]
                    predicted=semivariogram(chunk['delta'],p,model_type,
                                              same_observation=False)
                    pred_sum+=np.bincount(chunk['bin'],weights=predicted*chunk['multiplicity'],
                                          minlength=cfg['nmax'])
                y[output_slices[k]]=pred_sum[cfg['goodbins']]/cfg['count'][cfg['goodbins']]
            return y

        def resid(x):
            p=_unpack(x,seed,rkeys,akeys,fit_orientation,fix_sill,fix_nugget,spatial_dim)
            return np.sqrt(weights)*(predict(p)-g)

        rng=np.random.default_rng(random_state)
        best=None
        trials=[]
        # Start 0 honours the caller's supplied initial guess. Other starts
        # sample different scales/orientations, useful for multimodal axes.
        for start_id in range(n_starts):
            x0=starts.copy()
            if start_id:
                x0[0]+=rng.normal(0.,0.3)
                x0[1:len(rkeys)]=np.minimum(0.,x0[1:len(rkeys)]+rng.normal(0.,0.3,size=len(rkeys)-1))
                if fit_orientation:
                    n_angles=len(akeys)
                    x0[-n_angles:]=rng.uniform(bounds[0][-n_angles:]+1e-5,
                                               bounds[1][-n_angles:]-1e-5)
            x0=np.clip(x0,bounds[0]+1e-8,bounds[1]-1e-8)
            trial=least_squares(resid,x0,bounds=bounds,max_nfev=max_nfev,
                                x_scale='jac',ftol=1e-9,xtol=1e-9,gtol=1e-9)
            trials.append(trial)
            if best is None or np.sum(trial.fun**2)<np.sum(best.fun**2):
                best=trial
        if not best.success:
            raise RuntimeError(f'Joint anisotropy fit did not converge: {best.message}')
        params=_unpack(best.x,seed,rkeys,akeys,fit_orientation,fix_sill,fix_nugget,spatial_dim)
        _check_params(params,model_type)
        expected=predict(params)
        empirical['expected']=expected
        empirical['residual']=g-expected
        # Diagnostic only: the previous notebook fitted at nominal bin centres.
        # The differences quantify finite-tolerance sampling-window effects.
        axis_vectors = np.vstack([configs[int(k)]['spec']['axis'] for k in empirical['direction']])
        nominal_offsets = empirical['h_lag'].to_numpy(float)[:,None] * axis_vectors
        empirical['expected_axis'] = semivariogram(nominal_offsets, params, model_type,
                                                   same_observation=False)
        empirical['window_minus_axis'] = empirical['expected']-empirical['expected_axis']
        den=np.sum((g-np.mean(g))**2)
        gbar=np.average(g,weights=weights)
        wden=np.sum(weights*(g-gbar)**2)
        diagnostics=dict(model_type=model_type, method='OLS' if weight_fn in (None,'ols') else 'WLS',
            success=bool(best.success), message=str(best.message), nfev=int(best.nfev),
            cost=float(np.sum(best.fun**2)), n_starts=int(n_starts),
            r2_ols=(float(1.-np.sum((g-expected)**2)/den) if den>0 else np.nan),
            r2_wls=(float(1.-np.sum(weights*(g-expected)**2)/wden) if wden>0 else np.nan),
            n_bins=int(len(g)),n_directions=int(len(configs)),
            n_geometry_searches=int(geo_searches),geometry_reused_fields=int(reused_fields),
            n_pairs=int(sum(np.sum(cfg['count']) for cfg in configs)),
            experimental=empirical)
        # Multistart and identifiability diagnostics; the fitted covariance is
        # unchanged, and no standard errors are inferred from dependent pairs.
        starts_table=pd.DataFrame([dict(start=k,success=bool(f.success),
            weighted_sse=float(np.sum(f.fun**2)),nfev=int(f.nfev),
            status=int(f.status),message=str(f.message)) for k,f in enumerate(trials)])
        best_sse=float(np.sum(best.fun**2))
        nearly_optimal=[f for f in trials if f.success and
            np.sum(f.fun**2)<=best_sse+max(0.05*best_sse,1.e-7)]
        ranges=np.array([params[k] for k in rkeys],float)
        axis_frame=principal_frame(params['azimuth'],params.get('dip',0.),
                                  params.get('roll',0.),spatial_dim)
        coords_all=df[cols].to_numpy(float)
        coords_all=coords_all[np.all(np.isfinite(coords_all),axis=1)]
        projections=coords_all@axis_frame
        axis_spans=np.ptp(projections,axis=0)
        range_span_ratio=np.divide(ranges,axis_spans,
            out=np.full_like(ranges,np.inf),where=axis_spans>0)
        ratios=ranges[1:]/ranges[:-1]
        # Shortest pair angle along ellipsoid axes is not resolved when the
        # corresponding ranges nearly coincide; this is a structural fact.
        principal_identifiable=(1.-ratios)>0.1
        fitted_tensor=[]
        for f in nearly_optimal:
            pp=_unpack(f.x,seed,rkeys,akeys,fit_orientation,fix_sill,fix_nugget,spatial_dim)
            frame=principal_frame(pp['azimuth'],pp.get('dip',0.),pp.get('roll',0.),spatial_dim)
            rr=np.array([pp[k] for k in rkeys])
            fitted_tensor.append((frame/(rr**1)) @ (frame/(rr**1)).T)
        tensor_spread=(float(max(np.linalg.norm(A-fitted_tensor[0])/max(np.linalg.norm(fitted_tensor[0]),1.e-12)
                       for A in fitted_tensor)) if fitted_tensor else np.nan)
        warnings_list=[]
        if (directional_support.n_pairs==0).any():
            warnings_list.append('One or more requested directions have no accepted pairs.')
        if (directional_support.n_bins<3).any():
            warnings_list.append('Some directions contain fewer than three populated bins.')
        if np.any(range_span_ratio>1.):
            warnings_list.append('At least one principal range is larger than the observed span along its axis; check spatial identifiability.')
        if np.any(~principal_identifiable):
            warnings_list.append('Near-equal principal ranges (<10% separation) make their common orientation poorly identifiable.')
        if fit_orientation and spatial_dim==3:
            # A borehole geometry with horizontal and vertical offsets but no
            # oblique offsets cannot strongly constrain unrestricted dip/roll.
            n_all=directional_support.n_pairs.sum()
            frac_oblique=(float((directional_support.n_pairs*directional_support.frac_oblique.fillna(0)).sum()/n_all)
                          if n_all else 0.)
            if frac_oblique<.02:
                warnings_list.append('Fewer than 2% of accepted 3D offsets are oblique (10–80 degrees); dip/roll are weakly constrained by the sampled geometry.')
        if np.isfinite(tensor_spread) and tensor_spread>0.2:
            warnings_list.append('Near-optimal restarts yield materially different anisotropy tensors; inspect parameter stability.')
        if best.active_mask.any():
            warnings_list.append('At least one parameter is at an optimizer bound.')
        # A global far-lag median can mislead if vertical and horizontal
        # directions use different lag grids. Record per-direction plateaus.
        for row in support_rows:
            gg=empirical.loc[empirical.direction==row['direction']].sort_values('h_lag')
            num=max(1,int(np.ceil(len(gg)*0.2)))
            row['empirical_far_lag_semivariance']=(float(np.median(gg.gamma.iloc[-num:]))
                                                    if len(gg) else np.nan)
        directional_support=pd.DataFrame(support_rows)
        empirical_sill=float(np.median(directional_support.empirical_far_lag_semivariance.dropna()))
        model_sill=float(params['c0']+params['b'])
        value_depth_corr=np.nan
        if spatial_dim==3:
            vv=df[[cols[2],values_col]].dropna().to_numpy(float)
            if len(vv)>=3 and min(np.std(vv[:,0]),np.std(vv[:,1]))>0:
                value_depth_corr=float(np.corrcoef(vv[:,0],vv[:,1])[0,1])
            if np.isfinite(value_depth_corr) and abs(value_depth_corr)>.3:
                warnings_list.append('Strong depth association (|r|>0.3): assess the geological mean structure and the stationary covariance assumption; detrending is optional and must not be applied automatically.')
        if np.isfinite(diagnostics['r2_ols']) and diagnostics['r2_ols'] < 0.4:
            warnings_list.append('Low geometry-conditioned fit R² (<0.4); avoid interpreting fitted ranges as well constrained without predictive validation.')
        diagnostics['directions']=[{key:cfg[key] for key in ('azimuth','dip','max_distance','bin_size')}
                                  for cfg in configs]
        diagnostics.update(dict(directional_support=directional_support,
            pair_orientation_histograms=orientation_hist,
            restarts=starts_table,n_near_optimal_starts=len(nearly_optimal),
            near_optimal_tensor_spread=tensor_spread,
            optimizer_active_mask=best.active_mask.copy(),
            principal_axis_spans=axis_spans,
            principal_range_to_span=range_span_ratio,
            principal_range_separation=1.-ratios,
            near_equal_principal_ranges=bool(np.any(~principal_identifiable)),
            depth_value_correlation=value_depth_corr,
            empirical_far_lag_semivariance=empirical_sill,
            model_total_sill=model_sill,
            geometry_window_mean_absolute_difference=float(np.nanmean(np.abs(empirical.window_minus_axis))),
            warnings=warnings_list))
        # Close memory maps before temporary files are removed on Windows.
        del offsets
    if plot:
        plot_anisofit(params, diagnostics)
    return params, diagnostics


def anisofit_profile_validation(df, values_col, coord_cols, group_col,
                                params, model_type='exponential',
                                max_neighbors=28, refit_kwargs=None,
                                min_training=3):
    """Leave-one-whole-profile/field-out predictive validation (no leakage).

    Given a FIXED fitted model, ``refit_kwargs=None`` means parameters were
    estimated from all observations: predictive means are conditional on other
    profiles, but *model selection is not held out*. For strict out-of-sample
    evaluation, pass the keyword arguments used with ``anisofit`` via
    ``refit_kwargs``; a new model is then fitted on the TRAINING subset of
    each fold. Value transformations or detrending must also be fitted within
    training folds by the caller: this helper does not apply either.

    The log predictive scores below use UNIVARIATE Gaussian marginals. They
    do not pretend that densely sampled depths within a CPT are independent.
    Profile-level mean scores are provided for meaningful comparisons.

    Returns a DataFrame with one row per held-out profile.
    """
    from scipy.stats import norm
    if __package__:
        from .okrig import ordinary_kriging
    else:
        from okrig import ordinary_kriging
    if group_col not in df or values_col not in df:
        raise ValueError('group_col and values_col must be DataFrame columns.')
    cols=[coord_cols] if isinstance(coord_cols,str) else list(coord_cols)
    if len(cols)!=int(params['spatial_dim']):
        raise ValueError('Coordinate dimension differs from fitted parameters.')
    results=[]
    for group,test in df.groupby(group_col,sort=False):
        train=df.loc[df[group_col]!=group]
        if len(train)<min_training or not len(test):
            continue
        model=params
        if refit_kwargs is not None:
            kw=dict(refit_kwargs)
            kw.pop('df',None);kw.pop('values_col',None);kw.pop('coord_cols',None)
            kw.setdefault('model_type',model_type)
            model,_=anisofit(train, values_col, cols, **kw)
        pred,var=ordinary_kriging(train[values_col].to_numpy(float),train[cols].to_numpy(float),
            test[cols].to_numpy(float),model_family='variogram',model_type=model_type,
            params=model,distance_type='euclidean',max_neighbors=max_neighbors)
        actual=test[values_col].to_numpy(float)
        pred=np.asarray(pred,float).reshape(-1)
        var=np.asarray(var,float).reshape(-1)
        good=np.isfinite(actual)&np.isfinite(pred)&np.isfinite(var)&(var>0)
        if not np.any(good):
            continue
        residual=actual[good]-pred[good]
        lp=norm.logpdf(actual[good],loc=pred[good],scale=np.sqrt(var[good]))
        results.append(dict(group=group,n_test=int(np.sum(good)),
            rmse=float(np.sqrt(np.mean(residual**2))),
            bias=float(np.mean(residual)),
            mean_log_predictive_density=float(np.mean(lp)),
            coverage95=float(np.mean(np.abs(residual)<=1.96*np.sqrt(var[good]))),
            fitted_on_training_only=refit_kwargs is not None))
    return pd.DataFrame(results)


# Stage B public alias; the implementation is maintained below in this module.
def anisofit_nested(*args, **kwargs):
    """Joint geometry-conditioned fit of editable nested 2D/3D covariance models."""
    return fit_nested_anisotropy(*args, **kwargs)


# -----------------------------------------------------------------------------
# Stage B: nested geometric anisotropy fitting (OLS / WLS).
# Shared selected-pair construction is provided by aniso_utils.
# -----------------------------------------------------------------------------
def _nested_ranges_for(d):
    return ('r_major','r_minor') if d==2 else ('r_major','r_intermediate','r_tertiary')


def _nested_verify(params):
    dim=int(params['spatial_dim'])
    for st in params['structures']:
        pp=st['params']; pp['spatial_dim']=dim
        if st['model_type'] not in _VALID_MODELS:raise ValueError('Unsupported scalar covariance family')
        if abs(float(pp.get('b',0)))>1.e-12:raise ValueError('Use ONLY the outer nested nugget b; component b must be zero.')
        # c0==0 is allowed for an inactive component; the shape still has valid ranges.
        if float(pp['c0'])<0:raise ValueError('Nested partial sills must be nonnegative.')
        check=dict(pp,c0=max(float(pp['c0']),1e-12),b=0.)
        _check_params(check,st['model_type'])
    if float(params.get('b',0))<0:raise ValueError('Nugget b must be nonnegative.')


def _nested_bin_semivariance(params, delta):
    result=np.full(len(delta),float(params.get('b',0)),float)
    for s in params['structures']:
        p=s['params']; c=float(p['c0'])
        if c==0:continue
        pp=dict(p,c0=1.,b=0.)
        frame=principal_frame(pp['azimuth'],pp.get('dip',0.),pp.get('roll',0.),pp['spatial_dim'])
        keys=_nested_ranges_for(pp['spatial_dim'])
        scale=np.array([pp[k] for k in keys],float)
        q=np.linalg.norm((delta @ frame)/scale,axis=-1)
        result+=c*(1.-_structural_correlation(q,s['model_type'],pp))
    return result


def fit_nested_anisotropy(df,values_col,coord_cols,*,directions,structures,
        nugget=0.,fit_nugget=False,nugget_bounds=(0.,1.5),weight_fn='ols',
        n_starts=3,random_state=43,max_nfev=180,max_pair_records=3_000_000,
        bounds=None,verbose=False,fit_method=None,likelihood_options=None):
    """Jointly fit 1-3 editable nested structures to selected Matheron bins.

    ``structures`` are ``[{model_type, params, fit, bounds, tied}, ...]``.
    ``fit`` is an *explicit* list of free parameter names (e.g. ['c0',
    'r_major','r_tertiary']), ``bounds`` maps parameter to (lo,hi), and
    ``tied`` maps a dependent name to another within the same structure
    (e.g. {'r_intermediate':'r_major'} for horizontal isotropy). All other
    parameters remain fixed. The outer ``b`` is the sole independent nugget.
    Ranges must be ordered; invalid configurations are rejected. ``weight_fn``
    supports OLS (equal bin weight), pairs and sqrt_pairs. Each expected bin
    is evaluated over the actual contributing separation vectors, never just
    at a nominal bin centre.

    Returns (editable_model_dict, diagnostics_dict).
    """
    if not (1<=len(structures)<=3):raise ValueError('Provide 1-3 nested components.')
    dim=len(coord_cols);x=df[list(coord_cols)].to_numpy(float)
    if fit_method is not None and str(fit_method).lower() in ('ml','reml','composite'):
        # The likelihood is over the original observations, NOT the binned
        # experimental semivariogram. Geometry-conditioned Matheron bins remain
        # available as diagnostics; they do not enter the likelihood.
        model={'spatial_dim':dim,'structures':deepcopy(list(structures)),
               'b':float(nugget),'fit_nugget':bool(fit_nugget),
               'nugget_bounds':tuple(nugget_bounds)}
        opts=dict(likelihood_options or {})
        opts.setdefault('n_starts',n_starts)
        opts.setdefault('random_state',random_state)
        fitted,diag=fit_anisotropy_likelihood(
            x,df[values_col].to_numpy(float),model=model,
            method=str(fit_method).lower(),**opts)
        bins=_du.fit_auto_pairs(x,df[values_col].to_numpy(float),directions,
                                max_pair_records=max_pair_records)
        predicted=_du.fit_bin_predict(_nested_bin_semivariance(fitted,bins['delta']),bins)
        table=bins['table'].copy();table['expected']=predicted
        table['residual']=table['value']-predicted
        diag['experimental']=table
        diag['r2_ols']=1.-float(np.sum((table.value-predicted)**2))/float(np.sum((table.value-table.value.mean())**2)) if len(table)>1 and np.var(table.value)>0 else np.nan
        diag['estimation_method']=str(fit_method).lower()
        return fitted,diag
    if fit_method is not None and str(fit_method).lower() not in ('wls','ols'):
        raise ValueError("fit_method must be None, ols, wls, ml, reml or composite.")
    if dim not in (2,3):raise ValueError('Only projected 2D/3D coordinates supported.')
    pair=_du.fit_auto_pairs(x,df[values_col].to_numpy(float),directions,max_pair_records=max_pair_records)
    params=dict(spatial_dim=dim,structures=deepcopy(structures),b=float(nugget))
    for s in params['structures']:
        s.setdefault('fit',[]);s.setdefault('bounds',{});s.setdefault('tied',{})
        p=s['params'];p['spatial_dim']=dim;p.setdefault('b',0.)
        p.setdefault('dip',0.);p.setdefault('roll',0.);p.setdefault('azimuth',0.)
        for other in s['tied']:
            if other in s['fit']:raise ValueError('A tied parameter cannot also be free')
            p[other]=float(p[s['tied'][other]])
    _nested_verify(params)
    default_max=np.max(np.ptp(x,axis=0)); minrange=0.05*min(c['bin_size'] for c in pair['directions'])
    default_bounds={'c0':(0.,max(5*np.var(df[values_col]),0.5)),
        'r_major':(max(minrange,1e-3),max(default_max*3,1.)),
        'r_minor':(max(minrange,1e-3),max(default_max*3,1.)),
        'r_intermediate':(max(minrange,1e-3),max(default_max*3,1.)),
        'r_tertiary':(max(minrange,1e-3),max(default_max*3,1.)),
        'azimuth':(0.,180.),'dip':(-80.,80.),'roll':(-90.,90.),
        'beta':(0.05,2.),'s':(0.08,10.)}
    if bounds:default_bounds.update(bounds)
    variables=[];lo=[];hi=[];seed=[]
    for j,s in enumerate(params['structures']):
        for key in s['fit']:
            if key in ('spatial_dim','b') or key not in default_bounds:
                raise ValueError(f'Unsupported fitted scalar parameter: {key}')
            a,b=tuple(s['bounds'].get(key,default_bounds[key]))
            if not (np.isfinite([a,b]).all() and b>a):raise ValueError('Invalid parameter bounds')
            value=float(s['params'][key])
            if not a<=value<=b:raise ValueError(f'Initial {key} outside bounds for component {j}')
            variables.append((j,key));lo.append(a);hi.append(b);seed.append(value)
    if fit_nugget:
        a,b=map(float,nugget_bounds)
        if b<=a or not a<=nugget<=b:raise ValueError('Invalid nugget bounds/initial')
        variables.append((-1,'b'));lo.append(a);hi.append(b);seed.append(float(nugget))
    if not variables:raise ValueError('No fitted parameters requested; provide explicit structure fit lists.')
    lo=np.asarray(lo);hi=np.asarray(hi);seed=np.asarray(seed)
    target=pair['values'][pair['keep']]
    if fit_method=='ols':weight_fn='ols'
    weights=_du.fit_weights(pair['counts'][pair['keep']],weight_fn)
    def unpack(v):
        p=deepcopy(params)
        for (j,key),val in zip(variables,v):
            if j<0:p['b']=float(val)
            else:p['structures'][j]['params'][key]=float(val)
        for s in p['structures']:
            for destination,source in s['tied'].items():s['params'][destination]=float(s['params'][source])
        return p
    def objective(v):
        p=unpack(v)
        # Finite smooth-ish penalty prevents invalid inverted ordered ranges.
        penalty=[]
        for s in p['structures']:
            rr=np.array([s['params'][k] for k in _nested_ranges_for(dim)],float)
            penalty.extend(20*np.maximum(np.diff(rr),0.)/max(default_max,1.))
        y=_du.fit_bin_predict(_nested_bin_semivariance(p,pair['delta']),pair)
        return np.r_[np.sqrt(weights)*(y-target),penalty]
    rng=np.random.default_rng(random_state);trials=[]
    for i in range(n_starts):
        st=seed.copy() if i==0 else np.clip(seed*rng.uniform(.78,1.22,len(seed)),lo,hi)
        st=np.clip(st,lo+1.e-7*(hi-lo),hi-1.e-7*(hi-lo))
        try:
            fit=least_squares(objective,st,bounds=(lo,hi),max_nfev=max_nfev,
                               x_scale='jac',ftol=2.e-7,xtol=2.e-7)
            trials.append(fit)
        except (ValueError,FloatingPointError,OverflowError):continue
    if not trials:raise RuntimeError('All nested optimizations failed.')
    successful=[r for r in trials if r.success]
    chosen=min(successful or trials,key=lambda z:np.sum(z.fun**2))
    p=unpack(chosen.x);_nested_verify(p)
    predicted=_du.fit_bin_predict(_nested_bin_semivariance(p,pair['delta']),pair)
    table=pair['table'].copy();table['expected']=predicted;table['residual']=table.value-predicted
    sse=float(np.sum(weights*(predicted-target)**2))
    den=float(np.sum((target-target.mean())**2))
    rr2=1.-float(np.sum((predicted-target)**2))/den if den else np.nan
    notes=[]
    if not chosen.success:notes.append('Optimizer terminated without satisfying convergence criteria.')
    if any(np.any(np.diff([s['params'][k] for k in _nested_ranges_for(dim)])>-1e-8) for s in p['structures']):
        notes.append('Equal or near-equal ranges: orientation may not be identifiable.')
    if np.any(np.minimum(chosen.x-lo,hi-chosen.x)<.01*(hi-lo)):
        notes.append('One or more estimated parameters are near an imposed bound.')
    for s in p['structures']:
        r=s['params']['r_major']
        if r>max(np.ptp(x[:,0]),np.ptp(x[:,1])):notes.append('Major range exceeds lateral sampling extent; avoid geological overinterpretation.')
    totals=[float(s['params']['c0']) for s in p['structures']]
    if len(totals)>1 and min(totals)/max(sum(totals),1e-12)<0.05:
        notes.append('A nested component contributes <5% variance; data may not distinguish the extra structure.')
    dct=dict(success=bool(chosen.success),message=str(chosen.message),r2_ols=rr2,
       weighted_sse=sse,n_bins=len(table),n_pairs=len(pair['delta']),experimental=table,
       starts=[dict(cost=float(np.sum(t.fun**2)),success=bool(t.success),nfev=int(t.nfev)) for t in trials],
       warnings=list(dict.fromkeys(notes)),free_parameters=[f'structure{j}.{k}' if j>=0 else 'b' for j,k in variables],
       model_total_variance=float(nested_variance(p)),method=('OLS' if weight_fn in ('ols',None) else 'WLS'))
    if verbose:print(dct['warnings'])
    # No optimizer/bookkeeping internals are required by the user-facing model.
    for s in p['structures']:
        for key in ('fit','bounds','tied'):s.pop(key,None)
    return p,dct

# -----------------------------------------------------------------------------
# Stage D: exact profiled Gaussian ML/REML and marginal pairwise composite ML.
# The covariance functions above remain the sole mathematical model layer.
# -----------------------------------------------------------------------------
def _likelihood_gls(y, X, *, K=None, diagonal=None, cov_pairs=None, pairs=None,
                    method='ml', beta_fixed=None, pair_weights=None):
    """Gaussian negative log likelihood, with optional analytically profiled GLS mean.

    For composite inference a *marginal bivariate normal density* is used for
    every selected pair; all pair covariances (including unequal marginal
    variances and measurement noise) are evaluated individually. Pairs are
    dependent: the inverse optimizer Hessian is NOT a valid uncertainty matrix.
    """
    from scipy.linalg import cho_factor, cho_solve
    y = np.asarray(y, float).ravel()
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError('Mean design matrix must be (n, p).')
    n, p = X.shape
    if method not in ('ml', 'reml', 'composite'):
        raise ValueError("method must be 'ml', 'reml', or 'composite'.")
    if method == 'reml' and (p >= n or beta_fixed is not None):
        raise ValueError('REML needs fewer free mean coefficients than observations.')
    if beta_fixed is not None:
        beta = np.asarray(beta_fixed, float).ravel()
        if beta.shape != (p,):
            raise ValueError('Fixed mean coefficients must have design-matrix length.')
    if method != 'composite':
        if K is None or K.shape != (n, n):
            raise ValueError('Exact likelihood requires an n-by-n covariance.')
        cf = cho_factor(K, lower=True, check_finite=False)
        logdet = 2.0*np.log(np.diag(cf[0])).sum()
        ki_y = cho_solve(cf, y, check_finite=False)
        ki_x = cho_solve(cf, X, check_finite=False)
        if beta_fixed is None:
            H = X.T @ ki_x
            beta = np.linalg.solve(H, X.T @ ki_y) if p else np.zeros(0)
        residual = y - X @ beta
        quad = float(residual @ cho_solve(cf, residual, check_finite=False))
        nll = .5*(logdet + quad + n*np.log(2*np.pi))
        if method == 'reml':
            H = X.T @ ki_x
            sign, ld = np.linalg.slogdet(H)
            if sign <= 0:
                raise np.linalg.LinAlgError('Mean design is rank deficient for REML.')
            nll += .5*(ld - p*np.log(2*np.pi))
        return float(nll), beta
    edges = np.asarray(pairs, int)
    if edges.ndim != 2 or edges.shape[1] != 2 or not len(edges):
        raise ValueError('Composite likelihood needs (n_pairs, 2) observation indices.')
    i, j = edges.T
    aa, bb = np.asarray(diagonal)[i], np.asarray(diagonal)[j]
    cc = np.asarray(cov_pairs)
    if cc.shape != aa.shape:
        raise ValueError('Pair covariance shape differs from pair geometry.')
    det = aa*bb-cc**2
    if np.any(det <= np.maximum(aa*bb, 1.)*1e-13):
        raise np.linalg.LinAlgError('Bivariate pair covariance is singular.')
    w = np.ones(len(edges)) if pair_weights is None else np.asarray(pair_weights,float)
    if w.shape != det.shape or np.any(~np.isfinite(w)) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError('Pair weights must be finite nonnegative values with positive sum.')
    if beta_fixed is None:
        # GLS normal equations using the pairwise inverse covariance weights.
        xi, xj, yi, yj = X[i], X[j], y[i], y[j]
        invaa, invbb, invab = bb/det*w, aa/det*w, -cc/det*w
        H = (xi.T @ (invaa[:,None]*xi + invab[:,None]*xj) +
             xj.T @ (invbb[:,None]*xj + invab[:,None]*xi))
        v = (xi.T @ (invaa*yi + invab*yj) +
             xj.T @ (invbb*yj + invab*yi))
        beta = np.linalg.solve(H, v) if p else np.zeros(0)
    rr = y - X @ beta
    ri, rj = rr[i], rr[j]
    quad = (bb*ri**2 + aa*rj**2 - 2*cc*ri*rj)/det
    nll = .5*np.sum(w*(np.log(det) + quad + 2*np.log(2*np.pi)))
    return float(nll), beta


def _bounded_likelihood_optimization(objective, initial, lower, upper, *,
                                      n_starts=2, random_state=33, maxiter=120):
    """Optimize bounds-normalized parameters without exposing an optimizer object."""
    from scipy.optimize import minimize
    initial = np.asarray(initial, float)
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if not len(initial) or not (len(lo) == len(hi) == len(initial)):
        raise ValueError('Supply explicit fitted parameters and bounds.')
    if np.any(~np.isfinite(lo+hi+initial)) or np.any(hi <= lo) or np.any((initial < lo)|(initial > hi)):
        raise ValueError('Finite increasing bounds must contain initial values.')
    if n_starts < 1:
        raise ValueError('n_starts must be at least 1.')
    scale = hi-lo
    seeds = [np.clip((initial-lo)/scale, 1e-7, 1-1e-7)]
    rng = np.random.default_rng(random_state)
    for _ in range(n_starts-1):
        seeds.append(np.clip(seeds[0] + rng.normal(0., .09, size=len(initial)), 1e-7, 1-1e-7))
    # Subtract a constant baseline so the optimizer's relative ftol test is
    # not dominated by the thousands of log(2*pi) terms in a composite score.
    # This changes neither the objective gradient nor its minimizer.
    baseline=float(objective(initial))
    if not np.isfinite(baseline):
        raise ValueError('Initial covariance/likelihood must be finite and feasible.')
    def scaled(t):
        try:
            out = float(objective(lo + np.asarray(t)*scale))
            return out-baseline if np.isfinite(out) else 1e20
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            return 1e20
    results = [minimize(scaled, t, method='L-BFGS-B',
                        bounds=[(0.,1.)]*len(t), options={'maxiter':maxiter,
                        'ftol':1e-9,'maxls':25}) for t in seeds]
    # With highly correlated nested LMC parameters, an L-BFGS-B line search
    # can declare success at its seed without changing ANY parameter. A
    # bounded derivative-free rescue avoids reporting that as a fitted model.
    if all(np.max(np.abs(np.asarray(r.x)-t))<1e-6 for r,t in zip(results,seeds)):
        rescue=minimize(scaled, seeds[0], method='Powell',
                        bounds=[(0.,1.)]*len(initial),
                        options={'maxiter':maxiter,
                                 'maxfev':max(120,maxiter*max(20,3*len(initial))),
                                 'ftol':1e-6,'xtol':1e-4})
        results.append(rescue)
    best = min(results, key=lambda r:float(r.fun))
    report = [dict(success=bool(r.success),objective=float(r.fun+baseline),
                   nfev=int(r.nfev),message=str(r.message)) for r in results]
    return lo+np.asarray(best.x)*scale, dict(success=bool(best.success),
        objective=float(best.fun+baseline),starts=report,
        bound_parameters=np.where(np.minimum(best.x,1-best.x)<.01)[0].tolist(),
        message=str(best.message))


def _likelihood_univariate_model(model):
    """Normalize a user-editable single or nested model, preserving source dicts."""
    spec = deepcopy(model)
    if 'structures' in spec:
        if 'spatial_dim' not in spec:
            spec['spatial_dim'] = spec['structures'][0]['params']['spatial_dim']
        spec.setdefault('b', 0.)
        _nested_verify(spec)
        return spec, True
    if 'params' not in spec or 'model_type' not in spec:
        raise ValueError('Provide a single {model_type, params} or nested {structures, b} model.')
    pp = spec['params']
    pp.setdefault('b', 0.)
    pp.setdefault('azimuth', 0.)
    pp.setdefault('dip', 0.)
    pp.setdefault('roll', 0.)
    _check_params(pp, spec['model_type'])
    return spec, False


def _likelihood_gls_independent_blocks(y, X, indices, matrices, method, beta_fixed):
    """Profile one shared linear mean over independent spatial fields.

    The covariance matrix is block diagonal in *field*, not in geographic
    position: two independent realizations on the same station grid remain
    independent. Separate event-specific intercepts can be included in X.
    """
    from scipy.linalg import cho_factor, cho_solve
    n,p=X.shape
    if method=='reml' and (p>=n or beta_fixed is not None):
        raise ValueError('REML requires free mean parameters and n>p.')
    logs=0.;quad=0.;H=np.zeros((p,p));rhs=np.zeros(p)
    factors=[]
    for ii,K in zip(indices,matrices):
        cf=cho_factor(K,lower=True,check_finite=False)
        logs+=2.*np.log(np.diag(cf[0])).sum()
        factors.append(cf)
        if beta_fixed is None:
            ki_x=cho_solve(cf,X[ii],check_finite=False)
            H+=X[ii].T@ki_x
            rhs+=X[ii].T@cho_solve(cf,y[ii],check_finite=False)
    beta=(np.linalg.solve(H,rhs) if p else np.zeros(0)) if beta_fixed is None else np.asarray(beta_fixed,float)
    for ii,cf in zip(indices,factors):
        r=y[ii]-X[ii]@beta
        quad+=float(r@cho_solve(cf,r,check_finite=False))
    nll=.5*(logs+quad+n*np.log(2*np.pi))
    if method=='reml':
        sign,ld=np.linalg.slogdet(H)
        if sign<=0:raise np.linalg.LinAlgError('Mean design is rank deficient for REML.')
        nll+=.5*(ld-p*np.log(2*np.pi))
    return float(nll),beta


def fit_anisotropy_likelihood(coordinates, values, *, model, method='reml',
                               design_matrix=None, mean_coefficients=None,
                               observation_error_var=None, pairs=None, pair_weights=None,
                               pair_max_distance=np.inf, pair_max_neighbors=48,
                               max_pairs=60000, pair_random_state=42,
                               anchor_indices=None, pair_group_labels=None, independent_groups=None, n_starts=2,
                               random_state=33, maxiter=120,
                               max_exact_observations=2500, jitter=0.):
    """Fit univariate single/nested 2D/3D covariance by ML, REML or pairwise CL.

    Parameters
    ----------
    model : dict
        Existing editable anisofit model; use ``fit`` and ``bounds`` to choose
        parameters, and ``tied`` to set e.g. r_intermediate=r_major. For nested
        models put fit/bounds/tied in each structure; use outer ``fit_nugget``
        and ``nugget_bounds`` for the shared nugget. Only explicitly listed
        parameters are fitted; omitted parameters remain unchanged.
    design_matrix : array, shape (n,p) or None
        User-defined mean regressors. Default is a constant intercept. An
        explicit depth trend can be supplied without preprocessing or silently
        detrending the observed property. The coefficients are profiled unless
        ``mean_coefficients`` fixes them. Rank must be full.
    observation_error_var : scalar or length-n array
        Independent observation-error variance, *separate* from the nugget.
    independent_groups : length-n array of field/realization IDs or None
        Independent groups have ZERO cross-group covariance, even when they
        repeat the same coordinates. The exact likelihood is factorized by
        group and a single shared covariance model is fitted. Supply an
        explicit mean design (e.g. event-intercept columns) if groups need
        distinct mean parameters. Composite pairs are *within-group only*.
    pairs : (m,2) int array or None
        Exact fixed composite-likelihood pair graph; otherwise select using
        project-independent geometry with equal allocation per variable pair
        type. The same graph is used at EVERY optimizer iteration.

    pair_weights : None, array or 'equal_group'
        Optional nonnegative weights on the *fixed* composite pair graph.
        'equal_group' gives each independent field equal aggregate weight,
        even when its number of selected pairs differs. If None, all pairs
        have weight one. The weights must not depend on observed values.

    REML uses an integrated/profiled GLS fixed-effects term and is not
    supported for a pre-fixed mean. Composite likelihood is the weighted sum
    of bivariate MARGINAL Gaussian log densities, not an exact REML or an
    independent-pairs likelihood. It does not yield Hessian-based CIs.

    Returns (fitted_model, diagnostics) including the estimated mean vector.
    """
    x = np.asarray(coordinates,float)
    y = np.asarray(values,float).ravel()
    if x.ndim != 2 or x.shape[1] not in (2,3) or y.shape != (len(x),):
        raise ValueError('Use (n,2/3) coordinates with one value per observation.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Screen missing/nonfinite observations before fitting.')
    d=x.shape[1]
    spec, nested = _likelihood_univariate_model(model)
    dim=int(spec['spatial_dim'] if nested else spec['params']['spatial_dim'])
    if dim != d:
        raise ValueError('Anisotropy model and coordinate dimension disagree.')
    X = np.ones((len(y), 1)) if design_matrix is None else np.asarray(design_matrix, float)
    if X.ndim != 2 or X.shape[0] != len(y) or not np.isfinite(X).all():
        raise ValueError('Invalid mean design matrix.')
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError('Mean design matrix has dependent columns.')
    if len(y) <= X.shape[1] or method not in ('ml','reml','composite'):
        raise ValueError('Not enough observations or invalid method.')
    err = np.broadcast_to(np.asarray(0. if observation_error_var is None else
                           observation_error_var,float), (len(y),)).copy()
    if np.any(~np.isfinite(err)) or np.any(err < 0) or jitter < 0:
        raise ValueError('Observation errors/jitter must be finite nonnegative variances.')
    if independent_groups is None:
        group_codes=np.zeros(len(x),dtype=int)
    else:
        raw_groups=np.asarray(independent_groups)
        if raw_groups.shape!=(len(x),):
            raise ValueError('independent_groups needs one realization ID per observation.')
        group_codes=np.unique(raw_groups,return_inverse=True)[1]
    group_indices=[np.flatnonzero(group_codes==k) for k in np.unique(group_codes)]
    if method != 'composite' and max(len(g) for g in group_indices)>max_exact_observations:
        raise ValueError('An independent group exceeds max_exact_observations; '
                         'choose a smaller explicit subset or composite likelihood.')
    variables=[]; initial=[]; lower=[]; upper=[]
    xmax=max(float(np.ptp(x,axis=0).max()),1.)
    max_var=max(float(np.var(y)),.1)
    general = dict(c0=(0.,5*max_var),r_major=(1.e-4,3*xmax),
        r_minor=(1.e-4,3*xmax),r_intermediate=(1.e-4,3*xmax),
        r_tertiary=(1.e-4,3*xmax),azimuth=(0.,180.),
        dip=(-80.,80.),roll=(-90.,90.),beta=(.05,2.),s=(.08,10.),
        b=(0.,5*max_var))
    items = spec['structures'] if nested else [spec]
    for j, component in enumerate(items):
        component.setdefault('fit',[])
        component.setdefault('bounds',{})
        component.setdefault('tied',{})
        pp=component['params']
        for dest, src in component['tied'].items():
            if dest in component['fit']:
                raise ValueError('A tied spatial parameter cannot also be free.')
            pp[dest]=float(pp[src])
        for key in component['fit']:
            if key not in general or (nested and key == 'b'):
                raise ValueError(f'Unsupported free parameter {key}.')
            a,b=map(float,component['bounds'].get(key,general[key]))
            variables.append((j,key)); initial.append(float(pp[key]));lower.append(a);upper.append(b)
    if nested and spec.get('fit_nugget',False):
        a,b=map(float,spec.get('nugget_bounds',general['b']))
        variables.append((-1,'b'));initial.append(float(spec['b']));lower.append(a);upper.append(b)
    if not variables:
        raise ValueError('Set explicit fit lists; fixed-only likelihoods need no optimization.')
    if mean_coefficients is not None:
        mean_coefficients = np.asarray(mean_coefficients,float)
        if mean_coefficients.shape != (X.shape[1],):
            raise ValueError('Fixed mean coefficient shape mismatch.')
    if method == 'reml' and mean_coefficients is not None:
        raise ValueError('REML requires estimated, not fixed mean coefficients.')
    if pair_group_labels is not None:
        pair_group_labels=np.asarray(pair_group_labels)
        if pair_group_labels.shape!=(len(y),):
            raise ValueError('pair_group_labels must be one group ID per observation.')
    if method == 'composite':
        from .aniso_utils import select_likelihood_pairs
        edges = (select_likelihood_pairs(x, labels=group_codes,
            pair_types=[(int(k),int(k)) for k in np.unique(group_codes)],
            max_distance=pair_max_distance,max_neighbors=pair_max_neighbors,max_pairs=max_pairs,
            random_state=pair_random_state,anchor_indices=anchor_indices)
            if pairs is None else np.asarray(pairs,int))
        if edges.ndim != 2 or edges.shape[1] != 2 or not len(edges) or np.any(edges<0) or np.any(edges>=len(x)) or np.any(edges[:,0] >= edges[:,1]):
            raise ValueError('Composite pairs require unique increasing observation indices.')
        if len(np.unique(edges,axis=0)) != len(edges):
            raise ValueError('Composite pairs contain duplicates.')
        if np.any(group_codes[edges[:,0]]!=group_codes[edges[:,1]]):
            raise ValueError('Independent realizations cannot contribute cross-realization pairs.')
        off = x[edges[:,0]]-x[edges[:,1]]
        if isinstance(pair_weights,str):
            if pair_weights!='equal_group':
                raise ValueError("pair_weights string must be 'equal_group'.")
            counts=np.bincount(group_codes[edges[:,0]],minlength=len(group_indices))
            if np.any(counts==0):
                raise ValueError('At least one independent group has no selected pairs.')
            pair_w=len(edges)/(len(group_indices)*counts[group_codes[edges[:,0]]])
        else:
            pair_w=pair_weights
    else:
        edges=None
        pair_w=None
        if len(group_indices)==1:
            off=x[:,None,:]-x[None,:,:]
            identity=np.eye(len(x),dtype=bool)
        else:
            off=[x[ii,None,:]-x[ii][None,:,:] for ii in group_indices]
            identity=[np.eye(len(ii),dtype=bool) for ii in group_indices]

    def unpack(v):
        out=deepcopy(spec)
        oo=out['structures'] if nested else [out]
        for (j,key),val in zip(variables,v):
            if j<0:out['b']=float(val)
            else:oo[j]['params'][key]=float(val)
        for component in oo:
            for dest,src in component.get('tied',{}).items():
                component['params'][dest]=float(component['params'][src])
        return out

    def covariance_for(p):
        if nested:
            _nested_verify(p)
            total = nested_variance(p)
            kernel=lambda delta,ident:nested_covariance(delta,p,ident)
        else:
            _check_params(p['params'],p['model_type'])
            total = float(p['params']['c0']+p['params']['b'])
            kernel=lambda delta,ident:covariance(delta,p['params'],p['model_type'],ident)
        if edges is not None:
            cov=kernel(off,False)
        elif len(group_indices)>1:
            cov=[kernel(d,m) for d,m in zip(off,identity)]
        else:
            cov=kernel(off,identity)
        if total <= 0:
            raise ValueError('A positive total variance is required.')
        return cov,total

    def eval_likelihood(v, return_mean=False):
        p=unpack(v)
        cov,total=covariance_for(p)
        if edges is None:
            if len(group_indices)>1:
                K=[]
                for ii, block in zip(group_indices,cov):
                    kk=block.copy()
                    kk.flat[::len(ii)+1]+=err[ii]+jitter
                    K.append(kk)
                nll,beta=_likelihood_gls_independent_blocks(y,X,group_indices,K,method,mean_coefficients)
            else:
                K=cov.copy()
                K.flat[::len(x)+1] += err+jitter
                nll,beta=_likelihood_gls(y,X,K=K,method=method,beta_fixed=mean_coefficients)
        else:
            nll,beta=_likelihood_gls(y,X,diagonal=total+err+jitter,
                cov_pairs=cov,pairs=edges,pair_weights=pair_w,method=method,beta_fixed=mean_coefficients)
        return (nll,beta) if return_mean else nll

    best, info = _bounded_likelihood_optimization(eval_likelihood,initial,lower,upper,
            n_starts=n_starts, random_state=random_state,maxiter=maxiter)
    fitted=unpack(best)
    try:
        nll,beta=eval_likelihood(best,True)
    except (ValueError,np.linalg.LinAlgError) as exc:
        raise RuntimeError('No feasible Gaussian covariance found; reduce/free fewer parameters.') from exc
    for item in (fitted['structures'] if nested else [fitted]):
        for key in ('fit','bounds','tied'):
            item.pop(key,None)
    for key in ('fit_nugget','nugget_bounds'):
        fitted.pop(key,None)
    warnings_list=[]
    if not info['success']:warnings_list.append('Optimizer convergence criteria not satisfied.')
    if info['bound_parameters']:warnings_list.append('At least one parameter within 1% of bound.')
    if nested:
        for st in fitted['structures']:
            if st['params']['r_major']>xmax:warnings_list.append('Range exceeds maximum component of sampled footprint.')
    elif fitted['params']['r_major']>xmax:
        warnings_list.append('Range exceeds maximum component of sampled footprint.')
    pair_counts = None
    if edges is not None and pair_group_labels is not None:
        n_within=int(np.count_nonzero(pair_group_labels[edges[:,0]]==pair_group_labels[edges[:,1]]))
        pair_counts=dict(within_group=n_within,between_group=len(edges)-n_within)
        if n_within==0 or n_within==len(edges):
            warnings_list.append('Composite graph excludes within-group or between-group pairs; spatial ranges may be unidentifiable.')
    info.update(method=method,nll=float(nll),mean_coefficients=beta.copy(),
        pair_group_counts=pair_counts,pair_weights_mode='equal_group' if isinstance(pair_weights,str) else ('user' if pair_weights is not None else 'uniform'),
        pair_weights_values=None if pair_w is None or isinstance(pair_w,str) else np.asarray(pair_w,float).copy(),
        n_observations=len(y),n_independent_groups=len(group_indices),
        group_sizes=[len(ii) for ii in group_indices],
        n_pairs=0 if edges is None else len(edges),
        n_mean_coefficients=X.shape[1],pair_selection=edges if edges is not None else None,
        observation_error_variance=err.copy(),warnings=list(dict.fromkeys(warnings_list)),
        uncertainty_note='Composite pairs are dependent: optimizer Hessian is not a valid covariance estimate.' if edges is not None else
            'Optimizer convergence does not establish parameter identifiability; validate profile likelihood/holdout.')
    return fitted, info



def fit_isotropic_likelihood(coordinates, values, *, model_type, method='reml',
                             initial=None, fix_nugget=True, fix_sill=False,
                             likelihood_options=None):
    """Use the shared Gaussian likelihood on an isotropic model.

    This is the compatibility adapter for ``variofit`` and ``correfit``.
    Estimation operates on *observations*, not binned semivariances/correlations.
    Its return parameters use the historical ``r,c0,b`` convention.
    Angular and geographic distance formulations are deliberately rejected by
    the calling functions: the Cartesian covariance must be PSD for any sites.

    No new covariance kernel is implemented here. ML/REML/composite use exactly
    the same distance/range convention as the anisotropic model and kriging.
    """
    pp=dict(initial or {})
    dim=np.asarray(coordinates).shape[1]
    if dim not in (2,3):raise ValueError('Isotropic likelihood requires 2D or 3D projected coordinates.')
    if model_type not in _VALID_MODELS:raise ValueError('Unsupported Gaussian covariance family.')
    if fix_sill and not fix_nugget:
        raise ValueError('Likelihood fixed-total-sill with free nugget is not yet supported; '
                         'set fix_nugget=True or use an explicit constrained covariance model.')
    yy=np.asarray(values,float).ravel()
    coords=np.asarray(coordinates,float)
    span=float(np.ptp(coords,axis=0).max())
    rang=float(pp.get('r',max(span/3.,1.e-3)))
    var=float(np.var(yy))
    c0=float(pp.get('c0',1. if fix_sill else max(var,.05)))
    b=float(pp.get('b',0. if fix_nugget else .05*max(var,.05)))
    shape={'spatial_dim':dim,'r_major':rang,'azimuth':0.,'dip':0.,'roll':0.,
           'r_minor':rang,'c0':c0,'b':b}
    if dim==3:shape.update(r_intermediate=rang,r_tertiary=rang)
    if model_type=='powered_exponential':shape['beta']=float(pp.get('beta',1.))
    if model_type=='matern':shape['s']=float(pp.get('s',.5))
    fit=['r_major']
    if not fix_sill:fit.append('c0')
    if not fix_nugget:fit.append('b')
    if model_type=='powered_exponential' and pp.get('fit_shape',False):fit.append('beta')
    if model_type=='matern' and pp.get('fit_shape',False):fit.append('s')
    tied={'r_minor':'r_major'} if dim==2 else {'r_intermediate':'r_major','r_tertiary':'r_major'}
    opts=dict(likelihood_options or {})
    user_bounds=opts.pop('bounds',{})
    if 'r' in user_bounds and 'r_major' not in user_bounds:user_bounds['r_major']=user_bounds.pop('r')
    spec={'model_type':model_type,'params':shape, 'fit':fit, 'tied':tied, 'bounds':user_bounds}
    out,diagnostics=fit_anisotropy_likelihood(coords,yy,model=spec,method=method,**opts)
    fitted=out['params']
    params=dict(r=float(fitted['r_major']),c0=float(fitted['c0']),b=float(fitted['b']))
    for key in ('beta','s'):
        if key in fitted:params[key]=float(fitted[key])
    return params,diagnostics


def bootstrap_composite_anisotropy(coordinates, values, *, model_template,
                                    fitted_model, fit_diagnostics,
                                    design_matrix=None, observation_error_var=None,
                                    independent_groups=None, n_bootstrap=50,
                                    random_state=2026, maxiter=75,
                                    max_simulation_observations=1200,
                                    min_success_fraction=.8,
                                    fit_options=None):
    """Dependence-preserving parametric bootstrap of *composite* ML estimates.

    Simulate full jointly Gaussian spatial fields from the fitted covariance,
    respecting nugget, observation error and independent-realization blocks;
    refit exactly the same *fixed pair graph* and free parameters. Unlike
    pair-resampling or an inverse composite Hessian, these simulations retain
    pair overlap and the dependence between observations. The uncertainty is
    model-conditional (misspecified spatial covariance can give poor coverage).

    ``model_template`` must be the ORIGINAL input with explicit ``fit`` lists,
    bounds and ties. ``fitted_model``/``fit_diagnostics`` are the outputs from
    ``fit_anisotropy_likelihood(method='composite')``. No fitting parameters or
    covariance conventions are inferred from a returned optimizer object.
    Failures are reported; intervals are not reported if fit reliability fails.
    """
    from scipy.linalg import cholesky
    x=np.asarray(coordinates,float)
    y=np.asarray(values,float).ravel()
    n=len(y)
    if x.ndim!=2 or len(x)!=n or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite matched coordinates and values required.')
    if not 2<=int(n_bootstrap) or not 0<min_success_fraction<=1:
        raise ValueError('Invalid bootstrap count or success threshold.')
    if n>max_simulation_observations:raise ValueError('Parametric bootstrap dense simulation exceeds explicit observation limit.')
    if fit_diagnostics.get('method')!='composite' or fit_diagnostics.get('pair_selection') is None:
        raise ValueError('Bootstrap requires composite-likelihood fit and its saved pair graph.')
    X=np.ones((n,1)) if design_matrix is None else np.asarray(design_matrix,float)
    beta=np.asarray(fit_diagnostics['mean_coefficients'],float)
    if X.shape!=(n,len(beta)):raise ValueError('Mean design incompatible with fitted coefficient count.')
    err=np.broadcast_to(np.asarray(0. if observation_error_var is None else observation_error_var,float),(n,)).copy()
    if np.any(~np.isfinite(err)) or np.any(err<0):raise ValueError('Invalid observation noise variances.')
    groups=np.zeros(n,dtype=int) if independent_groups is None else np.unique(np.asarray(independent_groups),return_inverse=True)[1]
    if groups.shape!=(n,):raise ValueError('Independent-group labels must have n elements.')
    independent=[np.flatnonzero(groups==i) for i in np.unique(groups)]
    fit_model=deepcopy(model_template)
    if 'structures' in fit_model:
        if len(fit_model['structures'])!=len(fitted_model['structures']):raise ValueError('Structure count mismatch.')
        for spec,est in zip(fit_model['structures'],fitted_model['structures']):spec['params'].update(est['params'])
        fit_model['b']=float(fitted_model['b'])
    else:
        fit_model['params'].update(fitted_model['params'])
    sample_factors=[]
    for ii in independent:
        d=x[ii,None,:]-x[ii][None,:,:]
        ident=np.eye(len(ii),dtype=bool)
        K=(nested_covariance(d,fitted_model,ident) if 'structures' in fitted_model else
           covariance(d,fitted_model['params'],fitted_model['model_type'],ident)).copy()
        K.flat[::len(ii)+1]+=err[ii]
        try:sample_factors.append(cholesky(K,lower=True,check_finite=False))
        except np.linalg.LinAlgError as exc:
            raise ValueError('Fitted covariance is singular at the observations; cannot simulate bootstrap data.') from exc
    keys=[]
    def flatten(p):
        if 'structures' in p:
            return {f'structure{k}.{name}':float(s['params'][name]) for k,s in enumerate(p['structures'])
                    for name in s['params'] if name in ('c0','r_major','r_minor','r_intermediate','r_tertiary','azimuth','dip','roll','beta','s')} | {'b':float(p['b'])}
        return {name:float(value) for name,value in p['params'].items()
                if name in ('c0','b','r_major','r_minor','r_intermediate','r_tertiary','azimuth','dip','roll','beta','s')}
    target=flatten(fitted_model)
    # Only fitted scalars are inferentially meaningful; no CI for fixed/tied values.
    free_names=[]
    if 'structures' in fit_model:
        for k,s in enumerate(fit_model['structures']):free_names.extend(f'structure{k}.{name}' for name in s.get('fit',[]))
        if fit_model.get('fit_nugget',False):free_names.append('b')
    else:free_names=list(fit_model.get('fit',[]))
    if not free_names:raise ValueError('Original model must contain explicit free parameter lists.')
    samples=[];failures=[];rng=np.random.default_rng(random_state)
    chosen_pairs=np.asarray(fit_diagnostics['pair_selection'],int)
    options=dict(fit_options or {})
    forbidden={'pairs','method','model','independent_groups','design_matrix','observation_error_var'}
    if forbidden.intersection(options):raise ValueError('fit_options contains a controlled bootstrap setting.')
    for b in range(int(n_bootstrap)):
        simulated=X@beta
        for ii,L in zip(independent,sample_factors):
            simulated[ii]+=L@rng.standard_normal(len(ii))
        try:
            est,report=fit_anisotropy_likelihood(x,simulated,model=fit_model,method='composite',
                   design_matrix=X,observation_error_var=err,independent_groups=groups,
                   pairs=chosen_pairs,n_starts=1,random_state=random_state+b,maxiter=maxiter,
                   **options)
            if not report.get('success',False):
                failures.append((b,'Optimizer convergence not established'));continue
            vals=flatten(est)
            if all(np.isfinite(vals[key]) for key in free_names):samples.append([vals[key] for key in free_names])
            else:failures.append((b,'Nonfinite fitted parameter'))
        except (ValueError,RuntimeError,np.linalg.LinAlgError,OverflowError) as exc:
            failures.append((b,str(exc)[:160]))
    arr=np.asarray(samples,float).reshape(-1,len(free_names))
    valid=len(samples)/int(n_bootstrap)>=min_success_fraction
    intervals={k:tuple(map(float,np.percentile(arr[:,j],[2.5,97.5]))) for j,k in enumerate(free_names)} if valid else None
    return dict(method='parametric_spatial_bootstrap',model_conditional=True,
        n_bootstrap=int(n_bootstrap),n_success=len(samples),n_failed=len(failures),
        success_fraction=len(samples)/int(n_bootstrap),failed_replicates=failures,
        parameter_names=free_names,samples=arr,intervals=intervals,
        interval_status=('calculated' if valid else 'unavailable_insufficient_convergence'),
        warning=('Intervals are model-conditional; assess misspecification and spatial parameter boundaries. '
                 'Small bootstrap counts are diagnostic only, not stable 95% confidence limits. '
                 'Resampling observation pairs independently is deliberately not used.'))


def godambe_composite_anisotropy(coordinates, values, *, model_template,
                                  fitted_model, fit_diagnostics, independent_groups,
                                  design_matrix=None, observation_error_var=None,
                                  min_groups=10, relative_step=1.0e-4,
                                  max_joint_parameters=12):
    """Godambe sandwich based on INDEPENDENT spatial-field composite scores.

    Each field contributes its *entire weighted marginal-pair score*; pairs
    inside a field are dependent and are NOT treated as replicates. Sensitivity
    H is the numerical Hessian of the full joint negative composite likelihood.
    J is the empirical variance of independent field scores, including mean
    nuisance coefficients. Covariance is H^-1 J H^-1 (on physical scales).

    Requires >= min_groups genuinely independent fields/realizations and the
    original model's explicit free parameters; small-group asymptotics may be
    unreliable even when this threshold is met. Does NOT apply to a single CPT
    field. Boundary or ill-conditioned solutions fail closed rather than report
    misleading confidence intervals. Standard 95% Wald intervals are returned
    only for a regular interior solution. For one field, use the spatial
    parametric bootstrap instead.
    """
    from copy import deepcopy
    x=np.asarray(coordinates,float);y=np.asarray(values,float).ravel()
    n=len(y)
    if x.ndim!=2 or len(x)!=n or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite projected coordinates and observed values required.')
    if fit_diagnostics.get('method')!='composite':raise ValueError('Godambe is only defined here for composite fits.')
    group_id=np.asarray(independent_groups)
    if group_id.shape!=(n,):raise ValueError('Each observation needs an independent group ID.')
    groups=np.unique(group_id,return_inverse=True)[1]
    ng=len(np.unique(groups))
    if ng<int(min_groups) or ng<3:
        raise ValueError('Insufficient independent groups for empirical Godambe score variability.')
    edges=np.asarray(fit_diagnostics['pair_selection'],int)
    if edges.ndim!=2 or edges.shape[1]!=2 or not len(edges):raise ValueError('Composite pair selection is missing.')
    if np.any(groups[edges[:,0]]!=groups[edges[:,1]]):raise ValueError('Pairs cross independent fields.')
    err=np.broadcast_to(np.asarray(0. if observation_error_var is None else observation_error_var,float),(n,)).copy()
    X=np.ones((n,1)) if design_matrix is None else np.asarray(design_matrix,float)
    beta=np.asarray(fit_diagnostics['mean_coefficients'],float)
    if X.shape!=(n,len(beta)):raise ValueError('Design matrix/estimated mean mismatch.')
    model, nested = _likelihood_univariate_model(model_template)
    orig=deepcopy(model)
    sample=deepcopy(fitted_model)
    items=orig['structures'] if nested else [orig]
    fitted_items=sample['structures'] if nested else [sample]
    names=[];coeffs=[];lo=[];hi=[]
    span=max(float(np.ptp(x,axis=0).max()),1.)
    for k,(a,b) in enumerate(zip(items,fitted_items)):
        for key in a.get('fit',[]):
            if key in a.get('tied',{}):raise ValueError('Free and tied parameters conflict.')
            val=float(b['params'][key]);typ='r' if key.startswith('r_') else key
            defaults=(1e-4,span*3) if typ=='r' else ((0.,180.) if key=='azimuth' else
                     ((-80.,80.) if key in ('dip','roll') else (0.,max(5*np.var(y),.5))))
            bounds=tuple(a.get('bounds',{}).get(key,defaults))
            names.append((k,key));coeffs.append(val);lo.append(bounds[0]);hi.append(bounds[1])
    if nested and orig.get('fit_nugget',False):
        names.append((-1,'b'));coeffs.append(float(sample['b']))
        bounds=orig.get('nugget_bounds',(0.,max(5*np.var(y),.5)))
        lo.append(bounds[0]);hi.append(bounds[1])
    if not names:raise ValueError('No free covariance parameters.')
    if not (0<relative_step<.01):raise ValueError('Invalid finite-difference step.')
    p=len(coeffs);q=len(beta)
    if p+q>max_joint_parameters:
        raise ValueError('Joint Godambe dimension too large; restrict parameters or use bootstrap.')
    lo=np.asarray(lo,float);hi=np.asarray(hi,float);coeffs=np.asarray(coeffs,float)
    width=hi-lo
    interior=np.minimum((coeffs-lo)/width,(hi-coeffs)/width)
    if np.any(interior<10*relative_step):
        raise ValueError('Fitted covariance parameter near bound: normal Wald intervals are unreliable.')
    scale_beta=np.maximum(np.std(y),.1)*np.ones(q)
    z0=np.r_[(coeffs-lo)/width,beta/scale_beta]
    weights=fit_diagnostics.get('pair_weights_values')
    if weights is None:
        weights=np.ones(len(edges))
    else:weights=np.asarray(weights,float)
    if weights.shape!=(len(edges),):raise ValueError('Saved pair weights do not match saved graph.')
    # Stable masks/multiplicities reused in all numerical evaluations.
    off=x[edges[:,0]]-x[edges[:,1]]
    per_group=[np.flatnonzero(groups[edges[:,0]]==g) for g in range(ng)]
    if any(len(ii)==0 for ii in per_group):raise ValueError('Every group needs at least one pair.')
    def score_components(z):
        v=lo+z[:p]*width
        pp=deepcopy(orig)
        oo=pp['structures'] if nested else [pp]
        for (k,key),value in zip(names,v):
            if k<0:pp['b']=float(value)
            else:oo[k]['params'][key]=float(value)
        for st in oo:
            for dest,src in st.get('tied',{}).items():st['params'][dest]=float(st['params'][src])
        if nested:
            _nested_verify(pp)
            total=nested_variance(pp);paircov=nested_covariance(off,pp,False)
        else:
            _check_params(pp['params'],pp['model_type'])
            total=float(pp['params']['c0']+pp['params']['b'])
            paircov=covariance(off,pp['params'],pp['model_type'],False)
        d=total+err
        fixedbeta=z[p:]*scale_beta
        nll=np.zeros(ng)
        for ig,sel in enumerate(per_group):
            nll[ig]=_likelihood_gls(y,X,diagonal=d,cov_pairs=paircov[sel],pairs=edges[sel],
                        method='composite',pair_weights=weights[sel],beta_fixed=fixedbeta)[0]
        return nll
    dz=np.full(len(z0),float(relative_step))
    def gradient(z):
        arr=[]
        for j in range(len(z)):
            step=np.zeros_like(z);step[j]=dz[j]
            arr.append((score_components(z+step)-score_components(z-step))/(2*dz[j]))
        return np.column_stack(arr)
    scores=gradient(z0)
    # H=Jacobian(total score); finite differences also account for estimated
    # nuisance mean. Symmetry and PD are mandatory checks, not silent clipping.
    H=np.zeros((len(z0),len(z0)))
    for j in range(len(z0)):
        step=np.zeros_like(z0);step[j]=dz[j]
        H[:,j]=(gradient(z0+step).sum(axis=0)-gradient(z0-step).sum(axis=0))/(2*dz[j])
    H=(H+H.T)*.5
    centered=scores-scores.mean(axis=0)
    J=ng/(ng-1.)*(centered.T@centered)
    eig=np.linalg.eigvalsh(H)
    if eig.min()<=0 or np.linalg.cond(H)>1e10:
        raise ValueError('Composite sensitivity singular/indefinite: parameters are not locally identified.')
    inv=np.linalg.inv(H)
    cov_z=inv@J@inv
    cov_z=(cov_z+cov_z.T)*.5
    scales=np.r_[width,scale_beta]
    C=(scales[:,None]*cov_z)*scales[None,:]
    if np.linalg.eigvalsh(C).min() < -1e-7*max(np.max(np.diag(C)),1.):
        raise ValueError('Estimated Godambe covariance is not PSD.')
    stderrs=np.sqrt(np.maximum(np.diag(C),0.))
    point=np.r_[coeffs,beta]
    labels=([(f'structure{k}.{key}' if nested and k>=0 else key) for k,key in names] +
            [f'beta{k}' for k in range(q)])
    # More reliable for many independent groups; use an approximate 1.96
    # multiplier rather than pretending finite field counts imply exact normality.
    ci={label:(float(val-1.96*se),float(val+1.96*se)) for label,val,se in zip(labels,point,stderrs)}
    return dict(method='independent_field_godambe',parameters=labels,estimate=point,
         covariance=C,stderr=stderrs,intervals=ci,n_independent_fields=ng,
         H_scaled=H,J_scaled=J,condition_number=float(np.linalg.cond(H)),
         score_matrix=scores,
         warning=('Godambe inference assumes independent replicate fields with a common fitted model; '
                  'the pair counts are NOT replicate counts. Near-bound parameters and weak spatial '
                  'identifiability invalidate Gaussian Wald intervals.'))
