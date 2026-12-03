"""Categorical indicator kriging and sequential indicator simulation (SIS).

A single indicator model is fitted/provided for each *category*. The existing
SK/OK solvers evaluate the covariance, including anisotropic or nested models;
no alternate kriging mathematics is introduced here. See Mizuno & Deutsch
(2022), Geostatistics Lessons, Sequential Indicator Simulation.

Only mutually exclusive *categorical* indicators are simulated here. Continuous
threshold-indicator CDFs require threshold order correction and tail models and
are deliberately not represented as categorical SIS.
"""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
import warnings
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.spatial import cKDTree
from . import anisofit as _af

from .skrig import simple_kriging
from .okrig import ordinary_kriging


def _prepare(values, coords, categories, proportions, weights=None):
    values = np.asarray(values)
    x = np.asarray(coords, dtype=float)
    if x.ndim != 2 or x.shape[1] not in (1, 2, 3) or len(values) != len(x) or not len(x):
        raise ValueError('values and coordinates must have consistent shapes (n,) and (n,d), d=1,2,3.')
    if not np.isfinite(x).all():
        raise ValueError('All coordinates must be finite; filter missing locations before calling.')
    if categories is None:
        categories = np.unique(values)
    categories = np.asarray(categories)
    if categories.ndim != 1 or len(categories) < 2 or len(np.unique(categories)) != len(categories):
        raise ValueError('Provide at least two distinct categories.')
    if not np.isin(values, categories).all():
        raise ValueError('Every observation must belong to a supplied category.')
    if proportions is None:
        if weights is None:
            w = np.ones(len(values)) / len(values)
        else:
            w = np.asarray(weights, float)
            if w.shape != (len(values),) or np.any(w < 0) or not np.isfinite(w).all() or not w.sum() > 0:
                raise ValueError('weights must be nonnegative finite observation weights with positive sum.')
            w = w / w.sum()
        proportions = np.array([w @ (values == k) for k in categories], float)
    else:
        proportions = np.asarray(proportions, float)
        if proportions.shape != (len(categories),) or not np.isfinite(proportions).all() or np.any(proportions < 0) or not np.isclose(proportions.sum(), 1, atol=1e-8):
            raise ValueError('proportions must be nonnegative and sum to one.')
    # Ambiguous hard data cannot be honoured by indicator kriging or SIS.
    _, inverse = np.unique(x, axis=0, return_inverse=True)
    for j in np.unique(inverse):
        if np.unique(values[inverse == j]).size > 1:
            raise ValueError('Contradictory categories at an identical observation coordinate.')
    return values, x, categories, proportions


def _models_for_categories(models, categories):
    if isinstance(models, Mapping):
        try:
            entries = [models[k] for k in categories]
        except KeyError as exc:
            raise ValueError(f'Missing covariance specification for indicator {exc}.') from exc
    else:
        entries = list(models)
    if len(entries) != len(categories):
        raise ValueError('Supply exactly one covariance model per category.')
    specs = []
    for e in entries:
        if not isinstance(e, Mapping):
            raise ValueError('Each indicator model must be a mapping.')
        family = str(e.get('model_family', 'variogram'))
        name = e.get('model_type')
        if family not in ('variogram', 'correlation') or not isinstance(name, str):
            raise ValueError("Models require model_type and model_family='variogram'/'correlation'.")
        if (e.get('theta') is None) == (e.get('params') is None):
            raise ValueError('Specify exactly one of model params or theta.')
        specs.append(dict(model_family=family, model_type=name,
                          params=e.get('params'), theta=e.get('theta'),
                          sigma2=e.get('sigma2')))
    return specs


def _lvm_inputs(obs, targets, n, m, K):
    if obs is None or targets is None:
        raise ValueError("method='lvm' requires local_proportions_obs and local_proportions_targets.")
    a = np.asarray(obs, float)
    b = np.asarray(targets, float)
    if a.shape != (n, K) or b.shape != (m, K):
        raise ValueError('LVM probability maps must have shapes (n_observations, K) and (n_targets, K).')
    for p in (a, b):
        if not np.isfinite(p).all() or np.any(p < -1e-10) or np.any(p > 1+1e-10) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-7):
            raise ValueError('Every LVM row must be a valid categorical probability vector.')
    return a, b


def _correct_probabilities(raw):
    """GSLIB-style nonnegative truncation and sum-to-one renormalization.

    This is a correction of *indicator kriging estimates*, not a proof that the
    univariate indicator covariance models form a jointly valid categorical RF.
    """
    raw = np.asarray(raw, float)
    if not np.isfinite(raw).all():
        raise ValueError('Indicator kriging produced non-finite probability estimates.')
    positive = np.maximum(raw, 0.)
    denominator = positive.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0):
        raise ValueError('All indicators were nonpositive at a target. Check covariance models and local means.')
    corrected = positive / denominator
    return corrected


def indicator_kriging(values, coords, targets, *, models=None, lmc_structures=None, categories=None, method='sk',
                      proportions=None, local_proportions_obs=None,
                      local_proportions_targets=None, weights=None, max_neighbors=24,
                      distance_type='cartesian', projection='WGS84', jitter=1e-10,
                      honor_observations=True, return_diagnostics=False,
                      soft_probabilities_obs=None, soft_error_var=None):
    """Estimate categorical probabilities by class-specific SK, OK, or LVM-SK.

    Parameters
    ----------
    values : (n,) categorical labels or None
        Hard category labels, or None when all conditioning information is
        supplied through ``soft_probabilities_obs``. With soft data the
        nominal hard labels (if supplied) are not used in the estimator.
    coords, targets : (n,d), (m,d) coordinates; d=1,2,3
    models : mapping {category: specification} or list in ``categories`` order, optional
        Each specification holds ``model_type`` and either ``params`` or
        ``theta``; optional ``model_family`` and ``sigma2``. Principal-axis
        anisotropy and nested covariance models use the existing parameter
        dictionaries, with ``model_type='nested'`` when appropriate.
        Exactly one of ``models`` and ``lmc_structures`` is required.
    lmc_structures : list[dict], optional
        A jointly valid categorical LMC with PSD coregionalization matrices.
        One-hot sum constraints and Bernoulli marginal covariance are checked.
        Joint cokriging operates in a K-1 contrast basis, avoiding singular
        three-indicator systems; projected Cartesian coordinates are required.
    method : {'sk','ok','lvm'}
        SK uses the supplied/estimated global proportions. LVM uses *known*
        location-specific probability vectors at all observations/targets.
        OK treats each category mean as unknown over the selected neighbours.
        Spatially varying proportions with a stationary residual LMC are a
        working approximation: a fixed zero-lag indicator covariance cannot
        equal diag(p(s))-p(s)p(s).T for every varying local proportion.
    proportions : (K,) array, optional
        Global category probabilities, ordered as categories. These are also
        used as SK means. Supply declustering weights or known population
        probabilities for spatially biased samples.
    local_proportions_obs, local_proportions_targets : (n,K), (m,K) arrays
        Required with method='lvm'. Provided by an external proportion/trend
        model, not fitted using validation target categories.
    honor_observations : bool
        Force exact one-hot probabilities at colocated hard-data sites.
    soft_probabilities_obs : (n,K) array_like, optional
        Calibrated probabilities for the observed categories, in category order.
        Used as soft indicator values instead of one-hot labels, even when
        no hard labels were observed. This is a linear working-indicator
        approximation, not exact inference under a latent categorical
        observation model. Colocated targets are not forced to hard labels.
        SIS still requires hard categories.
    soft_error_var : scalar, (n,) or (n,K) array_like, optional
        Known additive error variance of the soft *indicator proxy*, in
        squared-indicator units. Do not pass measurement-error variance of
        the original continuous variable (e.g. variance of ln Vs30), nor
        automatically equate it with p(1-p). Omitted means no extra error.
        Currently supported with independent indicator models, not joint LMC.
    return_diagnostics : bool
        Also return raw uncorrected kriging estimates, correction magnitudes,
        category order and per-category working-model kriging variances.

    Returns
    -------
    probabilities : (m,K) float array
        Valid categorical probabilities after nonnegative truncation and
        normalization. The kriging variance of a binary indicator is *not*
        the posterior categorical uncertainty; use p*(1-p) or entropy.
    diagnostics : dict, optional
    """
    if values is None:
        if soft_probabilities_obs is None or categories is None:
            raise ValueError('Without hard labels, provide soft_probabilities_obs and categories.')
        x = np.asarray(coords, float)
        cats = np.asarray(categories)
        if (x.ndim != 2 or x.shape[1] not in (1,2,3) or len(x) == 0
                or not np.isfinite(x).all() or cats.ndim != 1
                or len(cats) < 2 or len(np.unique(cats)) != len(cats)):
            raise ValueError('Provide valid coordinates and at least two category labels.')
        soft_input = np.asarray(soft_probabilities_obs, float)
        if (soft_input.shape != (len(x),len(cats)) or not np.isfinite(soft_input).all()
                or np.any((soft_input<0.) | (soft_input>1.))
                or not np.allclose(soft_input.sum(axis=1), 1., atol=1e-8)):
            raise ValueError('Soft category probabilities must have shape (n,K) and sum to one.')
        priors = soft_input.mean(axis=0) if proportions is None else np.asarray(proportions,float)
        if (priors.shape != (len(cats),) or not np.isfinite(priors).all()
                or np.any(priors<0.) or not np.isclose(priors.sum(),1.,atol=1e-8)):
            raise ValueError('proportions must be nonnegative, length K and sum to one.')
        # Labels are a placeholder for paths that only operate on hard data.
        # Both independent and LMC calculations use soft probabilities below.
        values = np.full(len(x), cats[0], dtype=cats.dtype)
    else:
        values, x, cats, priors = _prepare(values, coords, categories, proportions, weights)
    t = np.asarray(targets, float)
    if t.ndim != 2 or t.shape[1] != x.shape[1] or not np.isfinite(t).all():
        raise ValueError('targets must be a finite (m,d) coordinate array matching coords.')
    K, m, n = len(cats), len(t), len(x)
    soft = None
    if soft_probabilities_obs is not None:
        soft = np.asarray(soft_probabilities_obs, dtype=float)
        if soft.shape != (n, K) or not np.isfinite(soft).all():
            raise ValueError('soft_probabilities_obs must be a finite (n,K) array.')
        if np.any((soft < 0.) | (soft > 1.)) or not np.allclose(soft.sum(axis=1), 1., atol=1e-8):
            raise ValueError('Soft category probabilities must be in [0,1] and sum to one.')
        if proportions is None:
            priors = soft.mean(axis=0)
    if soft_error_var is not None and soft is None:
        raise ValueError('soft_error_var requires soft_probabilities_obs.')
    if soft_error_var is not None and lmc_structures is not None:
        raise ValueError('soft_error_var is not implemented for joint categorical LMC.')
    error = None
    if soft_error_var is not None:
        error = np.asarray(soft_error_var, float)
        try:
            error = np.broadcast_to(error, (n,K))
        except ValueError as exc:
            if error.shape == (n,):
                error = np.repeat(error[:,None], K, axis=1)
            else:
                raise ValueError('soft_error_var must be scalar, (n,) or (n,K).') from exc
        if not np.isfinite(error).all() or np.any(error < 0.):
            raise ValueError('soft_error_var must be nonnegative and finite.')
    if method not in ('sk','ok','lvm'):
        raise ValueError("method must be 'sk', 'ok', or 'lvm'.")
    if lmc_structures is not None:
        if models is not None:
            raise ValueError('Specify either individual indicator models or joint lmc_structures, not both.')
        lm_obs = lm_t = None
        if method == 'lvm':
            lm_obs, lm_t = _lvm_inputs(local_proportions_obs, local_proportions_targets, n, m, K)
        elif local_proportions_obs is not None or local_proportions_targets is not None:
            raise ValueError('Local proportions are only valid with method=lvm.')
        return _indicator_lmc_kriging(values,x,t,lmc_structures,cats,priors,method,
              lm_obs,lm_t,max_neighbors,jitter,honor_observations and soft is None,
              return_diagnostics, distance_type=distance_type,projection=projection,
              soft_obs=soft)
    specs = _models_for_categories(models, cats)
    # A stationary binary indicator has variance p(1-p). Warn rather than
    # silently rescale user-provided covariance dictionaries.
    for k, (cat, spec) in enumerate(zip(cats, specs)):
        prm = spec['params']
        if prm is None:
            continue
        if 'structures' in prm:
            v_model = float(prm.get('b', 0)) + sum(float(part['params'].get('c0', 0))
                for part in prm['structures'])
        else:
            v_model = float(prm.get('c0', 0)) + float(prm.get('b', 0))
        if spec['sigma2'] is not None:
            v_model = float(spec['sigma2'])
        v_bern = float(priors[k]*(1.-priors[k]))
        if not np.isclose(v_model, v_bern, rtol=.15, atol=.002):
            warnings.warn(f'Indicator {cat}: model variance {v_model:g} differs from '
                f'Bernoulli p(1-p)={v_bern:g}; check the indicator covariance sill.',
                RuntimeWarning, stacklevel=2)
    lm_obs = lm_t = None
    if method == 'lvm':
        lm_obs, lm_t = _lvm_inputs(local_proportions_obs, local_proportions_targets, n, m, K)
    elif local_proportions_obs is not None or local_proportions_targets is not None:
        raise ValueError('Local probabilities are only used with method=lvm.')
    raw = np.zeros((m, K), float)
    kriging_variances = np.zeros((m, K), float)
    kwargs = dict(coords=x, targets=t, distance_type=distance_type,
                  projection=projection, max_neighbors=max_neighbors, jitter=jitter)
    for k, (cat, spec) in enumerate(zip(cats, specs)):
        indicator = np.asarray(values == cat, float) if soft is None else soft[:,k]
        if method == 'sk' and priors[k] in (0., 1.) and np.all(indicator == priors[k]):
            raw[:,k] = priors[k]
            continue
        if method == 'ok' and np.all(indicator == indicator[0]):
            # Ordinary kriging of a spatially constant hard indicator is constant.
            raw[:,k] = indicator[0]
            continue
        if method == 'lvm' and spec['params'] is not None:
            pp = spec['params']
            if 'structures' not in pp and float(pp.get('c0', 1)) + float(pp.get('b', 0)) == 0:
                raw[:,k] = lm_t[:,k]
                continue
        extra = {**kwargs, **spec}
        if error is not None:
            extra['obs_error_var'] = error[:,k]
        if method == 'ok':
            estimate, variance = ordinary_kriging(indicator, **extra)
        elif method == 'lvm':
            estimate, variance = simple_kriging(indicator, mean='lvm',
                mean_obs=lm_obs[:, k], mean_targets=lm_t[:, k], **extra)
        else:
            estimate, variance = simple_kriging(indicator, mean=float(priors[k]), **extra)
        raw[:,k] = estimate
        kriging_variances[:,k] = variance
    corrected = _correct_probabilities(raw)
    hard_matches = np.zeros(m, bool)
    if honor_observations and soft is None:
        # Exact one-hot conditioning for hard labels, independent of nugget.
        # If duplicate data locations disagree, a one-hot correction would be ambiguous.
        from scipy.spatial import cKDTree
        tree = cKDTree(x)
        nearest, ids = tree.query(t, k=1)
        hard_matches = nearest <= (1e-9 * max(1., np.ptp(x, axis=0).max()))
        if np.any(hard_matches):
            match_indices = np.flatnonzero(hard_matches)
            for ti in match_indices:
                co_ids = tree.query_ball_point(t[ti], r=1e-9*max(1., np.ptp(x,axis=0).max()))
                if len(set(values[co_ids].tolist())) != 1:
                    raise ValueError('Conflicting hard-data categories at coincident observation locations.')
                corrected[ti] = (cats == values[ids[ti]]).astype(float)
    if return_diagnostics:
        delta = np.max(np.abs(corrected-raw), axis=1)
        return corrected, dict(categories=cats.copy(), raw=raw, working_variance=kriging_variances,
            adjusted=np.any(np.abs(corrected - raw)>1e-8, axis=1),
            correction_max=delta, hard_matches=hard_matches,
            n_adjusted=int(np.count_nonzero(delta>1e-8)),
            soft_observations=soft is not None)
    return corrected


def sequential_indicator_simulation(values, coords, targets, *, models=None, lmc_structures=None,
                                    categories=None, method='sk', proportions=None,
                                    local_proportions_obs=None,
                                    local_proportions_targets=None, weights=None,
                                    n_realizations=1, random_state=None,
                                    max_neighbors=16, distance_type='cartesian',
                                    projection='WGS84', jitter=1e-10,
                                    return_diagnostics=False, show_progress=False):
    """Sequential categorical simulation on a random path with hard conditioning.

    At each unvisited site the existing indicator SK/OK/LVM estimator produces
    a categorical PDF, corrected to the simplex; a category is drawn from it
    and becomes a hard observation for subsequent locations. Different
    categories may have different valid isotropic or rotated covariance models.
    Returns (n_realizations, n_targets) labels in the provided category dtype.

    For unconditional simulation pass values=None, coords=None and explicit
    categories/proportions, with method='sk' or 'lvm'. The first node is
    drawn from its prior probabilities; subsequent nodes use the same SIS
    algorithm. SIS is a sequential approximation, not exact categorical
    joint simulation from an arbitrary indicator covariance.

    The n_targets locations must be unique. Targets collocated with hard data
    are fixed without simulation. LVM maps apply to simulated nodes too.
    The method assumes stationary indicator residual covariances; 3D uses the
    same projected coordinate/metric conventions as the existing kriging tools.
    Supply exactly one of ``models`` (independent indicator working models)
    and ``lmc_structures`` (constrained joint categorical LMC).
    ``show_progress=True`` displays a tqdm bar updated after each simulated
    site, over all requested realizations. Its default is False for backwards
    compatibility; it has no effect on random sampling.
    """
    t = np.asarray(targets, float)
    # With no conditioning data a proper categorical prior must be supplied.
    # Do not invent unknown ordinary-kriging proportions from simulated data.
    unconditional = values is None or len(values)==0
    if unconditional:
        if values is None and coords is not None and len(coords):
            raise ValueError('Unconditional SIS cannot have nonempty observation coordinates.')
        if coords is not None and len(coords):
            raise ValueError('No observation coordinates are allowed without values.')
        if t.ndim!=2 or not len(t) or t.shape[1] not in (1,2,3):
            raise ValueError('Unconditional SIS requires nonempty (m,d) targets.')
        if categories is None or proportions is None or method not in ('sk','lvm') or weights is not None:
            raise ValueError('Unconditional SIS requires categories, proportions and SK/LVM; no observation weights.')
        cats=np.asarray(categories); priors=np.asarray(proportions,float)
        if cats.ndim!=1 or len(cats)<2 or len(np.unique(cats))!=len(cats) or priors.shape!=(len(cats),) or not np.isfinite(priors).all() or np.any(priors<0) or not np.isclose(priors.sum(),1.,atol=1e-8):
            raise ValueError('Invalid categories or prior proportions.')
        values=np.empty(0,dtype=cats.dtype); x=np.empty((0,t.shape[1]))
        if method=='lvm' and local_proportions_obs is None:
            local_proportions_obs=np.empty((0,len(cats)))
    else:
        values, x, cats, priors = _prepare(values, coords, categories, proportions, weights)
    if t.ndim != 2 or t.shape[1] != x.shape[1] or not np.isfinite(t).all():
        raise ValueError('targets must be finite (m,d) locations matching coords.')
    if len(np.unique(t, axis=0)) != len(t):
        raise ValueError('SIS target locations must be distinct.')
    if method not in ('sk', 'ok', 'lvm'):
        raise ValueError("method must be 'sk', 'ok', or 'lvm'.")
    if (models is None) == (lmc_structures is None):
        raise ValueError('Specify exactly one of models or lmc_structures.')
    if lmc_structures is None:
        _models_for_categories(models, cats)
    else:
        _validate_indicator_lmc(lmc_structures, priors, len(cats), x.shape[1])
    if not isinstance(n_realizations, (int, np.integer)) or n_realizations < 1:
        raise ValueError('n_realizations must be a positive integer.')
    lm_obs = lm_t = None
    if method == 'lvm':
        lm_obs, lm_t = _lvm_inputs(local_proportions_obs, local_proportions_targets,
                                  len(x), len(t), len(cats))
    rng = np.random.default_rng(random_state)
    from scipy.spatial import cKDTree
    if unconditional:
        hard=np.zeros(len(t),dtype=bool); ids=np.zeros(len(t),dtype=int)
    else:
        tree = cKDTree(x)
        nearest, ids = tree.query(t, k=1)
        spatial_tol = 1e-9 * max(1., np.ptp(x, axis=0).max())
        hard = nearest <= spatial_tol
    if np.any(hard):
        for j in np.flatnonzero(hard):
            close = tree.query_ball_point(t[j], spatial_tol)
            if len(set(values[close].tolist())) != 1:
                raise ValueError('Conflicting hard categories at coincident observations.')
    free = np.flatnonzero(~hard)
    out = np.empty((n_realizations, len(t)), dtype=cats.dtype)
    correction_counts = np.zeros(n_realizations, dtype=int)
    # The bar tracks simulated sites across *all* realizations; unlike a bar
    # updated only after each realization, users see progress during a long run.
    from contextlib import nullcontext
    if show_progress:
        from tqdm.auto import tqdm
        progress=tqdm(total=int(n_realizations)*len(free),desc='SIS',unit='site',mininterval=.5)
    else:
        progress=nullcontext(None)
    with progress as bar:
        for r in range(n_realizations):
            out[r, hard] = values[ids[hard]]
            current_coords = x.copy()
            current_values = values.copy()
            current_lvm = None if lm_obs is None else lm_obs.copy()
            for j in rng.permutation(free):
                if not len(current_values):
                    p = priors if lm_t is None else lm_t[j]
                    chosen = cats[rng.choice(len(cats),p=p/p.sum())]
                    out[r,j]=chosen
                    current_coords=t[j:j+1].copy(); current_values=np.asarray([chosen],dtype=cats.dtype)
                    if current_lvm is not None: current_lvm=lm_t[j:j+1].copy()
                    if bar is not None: bar.update(1)
                    continue
                # Neighbour ranking only needs the selected conditioning sites.
                # Build a candidate UNION for the per-class anisotropic metrics
                # once, then let the original SK/OK solvers select their exact
                # nearest neighbours inside this candidate set. This is crucial
                # for SIS, whose conditioning set grows after every draw.
                local_idx = np.arange(len(current_coords))
                local_max = max_neighbors
                if (max_neighbors is not None and distance_type in ('cartesian','euclidean')
                        and len(current_coords) > max_neighbors):
                    offset = current_coords - t[j]
                    if lmc_structures is not None:
                        metric = np.einsum('ij,ij->i',offset,offset)
                        local_idx = np.argpartition(metric,int(max_neighbors)-1)[:int(max_neighbors)]
                        local_max=None
                    else:
                        specs=_models_for_categories(models,cats)
                        selected=[]
                        for spec in specs:
                            pp=spec['params']
                            if pp is not None and 'spatial_dim' in pp and 'structures' not in pp:
                                metric=_af.normalized_lag(offset,pp)
                            elif pp is not None and 'structures' in pp:
                                from .krig_utils import _covariance_neighbour_indices
                                ix=_covariance_neighbour_indices(current_coords,t[j:j+1],pp,
                                    int(max_neighbors)).ravel()
                                selected.extend(ix.tolist())
                                continue
                            else:
                                metric=np.einsum('ij,ij->i',offset,offset)
                            ix=np.argpartition(metric,int(max_neighbors)-1)[:int(max_neighbors)]
                            selected.extend(ix.tolist())
                        local_idx=np.unique(selected)
                prob, info = indicator_kriging(
                    current_values[local_idx], current_coords[local_idx], t[j:j+1],
                    models=models, lmc_structures=lmc_structures, categories=cats,
                    method=method, proportions=priors,
                    local_proportions_obs=None if current_lvm is None else current_lvm[local_idx],
                    local_proportions_targets=None if lm_t is None else lm_t[j:j+1],
                    max_neighbors=local_max, distance_type=distance_type,
                    projection=projection, jitter=jitter,
                    honor_observations=False, return_diagnostics=True)
                correction_counts[r] += info['n_adjusted']
                chosen = cats[rng.choice(len(cats), p=prob[0])]
                out[r, j] = chosen
                current_coords = np.vstack((current_coords, t[j:j+1]))
                current_values = np.append(current_values, chosen)
                if current_lvm is not None:
                    current_lvm = np.vstack((current_lvm, lm_t[j:j+1]))
                if bar is not None:
                    bar.update(1)
    if return_diagnostics:
        return out, dict(categories=cats.copy(), n_adjusted=correction_counts,
                         hard_target_count=int(np.sum(hard)), n_targets=len(t),
                         method=method)
    return out

# ---------------------------------------------------------------------------
# Joint categorical LMC: K one-hot indicators have only K-1 free contrasts.
# The constraint C(h) 1 = 0 is essential: generic PSD LMCs do not impose it.
# ---------------------------------------------------------------------------

def _validate_indicator_lmc(structures, proportions, n_categories, dim, atol=2e-6):
    """Check PSD, one-hot zero-sum constraints and exact Bernoulli marginals."""
    p = np.asarray(proportions, float)
    if p.shape != (n_categories,) or not np.isclose(p.sum(),1.) or np.any(p <= 0):
        raise ValueError('Categorical LMC requires positive category proportions summing to one.')
    sigma = np.diag(p) - np.outer(p,p)
    total = np.zeros_like(sigma)
    if not structures:
        raise ValueError('At least one LMC spatial structure is required.')
    for idx, structure in enumerate(structures):
        B=np.asarray(structure['B'],float)
        if B.shape != (n_categories,n_categories) or not np.isfinite(B).all():
            raise ValueError(f'LMC component {idx}: B must have shape (n_categories,n_categories).')
        if not np.allclose(B,B.T,atol=atol) or np.linalg.eigvalsh(B).min() < -atol:
            raise ValueError(f'LMC component {idx} is not symmetric positive semidefinite.')
        if np.max(np.abs(B.sum(axis=1))) > atol:
            raise ValueError(f'LMC component {idx} violates the one-hot zero-sum constraint B @ 1 = 0.')
        model=structure['model_type']
        if model!='nugget':
            prm=structure['params']
            _af._check_params(prm,model)
            if int(prm['spatial_dim']) != dim:
                raise ValueError('LMC spatial dimension does not match coordinate dimension.')
        total+=B
    if not np.allclose(total,sigma,rtol=0,atol=atol):
        raise ValueError('Categorical LMC zero-lag covariance must equal diag(p)-p p.T. '
                         'Use fit_indicator_lmc or provide category-consistent matrices.')
    return sigma


def _joint_kernel(delta,structure):
    """Stationary spatial correlation of a prescribed LMC component."""
    prm=structure['params']
    d=int(prm['spatial_dim'])
    frame=_af.principal_frame(prm['azimuth'],prm.get('dip',0.),prm.get('roll',0.),d)
    keys=('r_major','r_minor') if d==2 else ('r_major','r_intermediate','r_tertiary')
    scales=np.array([float(prm[k]) for k in keys])
    q=np.linalg.norm((np.asarray(delta) @ frame)/scales,axis=-1)
    return _af._structural_correlation(q,structure['model_type'],prm)


def _indicator_lmc_kriging(values,x,t,structures,cats,priors,method,
                            lm_obs,lm_t,max_neighbors,jitter,
                            honor_observations,return_diagnostics,*,
                            distance_type,projection,soft_obs=None):
    """Joint indicator cokriging in a K-1 contrast basis to avoid singularity.

    All one-hot categories are conditioned jointly, including cross-covariances.
    A full K-indicator covariance is singular since sum(I_k)=1 exactly. Dropping
    one contrast using an orthonormal basis preserves all available information.
    """
    if distance_type not in ('cartesian', 'euclidean'):
        raise ValueError('Joint categorical LMC requires projected Euclidean/Cartesian 2D/3D coordinates.')
    K=len(cats)
    sigma=_validate_indicator_lmc(structures,priors,K,x.shape[1])
    eig,Q=np.linalg.eigh(sigma)
    basis=Q[:,-(K-1):]
    nb=len(x); m=len(t)
    raw=np.zeros((m,K)); variances=np.zeros((m,K))
    tree=cKDTree(x)
    extent=max(1.,float(np.ptp(x,axis=0).max()))
    tol=1e-9*extent
    dist0,nearest0=tree.query(t,k=1)
    hard=dist0<=tol
    transformed_B=[basis.T@np.asarray(s['B'])@basis for s in structures]
    for a, target in enumerate(t):
        if hard[a] and honor_observations:
            raw[a]=(cats==values[nearest0[a]]).astype(float)
            continue
        if max_neighbors is None:
            ix=np.arange(nb)
        else:
            nlocal=min(nb,int(max_neighbors))
            if nlocal < 2 or nlocal < K-1:
                raise ValueError('Too few neighbours for the requested categorical LMC.')
            _,ix=tree.query(target,k=nlocal)
            ix=np.atleast_1d(ix)
        xy=x[ix]; y=values[ix]
        n=len(ix); qdim=K-1
        delta_nn=xy[:,None,:]-xy[None,:,:]
        delta_nt=xy-target
        cov=np.zeros((n,qdim,n,qdim),float)
        cross=np.zeros((n,qdim,qdim),float)
        C0=np.zeros((qdim,qdim),float)
        for structure,B in zip(structures,transformed_B):
            C0+=B
            if structure['model_type']=='nugget':
                rn=np.eye(n)
                rt=np.zeros(n)
            else:
                rn=_joint_kernel(delta_nn,structure)
                rt=_joint_kernel(delta_nt,structure)
            cov+=rn[:,None,:,None]*B[None,:,None,:]
            cross+=rt[:,None,None]*B[None,:,:]
        Kobs=cov.reshape(n*qdim,n*qdim)
        Kobs=.5*(Kobs+Kobs.T)
        Kobs.flat[::(n*qdim+1)] += float(jitter)*max(1.,float(np.max(np.diag(Kobs))))
        c0=cross.reshape(n*qdim,qdim)
        fact=cho_factor(Kobs,check_finite=False)
        working=(y[:,None]==cats).astype(float) if soft_obs is None else soft_obs[ix]
        if method=='lvm':
            working=working-lm_obs[ix]
            mean_t=lm_t[a]
        elif method=='sk':
            working=working-priors
            mean_t=priors
        else:
            mean_t=np.zeros(K)
        rhs=(working@basis).ravel()
        if method=='ok':
            F=np.tile(np.eye(qdim),(n,1))
            Kinvy=cho_solve(fact,rhs,check_finite=False)
            KinvF=cho_solve(fact,F,check_finite=False)
            ft=F.T@KinvF
            beta=np.linalg.solve(ft,F.T@Kinvy)
            red_mean=beta+c0.T@(Kinvy-KinvF@beta)
            adjustment=(np.eye(qdim)-F.T@cho_solve(fact,c0,check_finite=False))
            cv=C0-c0.T@cho_solve(fact,c0,check_finite=False)+adjustment.T@np.linalg.solve(ft,adjustment)
        else:
            red_mean=(mean_t@basis)+c0.T@cho_solve(fact,rhs,check_finite=False)
            cv=C0-c0.T@cho_solve(fact,c0,check_finite=False)
        raw[a]=mean_t+basis@(red_mean-mean_t@basis) if method!='ok' else priors+basis@(red_mean-priors@basis)
        variances[a]=np.maximum(np.diag(basis@cv@basis.T),0.)
    probabilities=_correct_probabilities(raw)
    if honor_observations and hard.any():
        probabilities[hard]=(values[nearest0[hard],None]==cats).astype(float)
    if return_diagnostics:
        delta=np.max(np.abs(probabilities-raw),axis=1)
        return probabilities,dict(categories=cats.copy(),raw=raw,working_variance=variances,
             adjusted=delta>1e-8,correction_max=delta,
             n_adjusted=int(np.count_nonzero(delta>1e-8)),hard_matches=hard,
             joint_model=True,contrast_dimension=K-1)
    return probabilities


def fit_indicator_lmc(values, coords, *, categories=None, proportions=None,
                      structures, max_distance, bin_size, azimuths=(0., 45., 90., 135.),
                      tolerance=22.5, min_pairs=20, n_starts=4, random_state=42,
                      max_nfev=120):
    """Jointly fit a categorical three-indicator, two-structure anisotropic LMC.

    Fit the two PSD coregionalization matrices under the exact constraints
    ``B_k @ ones == 0`` and ``sum(B_k) = diag(p) - outer(p,p)``. Optionally
    estimate the spatial ranges and azimuths *jointly* with the matrices by
    specifying ``fit`` in each input structure, for example::

        dict(model_type='exponential', params={...},
             fit=['r_major', 'r_minor', 'azimuth'],
             bounds={'r_major': (400, 1300), 'r_minor': (200, 850),
                     'azimuth': (80, 160)})

    A missing/empty ``fit`` leaves that structure's spatial parameters fixed,
    preserving the original interface. The fitted parameters are optimized
    against geometry-conditioned expected direct and cross-semivariogram bins.
    Every candidate is a valid LMC, not a set of independent direct fits.

    Notes
    -----
    Fits are non-convex. Close ranges, coincident spatial kernels, near-isotropy,
    or poor azimuthal pair coverage can make orientation and individual nested
    structures unidentifiable. Estimating *more* parameters cannot guarantee
    better predictive performance. The categorical indicators are mutually
    exclusive; the model enforces their exact one-hot zero-lag covariance.

    Only two-dimensional Cartesian, three-category, two-structure LMCs are
    supported by this categorical fitting interface. A separate general LMC
    estimator handles other multivariate covariance models, but without the
    categorical sum-to-one constraints needed here.
    """
    values, x, cats, p = _prepare(values, coords, categories, proportions)
    if len(cats) != 3 or x.shape[1] != 2 or len(structures) != 2:
        raise ValueError('This categorical LMC fitter requires 3 indicators, 2 kernels and 2D coordinates.')
    if not 0. < tolerance <= 90. or not max_distance > 0 or not bin_size > 0:
        raise ValueError('Require positive spatial distance/bin size and 0 < tolerance <= 90 degrees.')
    if not int(n_starts) >= 1 or not int(max_nfev) >= 1:
        raise ValueError('n_starts and max_nfev must be positive integers.')

    import copy
    initial = copy.deepcopy(list(structures))
    valid_fit = {'r_major', 'r_minor', 'azimuth'}
    keys = []
    x0_spatial, lo_spatial, hi_spatial = [], [], []
    for k, s in enumerate(initial):
        if s['model_type'] == 'nugget':
            raise ValueError('Only two continuous spatial kernels are supported by this fitter.')
        _af._check_params(s['params'], s['model_type'])
        if int(s['params']['spatial_dim']) != 2:
            raise ValueError('Expected two-dimensional anisotropic kernels.')
        if float(s['params'].get('b', 0.)) != 0.:
            raise ValueError('Put the indicator marginal variance in B; individual kernel nugget b must be zero.')
        requested = list(s.get('fit', ()))
        if len(requested) != len(set(requested)) or any(q not in valid_fit for q in requested):
            raise ValueError("Each structure's fit list may contain r_major, r_minor, azimuth once.")
        bounds = s.get('bounds', {})
        for name in requested:
            val = float(s['params'][name])
            default = (max(bin_size*.1, 1e-8), 3.*max_distance) if name != 'azimuth' else (-180., 180.)
            bottom, top = (float(z) for z in bounds.get(name, default))
            if not (np.isfinite(bottom) and np.isfinite(top) and bottom < top and bottom <= val <= top):
                raise ValueError(f'Invalid {name} bounds or initial value in structure {k}.')
            if name != 'azimuth' and bottom <= 0.:
                raise ValueError('Fitted principal ranges must remain strictly positive.')
            keys.append((k, name))
            x0_spatial.append(val)
            lo_spatial.append(bottom)
            hi_spatial.append(top)

    # Pair and directional selection is fixed throughout optimization.
    # This avoids fitting to a graph that itself changes with the parameters.
    ii, jj = np.triu_indices(len(x), 1)
    delta = x[ii] - x[jj]
    dist = np.linalg.norm(delta, axis=1)
    eligible = (dist > 0.) & (dist <= max_distance)
    ii, jj, delta, dist = ii[eligible], jj[eligible], delta[eligible], dist[eligible]
    if len(dist) == 0:
        raise ValueError('No noncoincident observation pairs within max_distance.')
    nbin = int(np.ceil(float(max_distance)/bin_size))
    group_id, selected = [], []
    for direction, az in enumerate(azimuths):
        a = np.deg2rad(float(az))
        u = np.array([np.sin(a), np.cos(a)])
        permitted = np.abs(delta @ u) >= np.cos(np.deg2rad(tolerance))*dist
        take = np.flatnonzero(permitted)
        lag = np.minimum((dist[take]/bin_size).astype(int), nbin-1)
        selected.append(take)
        group_id.append(direction*nbin+lag)
    if not selected or not any(len(s) for s in selected):
        raise ValueError('No selected directional pairs.')
    selected = np.concatenate(selected)
    group_id = np.concatenate(group_id)
    delta_sel = delta[selected]
    counts = np.bincount(group_id, minlength=len(azimuths)*nbin)
    use = np.flatnonzero(counts >= min_pairs)
    if len(use) < 3:
        raise ValueError('Insufficient populated directional bins for fitting.')
    onehot = (values[:, None] == cats).astype(float)
    diffs = onehot[ii[selected]]-onehot[jj[selected]]
    comp = np.array([(i,j) for i in range(3) for j in range(i,3)], dtype=int)
    observed = np.column_stack([
        np.bincount(group_id, weights=.5*diffs[:,a]*diffs[:,b],
                    minlength=len(counts))[use]/counts[use]
        for a,b in comp
    ])

    sigma = np.diag(p)-np.outer(p,p)
    eig, Q = np.linalg.eigh(sigma)
    F = Q[:, -2:]*np.sqrt(np.maximum(eig[-2:],0.))[None,:]
    def matrices(z):
        w1,w2,rotation = z[:3]
        a = np.deg2rad(rotation)
        U = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        B1 = F@(U@np.diag([w1,w2])@U.T)@F.T
        B1 = (B1+B1.T)/2
        B2 = sigma-B1
        return np.stack((B1,(B2+B2.T)/2))

    def spatial_specs(z):
        specs = [dict(s['params']) for s in initial]
        for v, (k,name) in zip(z[3:], keys):
            specs[k][name] = float(v)
        return specs

    def responses(z):
        result = []
        pars = spatial_specs(z)
        for k, prm in enumerate(pars):
            az = np.deg2rad(prm['azimuth'])
            dx,dy = delta_sel[:,0],delta_sel[:,1]
            a1 = dx*np.sin(az)+dy*np.cos(az)
            a2 = dx*np.cos(az)-dy*np.sin(az)
            # Axial scales are free during optimization: crossing is an
            # equivalent 90-degree rotation and will be canonicalized below.
            q = np.sqrt((a1/prm['r_major'])**2+(a2/prm['r_minor'])**2)
            rho = _af._structural_correlation(q, initial[k]['model_type'], prm)
            values = 1.-rho
            result.append(np.bincount(group_id,weights=values,minlength=len(counts))[use]/counts[use])
        return np.column_stack(result)

    scale = np.array([max(np.sqrt(sigma[a,a]*sigma[b,b]),.015) for a,b in comp])
    weights = np.sqrt(counts[use]/np.median(counts[use]))
    def residual(z):
        B = matrices(z)
        base = responses(z)
        prediction = np.column_stack([base@B[:,a,b] for a,b in comp])
        return ((prediction-observed)*weights[:,None]/scale[None,:]).ravel()

    bounds_lo = np.r_[[0.,0.,-90.], lo_spatial]
    bounds_hi = np.r_[[1.,1.,90.], hi_spatial]
    default_z = np.r_[[.5,.5,0.],x0_spatial]
    rng = np.random.default_rng(random_state)
    # Fit the B matrices with the original spatial kernels first. This gives
    # the joint optimizer a reproducible fixed-kernel baseline and prevents an
    # unnecessary loss of fit simply because additional parameters were freed.
    fixed_baseline = None
    if keys:
        fixed_baseline = least_squares(
            lambda b: residual(np.r_[b, x0_spatial]),
            default_z[:3], bounds=(bounds_lo[:3], bounds_hi[:3]),
            max_nfev=max_nfev)
        default_z[:3] = fixed_baseline.x
    starts = [default_z]
    for _ in range(n_starts-1):
        z = np.r_[rng.uniform(.05,.95,2), rng.uniform(-85,85),
                  [rng.uniform(a,b) for a,b in zip(lo_spatial,hi_spatial)]]
        starts.append(z)
    solutions = [least_squares(residual, z, bounds=(bounds_lo,bounds_hi),
                               max_nfev=max_nfev) for z in starts]
    best = min(solutions, key=lambda v: np.dot(v.fun,v.fun))
    baseline_sse = None
    if fixed_baseline is not None:
        baseline_sse = float(np.dot(fixed_baseline.fun,fixed_baseline.fun))
        # The free fit includes the fixed solution, so this is a safe fallback
        # when the nonconvex optimizer finds only worse local optima.
        if np.dot(best.fun,best.fun) > baseline_sse:
            from types import SimpleNamespace
            best = SimpleNamespace(x=default_z.copy(),fun=fixed_baseline.fun,
                                   success=fixed_baseline.success,
                                   message='Retained better fixed-kernel warm start',
                                   nfev=fixed_baseline.nfev)
    pars = spatial_specs(best.x)
    Bs = matrices(best.x)
    fitted = []
    for k, (s, B) in enumerate(zip(initial,Bs)):
        pp = pars[k]
        swapped = bool(pp['r_minor'] > pp['r_major'])
        if swapped:
            pp['r_major'],pp['r_minor'] = pp['r_minor'],pp['r_major']
            pp['azimuth'] = (pp['azimuth']+90.) % 180.
        fitted.append(dict(model_type=s['model_type'],model_family='variogram',
                           name=s.get('name',s['model_type']),params=pp,B=B))
    _validate_indicator_lmc(fitted,p,3,2)
    base = responses(best.x)
    pred = np.column_stack([base@Bs[:,a,b] for a,b in comp])
    table = []
    for row,g in enumerate(use):
        for idx,(a,b) in enumerate(comp):
            table.append(dict(direction=float(azimuths[g//nbin]),
                 h_lag=(g%nbin+.5)*bin_size,
                 component=f'I{a}-I{b}',i=int(a),j=int(b),
                 count=int(counts[g]),gamma=float(observed[row,idx]),
                 expected=float(pred[row,idx])))
    sst = np.sum((observed-observed.mean(axis=0))**2)
    r2 = 1.-np.sum((pred-observed)**2)/sst if sst>0 else np.nan
    warnings_fit = []
    for idx,(k,name) in enumerate(keys, start=3):
        width=bounds_hi[idx]-bounds_lo[idx]
        if min(abs(best.x[idx]-bounds_lo[idx]),abs(best.x[idx]-bounds_hi[idx])) < .01*width:
            warnings_fit.append(f'Structure {k+1} {name} near optimization bound.')
    for k,pp in enumerate(pars):
        ratio=min(pp['r_major'],pp['r_minor'])/max(pp['r_major'],pp['r_minor'])
        if ratio>.94 and 'azimuth' in initial[k].get('fit',()):
            warnings_fit.append(f'Structure {k+1} approximately isotropic: azimuth poorly identified.')
    if np.corrcoef(base.T)[0,1] > .985:
        warnings_fit.append('Nested kernels give nearly identical geometry-conditioned responses.')
    if ((initial[0]['params']['r_major']-initial[1]['params']['r_major'])
            * (pars[0]['r_major']-pars[1]['r_major']) < 0):
        warnings_fit.append('The fitted major-axis range ordering switched between structures; component names are not geological labels.')
    if any(max(q['r_major'],q['r_minor']) > max_distance for q in pars):
        warnings_fit.append('At least one fitted range exceeds the maximum experimental separation; range identification is weak.')
    if any(np.linalg.eigvalsh(B)[-1] < 0.01 * np.linalg.eigvalsh(sigma)[-1] for B in Bs):
        warnings_fit.append('At least one nested structure has a near-zero coregionalization contribution.')
    if any(not q.success for q in solutions):
        warnings_fit.append('Some optimization starts did not satisfy convergence criteria.')
    info = dict(success=bool(best.success),message=str(best.message),
        n_starts=len(solutions), weighted_sse=float(np.dot(best.fun,best.fun)),
        fixed_spatial_sse=baseline_sse,
        r2_ols=float(r2), proportions=p.copy(),
        component_matrices=[s['B'].copy() for s in fitted],
        experimental=__import__('pandas').DataFrame(table), n_observations=len(x),
        pair_count=int(np.sum(counts[use])),
        constraint_max=float(max(np.max(np.abs(B.sum(axis=1))) for B in Bs)),
        fitted_fractions=best.x[:3].copy(),
        fitted_spatial_parameters=[dict(p) for p in pars],
        optimized_parameters=[(int(k),name) for k,name in keys],
        parameter_bounds={f'{k}:{name}':(float(a),float(b)) for (k,name),a,b in
                          zip(keys,lo_spatial,hi_spatial)},
        starts_sse=[float(np.dot(q.fun,q.fun)) for q in solutions],
        nfev=[int(q.nfev) for q in solutions], warnings=warnings_fit,
        warning='; '.join(warnings_fit) if warnings_fit else None)
    return fitted,info


# ---------------------------------------------------------------------------
# Multiple-threshold indicator kriging for continuous variables
# ---------------------------------------------------------------------------

def gaussian_soft_indicator_cdf(values, thresholds, measurement_std, *,
                                prior_mean, prior_std):
    """Conditional threshold probabilities for uncertain Gaussian measurements.

    For a latent variable Z ~ N(prior_mean, prior_std**2) and measurement
    Y | Z ~ N(Z, measurement_std**2), return P(Z <= threshold | Y).
    All quantities are on the *same* scale. For Vs30 in log units, supply
    log Vs30, log thresholds, and sigma_lnVs30.

    Parameters
    ----------
    values : (n,) array_like
        Measured values on the chosen modelling scale.
    thresholds : (K,) array_like
        Strictly increasing finite thresholds on the same scale.
    measurement_std : scalar or (n,) array_like
        Observation standard deviations, not variances. Zero denotes an
        exact observation.
    prior_mean, prior_std : scalar or (n,) array_like
        Location-specific Gaussian prior parameters on the modelling scale.
        These should not already incorporate the same observations.

    Returns
    -------
    probabilities : (n,K) ndarray
        Nondecreasing conditional threshold probabilities. This calculation
        is exact under the stated one-site normal-normal model; spatial
        indicator kriging using these probabilities is a separate working
        linear interpolation, not an exact latent-process posterior.
    """
    y = np.asarray(values, float).reshape(-1)
    th = _check_thresholds(thresholds)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError('values must contain finite measurements.')
    def site_param(a, name, *, strict):
        arr = np.asarray(a, float)
        try:
            arr = np.broadcast_to(arr, y.shape)
        except ValueError as exc:
            raise ValueError(f'{name} must be scalar or match values length.') from exc
        if not np.isfinite(arr).all() or (np.any(arr <= 0.) if strict else np.any(arr < 0.)):
            raise ValueError(f'{name} contains invalid values.')
        return arr
    e = site_param(measurement_std, 'measurement_std', strict=False)
    # A prior mean can be positive, negative or zero.
    try:
        m0 = np.broadcast_to(np.asarray(prior_mean, float), y.shape)
    except ValueError as exc:
        raise ValueError('prior_mean must be scalar or match values length.') from exc
    if not np.isfinite(m0).all():
        raise ValueError('prior_mean must be finite.')
    sd0 = site_param(prior_std, 'prior_std', strict=True)
    exact = e == 0.
    post_mean = np.array(y, copy=True)
    post_sd = np.zeros_like(y)
    idx = ~exact
    # Stable precision arithmetic without computing huge inverse error scales.
    denom = sd0[idx]**2 + e[idx]**2
    post_mean[idx] = (e[idx]**2*m0[idx] + sd0[idx]**2*y[idx]) / denom
    post_sd[idx] = (sd0[idx]*e[idx])/np.sqrt(denom)
    cdf = np.empty((len(y),len(th)),float)
    cdf[exact] = (y[exact,None] <= th[None,:]).astype(float)
    cdf[idx] = ndtr((th[None,:]-post_mean[idx,None]) / post_sd[idx,None])
    return cdf


def _check_thresholds(thresholds):
    t=np.asarray(thresholds, float)
    if t.ndim != 1 or len(t)<1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('thresholds must be a nonempty, strictly increasing finite sequence.')
    return t


def _check_cdf(data, n, k, name):
    arr = np.asarray(data,float)
    if arr.shape != (n,k) or not np.isfinite(arr).all():
        raise ValueError(f'{name} must have shape ({n},{k}) and finite values.')
    if np.any(arr < -1e-10) or np.any(arr > 1+1e-10) or np.any(np.diff(arr,axis=1)<-1e-9):
        raise ValueError(f'{name} rows must be nondecreasing probabilities in [0,1].')
    return np.clip(arr,0.,1.)


def _isotonic_cdf(raw):
    """Euclidean projection of each row onto bounded nondecreasing CDF ordinates.

    Equal-weight pool-adjacent-violators minimises the squared change to
    kriged threshold probabilities. Clip to [0,1] after pooling; clipping
    preserves monotonicity. Unobserved tails are assigned 0 and 1.
    """
    raw=np.asarray(raw,float)
    if raw.ndim!=2 or not np.isfinite(raw).all():
        raise ValueError('Expected finite (n_targets,n_thresholds) CDF estimates.')
    result=np.empty_like(raw)
    for idx, v in enumerate(raw):
        level=[]; weight=[]; length=[]
        for value in v:
            level.append(float(value)); weight.append(1); length.append(1)
            while len(level)>1 and level[-2] > level[-1]:
                w=weight[-2]+weight[-1]
                a=(level[-2]*weight[-2]+level[-1]*weight[-1])/w
                level[-2:]=[a];weight[-2:]=[w];length[-2:]=[length[-2]+length[-1]]
        result[idx]=np.clip(np.repeat(level,length),0.,1.)
    return result


def multiple_indicator_kriging(values, coords, targets, *, thresholds, models,
                                method='sk', proportions=None,
                                local_cdf_obs=None, local_cdf_targets=None,
                                soft_cdf_obs=None, obs_error_var=None,
                                distance_type='cartesian', projection='WGS84',
                                max_neighbors=24, jitter=1e-10,
                                honor_observations=True, return_diagnostics=False):
    """Estimate a conditional CDF at multiple thresholds using indicator kriging.

    Each threshold has its own univariate covariance model, supplied in
    ascending threshold order or as {threshold: specification}. Built-in
    variogram/correlation models, including anisotropic and nested models,
    are passed unchanged to the existing SK/OK solvers.

    Parameters
    ----------
    values : (n,) array_like
        Observed continuous variable on the threshold scale. These are
        converted to 1[values <= threshold]. When ``soft_cdf_obs`` is given,
        those probabilities replace the hard threshold indicators.
    coords, targets : (n,d), (m,d) array_like
        Observation and prediction locations, d=1,2,3.
    thresholds : (K,) array_like
        Strictly increasing thresholds. Output CDF uses <=; for continuous
        measurements, equality at a threshold is immaterial.
    models : mapping or sequence
        One covariance specification per threshold, in the same format as
        ``indicator_kriging(models=...)``. Each independent indicator is a
        working binary covariance, not a constrained joint LMC.
    method : {'sk','ok','lvm'}
        Global simple, ordinary or locally varying mean indicator kriging.
    proportions : (K,), optional
        Global threshold probabilities for SK. If omitted, empirical hard
        (or soft) proportions are used. Must be nondecreasing.
    local_cdf_obs, local_cdf_targets : (n,K), (m,K), optional
        Required for LVM. Conditional prior CDFs supplied at both observation
        and prediction sites, for example from an external geologic model.
        These are not estimated by the kriging function.
    soft_cdf_obs : (n,K), optional
        Calibrated conditional threshold probabilities at measurement sites.
        In a working-indicator approximation these replace hard 0/1 inputs.
        This is not an exact posterior under a spatial latent-variable model.
    obs_error_var : scalar, (n,) or (n,K), optional
        Independently calibrated additive *indicator-proxy* error variances.
        Variance on the original measurement scale is NOT appropriate here;
        nor is p(1-p) automatically an additive observation-error variance.
        When omitted, the soft probabilities enter without extra error.
    honor_observations : bool, default True
        For hard indicators, enforce their CDF at colocated targets. Never
        force uncertain soft observations to hard categories.

    Returns
    -------
    cdf : (m,K) ndarray
        Corrected nondecreasing conditional CDF ordinates in [0,1].
    diagnostics : dict, optional
        Includes ``class_probabilities`` with K+1 disjoint bin masses,
        ``raw_cdf``, corrections and working kriging variances. The final
        class corresponds to values greater than the largest threshold.
        The bounded isotonic correction repairs order relations but is not a
        substitute for a jointly valid threshold covariance model.
    """
    th = _check_thresholds(thresholds)
    x=np.asarray(coords,float);tar=np.asarray(targets,float)
    y=np.asarray(values,float).reshape(-1)
    if x.ndim!=2 or x.shape[1] not in (1,2,3) or y.shape!=(len(x),) or not len(x):
        raise ValueError('values and coords must have shapes (n,) and (n,d).')
    if tar.ndim!=2 or tar.shape[1]!=x.shape[1] or not np.isfinite(tar).all() or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Coordinates and observations must be finite and dimensionally compatible.')
    if method not in ('sk','ok','lvm'):
        raise ValueError("method must be 'sk', 'ok' or 'lvm'.")
    n,m,k=len(y),len(tar),len(th)
    specs=_models_for_categories(models,th)
    soft=None if soft_cdf_obs is None else _check_cdf(soft_cdf_obs,n,k,'soft_cdf_obs')
    indicators=(y[:,None]<=th[None,:]).astype(float) if soft is None else soft
    if proportions is None:
        pi=indicators.mean(axis=0)
    else:
        pi=np.asarray(proportions,float)
        if pi.shape!=(k,) or not np.isfinite(pi).all() or np.any(pi<0) or np.any(pi>1) or np.any(np.diff(pi)<-1e-9):
            raise ValueError('proportions must be a nondecreasing CDF vector in [0,1].')
    prior_obs=prior_tar=None
    if method=='lvm':
        if local_cdf_obs is None or local_cdf_targets is None:
            raise ValueError('LVM requires both local_cdf_obs and local_cdf_targets.')
        prior_obs=_check_cdf(local_cdf_obs,n,k,'local_cdf_obs')
        prior_tar=_check_cdf(local_cdf_targets,m,k,'local_cdf_targets')
    elif local_cdf_obs is not None or local_cdf_targets is not None:
        raise ValueError('Local CDFs require method=lvm.')
    e=None
    if obs_error_var is not None:
        tmp=np.asarray(obs_error_var,float)
        if tmp.ndim==1 and tmp.shape==(n,):
            tmp=tmp[:,None]
        try:e=np.broadcast_to(tmp,(n,k))
        except ValueError as exc:raise ValueError('obs_error_var must be scalar, (n,) or (n,K).') from exc
        if not np.isfinite(e).all() or np.any(e<0):
            raise ValueError('obs_error_var must be finite and nonnegative.')
    raw=np.zeros((m,k),float)
    vv=np.zeros((m,k),float)
    for j,spec in enumerate(specs):
        q=indicators[:,j]
        if soft is None and np.all(q==q[0]) and (method=='ok' or (method=='sk' and pi[j]==q[0])):
            raw[:,j]=q[0]
            continue
        kwargs=dict(coords=x,targets=tar,distance_type=distance_type,
                    projection=projection,max_neighbors=max_neighbors,
                    jitter=jitter,**spec)
        if e is not None:kwargs['obs_error_var']=e[:,j]
        if method=='ok':
            pred, v=ordinary_kriging(q,**kwargs)
        elif method=='lvm':
            pred, v=simple_kriging(q,mean='lvm',mean_obs=prior_obs[:,j],
                                   mean_targets=prior_tar[:,j],**kwargs)
        else:
            pred, v=simple_kriging(q,mean=float(pi[j]),**kwargs)
        raw[:,j]=pred
        vv[:,j]=v
    cdf=_isotonic_cdf(raw)
    hard=np.zeros(m,bool)
    if honor_observations and soft is None:
        tree=cKDTree(x)
        dist, ix=tree.query(tar,k=1)
        tol=1e-9*max(1.,np.ptp(x,axis=0).max())
        hard=dist<=tol
        if hard.any():
            for t_idx in np.flatnonzero(hard):
                ids=tree.query_ball_point(tar[t_idx],r=tol)
                if np.any(y[ids]!=y[ids[0]]):
                    raise ValueError('Conflicting hard observations at the same coordinate.')
            cdf[hard]=(y[ix[hard],None]<=th[None,:]).astype(float)
    cls=np.diff(np.c_[np.zeros(m),cdf,np.ones(m)],axis=1)
    if return_diagnostics:
        diff=np.max(np.abs(cdf-raw),axis=1)
        return cdf, dict(thresholds=th.copy(),raw_cdf=raw,
                         working_variance=vv,class_probabilities=cls,
                         corrected=diff>1e-9,n_corrected=int(np.sum(diff>1e-9)),
                         max_correction=diff,hard_matches=hard,
                         soft_observations=soft is not None)
    return cdf
