"""Direct conditional Gaussian simulation and conditioning by kriging.

Both methods use the same observation-error model, target identity and mean
constraints as the shared VarioCorreKrigE covariance utilities. Direct sampling
and Matheron's conditioning-by-kriging are statistically equivalent when the
Gaussian covariance model and the kriging operator are consistent.

For very large fields the unconditional simulator can be supplied by the user;
its *joint* draws must include both simulated target fields and the same noisy
observation process as the conditioning data.

References
----------
Matheron (1973), intrinsic random functions and conditional simulation.
Deutsch & Journel (1998), GSLIB, sequential simulation and conditioning.
Geostatistics Lessons, "Conditioning by Kriging".
"""
from __future__ import annotations

import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from VarioCorreKrigE.krig_utils import (
    build_gaussian_covariance_blocks, gaussian_mean_design,
    _gaussian_error_covariance, _observation_error_variances,
)


from .rmvns import _psd_factor, _as_offset, _draw_gaussian_batch, _positive_int


class GaussianConditioner:
    """Factorized Gaussian conditioning with optional unknown linear mean.

    Observation model: Y = m_O + F_O beta + xi_O, Cov(Y)=K.
    Prediction model: Z = m_T + F_T beta + xi_T.

    The fitted generalized kriging operator W includes estimation uncertainty
    for beta under a flat-prior/improper-mean formulation when F has columns.
    ``method='cbk'`` draws unconditional (Y*, Z*) from the specified covariance
    and applies Z* + W (y-Y*). Using this *same* W reproduces the generalized
    Gaussian conditional covariance; a user-supplied approximate operator
    instead produces the covariance of the corresponding approximate simulator.
    """
    def __init__(self, observations, K, C_ot, C_tt, *,
                 mean_observations=0.0, mean_targets=0.0,
                 F_observations=None, F_targets=None, weights_override=None):
        self.observations = np.asarray(observations, float).reshape(-1)
        self.K = np.asarray(K, float)
        self.C_ot = np.asarray(C_ot, float)
        self.C_tt = np.asarray(C_tt, float)
        n = self.observations.size
        if self.K.shape != (n, n) or self.C_ot.ndim != 2 or self.C_ot.shape[0] != n:
            raise ValueError("Incompatible K and C_ot dimensions.")
        m = self.C_ot.shape[1]
        if self.C_tt.shape != (m, m) or not np.all(np.isfinite(self.C_ot)):
            raise ValueError("C_tt must have shape (n_targets, n_targets) and C_ot must be finite.")
        self.mean_observations = _as_offset(mean_observations,n,name="mean_observations")
        self.mean_targets = _as_offset(mean_targets,m,name="mean_targets")
        Fo = np.zeros((n, 0)) if F_observations is None else np.asarray(F_observations,float)
        Ft = np.zeros((m, 0)) if F_targets is None else np.asarray(F_targets,float)
        if Fo.ndim != 2 or Ft.ndim != 2 or Fo.shape[0] != n or Ft.shape[0] != m or Fo.shape[1] != Ft.shape[1]:
            raise ValueError("F_observations and F_targets must have matching mean-column counts.")
        if not (n and m and np.isfinite(self.observations).all() and np.isfinite(Fo).all() and np.isfinite(Ft).all()):
            raise ValueError('Finite observations and design matrices and nonempty supports are required.')
        for mat,name in [(self.K,'observation covariance'),(self.C_tt,'target covariance')]:
            if not np.isfinite(mat).all() or not np.allclose(mat,mat.T,rtol=1e-12,atol=1e-12*max(np.max(abs(mat)),np.finfo(float).tiny)):
                raise ValueError(f'{name} must be finite and symmetric.')
        self.F_observations = Fo
        self.F_targets = Ft
        scale=max(np.max(abs(self.C_tt)),np.finfo(float).tiny)
        self.exact_operator = weights_override is None
        self._joint_factor = None
        if self.exact_operator:
            self.K_factor = cho_factor(self.K, lower=True, check_finite=True)
            kiC = cho_solve(self.K_factor, self.C_ot, check_finite=False)
            base = self.C_tt - self.C_ot.T @ kiC
            base = 0.5*(base+base.T)
            if Fo.shape[1]:
                # The mean-estimation term must not conceal an indefinite
                # original observation/target covariance (Schur complement).
                _psd_factor(base, name='known-mean Schur complement', reference_scale=scale)
                kiF = cho_solve(self.K_factor, Fo, check_finite=False)
                H = Fo.T @ kiF
                if np.linalg.matrix_rank(H) < H.shape[0]:
                    raise ValueError("Unknown mean columns are not identifiable from observations.")
                M = Ft - self.C_ot.T @ kiF
                adjust = np.linalg.solve(H, M.T)
                self.weights = (kiC + kiF @ adjust).T
                C = base + M @ adjust
            else:
                self.weights = kiC.T
                C = base
        else:
            # An explicitly supplied prediction operator need not invert the
            # full observation covariance (e.g. repeated secondary supports).
            self.weights = np.asarray(weights_override,float)
            if self.weights.shape != (m,n) or not np.isfinite(self.weights).all():
                raise ValueError(f'weights_override must be finite, shape ({m}, {n}).')
            if Fo.shape[1] and not np.allclose(self.weights@Fo,Ft,rtol=1e-8,atol=1e-9):
                raise ValueError('weights_override violates the supplied unknown-mean constraints.')
            self._joint_factor = _psd_factor(np.block([[self.K,self.C_ot],[self.C_ot.T,self.C_tt]]),name='unconditional joint covariance')
            C = (self.C_tt - self.weights @ self.C_ot -
                 self.C_ot.T @ self.weights.T + self.weights @ self.K @ self.weights.T)
        self.conditional_mean = self.mean_targets + self.weights @ (self.observations-self.mean_observations)
        self.conditional_cov = 0.5*(C+C.T)
        self._conditional_factor = _psd_factor(self.conditional_cov, name='conditional covariance',reference_scale=scale)
        # Factor-derived variance cannot be negative from cancellation. Only
        # reconstruct covariance if cancellation produced a negative diagonal.
        self.conditional_var = np.sum(self._conditional_factor**2,axis=1)
        if np.any(np.diag(self.conditional_cov)<0):
            self.conditional_cov = self._conditional_factor@self._conditional_factor.T

    def sample(self, n_realizations=1, *, method="direct", batch_size=256,
               random_state=None, unconditional_simulator=None, return_cov=False):
        """Generate conditional realizations, shape (R, n_targets).

        method='direct' factors the full conditional covariance.
        method='cbk' draws a joint unconditional observation-and-target field,
        including independent/correlated observation errors, then corrects it
        using the kriging weights. An external unconditional_simulator callable
        may return (Y_star, Z_star) in shapes (batch, n_observations) and
        (batch, n_targets), permitting efficient spatial simulators in future.
        """
        R = _positive_int(n_realizations, "n_realizations")
        bs = _positive_int(batch_size, "batch_size")
        if method not in ("direct", "cbk"):
            raise ValueError("method must be 'direct' or 'cbk'.")
        rng = np.random.default_rng(random_state)
        out = np.empty((R, len(self.mean_targets)), float)
        if method == "direct":
            factor = self._conditional_factor
        elif unconditional_simulator is None:
            K, C, T = self.K, self.C_ot, self.C_tt
            joint = np.block([[K, C], [C.T, T]])
            factor = self._joint_factor if self._joint_factor is not None else _psd_factor(joint, name="unconditional joint covariance")
        for first in range(0, R, bs):
            b = min(bs,R-first)
            if method == "direct":
                out[first:first+b] = self.conditional_mean + _draw_gaussian_batch(factor, rng, b)
            else:
                if unconditional_simulator is None:
                    v = _draw_gaussian_batch(factor, rng, b)
                    uo = self.mean_observations + v[:, :len(self.observations)]
                    ut = self.mean_targets + v[:, len(self.observations):]
                else:
                    uo, ut = unconditional_simulator(b, rng)
                    uo = np.asarray(uo, float)
                    ut = np.asarray(ut, float)
                    if uo.shape != (b,len(self.observations)) or ut.shape != (b,len(self.mean_targets)):
                        raise ValueError("Unconditional simulator returned incompatible array shapes.")
                out[first:first+b] = ut + (self.observations[None,:] - uo) @ self.weights.T
        result = {"realizations":out, "mean":self.conditional_mean.copy(),
                  "variance":self.conditional_var.copy(), "weights":self.weights.copy(),
                  "method":method, "exact_operator":self.exact_operator}
        if return_cov:
            result["covariance"] = self.conditional_cov.copy()
        return result


def gaussian_conditioner(observations, K, C_ot, C_tt, **kwargs):
    """Create a Gaussian conditioner directly from covariance blocks.

    This low-level entry point works for independently constructed SK, OK,
    general CCK/LMC, and Markov I/II covariance systems. For collocated or
    intrinsic collocated shortcuts, supply their assembled target-specific
    weights via ``weights_override``: resulting conditional simulations then
    reproduce that *operator's* mean and covariance, but must not be called
    full-joint Gaussian posterior draws unless those weights are the full
    conditional operator. This distinction is essential for multiple targets.
    """
    return GaussianConditioner(observations,K,C_ot,C_tt,**kwargs)


def _lmc_blocks(primary_coords, secondary_coords, targets, *, structures,
                primary_error_var=None, secondary_error_var=None,
                obs_error_cov=None, target_type="new", same_observation_indices=None,
                future_error_var=None, distance_type="euclidean", projection="WGS84",
                jitter=0.0):
    from VarioCorreKrigE import cckrig as cck
    Xz, Xy, XT = (np.asarray(a, float) for a in (primary_coords, secondary_coords, targets))
    n = len(Xz)+len(Xy)
    K, variance = cck._assemble_lmc_sck_conditioning_matrix(
        Xz,Xy,structures=structures,distance_type=distance_type,projection=projection,jitter=0.)
    Cot = cck._assemble_lmc_sck_rhs(
        Xz,Xy,XT,structures=structures,distance_type=distance_type,projection=projection)
    # The historical LMC RHS permits a cross-variable pure nugget at
    # coincident coordinates, which is appropriate for the same physical
    # microscale support. A *new* process target, smooth target or future
    # observation has an independent microscale realization, however. Remove
    # this cross-nugget covariance rather than identifying support from
    # coordinate coincidence alone.
    if target_type != "same":
        delta = (Xy[:,None,:] == XT[None,:,:]).all(axis=-1)
        for component in structures:
            if component['model_family'] == 'nugget':
                Cot[len(Xz):, :] -= float(np.asarray(component['B'])[1,0])*delta

    # One auxiliary secondary position is sufficient to use the existing
    # validated LMC block builder for a primary target-target covariance.
    fake_y = XT[:1]
    Ct_joint, _ = cck._assemble_lmc_sck_conditioning_matrix(
        XT,fake_y,structures=structures,distance_type=distance_type,projection=projection,jitter=0.)
    Ctt = Ct_joint[:len(XT),:len(XT)].copy()
    # Compute independent primary microscale variance from self-covariance
    # less a new distinct target at an identical position.
    probe = cck._assemble_lmc_sck_rhs(Xz[:1],Xy, Xz[:1],structures=structures,
                                     distance_type=distance_type,projection=projection)
    nugget = max(0., variance-float(probe[0,0]))
    if target_type == "smooth":
        Ctt[np.diag_indices_from(Ctt)] -= nugget
    elif target_type == "same":
        idx = np.asarray(same_observation_indices)
        if idx.shape != (len(XT),) or np.any(idx<0) or np.any(idx>=len(Xz)) or not np.array_equal(Xz[idx],XT):
            raise ValueError("LMC 'same' targets require exact primary observation identities.")
        Cot[idx, np.arange(len(XT))] += nugget
        Ctt += nugget*(idx[:,None]==idx[None,:])*(1-np.eye(len(XT)))
    elif target_type == "future":
        Ctt[np.diag_indices_from(Ctt)] += _observation_error_variances(
            future_error_var,len(XT),name="future_error_var")
    elif target_type != "new":
        raise ValueError("Unknown LMC target_type.")
    if target_type != "same" and same_observation_indices is not None:
        raise ValueError("same_observation_indices only applies to 'same' targets.")
    if target_type != "future" and future_error_var is not None:
        raise ValueError("future_error_var only applies to 'future' targets.")
    v = np.r_[_observation_error_variances(primary_error_var,len(Xz)),
              _observation_error_variances(secondary_error_var,len(Xy))]
    K += _gaussian_error_covariance(v,n,error_cov=obs_error_cov)
    if jitter:
        K[np.diag_indices_from(K)] += jitter * max(variance,1.)
    return K, Cot, Ctt


def cmvns(values, coords, targets, *, model_family="variogram", model_type="exponential",
          params=None, theta=None, sigma2=None, distance_type="euclidean",
          projection="WGS84", mean=0.0, mean_constraints="known",
          obs_error_var=None, obs_error_cov=None,
          target_type="new", same_observation_indices=None, future_error_var=None,
          secondary_values=None, secondary_coords=None, structures=None,
          mean_secondary=0.0, secondary_error_var=None,
          standardize=False, method="direct", n_realizations=1,
          batch_size=256, random_state=None, return_cov=False, jitter=0.0,
          unconditional_simulator=None, weights_override=None,
          gaussian_transform=None, mean_obs=None, mean_targets=None,
          drift="constant", drift_obs=None, drift_targets=None, add_intercept=True):
    """Conditional multivariate Gaussian simulation for SK, OK, CCK and LMC.

    The default is *known mean*, corresponding to simple kriging.
    For known spatial offsets supply both mean_obs and mean_targets. For
    universal kriging use mean_constraints='universal' and the drift options
    of universal_kriging; the full drift-estimation covariance is retained.
    These high-level extensions are univariate; arbitrary multivariate mean
    design matrices are supported through gaussian_conditioner. Set
    ``mean_constraints='ordinary'`` for unknown univariate constant mean;
    with secondary data, 'common' uses the historical standardized OCK
    constraint, 'separate' estimates two independent means, and
    'primary_unknown' treats the secondary mean as known (mean_secondary).
    When the mean is unknown, its estimation uncertainty is included in the
    full predictive covariance under a flat-prior generalized GLS model.

    With ``structures``, ``secondary_values`` and ``secondary_coords``, the
    covariance model is an existing VarioCorreKrigE *valid* two-variable LMC;
    this covers full Markov I/II structures when expressed as LMC components.
    The target is always the primary variable. For collocated/intrinsic
    shortcuts, the user can instead supply covariance blocks and the method's
    weight operator through ``gaussian_conditioner`` (see README): a shortcut
    is not automatically the exact *joint* posterior for all targets.

    ``obs_error_var`` and ``secondary_error_var`` are variance, NOT standard
    deviation, on the input value scale. ``obs_error_cov`` is an optional
    additional full error covariance on the combined observation scale.
    ``target_type`` distinguishes separate process, identical observation,
    smooth structured component, and future noisy measurement.

    ``method`` is 'direct' or 'cbk' (conditioning by kriging). Full covariance
    matrices have O((n_obs+n_targets)**2) memory demand; both methods are dense
    reference implementations, not large-grid approximation algorithms.

    ``gaussian_transform`` optionally accepts a *fitted* NormalScoreTransform
    for a univariate original-scale input. Values are transformed, simulated
    on the Gaussian scale, and original-scale realizations, medians and
    quadrature-based original-scale means/variances are additionally returned.
    The supplied covariance must already be fitted on the Gaussian scale.
    This option rejects measurement errors because nonlinear transforms do
    not preserve additive Gaussian measurement-error variances.

    Returns
    -------
    dict: realizations, mean, variance, weights, method, exact_operator, and
    covariance when ``return_cov=True``. Realizations have shape (R, targets).
    """
    z = np.asarray(values,float).reshape(-1)
    if gaussian_transform is not None:
        if structures is not None or secondary_values is not None:
            raise ValueError("For LMC/cokriging, transform each variable explicitly on its own Gaussian scale.")
        has_independent_error = np.any(_observation_error_variances(obs_error_var,len(z))>0)
        has_correlated_error = (obs_error_cov is not None and
                                np.any(np.asarray(obs_error_cov,float)!=0))
        if has_independent_error or has_correlated_error:
            raise ValueError("Cannot automatically transform additive observation-error variances. "
                             "Condition on a justified Gaussian working scale instead.")
        z = np.asarray(gaussian_transform.transform(z),float)
    if standardize and structures is None:
        raise ValueError("standardize applies only to bivariate LMC input; use gaussian_transform for univariate data.")
    X = np.asarray(coords,float)
    T = np.asarray(targets,float)
    if X.ndim != 2 or T.ndim != 2 or X.shape[1] != T.shape[1] or len(z) != len(X):
        raise ValueError("Primary observations, coords and targets have inconsistent dimensions.")
    if len(z)==0 or len(T)==0:
        raise ValueError("At least one observation and target required.")
    if structures is None:
        if secondary_values is not None or secondary_coords is not None:
            raise ValueError("Provide valid structures for bivariate LMC conditioning.")
        K,Cot,Ctt = build_gaussian_covariance_blocks(
            X,T,model_family=model_family,model_type=model_type,theta=theta,params=params,
            sigma2=sigma2,distance_type=distance_type,projection=projection,
            obs_error_var=obs_error_var,obs_error_cov=obs_error_cov,
            target_type=target_type,same_observation_indices=same_observation_indices,
            future_error_var=future_error_var,jitter=jitter)
        if mean_constraints == 'universal':
            from .ukrig import _design_matrices
            Fobs,Ftar = _design_matrices(X,T,drift,drift_obs,drift_targets,add_intercept)
        else:
            if drift != 'constant' or drift_obs is not None or drift_targets is not None or not add_intercept:
                raise ValueError("Drift options require mean_constraints='universal'.")
            Fobs,Ftar = gaussian_mean_design(len(z),0,len(T),constraints=mean_constraints)
        if (mean_obs is None) != (mean_targets is None):
            raise ValueError('Supply both mean_obs and mean_targets.')
        mu_o = _as_offset(mean_obs,len(z),name='mean_obs') if mean_obs is not None else (_as_offset(mean,len(z),name='mean') if not Fobs.shape[1] else np.zeros(len(z)))
        mu_t = _as_offset(mean_targets,len(T),name='mean_targets') if mean_targets is not None else (_as_offset(mean,len(T),name='mean') if not Fobs.shape[1] else np.zeros(len(T)))
        scale, centre = 1., 0.
        work_values = z
    else:
        if mean_obs is not None or mean_targets is not None or mean_constraints=='universal' or drift != 'constant' or drift_obs is not None or drift_targets is not None or not add_intercept:
            raise ValueError('Use gaussian_conditioner for multivariate mean offsets or general drift.')
        if secondary_values is None or secondary_coords is None:
            raise ValueError("Bivariate LMC requires both secondary_values and secondary_coords.")
        y = np.asarray(secondary_values,float).ravel()
        Y = np.asarray(secondary_coords,float)
        if Y.ndim != 2 or Y.shape[1] != X.shape[1] or len(y)!=len(Y) or not len(y):
            raise ValueError("secondary_values and secondary_coords are incompatible.")
        if standardize:
            centre = float(z.mean())
            scale = float(z.std(ddof=1))
            centre_y = float(y.mean())
            scale_y = float(y.std(ddof=1))
            if scale <= 0 or scale_y <= 0:
                raise ValueError("Cannot standardize constant sample values.")
            work_values = np.r_[(z-centre)/scale, (y-centre_y)/scale_y]
            vz = _observation_error_variances(obs_error_var,len(z))/(scale**2)
            vy = _observation_error_variances(secondary_error_var,len(y))/(scale_y**2)
            if obs_error_cov is not None:
                scales = np.r_[np.full(len(z),scale),np.full(len(y),scale_y)]
                full_error = np.asarray(obs_error_cov,float)/(scales[:,None]*scales[None,:])
            else:
                full_error = None
            mean_sec = (float(mean_secondary)-centre_y)/scale_y if mean_constraints=="primary_unknown" else 0.
            mean_primary_work = 0.
        else:
            centre, scale = 0.,1.
            work_values = np.r_[z,y]
            vz, vy, full_error = obs_error_var, secondary_error_var, obs_error_cov
            mean_sec = mean_secondary
            mean_primary_work = mean
        K,Cot,Ctt = _lmc_blocks(
            X,Y,T,structures=structures,primary_error_var=vz,
            secondary_error_var=vy,obs_error_cov=full_error,
            target_type=target_type,same_observation_indices=same_observation_indices,
            future_error_var=(None if future_error_var is None else
                              np.asarray(future_error_var)/scale**2),
            distance_type=distance_type,projection=projection,jitter=jitter)
        Fobs,Ftar = gaussian_mean_design(len(z),len(y),len(T),constraints=mean_constraints)
        if Fobs.shape[1]:
            mu_o = np.r_[np.zeros(len(z)),
                         np.full(len(y),mean_sec if mean_constraints=="primary_unknown" else 0.)]
            mu_t = np.zeros(len(T))
        else:
            mu_o = np.r_[np.full(len(z),float(mean_primary_work)),np.full(len(y),float(mean_sec))]
            mu_t = np.full(len(T),float(mean_primary_work))
    obj = GaussianConditioner(work_values,K,Cot,Ctt,mean_observations=mu_o,
                              mean_targets=mu_t,F_observations=Fobs,F_targets=Ftar,
                              weights_override=weights_override)
    ans = obj.sample(n_realizations,method=method,batch_size=batch_size,
                     random_state=random_state,return_cov=return_cov,
                     unconditional_simulator=unconditional_simulator)
    if structures is not None and standardize:
        ans["realizations"] = centre + scale*ans["realizations"]
        ans["mean"] = centre + scale*ans["mean"]
        ans["variance"] = scale**2*ans["variance"]
        if return_cov:
            ans["covariance"] = scale**2*ans["covariance"]
    if gaussian_transform is not None:
        from VarioCorreKrigE.gauss_transform import original_scale_moments
        ans["original_realizations"] = gaussian_transform.inverse_transform(ans["realizations"])
        ans["original_median"] = gaussian_transform.inverse_transform(ans["mean"])
        ans["original_mean"], ans["original_variance"] = original_scale_moments(
            ans["mean"],ans["variance"],gaussian_transform)
    return ans


def collocated_weight_matrix(primary_weights, secondary_weights,
                             collocated_weights=None):
    """Embed target-specific collocated weights into a common observation list.

    Use this to form a conditioning-by-kriging *correction operator* from
    SCCK/ICCK/MM1/MM2 returned weights. Secondary collocated values must be
    included as one observation per target in the corresponding observation
    covariance, ordered [primary data, secondary data, secondary-at-target].
    The resulting draws have the specified shortcut's conditional mean but are
    not generally identical to full-joint CCK posterior simulations.
    """
    wz = np.asarray(primary_weights,float)
    wy = np.asarray(secondary_weights,float)
    if wz.ndim!=2 or wy.ndim!=2 or wz.shape[0]!=wy.shape[0]:
        raise ValueError("Weights must be 2D arrays with matching target rows.")
    if collocated_weights is None:
        return np.c_[wz,wy]
    wc = np.asarray(collocated_weights,float).ravel()
    if wc.shape!=(wz.shape[0],):
        raise ValueError("collocated_weights must contain one coefficient per target.")
    return np.c_[wz,wy,np.diag(wc)]


def markov_lmc_structures(markov_model, rho0, *, primary_model=None,
                          secondary_model=None, residual_model=None):
    """Build a valid unit-variance bivariate LMC for Markov I or II.

    Markov I (intrinsic closure): Cy=Cz, Czy=rho0*Cz.
    Markov II: Cy=R_y, Cz=rho0**2*R_y+(1-rho0**2)*R_r,
    Czy=rho0*R_y. Each nested component may have an independent anisotropy.
    The functions use the existing ``cckrig`` scalar shape conventions. Model
    specifications must include model_family, model_type and params/theta.

    Notes
    -----
    A Markov *closure* is a joint covariance assumption, not by itself a
    conditioning neighbourhood. SCCK/ICCK/OCCK/OICCK use different screening
    approximations even under the same closure. The returned LMC is suitable
    for fully coherent joint conditioning and direct CMVNS.
    """
    from VarioCorreKrigE.cckrig import make_lmc_structure_spec
    rho = float(rho0)
    if not np.isfinite(rho) or abs(rho)>1:
        raise ValueError("rho0 must be finite and lie in [-1,1].")
    mode = str(markov_model).lower()
    if mode not in ("mm1","mm2"):
        raise ValueError("markov_model must be 'mm1' or 'mm2'.")

    def parts(model):
        if not isinstance(model,dict):
            raise ValueError("Each Markov covariance model must be a specification dictionary.")
        raw=model.get('structures',[dict(model,weight=1.)])
        if not isinstance(raw,(list,tuple)) or not raw:
            raise ValueError("Nested covariance must contain nonempty structures.")
        wt=np.asarray([float(s.get('weight',s.get('c0',np.nan))) for s in raw])
        if np.any(~np.isfinite(wt)) or np.any(wt<0) or not np.any(wt>0):
            raise ValueError("Nested weights must be finite, nonnegative, and sum positively.")
        return [(spec,float(w)/wt.sum()) for spec,w in zip(raw,wt) if w>0]

    def add(items,B_fn):
        for spec,w in items:
            fam=spec.get('model_family',None)
            if fam not in ('variogram','correlation','nugget'):
                raise ValueError("Markov components require model_family, model_type and optional params/theta.")
            # The exact Markov shortcuts assume a collocated rho0; a component
            # nugget may require matching-support cross-nugget semantics not
            # offered by the shortcut. Reject rather than silently diverge.
            p=spec.get('params') or {}
            if fam=='variogram' and float(p.get('b',0.))>0:
                raise ValueError("Markov reconstruction currently requires zero component nugget.")
            if fam=='correlation' and float(p.get('alpha',p.get('c0',1.)))<1:
                raise ValueError("Markov reconstruction currently requires alpha=1.")
            if fam=='nugget':
                raise ValueError("Explicit Markov nugget structures require specified support identity.")
            out.append(make_lmc_structure_spec(B=B_fn(w),model_family=fam,
                        model_type=spec['model_type'],params=spec.get('params'),
                        theta=spec.get('theta'),sigma2=spec.get('sigma2')))

    out=[]
    if mode=='mm1':
        if primary_model is None:
            raise ValueError("MM1 requires primary_model.")
        add(parts(primary_model),lambda w: w*np.array([[1.,rho],[rho,1.]]))
    else:
        if secondary_model is None or residual_model is None:
            raise ValueError("MM2 requires secondary_model and residual_model.")
        add(parts(secondary_model),lambda w: w*np.array([[rho**2,rho],[rho,1.]]))
        add(parts(residual_model),lambda w: w*np.array([[1-rho**2,0.],[0.,0.]]))
    return out


def _expand_cokriging_weights(weights, n_obs):
    """Convert global or per-target sparse cokriging weights to a dense matrix."""
    if isinstance(weights,np.ndarray) and weights.ndim==2:
        if weights.shape[1]!=n_obs:
            raise ValueError("Weights have incompatible number of observations.")
        return np.asarray(weights,float)
    rows=[]
    for idx,w in weights:
        dense=np.zeros(n_obs,float)
        dense[np.asarray(idx,int)]=np.asarray(w,float)
        rows.append(dense)
    return np.asarray(rows,float)


def cmvns_collocated(primary_values, primary_coords, collocated_secondary_values,
                     targets, *, variant="scck", markov_model="mm1", rho0,
                     primary_model=None, secondary_model=None, residual_model=None,
                     secondary_values=None, secondary_coords=None,
                     primary_error_var=None, secondary_error_var=None,
                     collocated_error_var=None, n_realizations=1,
                     batch_size=256, random_state=None, return_cov=False,
                     distance_type="euclidean"):
    """Condition by kriging using SCCK/ICCK/OCCK/OICCK Markov I/II operators.

    This function is for *Gaussian working-scale, unit-variance* variables
    with mean zero (or the common unknown standardized mean for ordinary modes).
    It calls the existing named shortcut to obtain its actual kriging weights,
    generates a joint unconditional Markov-LMC field for the combined primary,
    secondary and target-collocated observation locations, and applies the
    target-specific correction. ``variant`` selects one of 'scck', 'icck',
    'occk', 'oicck'; ``markov_model`` is 'mm1' or 'mm2'.

    The returned expected values reproduce the *named shortcut estimates*.
    For multiple target points, the shortcut's per-target screening generally
    differs from conditioning on ALL available secondary measurements. Thus
    resulting spatial draws are valid covariance-of-correction realizations,
    but are NOT the unique full-joint Gaussian posterior (which is available
    through ``cmvns(..., structures=markov_lmc_structures(...))``).

    With intrinsic variants, do not supply the same noiseless secondary
    datum twice (as both a neighboring and target-collocated observation).
    Redundant exact observations can make the named shortcut system singular.
    Use the datum once, or use full joint conditioning with distinct observations.

    All observation-error arrays are variances. Existing shortcut functions
    retain their original defaults. This convenience function deliberately
    exposes no unknown-mean variations beyond the named ordinary common-mean
    constraint; use cmvns() for separate mean constraints.
    """
    from VarioCorreKrigE import cckrig as cck
    mode=str(variant).lower().strip()
    if mode not in ("scck","icck","occk","oicck"):
        raise ValueError("variant must be 'scck', 'icck', 'occk' or 'oicck'.")
    Z=np.asarray(primary_values,float).ravel()
    X=np.asarray(primary_coords,float)
    T=np.asarray(targets,float)
    y0=np.asarray(collocated_secondary_values,float).ravel()
    if len(y0)!=len(T) or X.shape[0]!=len(Z):
        raise ValueError("One collocated secondary value is required per target.")
    has_y = mode in ('icck','oicck')
    if has_y:
        if secondary_values is None or secondary_coords is None:
            raise ValueError("Intrinsic collocated variants require neighboring secondary observations.")
        y=np.asarray(secondary_values,float).ravel()
        Y=np.asarray(secondary_coords,float)
        if len(y)!=len(Y):
            raise ValueError("Neighboring secondary values and coordinates must match.")
    else:
        y=np.empty(0)
        Y=np.empty((0,X.shape[1]))
    common = dict(markov_model=markov_model,rho0=rho0,primary_model=primary_model,
                  secondary_model=secondary_model,residual_model=residual_model,
                  distance_type=distance_type,standardize=False,jitter=0.,
                  primary_error_var=primary_error_var,
                  collocated_error_var=collocated_error_var,
                  return_weights=True,show_progress=False)
    if mode in ('scck','icck'):
        common.update(mean_primary=0.,mean_secondary=0.)
    if has_y:
        common.update(secondary_error_var=secondary_error_var)
        fn=cck.intrinsic_collocated_cokriging if mode=='icck' else cck.ordinary_intrinsic_collocated_cokriging
        result=fn(Z,X,y,Y,y0,T,**common)
        reference_mean,reference_var,wz,wy,w0=result
        Wy=_expand_cokriging_weights(wy,len(y))
    else:
        fn=cck.simple_collocated_cokriging if mode=='scck' else cck.ordinary_collocated_cokriging
        result=fn(Z,X,y0,T,**common)
        reference_mean,reference_var,wz,w0=result
        Wy=np.empty((len(T),0))
    Wz=_expand_cokriging_weights(wz,len(Z))
    W=collocated_weight_matrix(Wz,Wy,w0)
    structures=markov_lmc_structures(markov_model,rho0,primary_model=primary_model,
                                     secondary_model=secondary_model,residual_model=residual_model)
    Y_aug=np.vstack([Y,T]); vals=np.r_[Z,y,y0]
    secondary_var = np.r_[_observation_error_variances(secondary_error_var,len(y)),
                          _observation_error_variances(collocated_error_var,len(y0))]
    K,Cot,Ctt=_lmc_blocks(X,Y_aug,T,structures=structures,
                          primary_error_var=primary_error_var,
                          secondary_error_var=secondary_var,
                          distance_type=distance_type)
    # The actual shortcut weight operator can be distinct from the full
    # conditional Gaussian operator. The covariance of the resulting draw is
    # computed from its own W, not falsely reported as the full posterior.
    F,Ft=gaussian_mean_design(len(Z),len(Y_aug),len(T),constraints=(
        'known' if mode in ('scck','icck') else 'common'))
    cond=GaussianConditioner(vals,K,Cot,Ctt,F_observations=F,F_targets=Ft,
                             weights_override=W)
    ans=cond.sample(n_realizations,method='cbk',batch_size=batch_size,
                    random_state=random_state,return_cov=return_cov)
    ans['reference_estimate']=np.asarray(reference_mean,float)
    ans['reference_variance']=np.asarray(reference_var,float)
    ans['variant']=mode
    ans['markov_model']=markov_model
    ans['full_joint_posterior']=False
    if not np.allclose(ans['mean'],reference_mean,atol=1e-8,rtol=1e-8):
        raise RuntimeError("Markov correction operator does not reproduce the named shortcut's estimate.")
    if not np.allclose(ans["variance"],reference_var,atol=1e-8,rtol=1e-8):
        raise RuntimeError("Markov correction operator does not reproduce the named shortcut's variance.")
    return ans
