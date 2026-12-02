"""Valid nested linear models of coregionalization and estimation.

Supports two-variable geometry-conditioned direct Matheron semivariograms and
centred cross-covariance moments, general multivariate LMC fitting, exact
Gaussian ML/REML and pairwise composite likelihood on unequal supports.
Every coregionalization matrix is PSD by Cholesky construction (B = L @ L.T).
Spatial kernels and axis conventions are shared with ``anisofit``; the
published Matplotlib representation preserves original experimental bins as
unconnected points while plotting continuous covariance-model curves.
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from . import anisofit as af
from .aniso_utils import (fit_auto_pairs as auto_pairs,
                          fit_cross_pairs as cross_pairs,
                          fit_bin_predict as bin_predict,
                          fit_weights as fitting_weights)

def _normalized_candidate(delta,p):
    """Candidate ellipsoid norm before applying principal-range order penalty."""
    dim=int(p["spatial_dim"]);rkeys=("r_major","r_minor") if dim==2 else ("r_major","r_intermediate","r_tertiary")
    frame=af.principal_frame(p["azimuth"],p.get("dip",0.),p.get("roll",0.),dim)
    rr=np.array([p[k] for k in rkeys],float)
    return np.linalg.norm((delta @ frame)/rr,axis=-1)


def _from_cholesky(l):
    a,b,c=map(float,l)
    return np.array([[a*a,a*b],[a*b,b*b+c*c]],float)


def _cholesky_B(B):
    B=np.asarray(B,float); B=.5*(B+B.T)
    if B.shape!=(2,2) or np.linalg.eigvalsh(B).min()<-1e-9:
        raise ValueError('Initial B matrices must be symmetric PSD.')
    # Small diagonal regularisation only for initialization; all subsequently
    # fitted matrices are defined by their exact Cholesky factors.
    a=np.sqrt(max(B[0,0],0.))
    b=B[0,1]/a if a>1e-12 else 0.
    c=np.sqrt(max(B[1,1]-b*b,0.))
    return np.array([a,b,c],float)


def fit_lmc_joint(primary_coords,primary_values,secondary_coords,secondary_values,
                  *,directions,structures,secondary_auto_indices=None,
                  center_primary=None,center_secondary=None,
                  collocated_primary=None,collocated_secondary=None,
                  weight_fn='sqrt_pairs',component_weights=(1.,1.,1.),
                  collocated_weight=1.,n_starts=3,random_state=31,max_nfev=170,
                  max_pair_records=2_000_000,verbose=False,
                  fit_method=None,likelihood_options=None):
    """Fit 2-variable LMC with geometry-conditioned joint OLS or WLS.

    Parameters
    ----------
    structures : list[dict]
        Each item: {model_type, params, B, fit, fit_B, bounds, tied}.
        ``model_type='nugget'`` has no spatial params. Other models require
        ordered 2D or 3D principal ranges and the existing angles. ``fit``
        explicitly selects spatial parameters, e.g. ['r_major','r_minor'];
        ``fit_B`` selects Cholesky entries from ['l11','l21','l22'].
        All unspecified parameters stay fixed. Spatial nugget is represented
        ONLY by a separate model_type='nugget' structure.
    secondary_auto_indices : array_like or None
        Explicit subset indices of secondary data used to estimate its *direct*
        variogram, useful when its full support contains 10,000+ locations.
        Cross-covariance always uses the COMPLETE provided secondary data.
        No automatic/silent subsampling occurs.
    center_primary, center_secondary : float or None
        Means for centred cross-covariance moments. Defaults to sample means.
        Inference from one nonstationary realization can be biased; separately
        validate centring and drift. Direct semivariances are shift-invariant.
    collocated_primary, collocated_secondary : arrays or None
        Two variable values at matching coordinates, to constrain C12(0).
        Their moment is calculated with the specified centring means.
    component_weights : triple
        Relative total weight for direct primary, direct secondary, and cross
        covariance groups (rather than blindly pooling all pair counts).

    Returns
    -------
    structures : list[dict]
        Directly consumable by ``cckrig.simple_cokriging`` with
        ``covariance_mode='lmc'``. Each B is guaranteed PSD.
    diagnostics : dict
        Empirical vs geometry-averaged fits, restarts, covariance checks and
        warnings about weakly identified components.
    """
    if fit_method is not None and str(fit_method).lower() in ('ml','reml','composite'):
        # The supplied Stage C structures (spatial fit lists and PSD B) are
        # used unchanged. ML/REML/CL estimate the joint *observed* Gaussian
        # model rather than treating empirical bins as independent Gaussian data.
        ff=[dict(coords=np.asarray(primary_coords,float),values=np.asarray(primary_values,float)),
            dict(coords=np.asarray(secondary_coords,float),values=np.asarray(secondary_values,float))]
        opts=dict(likelihood_options or {})
        opts.setdefault('n_starts',n_starts)
        opts.setdefault('random_state',random_state)
        return fit_lmc_likelihood(ff,structures=structures,method=str(fit_method).lower(),**opts)
    if fit_method is not None and str(fit_method).lower() not in ('ols','wls'):
        raise ValueError('fit_method must be ols, wls, ml, reml or composite.')
    if fit_method=='ols':weight_fn='ols'
    xp=np.asarray(primary_coords,float); xs=np.asarray(secondary_coords,float)
    zp=np.asarray(primary_values,float).ravel();ys=np.asarray(secondary_values,float).ravel()
    if xp.ndim!=2 or xs.ndim!=2 or xp.shape[1]!=xs.shape[1] or xp.shape[1] not in (2,3):
        raise ValueError('Projected primary/secondary geometry must have a common 2D/3D dimension.')
    dim=xp.shape[1]
    if secondary_auto_indices is None:
        xauto,yauto=xs,ys
    else:
        ii=np.asarray(secondary_auto_indices,dtype=int)
        if not len(ii) or np.any(ii<0) or np.any(ii>=len(xs)):
            raise ValueError('Invalid explicit secondary_auto_indices')
        xauto,yauto=xs[ii],ys[ii]
    g1=auto_pairs(xp,zp,directions,max_pair_records=max_pair_records)
    g2=auto_pairs(xauto,yauto,directions,max_pair_records=max_pair_records)
    g12=cross_pairs(xp,zp,xs,ys,directions,max_pair_records=max_pair_records,
                    center_primary=center_primary,center_secondary=center_secondary)
    groups=(g1,g2,g12)
    settings=deepcopy(list(structures));keys=('l11','l21','l22')
    if not 1<=len(settings)<=4:raise ValueError('Provide 1-4 components including optional nugget.')
    if sum(s['model_type']=='nugget' for s in settings)>1:
        raise ValueError('Only one independent nugget structure is supported.')
    general_bounds=dict(r_major=(1e-3,2*max(np.ptp(xp,axis=0).max(),np.ptp(xs,axis=0).max())),
        r_minor=(1e-3,2*max(np.ptp(xp,axis=0).max(),np.ptp(xs,axis=0).max())),
        r_intermediate=(1e-3,2*max(np.ptp(xp,axis=0).max(),np.ptp(xs,axis=0).max())),
        r_tertiary=(1e-3,2*max(np.ptp(xp,axis=0).max(),np.ptp(xs,axis=0).max())),
        azimuth=(0.,180.),dip=(-80.,80.),roll=(-90.,90.),beta=(0.05,2.),s=(0.08,8.))
    variable=[];low=[];high=[];initial=[]
    for j,s in enumerate(settings):
        model=s['model_type'];s.setdefault('fit',[]);s.setdefault('fit_B',keys)
        s.setdefault('bounds',{});s.setdefault('tied',{})
        if model!='nugget':
            if model not in af._VALID_MODELS:raise ValueError('Unsupported spatial kernel')
            p=s['params'];p['spatial_dim']=dim;p.setdefault('azimuth',0.)
            p.setdefault('dip',0.);p.setdefault('roll',0.)
            p['c0']=1.;p['b']=0.
            for dest,src in s['tied'].items():
                if dest in s['fit']:raise ValueError('Tied spatial parameter cannot also be fitted.')
                p[dest]=float(p[src])
            af._check_params(p,model)
            for key in s['fit']:
                if key not in general_bounds or key in ('c0','b'):
                    raise ValueError(f'Invalid fitted shape parameter: {key}')
                a,b=s['bounds'].get(key,general_bounds[key]);v=float(p[key])
                if not a<=v<=b or b<=a:raise ValueError('Spatial initial parameter outside bounds')
                variable.append((j,'spatial',key));low.append(a);high.append(b);initial.append(v)
        else:
            if s['fit']:raise ValueError('No spatial parameters can be fit to pure nugget')
        ll=_cholesky_B(s['B']);s['_L']=ll
        for k in s['fit_B']:
            if k not in keys:raise ValueError('fit_B names must be l11,l21,l22')
            idx=keys.index(k);a,b=s['bounds'].get(k,((0.,3.) if idx!=1 else (-3.,3.)))
            if b<=a or not a<=ll[idx]<=b:raise ValueError('LMC Cholesky initial factor outside bounds')
            variable.append((j,'B',idx));low.append(a);high.append(b);initial.append(float(ll[idx]))
    if not variable:raise ValueError('No free LMC coefficients or spatial parameters.')
    low=np.asarray(low,float);high=np.asarray(high,float);initial=np.asarray(initial,float)
    obs=[g['values'][g['keep']] for g in groups]
    scale=[max(float(np.std(v)),.05) for v in obs]
    base_weights=[fitting_weights(g['counts'][g['keep']],weight_fn) for g in groups]
    group_weights=np.asarray(component_weights,float)
    if group_weights.shape!=(3,) or np.any(group_weights<0) or not np.any(group_weights>0):
        raise ValueError('component_weights must be three nonnegative entries with a positive sum')
    # Put groups on comparable total scales and account for their *unequal*
    # numbers of directional bins. This is WLS, NOT an independence likelihood.
    scaling=[np.sqrt(group_weights[k]*w/(len(obs[k])*scale[k]**2)) for k,w in enumerate(base_weights)]
    m1,m2=g12['means']
    cv0=None
    if collocated_primary is not None or collocated_secondary is not None:
        if collocated_primary is None or collocated_secondary is None:
            raise ValueError('Both collocated series are required for C12(0)')
        z0=np.asarray(collocated_primary,float);y0=np.asarray(collocated_secondary,float)
        if z0.shape!=y0.shape or len(z0)<2:raise ValueError('Invalid collocated samples')
        cv0=float(np.mean((z0-m1)*(y0-m2)))
    def unpack(v):
        out=deepcopy(settings)
        for (j,category,key),val in zip(variable,v):
            if category=='B':out[j]['_L'][key]=float(val)
            else:out[j]['params'][key]=float(val)
        for s in out:
            for dest,src in s['tied'].items():s['params'][dest]=float(s['params'][src])
            s['B']=_from_cholesky(s['_L'])
        return out
    # Precompute the geometry for each pair TYPE; observed target is averaged
    # at the SAME bin membership as each predicted model.
    def evaluate(slist):
        output=[]
        for k,group in enumerate(groups):
            delta=group['delta'];model=np.zeros(len(delta),float)
            if k!=2:
                model[:]=sum(float(s['B'][k,k]) for s in slist)
            for s in slist:
                if s['model_type']=='nugget':continue
                p=s['params'];rr=af._structural_correlation(_normalized_candidate(delta,p),s['model_type'],p)
                if k==2:model+=s['B'][0,1]*rr
                else:model-=s['B'][k,k]*rr
            output.append(bin_predict(model,group))
        return output
    spatial_span=max(float(np.ptp(xp,axis=0).max()),float(np.ptp(xs,axis=0).max()),1.)
    def objective(v):
        ss=unpack(v);yhat=evaluate(ss)
        res=[(yhat[k]-obs[k])*scaling[k] for k in range(3)]
        if cv0 is not None and collocated_weight>0:
            c0=sum(s['B'][0,1] for s in ss)
            res.append(np.array([np.sqrt(collocated_weight)*(c0-cv0)/max(np.std(obs[2]),.1)]))
        # Penalties only for reversed ordering; valid parameters are checked
        # independently after fitting. A fixed tie is exactly enforced.
        for s in ss:
            if s['model_type']=='nugget':continue
            rk=('r_major','r_minor') if dim==2 else ('r_major','r_intermediate','r_tertiary')
            r=np.array([s['params'][key] for key in rk]);res.append(15*np.maximum(np.diff(r),0.)/spatial_span)
        return np.concatenate(res)
    rng=np.random.default_rng(random_state);results=[]
    for start_id in range(n_starts):
        x=initial.copy() if start_id==0 else initial*rng.uniform(.85,1.15,len(initial))
        x=np.clip(x,low+1e-8*(high-low),high-1e-8*(high-low))
        trial=least_squares(objective,x,bounds=(low,high),max_nfev=max_nfev,
                            x_scale='jac',ftol=1e-6,xtol=1e-6,gtol=1e-6)
        results.append(trial)
    good=[t for t in results if t.success]
    best=min(good or results,key=lambda a:np.dot(a.fun,a.fun))
    fitted=unpack(best.x)
    for s in fitted:
        if s['model_type']=='nugget':continue
        af._check_params(s['params'],s['model_type'])
    yhat=evaluate(fitted)
    tables=[]
    for k,tag in enumerate(('primary_variogram','secondary_variogram','cross_covariance')):
        tt=groups[k]['table'].copy();tt['component']=tag;tt['expected']=yhat[k];tt['residual']=obs[k]-yhat[k]
        tables.append(tt)
    warning_list=[]
    if not best.success:warning_list.append('Joint LMC optimizer did not satisfy convergence tolerances.')
    if np.any(np.minimum(best.x-low,high-best.x)<.01*(high-low)):
        warning_list.append('At least one parameter is within 1% of a parameter bound.')
    for s in fitted:
        if s['model_type']=='nugget':continue
        if s['params']['r_major']>np.ptp(xs,axis=0).max():
            warning_list.append('A major spatial range exceeds the sampled domain.')
    if len(fitted)>=2 and any(np.linalg.eigvalsh(s['B'])[0]<1e-7 for s in fitted):
        warning_list.append('One or more B matrices are rank-deficient/near boundary; component attribution may be weak.')
    if secondary_auto_indices is not None:
        warning_list.append(f'Secondary direct variogram uses explicit subset of {len(xauto)} / {len(xs)} secondary sites; cross fit uses all {len(xs)}.')
    for s in fitted:
        for key in ('fit','fit_B','bounds','tied','_L'):s.pop(key,None)
        s['model_family']='nugget' if s['model_type']=='nugget' else 'variogram'
        s['name']=s.get('name',s['model_type'])
        if s['model_type']=='nugget':s['params']=None
    # Optional independent check that the B matrices stayed symmetric PSD.
    mindev=min(np.linalg.eigvalsh(s['B'])[0] for s in fitted)
    diag=dict(success=bool(best.success),message=str(best.message),method='OLS' if weight_fn in (None,'ols') else 'WLS',
        weighted_sse=float(np.dot(best.fun,best.fun)),
        experimental=pd.concat(tables,ignore_index=True),
        starts=[dict(success=bool(t.success),cost=float(np.dot(t.fun,t.fun)),nfev=int(t.nfev)) for t in results],
        primary_mean=m1,secondary_mean=m2,
        collocated_cross_covariance_observed=cv0,
        collocated_cross_covariance_expected=sum(s['B'][0,1] for s in fitted),
        n_primary_pairs=len(g1['delta']),n_secondary_pairs=len(g2['delta']),
        n_cross_pairs=len(g12['delta']),
        eigenvalue_min=float(mindev),
        warnings=list(dict.fromkeys(warning_list)))
    if verbose:
        print('LMC joint fit:',diag['weighted_sse'], diag['warnings'])
    return fitted,diag


def fit_lmc_multivariate(fields, *, directions, structures, weight_fn='sqrt_pairs',
                         n_starts=2, max_nfev=110, random_state=123,
                         max_pair_records=2_000_000, component_weights=None,
                         fit_method=None, likelihood_options=None):
    """General m-variable (m>=2) PSD joint LMC estimator on unequal supports.

    This estimator expands the Stage C bivariate fitter to arbitrary m. Each
    field must be a dict with ``coords``, ``values``, optional ``mean`` and
    ``auto_indices``. Use explicit auto_indices for very large exhaustively
    sampled fields; cross-pairs still use their full original supports.
    Structures supply an m x m initial PSD B, shape ``params`` and optional
    ``fit`` (selected spatial parameters), ``fit_B`` (selected lower-triangular
    Cholesky indices as (row,column) tuples), ``bounds`` and ``tied``.
    Missing fit_B means all lower-triangular entries are free. Fixed rows and
    component spatial ranges are supported. A nugget has model_type='nugget'.

    Important: the existing VarioCorreKrigE cokriging solvers accept exactly two
    variables. For m>2, this returns a covariance-valid mathematical LMC but
    DOES NOT claim compatibility with the present bivariate predictor APIs.
    """
    if fit_method is not None and str(fit_method).lower() in ('ml','reml','composite'):
        opts=dict(likelihood_options or {})
        opts.setdefault('n_starts',n_starts)
        opts.setdefault('random_state',random_state)
        return fit_lmc_likelihood(fields,structures=structures,method=str(fit_method).lower(),**opts)
    if fit_method is not None and str(fit_method).lower() not in ('ols','wls'):
        raise ValueError('fit_method must be ols, wls, ml, reml or composite.')
    if fit_method=='ols':weight_fn='ols'
    m=len(fields)
    if m<2:raise ValueError('At least two variables are required.')
    dimensions=[np.asarray(f['coords']).shape[1] for f in fields]
    if len(set(dimensions))!=1 or dimensions[0] not in (2,3):
        raise ValueError('All variable fields must share a common 2D/3D projected coordinate dimension.')
    dim=dimensions[0]
    X=[np.asarray(f['coords'],float) for f in fields]
    Z=[np.asarray(f['values'],float).ravel() for f in fields]
    means=[float(f.get('mean',np.mean(z))) for f,z in zip(fields,Z)]
    groups=[]; pairs=[]; labels=[]
    for i in range(m):
        f=fields[i]
        idx=f.get('auto_indices',None)
        idx=np.arange(len(Z[i])) if idx is None else np.asarray(idx,int)
        gp=auto_pairs(X[i][idx],Z[i][idx],directions,max_pair_records=max_pair_records)
        groups.append(gp);pairs.append((i,i));labels.append(f'var{i}:direct')
    for i in range(m):
        for j in range(i+1,m):
            g=cross_pairs(X[i],Z[i],X[j],Z[j],directions,
                          center_primary=means[i],center_secondary=means[j],
                          max_pair_records=max_pair_records)
            groups.append(g);pairs.append((i,j));labels.append(f'var{i}-var{j}:cross')
    st=deepcopy(list(structures))
    if not st:raise ValueError('At least one structure is required')
    extent=max(float(np.ptp(x,axis=0).max()) for x in X)
    defaults=dict(r_major=(1e-3,max(2*extent,1.)),r_minor=(1e-3,max(2*extent,1.)),
                  r_intermediate=(1e-3,max(2*extent,1.)),r_tertiary=(1e-3,max(2*extent,1.)),
                  azimuth=(0.,180.),dip=(-80.,80.),roll=(-90.,90.),beta=(.05,2.),s=(.08,8.))
    unknown=[];lower=[];upper=[];start=[]
    for k,s in enumerate(st):
        name=s['model_type']
        B=np.asarray(s['B'],float)
        if B.shape!=(m,m) or not np.allclose(B,B.T,atol=1e-9) or np.linalg.eigvalsh(B).min()<-1e-8:
            raise ValueError(f'Initial B {k} must be symmetric PSD with shape ({m},{m}).')
        # PSD matrices can have zero eigenvalues. Tiny diagonal stabilization
        # is only for the initial Cholesky decomposition, NOT added later.
        L=np.linalg.cholesky(.5*(B+B.T)+1e-10*np.eye(m))
        s['_L']=L
        s.setdefault('bounds',{});s.setdefault('tied',{});s.setdefault('fit',[])
        s.setdefault('fit_B',[(i,j) for i in range(m) for j in range(i+1)])
        if name=='nugget':
            if s['fit']:raise ValueError('Nugget structure has no spatial params')
            s['params']=None
        else:
            p=s['params'];p['spatial_dim']=dim;p.setdefault('azimuth',0.);
            p.setdefault('dip',0.);p.setdefault('roll',0.);p['c0']=1.;p['b']=0.
            for dest,src in s['tied'].items():
                if dest in s['fit']:raise ValueError('Tied parameter cannot also be free.')
                p[dest]=float(p[src])
            af._check_params(p,name)
            for key in s['fit']:
                if key not in defaults:raise ValueError('Unsupported fitted spatial parameter')
                aa,bb=s['bounds'].get(key,defaults[key]);v=float(p[key])
                if not aa<=v<=bb or bb<=aa:raise ValueError('Invalid spatial initial/bounds')
                unknown.append((k,'spatial',key));lower.append(aa);upper.append(bb);start.append(v)
        for i,j in s['fit_B']:
            if not 0<=j<=i<m:raise ValueError('fit_B indices must be lower triangular')
            key=f'L{i}{j}';v=float(L[i,j])
            aa,bb=s['bounds'].get(key,(0.,3.) if i==j else (-3.,3.))
            if not aa<=v<=bb or bb<=aa:raise ValueError('Cholesky initial value outside bounds')
            unknown.append((k,'B',(i,j)));lower.append(aa);upper.append(bb);start.append(v)
    if not unknown:raise ValueError('No fitted parameters selected')
    lower=np.asarray(lower,float);upper=np.asarray(upper,float);start=np.asarray(start,float)
    observed=[g['values'][g['keep']] for g in groups]
    groups_weights=np.ones(len(groups)) if component_weights is None else np.asarray(component_weights,float)
    if groups_weights.shape!=(len(groups),) or np.any(groups_weights<0):
        raise ValueError('component_weights must match direct and cross groups')
    W=[np.sqrt(groups_weights[t]*fitting_weights(g['counts'][g['keep']],weight_fn) /
               (len(observed[t])*max(np.std(observed[t]),.05)**2)) for t,g in enumerate(groups)]
    def reconstruct(vec):
        out=deepcopy(st)
        for (k,typ,key),val in zip(unknown,vec):
            if typ=='B':out[k]['_L'][key]=float(val)
            else:out[k]['params'][key]=float(val)
        for ss in out:
            if ss['params'] is not None:
                for dest,src in ss['tied'].items():ss['params'][dest]=float(ss['params'][src])
            ss['B']=ss['_L']@ss['_L'].T
        return out
    def calculate(out):
        result=[]
        for g,(i,j) in zip(groups,pairs):
            D=g['delta']
            if i==j:pred=np.full(len(D),sum(float(ss['B'][i,i]) for ss in out))
            else:pred=np.zeros(len(D))
            for ss in out:
                if ss['model_type']=='nugget':continue
                p=ss['params'];R=af._structural_correlation(_normalized_candidate(D,p),ss['model_type'],p)
                if i==j:pred-=ss['B'][i,i]*R
                else:pred+=ss['B'][i,j]*R
            result.append(bin_predict(pred,g))
        return result
    def residuals(v):
        out=reconstruct(v);predict=calculate(out)
        resid=[(pr-obs)*wt for pr,obs,wt in zip(predict,observed,W)]
        for s in out:
            if s['params'] is None:continue
            names=('r_major','r_minor') if dim==2 else ('r_major','r_intermediate','r_tertiary')
            ranges=np.array([s['params'][key] for key in names])
            resid.append(20*np.maximum(np.diff(ranges),0.)/max(extent,1.))
        return np.concatenate(resid)
    rng=np.random.default_rng(random_state);sol=[]
    for it in range(n_starts):
        x=start.copy() if it==0 else start*rng.uniform(.85,1.15,len(start))
        x=np.clip(x,lower+1e-8*(upper-lower),upper-1e-8*(upper-lower))
        sol.append(least_squares(residuals,x,bounds=(lower,upper),max_nfev=max_nfev,
                                 x_scale='jac',ftol=1e-6,xtol=1e-6,gtol=1e-6))
    candidates=[r for r in sol if r.success]
    best=min(candidates or sol,key=lambda r:np.dot(r.fun,r.fun))
    out=reconstruct(best.x)
    for s in out:
        if s['params'] is not None:af._check_params(s['params'],s['model_type'])
        for key in ('bounds','fit','fit_B','tied','_L'):s.pop(key,None)
        s['model_family']='nugget' if s['model_type']=='nugget' else 'variogram'
    pred=calculate(out)
    table=[]
    for g,predict,label in zip(groups,pred,labels):
        t=g['table'].copy();t['component']=label;t['expected']=predict
        table.append(t)
    near=float(min(np.linalg.eigvalsh(s['B']).min() for s in out))
    diag=dict(success=bool(best.success),n_variables=m,
        weighted_sse=float(np.dot(best.fun,best.fun)),min_B_eigenvalue=near,
        empirical=pd.concat(table,ignore_index=True),
        starts=[dict(cost=float(np.dot(res.fun,res.fun)),success=bool(res.success)) for res in sol],
        warnings=[])
    if np.any(np.minimum(best.x-lower,upper-best.x)<.01*(upper-lower)):
        diag['warnings'].append('Some parameters are near an optimization bound.')
    if any(s['params'] is not None and s['params']['r_major']>extent for s in out):
        diag['warnings'].append('At least one fitted range exceeds spatial sampling extent.')
    return out,diag

# -----------------------------------------------------------------------------
# Stage D: Gaussian ML/REML and bivariate marginal composite likelihood for
# the SAME PSD nested LMC structure consumed by existing cokriging functions.
# -----------------------------------------------------------------------------
def fit_lmc_likelihood(fields, *, structures, method='reml',
                       design_matrix=None, mean_coefficients=None,
                       pair_types=None, pair_type_weights=None,
                       pairs=None, pair_max_distance=np.inf,
                       pair_max_neighbors=32, max_pairs=60000,
                       pair_random_state=42, anchor_indices=None,
                       n_starts=2, random_state=33,maxiter=120,
                       max_exact_observations=1800, jitter=0.):
    """Fit a PSD multivariate LMC by profiled Gaussian ML/REML or pairwise CL.

    Parameters
    ----------
    fields : list[dict]
        One dictionary per variable: ``coords`` (projected East,North[,Depth]),
        ``values``, optional ``observation_error_var`` and ``design_matrix``.
        Unlike cross-Matheron variograms, unequal variable sampling locations
        are fully supported without filling/matching missing measurements.
    structures : list[dict]
        Existing Stage C LMC representation: model_type, params, PSD B, explicit
        ``fit`` spatial names and ``fit_B`` selected Cholesky coefficients.
        ``fit_B`` accepts 'l11','l21','l22' or zero-based (row,col) tuples;
        'nugget' structures have no spatial params. All other quantities stay
        fixed. A Cholesky factor L guarantees B=L@L.T at every iteration.
    design_matrix : array or None
        Optional GLOBAL mean design (n_total,p). Otherwise each field has its
        own intercept, or project-supplied per-field design matrix. These are
        assembled block-diagonally: variable means remain distinct. REML
        correctly accounts for estimating these fixed effects.
    pair_type_weights : dict or None
        Optional (variable_i,variable_j): nonnegative relative weights for the
        composite marginal density. The default uses equal TOTAL weight per
        represented auto/cross type, avoiding unintentional domination by a
        densely sampled secondary variable. This is a WEIGHTED composite
        objective; it is not the full Gaussian likelihood.
    max_exact_observations : int
        Explicit limit for dense Cholesky factorization. No automatic subset.

    Result: (list of cokriging-compatible fitted structures, diagnostics).
    Parameter uncertainty from composite Hessian is NOT reported: pairwise
    scores are dependent and require Godambe/cluster-bootstrap uncertainty.
    """
    from scipy.linalg import block_diag
    from .aniso_utils import select_likelihood_pairs
    from .anisofit import (_likelihood_gls, _bounded_likelihood_optimization,
                            _structural_correlation, principal_frame, _check_params)
    from copy import deepcopy
    if not isinstance(fields,(list,tuple)) or len(fields)<2:
        raise ValueError('Provide at least two measured variables.')
    m=len(fields)
    xx=[]; yy=[]; errors=[]; xblocks=[]; field_sizes=[]; field_groups=[]
    has_groups=any('independent_groups' in f for f in fields)
    if has_groups and not all('independent_groups' in f for f in fields):
        raise ValueError('Specify independent_groups for every variable if using independent realizations.')
    for f in fields:
        coords=np.asarray(f['coords'],float)
        val=np.asarray(f['values'],float).ravel()
        if coords.ndim!=2 or coords.shape[1] not in (2,3) or len(coords)!=len(val) or not len(val):
            raise ValueError('Each field needs finite measured 2D/3D coordinates and values.')
        if not (np.isfinite(coords).all() and np.isfinite(val).all()):
            raise ValueError('Nonfinite observations: screen each field first.')
        xx.append(coords);yy.append(val);field_sizes.append(len(val))
        if has_groups:
            gg=np.asarray(f['independent_groups'])
            if gg.shape!=(len(val),):raise ValueError('Independent group IDs must match each field length.')
            field_groups.append(gg)
        er=np.broadcast_to(np.asarray(f.get('observation_error_var',0.),float),(len(val),)).copy()
        if np.any(~np.isfinite(er)) or np.any(er<0):
            raise ValueError('Observation errors must be finite, nonnegative variances.')
        errors.append(er)
        dc=np.asarray(f.get('design_matrix',np.ones((len(val),1))),float)
        if dc.ndim!=2 or dc.shape[0]!=len(val) or not np.isfinite(dc).all():
            raise ValueError('Invalid per-field mean design.')
        xblocks.append(dc)
    dim=xx[0].shape[1]
    if any(x.shape[1]!=dim for x in xx):
        raise ValueError('All variable supports must share projected spatial coordinates.')
    x=np.vstack(xx); y=np.concatenate(yy); err=np.concatenate(errors)
    vlab=np.repeat(np.arange(m,dtype=int),field_sizes)
    n=len(y)
    group_codes=(np.unique(np.concatenate(field_groups).astype(str),return_inverse=True)[1]
                 if has_groups else np.zeros(n,dtype=int))
    group_indices=[np.flatnonzero(group_codes==g) for g in np.unique(group_codes)]
    X = block_diag(*xblocks) if design_matrix is None else np.asarray(design_matrix,float)
    if X.ndim != 2 or X.shape[0]!=n or not np.isfinite(X).all() or np.linalg.matrix_rank(X)!=X.shape[1]:
        raise ValueError('Global mean design is invalid or rank deficient.')
    if n <= X.shape[1] or method not in ('ml','reml','composite') or jitter<0:
        raise ValueError('Invalid likelihood method, sample size, or jitter.')
    if method != 'composite' and n>max_exact_observations:
        raise ValueError('Exact LMC likelihood exceeds explicit dense observation limit; '
                         'use an explicitly selected subset or composite likelihood.')
    if mean_coefficients is not None:
        mean_coefficients=np.asarray(mean_coefficients,float).ravel()
        if mean_coefficients.shape!=(X.shape[1],):
            raise ValueError('Fixed mean coefficients do not match the design.')
    if method=='reml' and mean_coefficients is not None:
        raise ValueError('REML requires estimated mean coefficients.')
    specs=deepcopy(list(structures))
    if not specs:
        raise ValueError('Supply at least one spatial or nugget LMC component.')
    rkeys=('r_major','r_minor') if dim==2 else ('r_major','r_intermediate','r_tertiary')
    pspan=max(float(np.ptp(x,axis=0).max()),1.)
    bound_default=dict(r_major=(1.e-4,3*pspan),r_minor=(1.e-4,3*pspan),
        r_intermediate=(1.e-4,3*pspan),r_tertiary=(1.e-4,3*pspan),
        azimuth=(0.,180.),dip=(-80.,80.),roll=(-90.,90.),beta=(.05,2.),s=(.08,10.))
    free=[];initial=[];lower=[];upper=[]
    for k, st in enumerate(specs):
        st.setdefault('fit',[]);st.setdefault('bounds',{});st.setdefault('tied',{})
        model_type=st['model_type']
        B=np.asarray(st['B'],float)
        if B.shape != (m,m) or not np.isfinite(B).all() or not np.allclose(B,B.T,atol=1e-9) or np.linalg.eigvalsh(B).min()<-1e-9:
            raise ValueError('Each LMC coregionalization B must be symmetric PSD.')
        # A zero-eigenvalue is allowed at the solution, but an infinitesimal
        # positive perturbation of the initial factor permits free optimization.
        eig,V=np.linalg.eigh(.5*(B+B.T))
        Bstart=(V*np.maximum(eig,1e-12))@V.T
        L=np.linalg.cholesky(Bstart)
        st['_L']=L
        if model_type=='nugget':
            if st['fit']:
                raise ValueError('A nugget has no spatial shape parameters.')
            st['params']=None
        else:
            if model_type not in af._VALID_MODELS:
                raise ValueError(f'Unsupported spatial LMC family {model_type}.')
            p=st['params']
            if p is None: raise ValueError('Spatial LMC structure needs params.')
            p['spatial_dim']=dim
            p.setdefault('azimuth',0.);p.setdefault('dip',0.);p.setdefault('roll',0.)
            p['c0']=1.;p['b']=0.
            for dest,source in st['tied'].items():
                if dest in st['fit']:
                    raise ValueError('Tied spatial coefficient cannot also be free.')
                p[dest]=float(p[source])
            _check_params(p,model_type)
            for name in st['fit']:
                if name not in bound_default:
                    raise ValueError(f'Invalid spatial free parameter {name}.')
                a,b=map(float,st['bounds'].get(name,bound_default[name]))
                free.append((k,'spatial',name));initial.append(float(p[name]));
                lower.append(a);upper.append(b)
        # Explicit fit_B=[] fixes the entire B, including its off-diagonals.
        default_B=[(i,j) for i in range(m) for j in range(i+1)]
        fit_B=st.get('fit_B',default_B)
        for name in fit_B:
            if isinstance(name,str):
                # Historical l21 is retained for two-variable models. For
                # 10+ variables use l10_3, avoiding ambiguous digit parsing.
                import re
                matched=re.fullmatch(r'[lL](\d+)[_,](\d+)',name)
                if matched:
                    i,j=int(matched.group(1))-1,int(matched.group(2))-1
                elif len(name)==3 and name[0].lower()=='l' and name[1:].isdigit():
                    i,j=int(name[1])-1,int(name[2])-1
                else:
                    raise ValueError("Use Cholesky labels l21 or l10_3, or zero-based (row,col) tuples.")
            else:
                i,j=map(int,name)
            if not (0<=j<=i<m):
                raise ValueError('Invalid lower-triangular Cholesky index.')
            label=f'l{i+1}{j+1}'
            amp=max(float(np.std(vals)) for vals in yy)
            default_L_bounds=(0.,4*amp+1.) if i==j else (-4*amp-1.,4*amp+1.)
            a,b=map(float,st['bounds'].get(label,default_L_bounds))
            free.append((k,'B',(i,j)));initial.append(float(L[i,j]));
            lower.append(a);upper.append(b)
    if not free:
        raise ValueError('Specify at least one free LMC shape or Cholesky parameter.')
    if method=='composite':
        if pairs is None and len(group_indices)>1:
            chosen=[]
            for kk,ii in enumerate(group_indices):
                if len(ii)<2:continue
                # Per-field selection preserves scarce primary-secondary edges.
                try:
                    e=select_likelihood_pairs(x[ii],labels=vlab[ii],
                        max_distance=pair_max_distance,max_neighbors=pair_max_neighbors,
                        max_pairs=max(1,int(max_pairs)//len(group_indices)),
                        random_state=pair_random_state+kk,
                        pair_types=pair_types)
                except ValueError:
                    continue
                chosen.append(ii[e])
            if not chosen:raise ValueError('No within-realization LMC composite pairs.')
            edges=np.vstack(chosen)
        else:
            edges=(select_likelihood_pairs(x, labels=vlab,max_distance=pair_max_distance,
                max_neighbors=pair_max_neighbors,max_pairs=max_pairs,
                random_state=pair_random_state,anchor_indices=anchor_indices,
                pair_types=pair_types)
                if pairs is None else np.asarray(pairs,int))
        if edges.ndim!=2 or edges.shape[1]!=2 or not len(edges) or np.any(edges<0) or np.any(edges>=n) or np.any(edges[:,0]>=edges[:,1]):
            raise ValueError('Invalid composite pair indices; require unique i<j.')
        if len(np.unique(edges,axis=0))!=len(edges):
            raise ValueError('Duplicate likelihood pairs would double-count contributions.')
        if np.any(group_codes[edges[:,0]]!=group_codes[edges[:,1]]):
            raise ValueError('Composite pairs cannot connect independent realizations.')
        offsets=x[edges[:,0]]-x[edges[:,1]]
        va,vb=vlab[edges[:,0]],vlab[edges[:,1]]
        types=np.column_stack([np.minimum(va,vb),np.maximum(va,vb)])
        unique, inverse, counts=np.unique(types,axis=0,return_inverse=True,return_counts=True)
        type_weight={} if pair_type_weights is None else {
            tuple(sorted(map(int,t))):float(w) for t,w in pair_type_weights.items()}
        if any((not np.isfinite(v) or v<0) for v in type_weight.values()):
            raise ValueError('Composite type weights must be nonnegative and finite.')
        # Equal-total per type (average per type); keep overall score order
        # roughly n_pairs to make objective values interpretable.
        per_type=np.array([type_weight.get(tuple(t),1.) for t in unique],float)
        if not per_type.any():raise ValueError('Every represented pair type has zero weight.')
        weights=per_type[inverse]/counts[inverse]
        weights*=len(weights)/weights.sum()
        unit_diag=np.ones(n)
    else:
        edges=None
        offsets=x[:,None,:]-x[None,:,:]
        va,vb=vlab[:,None],vlab[None,:]
        weights=None
        unique=np.empty((0,2),dtype=int);counts=np.empty(0,dtype=int)

    def unpack(v):
        out=deepcopy(specs)
        for (k,typ,key),val in zip(free,v):
            if typ=='spatial':out[k]['params'][key]=float(val)
            else:
                i,j=key;out[k]['_L'][i,j]=float(val)
        for st in out:
            for dest,source in st['tied'].items():
                st['params'][dest]=float(st['params'][source])
            L=st['_L'];st['B']=L @ L.T
        return out

    def covariance_for(out):
        c = np.zeros(offsets.shape[:-1],float)
        total = np.zeros(m,float)
        for st in out:
            B=np.asarray(st['B'],float)
            total+=np.diag(B)
            if st['model_type']=='nugget':
                # A multivariate spatial nugget can correlate collocated
                # variables, as in the existing LMC cokriging evaluator.
                unit=np.all(offsets==0.,axis=-1)
                if edges is None:
                    unit &= ((va!=vb) | np.eye(n,dtype=bool))
                else:
                    unit &= (va!=vb)
                unit=unit.astype(float)
            else:
                pp=st['params']
                _check_params(pp,st['model_type'])
                frame=principal_frame(pp['azimuth'],pp.get('dip',0.),pp.get('roll',0.),dim)
                rr=np.asarray([pp[key] for key in rkeys],float)
                q=np.linalg.norm((offsets@frame)/rr,axis=-1)
                unit=_structural_correlation(q,st['model_type'],pp)
            c+=B[va,vb]*unit
        if edges is None and len(group_indices)>1:
            c=np.where(group_codes[:,None]==group_codes[None,:],c,0.)
        if np.any(total<=0):
            raise ValueError('All observed variable marginal variances must be positive.')
        return c,total

    def evaluate(v, return_mean=False):
        out=unpack(v)
        cov,total=covariance_for(out)
        if edges is None:
            K=cov.copy()
            K.flat[::n+1]+=err+jitter
            if len(group_indices)>1:
                Ks=[K[np.ix_(ii,ii)] for ii in group_indices]
                obj,beta=af._likelihood_gls_independent_blocks(
                    y,X,group_indices,Ks,method,mean_coefficients)
            else:
                obj,beta=af._likelihood_gls(y,X,K=K,method=method,beta_fixed=mean_coefficients)
        else:
            obj,beta=af._likelihood_gls(y,X,diagonal=total[vlab]+err+jitter,
                cov_pairs=cov,pairs=edges,method='composite',pair_weights=weights,
                beta_fixed=mean_coefficients)
        return (obj,beta) if return_mean else obj
    fitted_vector,info=af._bounded_likelihood_optimization(evaluate,initial,lower,upper,
        n_starts=n_starts,random_state=random_state,maxiter=maxiter)
    fitted=unpack(fitted_vector)
    try:
        nll,beta=evaluate(fitted_vector,True)
    except (ValueError,np.linalg.LinAlgError) as exc:
        raise RuntimeError('No feasible PSD LMC found during Gaussian optimization.') from exc
    for st in fitted:
        for key in ('fit','fit_B','bounds','tied','_L'):
            st.pop(key,None)
        st['model_family']='nugget' if st['model_type']=='nugget' else 'variogram'
    warnings_list=[]
    if not info['success']:warnings_list.append('Optimizer convergence criterion not satisfied.')
    if info['bound_parameters']:warnings_list.append('At least one LMC parameter near bound.')
    if any(float(np.linalg.eigvalsh(st['B']).min())<1e-7 for st in fitted):
        warnings_list.append('A coregionalization matrix is nearly rank deficient.')
    if any(st['params']['r_major']>pspan for st in fitted if st['model_type']!='nugget'):
        warnings_list.append('A principal range exceeds the sampling footprint.')
    info.update(method=method,nll=float(nll),mean_coefficients=beta.copy(),
        n_observations=n,n_variables=m,field_sizes=field_sizes,
        n_independent_groups=len(group_indices),
        group_sizes=[len(g) for g in group_indices],
        pair_selection=edges if edges is not None else None,
        n_pairs=0 if edges is None else len(edges),
        pair_type_counts={tuple(t):int(cnt) for t,cnt in zip(unique,counts)},
        pair_type_weights={tuple(t):float(w) for t,w in zip(unique,
            [weights[inverse==i].sum() for i in range(len(unique))])} if edges is not None else {},
        covariance_eigenvalue_min=min(float(np.linalg.eigvalsh(st['B']).min()) for st in fitted),
        warnings=warnings_list,
        uncertainty_note='Composite pairs share observations; use Godambe/block bootstrap, not inverse Hessian.' if edges is not None else
            'Valid PSD covariance is not proof of uniquely identifiable LMC components.')
    return fitted,info


def plot_lmc_fit(structures, *, max_lag, directions=None, components=None,
                 experimental=None, statistic='mixed', axes=None,
                 variable_names=None, n_curve=300):
    """Plot smooth LMC models and independent experimental lag-bin markers.

    Mirrors the established ``variofit``/``correfit`` presentation: filled
    direction-coloured circles with dark edges, smooth theoretical curves,
    unconnected experimental estimates, clean axes, and sensible data-driven
    limits. Model curves use nominal unit-direction lags; geometry-conditioned
    expected bins enter the fitting objective but are *not* joined as a curve.

    ``statistic`` selects semivariogram, covariance, correlation, or ``mixed``
    (direct semivariograms and cross-covariances). Auto-semivariograms start
    at zero and extend to include observations exceeding the theoretical sill.
    Correlations lie in [-1, 1], with [0, 1] for nonnegative direct models.
    *Covariance* is not restricted to [-1, 1] unless the marginal variances
    are normalized to one; its scale is derived from the fitted B matrices.
    Experimental estimates outside the theoretical bounds are not clipped.

    Pass optional existing Matplotlib ``axes`` or edit the returned ``axes``
    for figure customization, without adding public style switches. ``max_lag``
    sets the displayed x range, including zero, automatically.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    specs=list(structures)
    if not specs:
        raise ValueError('At least one fitted LMC structure is required.')
    B0=np.asarray(specs[0]['B'],float)
    if B0.ndim!=2 or B0.shape[0]!=B0.shape[1]:
        raise ValueError('Square LMC coregionalization required.')
    p=B0.shape[0]
    dim=next((int(s['params']['spatial_dim']) for s in specs
              if s['model_type']!='nugget'),2)
    if directions is None:
        directions=[{'azimuth':90.,'dip':0.}]
    if not isinstance(directions,(list,tuple)) or not directions:
        raise ValueError('Directions required.')
    if components is None:
        components=[(i,j) for i in range(p) for j in range(i,p)]
    components=[(int(i),int(j)) for i,j in components]
    if any(i<0 or j<0 or i>=p or j>=p for i,j in components):
        raise ValueError('Invalid component index.')
    if not np.isfinite(max_lag) or max_lag<=0 or int(n_curve)<10:
        raise ValueError('Invalid lag axis.')
    if statistic not in ('mixed','semivariogram','covariance','correlation'):
        raise ValueError("statistic must be 'mixed', 'semivariogram', 'covariance' or 'correlation'.")
    if variable_names is None:
        variable_names=[f'Variable {i+1}' for i in range(p)]
    if len(variable_names)!=p:
        raise ValueError('variable_names length mismatch.')
    if axes is None:
        fig, arr=plt.subplots(1,len(components),figsize=(4.6*len(components),3.7),
                             dpi=160,squeeze=False,constrained_layout=True)
        axes=arr[0]
    else:
        axes=np.asarray(axes,object).reshape(-1)
        if len(axes)!=len(components):
            raise ValueError('Supply one axis per selected component.')
        fig=axes[0].figure
        if any(ax.figure is not fig for ax in axes):
            raise ValueError('All supplied axes must belong to one figure.')
    C0=np.zeros((p,p),float)
    for st in specs:
        B=np.asarray(st['B'],float)
        if B.shape!=(p,p) or not np.isfinite(B).all() or not np.allclose(B,B.T,atol=1e-9) or np.linalg.eigvalsh(B).min()<-1e-8:
            raise ValueError('Each LMC B matrix must be finite, symmetric and PSD.')
        C0+=B
    variances=np.diag(C0)
    if np.any(variances<=0):
        raise ValueError('Positive marginal variances are required.')
    exp=pd.DataFrame(experimental).copy() if experimental is not None else pd.DataFrame()
    if not exp.empty:
        required={'component_i','component_j','h_lag','value'}
        if not required.issubset(exp.columns):
            raise ValueError(f'experimental requires {sorted(required)}')
        if 'direction' not in exp:
            exp['direction']=0
    h=np.linspace(0.,float(max_lag),int(n_curve))
    # Use one colour per direction consistently across all components.
    observed={c:[] for c in components}
    curves={c:[] for c in components}
    for k,d in enumerate(directions):
        az=float(d.get('azimuth',90.));dip=float(d.get('dip',0.))
        C=lmc_directional_statistics(specs,h,azimuth=az,dip=dip,
                                     statistic='covariance')
        color=f'C{k%10}'
        for ax,(i,j) in zip(axes,components):
            curve=C[:,i,j].copy()
            if statistic=='semivariogram' or (statistic=='mixed' and i==j):
                curve=C0[i,j]-curve
            elif statistic=='correlation':
                curve/=np.sqrt(variances[i]*variances[j])
            curves[(i,j)].append(curve)
            label=f'Az {az:g}°' + (f', dip {dip:g}°' if dim==3 else '')
            ax.plot(h[1:],curve[1:],lw=1.7,color=color,label=label)
            if k==0 and not np.isclose(curve[0],curve[1]):
                # A nugget jump is discontinuous at the origin; no spurious
                # interpolating diagonal segment is drawn.
                ax.plot([0.,0.],[curve[0],curve[1]],color=color,lw=1.0,ls=':')
            if not exp.empty:
                mask=(exp.component_i==i)&(exp.component_j==j)&(exp.direction==k)
                ee=exp.loc[mask]
                if len(ee):
                    vv=np.asarray(ee.value,float)
                    observed[(i,j)].append(vv)
                    ax.scatter(ee.h_lag,ee.value,s=24,marker='o',
                               facecolors=color,edgecolors='k',linewidths=.45,
                               zorder=3)
    for ax,(i,j) in zip(axes,components):
        direct=(i==j)
        semivariance=(statistic=='semivariogram' or
                      (statistic=='mixed' and direct))
        corr=(statistic=='correlation')
        vals=np.concatenate(curves[(i,j)]+observed[(i,j)])
        vals=vals[np.isfinite(vals)]
        if len(vals)==0:
            vals=np.array([0.])
        low=float(np.min(vals)); high=float(np.max(vals))
        if semivariance and direct:
            # Original variofit convention: zero origin and include all
            # experimental values, including estimates above the sill.
            upper=max(high,C0[i,i],1e-8)
            ax.set_ylim(0.,upper+max(.04*upper,.01))
        elif corr:
            # Valid model correlations are bounded by one, but do not hide
            # a supplied empirical diagnostic if its estimate falls outside.
            lo=-1. if not direct else 0.
            ax.set_ylim(min(lo,low),max(1.,high))
        elif statistic=='covariance' or (statistic=='mixed' and not direct):
            # Cauchy-Schwarz bound for covariance. Only unit-variance models
            # have absolute covariance bounded by one.
            scale=float(np.sqrt(variances[i]*variances[j]))
            if direct:
                ax.set_ylim(min(0.,low),max(scale,high)*1.04)
            else:
                # When all *displayed* covariances lie within [-1, 1], use
                # that familiar plot frame. Covariances are not intrinsically
                # correlations: non-unit-scale values can exceed one and
                # must never be clipped to this presentation convention.
                data_extent=max(abs(low),abs(high))
                if data_extent<=1.:
                    ax.set_ylim(-1.,1.)
                else:
                    bound=max(data_extent,1e-8)
                    ax.set_ylim(-1.04*bound,1.04*bound)
        else:
            # Cross-semivariances may have either sign.
            margin=max(.05*(high-low),.02*max(abs(low),abs(high)),.01)
            ax.set_ylim(min(0.,low)-margin,max(0.,high)+margin)
        ax.set_xlim(0.,float(max_lag))
        ax.grid(False)
        ax.set_title(f'{variable_names[i]} / {variable_names[j]}' if i!=j
                     else variable_names[i])
        ax.set_xlabel('Lag distance')
        ax.set_ylabel(('Semivariance' if direct else 'Cross-covariance')
                      if statistic=='mixed' else
                      {'semivariogram':'Semivariance','covariance':'Covariance',
                       'correlation':'Correlation'}[statistic])
        if len(directions)>1:
            ax.legend(frameon=False,fontsize=8)
    return fig,axes



def _check_cross_nugget_replicates(coord_arrays, B, groups=None, *, tolerance=1e-12):
    """Reject ambiguous cross-nugget couplings of repeated observations.

    A correlated nugget may couple different variables at the same observation
    site. When one variable has multiple *independent* replicates there,
    correlating every replicate with a single observation of another variable
    can produce an indefinite covariance even if B is PSD. Without explicit
    replicate identities there is no unique valid cross-variable pairing.
    Independent groups are checked separately.
    """
    matrix = np.asarray(B, float)
    if not np.any(np.abs(matrix - np.diag(np.diag(matrix))) > tolerance):
        return
    counts = {}
    for i, locations in enumerate(coord_arrays):
        g = None if groups is None else groups[i]
        for j, loc in enumerate(locations):
            key = (None if g is None else str(g[j]), tuple(np.asarray(loc).tolist()))
            entry = counts.setdefault(key, np.zeros(len(coord_arrays), dtype=int))
            entry[i] += 1
    for entry in counts.values():
        for i in np.flatnonzero(entry > 1):
            if any(entry[j] > 0 and abs(matrix[i,j]) > tolerance
                   for j in range(len(entry)) if j != i):
                raise ValueError(
                    'Ambiguous cross-nugget covariance: repeated independent '
                    'observations of a variable share a location with another '
                    'variable. Correlating all replicas is not a valid LMC '
                    'nugget model. Aggregate duplicates or supply a covariance '
                    'model with zero cross-nugget at those sites.'
                )


def lmc_observation_covariance(fields, structures, *, include_observation_error=True,
                               max_observations=2000):
    """Assemble an exact covariance on unequal multivariate observation supports.

    Uses the fitted PSD LMC kernels and explicit observed variable labels.
    Nugget cross-covariance at collocated *different* variables is allowed when
    the corresponding nugget B off-diagonal is nonzero. For repeated, distinct
    observations of the SAME variable at identical coordinates the nugget
    remains independent (diagonal only). Correlated cross-nuggets with ambiguous
    replicate pairings are rejected rather than assembling an indefinite
    covariance matrix. Independent measurement error is added only to the
    diagonal. No arbitrary covariance clipping.
    """
    from .anisofit import _structural_correlation, principal_frame, _check_params
    fs=list(fields)
    if len(fs)<2:raise ValueError('At least two measured variables required.')
    xlist=[];errors=[];labels=[];groups=[]
    has_groups=any('independent_groups' in f for f in fs)
    if has_groups and not all('independent_groups' in f for f in fs):
        raise ValueError('Specify independent_groups for every variable when using independent realizations.')
    for i,f in enumerate(fs):
        xx=np.asarray(f['coords'],float)
        if xx.ndim!=2 or xx.shape[1] not in (2,3) or not len(xx) or not np.isfinite(xx).all():
            raise ValueError('Invalid field coordinate support.')
        xlist.append(xx);labels.extend([i]*len(xx))
        if has_groups:
            gg=np.asarray(f['independent_groups'])
            if gg.shape!=(len(xx),):
                raise ValueError('Independent group IDs must match observation count.')
            groups.append(gg.astype(str))
        ee=np.broadcast_to(np.asarray(f.get('observation_error_var',0.),float),(len(xx),))
        if np.any(~np.isfinite(ee)) or np.any(ee<0):raise ValueError('Invalid observation-error variances.')
        errors.append(ee)
    dim=xlist[0].shape[1];n=sum(map(len,xlist))
    if any(z.shape[1]!=dim for z in xlist):raise ValueError('Dimension mismatch among fields.')
    if n>max_observations:raise ValueError('Exact multivariate covariance exceeds explicit dense limit.')
    labels=np.asarray(labels,int);coords=np.vstack(xlist)
    # Both prediction and likelihood covariances use the same LMC kernel
    # evaluator. Check ambiguous colocated replicate nuggets first.
    for component in structures:
        if component['model_type']=='nugget':
            _check_cross_nugget_replicates(xlist, np.asarray(component['B'],float),
                                           groups if has_groups else None)
    K=lmc_cross_covariance(coords, labels, coords, labels, structures,
                          same_observation=np.eye(n,dtype=bool))
    # Independent realizations are separate Gaussian fields even when two
    # observations share spatial coordinates. Cross-variable covariance is
    # preserved *within* a realization, zero between different realizations.
    if has_groups:
        gc=np.concatenate(groups)
        K *= (gc[:,None]==gc[None,:])
    if include_observation_error:
        diagonal=np.concatenate(errors)
        K.flat[::n+1]+=diagonal
    return K


def lmc_cross_covariance(coords_a, variables_a, coords_b, variables_b, structures,
                         *, same_observation=None):
    """Evaluate a valid LMC cross-covariance between arbitrary observations.

    Parameters
    ----------
    coords_a, coords_b : (n, d), (m, d) arrays
        Projected Cartesian coordinates in consistent units (d=2 or 3).
    variables_a, variables_b : (n,), (m,) integer arrays
        Zero-based variable indices into each LMC coregionalization matrix.
        Locations and variables need not be collocated or equally sampled.
    structures : sequence of dict
        Existing fitted LMC structures with ``model_type``, ``params`` and PSD
        coregionalization ``B``. A nugget structure uses ``model_type='nugget'``.
    same_observation : (n, m) bool array, optional
        Identify the *same original observation* on both sides. When omitted,
        independent same-variable observations do not share nugget covariance,
        even when their coordinates coincide. Cross-variable nugget is shared
        only at exactly collocated coordinates.

    Returns
    -------
    covariance : (n, m) ndarray
        Covariance of the latent LMC fields, excluding measurement error.

    Notes
    -----
    A positive-semidefinite B alone does not resolve whether duplicate records
    represent repeated independent observations. Ambiguous cross-variable
    nuggets should be checked before assembling the observation covariance
    (see ``lmc_observation_covariance``).
    """
    from .anisofit import _structural_correlation, principal_frame, _check_params
    xa=np.asarray(coords_a,float);xb=np.asarray(coords_b,float)
    ia=np.asarray(variables_a,dtype=int);ib=np.asarray(variables_b,dtype=int)
    if xa.ndim!=2 or xb.ndim!=2 or xa.shape[1]!=xb.shape[1] or xa.shape[1] not in (2,3):
        raise ValueError('Coordinate arrays must have the same 2D or 3D dimension.')
    if ia.shape!=(len(xa),) or ib.shape!=(len(xb),) or not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError('Invalid coordinates or variable labels.')
    n,m=len(xa),len(xb)
    if same_observation is None: same=np.zeros((n,m),bool)
    else:
        same=np.asarray(same_observation,bool)
        if same.shape!=(n,m):raise ValueError('same_observation has incompatible shape.')
    delta=xa[:,None,:]-xb[None,:,:]
    cov=np.zeros((n,m),float)
    for structure in structures:
        B=np.asarray(structure['B'],float)
        if B.ndim!=2 or B.shape[0]!=B.shape[1] or np.any(ia<0) or np.any(ib<0) or np.any(ia>=len(B)) or np.any(ib>=len(B)):
            raise ValueError('Variable indices do not match LMC B dimensions.')
        if not np.isfinite(B).all() or not np.allclose(B,B.T,rtol=1e-10,atol=1e-10) or np.linalg.eigvalsh(B).min()<-1e-9:
            raise ValueError('Every LMC coregionalization matrix must be symmetric PSD.')
        if structure['model_type']=='nugget':
            matches=np.all(delta==0.,axis=-1)
            kernel=matches & ((ia[:,None]!=ib[None,:]) | same)
        else:
            params=structure['params']
            _check_params(params,structure['model_type'])
            d=int(params['spatial_dim'])
            if d!=xa.shape[1]:raise ValueError('LMC spatial dimensions do not match coordinates.')
            frame=principal_frame(params['azimuth'],params.get('dip',0.),params.get('roll',0.),d)
            rr=([params['r_major'],params['r_minor']] if d==2 else
                [params['r_major'],params['r_intermediate'],params['r_tertiary']])
            q=np.linalg.norm((delta@frame)/np.asarray(rr),axis=-1)
            kernel=_structural_correlation(q,structure['model_type'],params)
        cov+=B[ia[:,None],ib[None,:]]*kernel
    return cov


def bootstrap_composite_lmc(fields, *, model_template, fitted_structures, fit_diagnostics,
                             design_matrix=None, n_bootstrap=50, random_state=2026,
                             maxiter=75, max_simulation_observations=800,
                             min_success_fraction=.8,fit_options=None):
    """Dependence-preserving parametric bootstrap for fitted multivariate LMC.

    A single jointly Gaussian realization is simulated over *all* auto/cross
    observations for each replicate, preserving unequal sampling locations,
    cross-variable dependence, noise and cross-nugget. The fixed pair graph
    used in composite estimation is reused in all bootstrap optimizations.
    This procedure estimates model-conditional uncertainty, not a naive
    inverse composite Hessian. It can be expensive; impose an explicit n cap.
    """
    from scipy.linalg import block_diag, cholesky
    from copy import deepcopy
    fields=[dict(f) for f in fields]
    n=sum(len(np.asarray(f['values'])) for f in fields)
    if n>max_simulation_observations:raise ValueError('Dense parametric LMC bootstrap exceeds explicit observation limit.')
    if not 2<=int(n_bootstrap) or not 0<min_success_fraction<=1:raise ValueError('Invalid bootstrap settings.')
    if fit_diagnostics.get('method')!='composite' or fit_diagnostics.get('pair_selection') is None:
        raise ValueError('A fitted composite likelihood and its fixed graph are required.')
    if len(model_template)!=len(fitted_structures):raise ValueError('Nested LMC structure mismatch.')
    X=(block_diag(*[np.asarray(f.get('design_matrix',np.ones((len(f['values']),1))),float)
                    for f in fields]) if design_matrix is None else np.asarray(design_matrix,float))
    beta=np.asarray(fit_diagnostics['mean_coefficients'],float)
    if X.shape!=(n,len(beta)):raise ValueError('Mean design mismatch.')
    K=lmc_observation_covariance(fields,fitted_structures,max_observations=max_simulation_observations)
    try:L=cholesky(K,lower=True,check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Fitted LMC covariance is singular at measurement support.') from exc
    cfg=deepcopy(list(model_template))
    for old,new in zip(cfg,fitted_structures):
        old['B']=np.asarray(new['B'],float).copy()
        if old['model_type']!='nugget':old['params'].update(new['params'])
    def extract(terms):
        pars={}
        for k,s in enumerate(terms):
            B=np.asarray(s['B'],float)
            for i in range(len(fields)):
                for j in range(i,len(fields)):
                    pars[f'B{k}.{i},{j}']=float(B[i,j])
            if s['model_type']!='nugget':
                for name in ('r_major','r_minor','r_intermediate','r_tertiary','azimuth','dip','roll','beta','s'):
                    if name in s['params']:pars[f'structure{k}.{name}']=float(s['params'][name])
        return pars
    fitnames=[]
    for k,s in enumerate(cfg):
        fitnames.extend([f'structure{k}.{v}' for v in s.get('fit',[])])
        if s.get('fit_B',None) != []:
            fitnames.extend([f'B{k}.{i},{j}' for i in range(len(fields)) for j in range(i,len(fields))])
    if not fitnames:raise ValueError('No fitted LMC parameters specified.')
    names=list(dict.fromkeys(fitnames));rng=np.random.default_rng(random_state)
    samples=[];fails=[]
    opts=dict(fit_options or {})
    if set(opts)&{'structures','method','pairs','design_matrix'}:
        raise ValueError('fit_options contains controlled bootstrap settings.')
    graph=np.asarray(fit_diagnostics['pair_selection'],int)
    for k in range(int(n_bootstrap)):
        simulated=X@beta+L@rng.standard_normal(n)
        ff=[];start=0
        for f in fields:
            ff.append(dict(f,values=simulated[start:start+len(f['values'])]))
            start+=len(f['values'])
        try:
            est,rep=fit_lmc_likelihood(ff,structures=cfg,method='composite',pairs=graph,
                design_matrix=X,n_starts=1,random_state=random_state+k,maxiter=maxiter,**opts)
            if not rep.get('success',False):
                fails.append((k,'Optimizer convergence not established'));continue
            m=extract(est)
            if all(np.isfinite(m[v]) for v in names):samples.append([m[v] for v in names])
            else:fails.append((k,'Nonfinite fitted parameter'))
        except (ValueError,RuntimeError,np.linalg.LinAlgError,OverflowError) as exc:
            fails.append((k,str(exc)[:160]))
    arr=np.asarray(samples,float).reshape(-1,len(names))
    good=len(samples)/int(n_bootstrap)>=min_success_fraction
    ci={v:tuple(map(float,np.percentile(arr[:,j],[2.5,97.5]))) for j,v in enumerate(names)} if good else None
    return dict(method='parametric_multivariate_spatial_bootstrap',n_bootstrap=int(n_bootstrap),
        n_success=len(samples),n_failed=len(fails),success_fraction=len(samples)/int(n_bootstrap),
        parameter_names=names,samples=arr,intervals=ci,failures=fails,
        interval_status='calculated' if good else 'unavailable_insufficient_convergence',
        warning=('Parametric model-conditional intervals preserve cross-variable and spatial dependence; '
                 'bootstrap counts under ~200 are illustrative, not precise coverage evidence. '
                 'Near-singular coregionalization or parameter boundaries require caution.'))


def lmc_directional_statistics(structures, lags, *, azimuth=90., dip=0.,
                               statistic='covariance'):
    """Evaluate continuous 2D/3D LMC statistics along one geographic bearing.

    Returns shape (n_lags, n_variables, n_variables). Supports valid direct
    and cross covariance, semivariograms and standardized correlations.
    Depth is positive downward; azimuth is clockwise from north. The nugget
    is a zero-distance discontinuity. The exact h=0 entry includes its B.
    """
    from .anisofit import principal_frame, _structural_correlation, _check_params
    h=np.asarray(lags,float).ravel()
    if not len(h) or not np.isfinite(h).all() or np.any(h<0):raise ValueError('Lags must be finite nonnegative distances.')
    st=list(structures)
    if not st:raise ValueError('Supply LMC structures.')
    p=np.asarray(st[0]['B']).shape[0]
    dim=int(next((s['params']['spatial_dim'] for s in st if s['model_type']!='nugget'),2))
    if dim==2 and not np.isclose(dip,0.):raise ValueError('Dip is only defined for 3D covariance.')
    ca=np.cos(np.deg2rad(azimuth));sa=np.sin(np.deg2rad(azimuth))
    cp=np.cos(np.deg2rad(dip));sp=np.sin(np.deg2rad(dip))
    u=np.array([sa*cp,ca*cp]+([sp] if dim==3 else []))
    dh=h[:,None]*u
    C=np.zeros((len(h),p,p),float);C0=np.zeros((p,p),float)
    for s in st:
        B=np.asarray(s['B'],float)
        if B.shape!=(p,p) or not np.allclose(B,B.T,atol=1e-9) or np.linalg.eigvalsh(B).min()<-1e-8:
            raise ValueError('LMC B must be symmetric PSD.')
        C0+=B
        if s['model_type']=='nugget':
            unit=(h==0).astype(float)
        else:
            par=s['params'];_check_params(par,s['model_type'])
            if int(par['spatial_dim'])!=dim:raise ValueError('LMC components have incompatible dimensions.')
            frame=principal_frame(par['azimuth'],par.get('dip',0.),par.get('roll',0.),dim)
            rr=([par['r_major'],par['r_minor']] if dim==2 else
                [par['r_major'],par['r_intermediate'],par['r_tertiary']])
            q=np.linalg.norm((dh@frame)/np.asarray(rr),axis=-1)
            unit=_structural_correlation(q,s['model_type'],par)
        C+=unit[:,None,None]*B
    if statistic=='covariance':return C
    if statistic=='semivariogram':return C0[None,:,:]-C
    if statistic=='correlation':
        v=np.diag(C0)
        if np.any(v<=0):raise ValueError('Positive LMC marginal variances required.')
        return C/np.sqrt(v[:,None]*v[None,:])[None,:,:]
    if statistic=='mixed':
        result=C.copy()
        for i in range(p):result[:,i,i]=C0[i,i]-C[:,i,i]
        return result
    raise ValueError('statistic must be covariance, semivariogram, correlation or mixed.')
