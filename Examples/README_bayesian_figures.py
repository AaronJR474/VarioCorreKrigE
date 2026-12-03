"""Reproduce the Bayesian figures in the README from the supplied Kappa0 data."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial.distance import cdist

from VarioCorreKrigE.bayes_krig import bayes_krig

DATA = Path(__file__).resolve().parent / 'Data'
posterior = pd.read_csv(DATA / 'bayesmcmc_modelESn.csv')
columns = ['LE', 'gammaE', 'LS', 'nugget']
assert np.isfinite(posterior[columns]).all().all()

# Posterior correlations between distinct sites; the nugget belongs to the
# diagonal of the covariance, not to the covariance between different sites.
h = np.linspace(0, 300, 301)
le, gamma, ls, nugget = posterior[columns].to_numpy().T
base = np.exp(-(h[None, :] / le[:, None]) ** gamma[:, None]) / (1 + nugget[:, None])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
for ax, name, label in zip(axes[:2], ['LE', 'nugget'], [r'$\ell_E$ (km)', r'Nugget variance $b$']):
    samples = posterior[name].to_numpy()
    ax.hist(samples, bins=45, density=True, color='steelblue', alpha=.8)
    ax.axvline(np.median(samples), color='black', linestyle='--', label='Median')
    ax.set(xlabel=label, ylabel='Posterior density', title=f'Posterior: {label}')
    ax.legend(frameon=False)
for ds, color in [(0, 'tab:blue'), (300, 'tab:orange')]:
    curves = base * np.exp(-ds / ls[:, None])
    lo, med, hi = np.quantile(curves, [.05, .5, .95], axis=0)
    axes[2].fill_between(h, lo, hi, color=color, alpha=.20)
    axes[2].plot(h, med, color=color, label=rf'$\Delta V_{{S30}}={ds}$ m/s')
axes[2].set(xlabel='Separation distance (km)', ylabel='Correlation', ylim=(0, 1.02),
            title='Posterior correlation (90% intervals)')
axes[2].legend(frameon=False, fontsize=9)
fig.suptitle(f'Bayesian spatial correlation model for $\\kappa_0$ (ESn; {len(posterior):,} saved draws)', fontsize=13)
fig.savefig(DATA / 'readme_bayesian_covariance.png', dpi=190, bbox_inches='tight')
plt.close(fig)

# Map the posterior predictive distribution with the same ESn model. A
# regular 9 km subset and 128 evenly spaced posterior draws keep the README
# example inexpensive; these are not the full-resolution production settings.
k0 = pd.read_csv(DATA / 'kappa0.csv')
transform = Transformer.from_crs(4326, 2193, always_xy=True)
x, y = transform.transform(k0.sta_lon.to_numpy(), k0.sta_lat.to_numpy())
obs = np.column_stack([x, y]) / 1000
values = k0.k0_mean.to_numpy()
mu, sig = values.mean(), values.std()
z = (values - mu) / sig
grid = pd.read_csv(DATA / 'NZVS30_XYZ_3000m.xyz', header=None, names=['x', 'y', 'vs30'])
grid = grid.loc[(grid.vs30 > 0) & np.isfinite(grid.vs30)].copy()
spacing = 9000
x0, y0 = grid.x.min(), grid.y.min()
grid = grid.loc[((grid.x-x0) % spacing == 0) & ((grid.y-y0) % spacing == 0)].copy()
target = grid[['x', 'y']].to_numpy() / 1000
sobs = k0.vs30.to_numpy()[:, None]
star = grid.vs30.to_numpy()[:, None]
blocks_nn = {'E': cdist(obs, obs), 'S': cdist(sobs, sobs)}
blocks_nt = {'E': cdist(obs, target), 'S': cdist(sobs, star)}

def kernel(nn, nt, theta):
    le, gamma, ls, b = theta
    def structured(d):
        return np.exp(-(d['E'] / le) ** gamma - d['S'] / ls)
    return (structured(nn) + b * np.eye(len(obs))) / (1+b), structured(nt) / (1+b)

samples = posterior.iloc[np.linspace(0, len(posterior)-1, 128, dtype=int)][columns].to_numpy()
threshold = np.median(values)
_, pred, exceed, _ = bayes_krig(
    values=z, krig_type='ok', custom_model_family='correlation',
    custom_kernel=kernel, blocks_nn=blocks_nn, blocks_nt=blocks_nt,
    theta=samples, sigma2=1+samples[:, -1], thr=(threshold-mu)/sig,
    progress=False,
)
assert np.isfinite(pred['mu']).all() and np.isfinite(pred['std']).all()
assert np.all((exceed['poe'] >= 0) & (exceed['poe'] <= 1))

fig, axes = plt.subplots(1, 3, figsize=(12, 6.6), layout='constrained')
xx = np.arange(grid.x.min(), grid.x.max()+spacing, spacing) / 1000
yy = np.arange(grid.y.min(), grid.y.max()+spacing, spacing) / 1000
ix = np.rint((target[:,0]-xx[0])/(spacing/1000)).astype(int)
iy = np.rint((target[:,1]-yy[0])/(spacing/1000)).astype(int)
for i, (ax, field, title, cmap, label) in enumerate(zip(
    axes, [pred['mu']*sig+mu, pred['std']*sig, exceed['poe']],
    ['Predictive mean', 'Predictive standard deviation', 'Exceedance probability'],
    ['viridis', 'magma', 'plasma'],
    [r'$\kappa_0$ (s)', r'SD of $\kappa_0$ (s)', rf'$P(\kappa_0>{threshold:.3f}\,s)$'])):
    image = np.full((len(yy), len(xx)), np.nan)
    image[iy, ix] = field
    limits = {'vmin':0,'vmax':1} if i == 2 else {}
    mesh = ax.pcolormesh(xx, yy, image, shading='nearest', cmap=cmap, **limits)
    ax.scatter(obs[:,0], obs[:,1], s=3, facecolors='none', edgecolors='black', linewidths=.3, alpha=.65)
    ax.set(title=title, xlabel='NZTM easting (km)', aspect='equal')
    if i==0:
        ax.set_ylabel('NZTM northing (km)')
    fig.colorbar(mesh, ax=ax, shrink=.70, pad=.02, label=label)
fig.suptitle(r'Empirical Bayesian ordinary kriging of $\kappa_0$ (ESn; 128 posterior draws, 9 km grid)', fontsize=13)
fig.savefig(DATA / 'EBK.png', dpi=190, bbox_inches='tight')
plt.close(fig)
print(f'{len(values)} observations; {len(target)} targets; {len(samples)} posterior draws')
