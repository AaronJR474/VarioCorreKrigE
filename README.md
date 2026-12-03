![Cover](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/output.png)

# VarioCorreKrigE: Variogram, Correlation and Kriging Estimation

[![PyPI](https://img.shields.io/pypi/v/variocorrekrige?color=blue&label=PyPI)](https://pypi.org/project/VarioCorreKrigE/)
[![Python](https://img.shields.io/pypi/pyversions/variocorrekrige)](https://pypi.org/project/VarioCorreKrigE/)
[![Tests](https://github.com/AaronJR474/VarioCorreKrigE/actions/workflows/tests.yml/badge.svg)](https://github.com/AaronJR474/VarioCorreKrigE/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/LICENSE)

VarioCorreKrigE is a Python package for geostatistical analysis, developed with engineering applications in mind. It provides functions for estimating spatial variograms and correlations, fitting covariance models, predicting values at unsampled locations and generating spatially correlated realizations. Applications include ground-motion residuals, site properties such as Vs30 and Kappa0, and three-dimensional soil-property estimation from CPT profiles.

The fitted parameter dictionaries can be inspected, modified and reused across kriging and simulation. Users can also supply their own covariance or correlation functions, including models that depend on several site or source-related dissimilarities rather than separation distance alone.

## Installation

Python 3.10 or later is required. Install the core package from PyPI:

```bash
python -m pip install VarioCorreKrigE
```

For the example notebooks (including plotting and GIS dependencies), or Bayesian covariance fitting:

```bash
python -m pip install "VarioCorreKrigE[notebooks]"
python -m pip install "VarioCorreKrigE[bayesmcmc]"
```

The Bayesian extra uses JAX, NumPyro and the ArviZ `InferenceData` API (`arviz<1.0`). The optional DEM section of the 3D notebook requires PyGMT and a working GMT installation; it is disabled by default.

To obtain the notebooks and data, clone the repository and install it in editable mode:

```bash
git clone https://github.com/AaronJR474/VarioCorreKrigE.git
cd VarioCorreKrigE
python -m pip install -e ".[notebooks]"
```

For developers, `python -m pip install -e ".[test]"` installs the test dependencies; run `python -m pytest -q tests` from the repository root. Install the Bayesian extra as well to run the optional MCMC tests. The example datasets are not included in the PyPI wheel.

## Getting started

The [quickstart notebook](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_quickstart.ipynb) uses a small synthetic dataset and requires no downloaded data. The example below fits a variogram, predicts at new locations and simulates both unconditional and conditional fields using the same covariance model.

```python
import numpy as np
from VarioCorreKrigE.variofit import variofit
from VarioCorreKrigE.okrig import ordinary_kriging
from VarioCorreKrigE.rmvns import rmvns
from VarioCorreKrigE.cmvns import cmvns

rng = np.random.default_rng(42)
coords = rng.uniform(0, 20, size=(80, 2))
values = rmvns(coords, model_family="variogram", model_type="exponential",
               params={"r": 12.0, "c0": 1.0, "b": 0.05},
               mean=2.0, random_state=42)["realizations"][0]

grid = np.linspace(0, 20, 15)
x, y = np.meshgrid(grid, grid)
targets = np.column_stack([x.ravel(), y.ravel()])

lags, counts, gamma, params, r2_wls, r2_ols = variofit(
    values, coords, distance_type="cartesian", max_distance=15,
    bin_size=2.5, estimator_type="Matheron", model_type="exponential",
)
model = dict(model_family="variogram", model_type="exponential",
             params=params, distance_type="cartesian")
mean, variance = ordinary_kriging(values, coords, targets, **model)
prior = rmvns(targets, mean=2.0, n_realizations=4, random_state=7, **model)
posterior = cmvns(values, coords, targets, mean_constraints="ordinary",
                  n_realizations=4, random_state=7, **model)
```

Kriging returns estimates and **variances**, not standard deviations. Simulation functions return dictionaries with realizations of shape `(n_realizations, n_locations)` for scalar fields. See the [theory notebook](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/theory.ipynb) for model conventions and the underlying formulations.

## Spatial dependence estimation

### Variograms and correlograms

`variofit`, `correfit` and their `multi` and `pool` counterparts support individual fields, multiple fields and pooled pairs. Bootstrap fitting, empirical OLS/WLS and Gaussian ML, REML and pairwise composite likelihood are available for supported models. Cross-variogram and cross-correlogram functions estimate pairwise dependence between variables.

```python
from VarioCorreKrigE.variofit import variofit, variofitmulti, variofitpool
from VarioCorreKrigE.correfit import correfit, correfitmulti, correfitpool
from VarioCorreKrigE.variofit import crossvariofit, multicrossvariofit
from VarioCorreKrigE.correfit import crosscorrefit, multicrosscorrefit
```

![Variogram fitting with bootstrap uncertainty](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/variofit_bootstrap.png)

![Correlogram fitting with bootstrap uncertainty](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/correfit_bootstrap.png)

In v3.0.0, the auto-correlation estimators `pearsonr`, `uncentered pearsonr` and `spearman` use both endpoint orientations for each unordered pair. This removes arbitrary row-order dependence for a fixed pair set. Pair counts are unchanged. Estimates from earlier versions may differ, particularly in sparsely populated lag bins. Cross-variable correlation estimates retain their original interpretation. A finite neighbour cap can change the retained pairs when data are reordered.

### Directional dependence, anisotropy and LMC

Directional fits describe dependence along individual directions in 2D or 3D. Joint anisotropy fits estimate a common covariance model; nested models allow several structures with different ranges, orientations and variance contributions.

```python
from VarioCorreKrigE.aniso_utils import variofitdirect, correfitdirect
from VarioCorreKrigE.anisofit import anisofit, fit_nested_anisotropy
from VarioCorreKrigE.lmcfit import fit_lmc_joint, fit_lmc_multivariate, fit_lmc_likelihood
```

![Directional correlograms of New Zealand ground-motion residuals](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_directional_correlogram.png)

![Directional statistics and a jointly fitted anisotropic model](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_joint_anisotropy.png)

The linear model of coregionalization (LMC) combines spatial structures with positive-semidefinite coregionalization matrices. The multivariate fitter supports unequal sampling supports and joint empirical or likelihood-based estimation. Independent cross-statistic fits are not, by themselves, guaranteed to define a valid joint covariance.

![Fitted six-variable linear model of coregionalization](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_multivariate_lmc.png)

## Spatial prediction

### Simple, ordinary and universal kriging

Simple kriging (SK) uses a specified mean. Ordinary kriging (OK) estimates an unknown constant mean, while universal kriging (UK) estimates coefficients for a specified drift. Locally varying mean SK (LVM-SK) uses known mean values at the observations and targets, for example predictions from a physical model. Unknown drift uncertainty is included in UK, but not in known-mean SK.

```python
from VarioCorreKrigE.skrig import simple_kriging, simple_kriging_custom_corr
from VarioCorreKrigE.okrig import ordinary_kriging, ordinary_kriging_custom_corr
from VarioCorreKrigE.ukrig import universal_kriging
```

![SK, OK, locally varying mean SK and UK with the same observations](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_uk_lvm.png)

### Cokriging and secondary information

Simple and ordinary cokriging, collocated and intrinsic collocated cokriging (Markov I and II), and multivariate simple cokriging using an LMC are available. The multivariate simple cokriging interface accepts more than two variables with unequal sampling locations and known variable-specific means. Multiple secondary variables may also be combined into a super-secondary variable or used in pointwise Bayesian updating.

```python
from VarioCorreKrigE.cckrig import (
    simple_cokriging, ordinary_cokriging, multivariate_cokriging,
    SCCK_MM1, SCCK_MM2, OCCK_MM1, OCCK_MM2,
    ICCK_MM1, ICCK_MM2, OICCK_MM1, OICCK_MM2,
    fit_super_secondary, transform_super_secondary, bayesian_update,
)
```

![Comparison of eight kriging and cokriging methods on a common prediction grid](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/cckrig.png)

Bayesian updating produces pointwise distributions. A joint covariance model or an explicit correction operator is needed to generate spatially coherent fields.

### Regression kriging

`regression_kriging` combines a scikit-learn regressor with SK or OK of its residuals. The regression model can be fitted externally or within the function. The residual covariance can likewise be supplied or estimated from the training residuals. Returned variances are conditional on the fitted regression trend; they do not include uncertainty in fitting the machine-learning model.

```python
from VarioCorreKrigE.regkrig import regression_kriging
```

![Christchurch Vs30: fitted regression trend, spatial correction, combined prediction and conditional uncertainty](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_regkrig.png)

The practical example compares linear and random forest regressors with regression kriging using measured Vs30 and a gridded slope predictor. It also demonstrates that spatial correction need not improve independent prediction accuracy.

### Block kriging and change of support

`block_kriging` supports SK, OK, UK and LVM for weighted spatial averages of a specified point-support covariance. Observations and targets may each be points, intervals, areas or volumes represented by discretization nodes and weights. The default block target is a smooth average; discrete process nuggets and measurement errors are handled separately. Inferring point covariance from block measurements (deconvolution) is not included.

```python
from VarioCorreKrigE.blockkrig import weighted_supports, block_kriging, block_rmvns, block_cmvns
```

![Engineering-style example comparing centroid and foundation footprint averages](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_blockkrig.png)

![Joint conditional realizations of foundation footprint averages](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_block_simulation.png)

### Indicator kriging and categorical fields

Indicator variograms, correlograms and kriging support categorical classes and threshold-based estimation. Categories can be modelled separately or using a joint categorical LMC. Probability corrections enforce nonnegativity and unit sums. Sequential indicator simulation (SIS) generates categorical fields rather than treating indicators as Gaussian variables.

```python
from VarioCorreKrigE.variofit import indicator_transform, indicator_variofit
from VarioCorreKrigE.correfit import indicator_correfit
from VarioCorreKrigE.ikrig import indicator_kriging, fit_indicator_lmc, sequential_indicator_simulation
```

![Independent and joint-LMC indicator kriging predictions](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_indicator_kriging.png)

![Categorical realization, ensemble probabilities and uncertainty](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_indicator_sis.png)

### Spatial cross-validation

`kriging_cv` supports leave-one-out, K-fold, group holdout, spatial blocks, buffers and user-specified splits. Models may be held fixed or refitted within the training folds. Native methods include SK, OK, UK, LVM, regression and indicator kriging. Cokriging, EBK and other specialized methods can be evaluated with a fold-specific callable.

```python
from VarioCorreKrigE.validation import kriging_cv, spatial_cv_splits
results, summary = kriging_cv(values, coords, method="ok", cv="loo", **model)
```

![Example buffered spatial-block holdout](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_spatial_cv.png)

![Held-out predictions with uncertainty and standardized residuals](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_validation.png)

Accuracy, interval coverage, standardized residuals, marginal Gaussian predictive log density and CRPS can be evaluated together. Fixed-model validation is conditional on the supplied covariance model; if fitted using all observations, it is not independent validation of the fitting procedure.

## Random-field simulation

`rmvns` and `rmvns_lmc` generate unconditional Gaussian fields from a specified mean and covariance. They support scalar and spatially varying means, correlation-based heteroscedastic fields, isotropic, anisotropic and nested structures, and multivariate LMCs. A user-supplied covariance matrix can also be simulated directly. `GaussianSampler` reuses a covariance factor for repeated batches.

```python
from VarioCorreKrigE.rmvns import rmvns, rmvns_lmc, GaussianSampler
from VarioCorreKrigE.cmvns import cmvns, gaussian_conditioner, cmvns_collocated
from VarioCorreKrigE.skrig import sgs_simple_kriging
from VarioCorreKrigE.okrig import sgs_ordinary_kriging
```

![Isotropic and anisotropic Gaussian realizations using common random numbers](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_rmvns.png)

![Joint realizations of three variables from a multivariate LMC](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_rmvns_lmc.png)

Conditional Gaussian simulation (CMVNS) uses direct Gaussian conditioning or conditioning by kriging (CBK). Known and unknown mean/drift formulations are supported. Collocated and intrinsic cokriging simulation reproduces the covariance of the selected correction operator, which need not equal the full joint Gaussian posterior. Sequential Gaussian simulation (SGS) and SIS are also available. Unconditional SIS requires specified category probabilities; arbitrary indicator covariance does not necessarily define a realizable categorical field.

![Conditional mean, direct conditional realization and conditioning by kriging](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_cmvns.png)

Dense Gaussian simulation requires quadratic covariance storage and cubic factorization work. Batching reduces temporary realization storage, not the covariance matrix itself. Local prediction and sequential simulation offer alternatives for larger problems where appropriate.

## Bayesian covariance fitting and empirical Bayesian kriging

`bayes_krig` propagates covariance parameter uncertainty from bootstrap or posterior draws into predictions. The optional `jax_models` module provides exponential, powered exponential, spherical, Gaussian and cubic Gaussian likelihood models and NumPyro fitting. Users can also supply custom models, as illustrated in the Bayesian notebook. PSIS-LOO is blockwise and requires multiple independent blocks; joint log predictive density is distinct from pointwise kriging validation.

```python
from VarioCorreKrigE.bayes_krig import bayes_krig
# Requires the Bayesian extra:
from VarioCorreKrigE.jax_models import modelEXP, run_model
```

The following example uses saved posterior draws for the New Zealand Kappa0 distance, Vs30 dissimilarity and nugget model (ESn). The posterior correlation curves describe distinct site pairs and show how the correlation changes with separation distance and Vs30 contrast. Shading denotes the 5th–95th posterior percentiles.

![Posterior covariance parameters and spatial correlation curves for Kappa0](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_bayesian_covariance.png)

The same model is used for empirical Bayesian ordinary kriging on a 9 km grid, using 128 of the 4,000 saved posterior draws. The maps show the predictive mean, standard deviation (including covariance parameter uncertainty) and probability of exceeding the observed median Kappa0.

![Empirical Bayesian ordinary kriging of Kappa0: mean, standard deviation and exceedance probability](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/EBK.png)

## Practical considerations

- Use consistent distance units: Cartesian distances use the input units; geographic distances use latitude/longitude in degrees and distances in kilometres. Geographic 3D coordinates include depth in kilometres where supported. Angular distances use degrees. Regional distance models are intended for local to subregional analysis; check covariance validity for the chosen geometry.
- A process nugget, numerical jitter and measurement error are distinct. Where supported, prediction targets distinguish a new latent value (`new`), the same identified process value (`same`), a smooth spatial component (`smooth`) and a future measured value (`future`).
- A custom covariance model must define a valid joint covariance on the selected locations. The package does not silently repair materially indefinite Gaussian simulation covariance matrices.
- Covariance parameters, transformations and regression models should be fitted on training data for independent spatial validation. Local neighbourhoods and block discretization should be chosen for the intended application.

![Three-dimensional CPT-based kriged volume with depth slices and intersecting sections](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_kriging.png)

The horizontal slices show the ordinary kriging estimate and variance at 4, 10 and 16 m below the borehole collars. Each row uses a common colour scale across depths.

![CPT horizontal depth slices: kriging estimates and variances at 4, 10 and 16 m](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_sections.png)

![CPT median cone tip resistance at 4, 10 and 16 m after inverse normal-score transformation](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_qc_slices.png)

The second figure shows the conditional median of cone tip resistance ($q_c$) in the original measurement units, after inverse normal-score transformation. The 3D CPT example uses depth relative to borehole collars unless a consistent elevation datum is supplied.

## Examples

The notebooks in [Examples](https://github.com/AaronJR474/VarioCorreKrigE/tree/main/Examples) contain complete workflows, figures and comparisons. Start with the quickstart and proceed to the methods relevant to your application.

| Notebook | Coverage |
|---|---|
| [Quickstart](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_quickstart.ipynb) | Fit, predict, validate and simulate a small field |
| [Variogram and correlation fitting](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_variofit_correfit_examples.ipynb) | Empirical fitting, pooling, bootstrap and likelihood |
| [Cross-fitting and LMC](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_crossfit_lmcfit_examples.ipynb) | Cross-statistics and multivariate LMC |
| [Anisotropic fitting](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_anisofit_examples.ipynb) | Directional, nested and 3D covariance models |
| [Simple kriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_skrig_example_v1_3.ipynb) | SK, custom kernels, SGS and EBK |
| [Ordinary kriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_okrig_example_v1_3.ipynb) | OK, custom kernels, SGS and EBK |
| [Universal kriging and LVM](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_ukrig_lvm_examples.ipynb) | Known mean and estimated drift |
| [Cokriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_cckrig_examples.ipynb) | Markov models, LMC, secondary aggregation and Bayesian updating |
| [Indicator variograms](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_indicator_variogram_examples.ipynb) | Categorical and threshold dependence |
| [Indicator kriging and SIS](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_indicator_kriging_sis_examples.ipynb) | Categorical prediction and simulation |
| [Unconditional Gaussian simulation](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_rmvns_examples.ipynb) | Isotropic, anisotropic, heteroscedastic and joint fields |
| [Conditional Gaussian simulation](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_cmvns_examples.ipynb) | Direct CMVNS, CBK and observation error |
| [Regression kriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_regkrig_examples.ipynb) | Synthetic and Christchurch Vs30 examples |
| [Block kriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_blockkrig_examples.ipynb) | Point, block and mixed support; foundation example |
| [Spatial validation](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_validation_examples.ipynb) | LOO, groups, spatial blocks and refitting |
| [3D geostatistics](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_3D_examples.ipynb) | Christchurch CPT profiles, kriging and simulation |
| [Vs30 NZ](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_Vs30_NZ_examples.ipynb) | Mapping and multiple secondary predictors |
| [Kappa0 mapping](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_Kappa0mapping_example_v1_1.ipynb) | Kriging, cokriging and EBK validation |
| [Bayesian MCMC](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_bayesmcmc_example.ipynb) | Custom covariance fitting and posterior-based EBK; optional dependencies |

## Citation

If you use VarioCorreKrigE in research, please refer to [CITATION.cff](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/CITATION.cff) and the [Zenodo record](https://doi.org/10.5281/zenodo.17070522). The existing DOI refers to the archived software record; cite the version used in your analysis.

## References

### Learning Resources

> Myers, Donald. (1997). Multivariate geostatistics By Hans Wackernagel. Mathematical Geology. 29. 307-310. 10.1007/BF02769635.

> Pyrcz, M.J., 2024, Applied Geostatistics in Python: a Hands-on Guide with GeostatsPy [e-book]. Zenodo. doi:10.5281/zenodo.15169133

> Deutsch, J., 2015–2025, Geostatistics Lessons [online]. Available at: https://geostatisticslessons.com/.

### Other Python Geostatistical Packages

> Mirko Mälicke, Egil Möller, Helge David Schneider, & Sebastian Müller. (2021, May 28). mmaelicke/scikit-gstat: A scipy flavoured geostatistical variogram analysis toolbox (Version v0.6.0). Zenodo. http://doi.org/10.5281/zenodo.4835779

> Müller, S., Schüler, L., Zech, A., and Heße, F.: GSTools v1.3: a toolbox for geostatistical modelling in Python, Geosci. Model Dev., 15, 3161–3182, https://doi.org/10.5194/gmd-15-3161-2022, 2022.

## Disclaimer

This project is provided “as is” without any warranties or guarantees of any kind. Use of this code is at your own risk. The authors and contributors are not liable for any damages, data loss, or issues arising from the use, modification, or distribution of this software.

The suitability of fitted spatial models and predictions should be assessed for the intended application.

You are responsible for reviewing and complying with all relevant licenses, data‑use agreements, and third‑party dependencies referenced in this project.
