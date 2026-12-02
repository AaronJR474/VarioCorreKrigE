![Cover](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/output.png)
# VarioCorreKrigE: Variogram, Correlation and Kriging Estimation

This repository was created to perform the estimation of variogram and correlation models, which are essential for many engineering uses. In particular, variogram and correlation models form the backbone for Kriging, by which values can be estimated at unknown locations. There are several available packages (see References), whilst some are thorough and fairly robust, they are largely niche in most cases and not tailored to specific use cases without additional modifications. In this regard, this repository focuses mainly on engineering applications such as:

1) Spatial Correlation Models (SCMs) for parameter and residual estimation (e.g., Vs30, $`\delta W`$)
2) Kriging Estimates of values at unknown locations
3) Sequential Gaussian Simulation (SGS) for statistically robust estimates at unknown locations

Version **3.0.0** extends these workflows to directional variograms and correlograms, 2D/3D anisotropy, nested covariance models, multivariate Linear Models of Coregionalization (LMC), and likelihood-based estimation using ML, REML and pairwise composite likelihood. It also introduces universal kriging, locally varying mean simple kriging, indicator variograms and correlograms, indicator kriging and sequential indicator simulation, together with super-secondary aggregation and multivariate Bayesian updating. The existing OLS/WLS methods, custom models, editable fitted-parameter dictionaries, kriging and simulation workflows are retained.

Refer to [Theory](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/theory.ipynb) for getting a quick overview of the process for estimating semivariance and correlation whereby models are developed. [Theory](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/theory.ipynb) also provides an overview of the available kernels and some of the underlying assumptions required to conduct robust geostatistical analyses.

## Installation

### Option A: PyPI

```bash
python -m pip install VarioCorreKrigE
```

For optional notebook or Bayesian MCMC dependencies:

```bash
python -m pip install "VarioCorreKrigE[notebooks]"
python -m pip install "VarioCorreKrigE[bayesmcmc]"
```

### Option B: Clone the repository

1. Clone the repository:

   ```bash
   git clone https://github.com/AaronJR474/VarioCorreKrigE.git
   cd VarioCorreKrigE
   ```

2. Install the package and its required dependencies:

   ```bash
   python -m pip install -e .
   ```

   Alternatively, install the repository's core dependencies separately with `python -m pip install -r requirements.txt` when working directly with the source.

### Option C: Install from GitHub

```bash
python -m pip install git+https://github.com/AaronJR474/VarioCorreKrigE.git
```

To include Bayesian MCMC support:

```bash
python -m pip install "VarioCorreKrigE[bayesmcmc] @ git+https://github.com/AaronJR474/VarioCorreKrigE.git"
```

Python **3.10 or later** is required for v3.0.0. The Bayesian examples use JAX/NumPyro, for which additional platform-specific installation requirements may apply. Some optional mapping examples also use PyGMT/GMT.

## Utilizing the package

The package is broken down into the following main functions and workflows. The original isotropic estimation, bootstrap, kriging and simulation examples are retained alongside the new anisotropic and likelihood-based methods.

### 1. `variofit.py`: Estimation of semivariance and fitting of variogram models

This includes bootstrapping with "pair" or "point" resampling, single-field estimation, and pooled/multiple-field analyses.

```python
from VarioCorreKrigE.variofit import variofit, variofitmulti, variofitpool
from VarioCorreKrigE.variofit import VARIOGRAM_MODELS
```

![variofit_bootstrap](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/variofit_bootstrap.png)

In addition to OLS/WLS, the v3.0.0 fitting interface supports Gaussian ML, REML and pairwise composite likelihood for the supported covariance models. The experimental variogram is retained for interpreting and comparing fitted models, even when likelihood estimation is performed on the original observations.

### 2. `correfit.py`: Estimation of correlation coefficients and fitting of correlation models

This includes bootstrapping with "pair" or "point" resampling, along with pooled and multiple-field fitting.

```python
from VarioCorreKrigE.correfit import correfit, correfitmulti, correfitpool
from VarioCorreKrigE.correfit import CORRELATION_MODELS
```

![correfit_bootstrap](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/correfit_bootstrap.png)

Likelihood-based estimation is also available for supported Gaussian covariance/correlation models. The experimental correlation estimator and the Gaussian likelihood are distinct; for example, a Gaussian likelihood should not be interpreted as the likelihood of the Spearman estimator itself.

### 3. Estimation of cross-variograms and cross-correlograms

```python
from VarioCorreKrigE.variofit import crossvariofit, multicrossvariofit
from VarioCorreKrigE.correfit import crosscorrefit, multicrosscorrefit
```

![crossfit](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/crossfit.png)

These functions provide experimental and fitted pairwise cross-statistics. For jointly valid multivariate covariance estimation, including likelihood-based estimation, use the LMC fitting functions described below rather than combining independently fitted cross-covariance models.

### 4. `skrig.py`: Estimation of Simple Kriging with predefined or custom models

Simple kriging includes Sequential Gaussian Simulation (SGS) and support for custom spatial correlation or variogram functions.

```python
from VarioCorreKrigE.skrig import simple_kriging, simple_kriging_custom_corr, sgs_simple_kriging, sgs_simple_kriging_custom_corr
from VarioCorreKrigE.correfit import CORRELATION_MODELS
from VarioCorreKrigE.variofit import VARIOGRAM_MODELS
```

![sgs](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/sgs.png)

Simple kriging also accepts `mean="lvm"`, with known mean values supplied at both observation and prediction locations. These means may come from a physical model, external covariates or an explicitly evaluated polynomial trend. The residual covariance can be stationary even when the mean varies spatially. See the universal and LVM examples below.

### 5. `okrig.py`: Estimation of Ordinary Kriging with predefined or custom models

Ordinary kriging supports estimation with an unknown constant mean and includes corresponding SGS implementations.

```python
from VarioCorreKrigE.okrig import ordinary_kriging, ordinary_kriging_custom_corr, sgs_ordinary_kriging
from VarioCorreKrigE.correfit import CORRELATION_MODELS
from VarioCorreKrigE.variofit import VARIOGRAM_MODELS
```

### 6. `cckrig.py`: Estimation of Cokriging

This includes Simple and Ordinary Cokriging variants, as well as collocated cokriging using Markov Model I and II approaches.

```python
from VarioCorreKrigE.cckrig import (
    simple_cokriging, ordinary_cokriging,
    SCCK_MM1, SCCK_MM2, OCCK_MM1, OCCK_MM2,
    ICCK_MM1, ICCK_MM2, OICCK_MM1, OICCK_MM2
)
```

![cckrig](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/cckrig.png)

The cokriging examples retain the original Geostatistics Lessons reproduction and demonstrate isotropic, anisotropic and LMC covariance specifications. The general multivariate LMC fitter supports more than two variables; the current public cokriging prediction functions remain bivariate. Super-secondary aggregation and Bayesian updating offer complementary ways to use multiple collocated secondary variables without replacing the existing cokriging solvers (Section 13).

### 7. `bayes_krig.py`: Empirical Bayesian Kriging (EBK)

Empirical Bayesian Kriging uses either bootstrapped variograms/correlograms or posterior samples from Bayesian MCMC (see the [Bayesian MCMC example](Examples/VarioCorreKrige_bayesmcmc_example.ipynb)).

```python
from VarioCorreKrigE.bayes_krig import bayes_krig
```

![EBK](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/Data/EBK.png)

### 8. Directional variograms, correlograms and joint anisotropy (new in v3.0.0)

`variofitdirect` and `correfitdirect` estimate spatial dependence along selected azimuths and, in 3D, dips. Directional tolerances and bandwidths allow control over which observation pairs contribute to each lag. Their plots retain the familiar experimental points, fitted curves and contributing-pair counts.

```python
from VarioCorreKrigE.aniso_utils import variofitdirect, correfitdirect
from VarioCorreKrigE.anisofit import anisofit, fit_nested_anisotropy
```

**Directional variograms**

![Directional variogram fitting](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_directional_variogram.png)

**Directional correlograms**

![Directional correlogram fitting](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_directional_correlogram.png)

`anisofit` estimates a common positive-semidefinite geometric-anisotropy covariance structure rather than treating independent directional model fits as a joint covariance model. The geometry-conditioned fitting compares empirical estimates with predictions evaluated over the contributing pairs. `fit_nested_anisotropy` extends the representation to multiple structures with their own ranges, orientations and variance contributions.

![Joint anisotropic model](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_joint_anisotropy.png)

The covariance model can be fitted using OLS/WLS, ML, REML or composite likelihood where supported, and its parameter dictionary can be edited and reused in prediction or simulation.

### 9. Multivariate Linear Model of Coregionalization (LMC) fitting (new in v3.0.0)

An LMC combines one or more valid spatial covariance structures with positive-semidefinite coregionalization matrices, allowing direct and cross-variable covariance to be estimated jointly.

```python
from VarioCorreKrigE.lmcfit import fit_lmc_joint, fit_lmc_likelihood, plot_lmc_fit
```

![Multivariate fitted LMC](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_multivariate_lmc.png)

The new fitting methods include joint OLS/WLS and Gaussian likelihood approaches for supported models, with parameter restrictions, unequal variable sampling locations and validity checks. The [cross-fitting and LMC notebook](Examples/VarioCorreKrige_crossfit_lmcfit_examples.ipynb) includes both two-variable and six-variable examples.

### 10. Three-dimensional kriging and conditional Gaussian simulation (new examples in v3.0.0)

The [3D geostatistics notebook](Examples/VarioCorreKrige_3D_examples.ipynb) demonstrates a practical Christchurch CPT workflow: measurement compositing, 3D directional variograms, anisotropy fitting, kriging, withheld-profile validation and conditional simulation.

![Three-dimensional kriging](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_kriging.png)

![Three-dimensional sections and kriging variance](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_sections.png)

The 3D predictions are depth-relative unless borehole collar elevations and geological alignment are established. The dense vertical CPT sampling does not imply equally dense lateral coverage.

Conditional multivariate Gaussian simulation (CMVNS) is also available, including examples comparing direct conditional Gaussian simulation with conditioning by kriging.

```python
from VarioCorreKrigE.cmvns import cmvns
```

![Conditional multivariate Gaussian simulation](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_cmvns.png)

### 11. Universal Kriging and Locally Varying Mean Simple Kriging (new in v3.0.0)

Universal kriging (UK) models an unknown spatial drift using polynomial, externally supplied or user-defined basis functions. Locally varying mean simple kriging (LVM-SK) instead takes **known mean values** at the observation and prediction locations. For example, a polynomial mean whose coefficients are known can be evaluated and supplied through LVM-SK; if the coefficients are unknown, UK can estimate them while accounting for drift-estimation uncertainty.

```python
from VarioCorreKrigE.ukrig import universal_kriging
from VarioCorreKrigE.skrig import simple_kriging
```

The [Universal and LVM-SK notebook](Examples/VarioCorreKrige_ukrig_lvm_examples.ipynb) compares SK, OK, UK and LVM-SK using the same observations and covariance model, including polynomial trends, ground-motion residuals and 3D borehole examples.

![Known and estimated spatial means: SK, OK, LVM-SK and UK](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_uk_lvm.png)

These methods change the treatment of the spatial **mean**; they do not, by themselves, introduce a non-stationary covariance. Cartesian 3D coordinates use consistent user-supplied units. Geographic 3D coordinates are interpreted as latitude, longitude and depth in kilometres, with the vertical reference specified consistently.

### 12. Indicator Variograms, Indicator Kriging and Sequential Indicator Simulation (new in v3.0.0)

Indicator variables describe categorical classes or threshold exceedance/non-exceedance. The fitting framework retains the familiar `variofit` and `correfit` interfaces, including experimental statistics, pair counts and fitted model curves. For a stationary binary indicator with proportion \(p\), its marginal variance is \(p(1-p)\), rather than one.

```python
from VarioCorreKrigE.variofit import indicator_transform, indicator_variofit
from VarioCorreKrigE.correfit import indicator_correfit
from VarioCorreKrigE.ikrig import (
    indicator_kriging, fit_indicator_lmc, sequential_indicator_simulation
)
```

![Indicator variogram, experimental points, fitted model, and indicator sill](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_indicator_variogram.png)

`indicator_kriging` supports stationary SK, OK and LVM-SK probability estimates with class-specific isotropic or anisotropic covariance models. Users can fit indicators separately or use a **joint categorical LMC**, which respects the indicator zero-sum and marginal covariance constraints. Local probabilities are checked and corrected as needed to be nonnegative and sum to one.

![Independent-indicator and joint-LMC categorical predictions](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_indicator_kriging.png)

`sequential_indicator_simulation` (SIS) generates categorical realizations through a random simulation path, conditioning on both observed and previously simulated categories. Multiple realizations can be used to estimate categorical frequencies and entropy; a larger ensemble stabilizes these summaries but does not make an individual realization more accurate.

![Joint-LMC SIS realization, categorical ensemble and uncertainty](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_indicator_sis.png)

The [indicator variogram notebook](Examples/VarioCorreKrige_indicator_variogram_examples.ipynb) and [indicator kriging/SIS notebook](Examples/VarioCorreKrige_indicator_kriging_sis_examples.ipynb) use a synthetic three-facies example inspired by Geostatistics Lessons. The published facies proportions and reference spatial ranges are retained, but the simulated facies field is **not** a reproduction of the original published realization. The SIS notebook permits users to adjust the prediction and simulation grid resolutions independently.

### 13. Super-Secondary Aggregation and Bayesian Updating (new in v3.0.0)

Multiple collocated secondary variables can be combined into a single standardized super-secondary variable. The aggregation accounts for their correlations with the primary variable and their redundancy with each other. The resulting field can be supplied to the existing collocated-cokriging methods; when a full multivariate LMC is available, it can also be reduced analytically to a valid two-variable LMC.

Bayesian updating provides a complementary approach: it combines a primary-only conditional distribution with information from one or more collocated secondary variables, subject to the appropriate Gaussian and Markov-type assumptions. The secondary input may be a vector, a matrix with one column per secondary variable, or a DataFrame with named secondary variables. It is **not necessary** to construct a super-secondary field before Bayesian updating.

```python
from VarioCorreKrigE.cckrig import (
    fit_super_secondary, transform_super_secondary,
    transform_lmc_super_secondary, bayesian_update
)
```

![Multivariate secondary correlations and aggregation weights](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_super_secondary.png)

The [CCK notebook, Section 9](Examples/VarioCorreKrige_cckrig_examples.ipynb) reproduces the published super-secondary numerical example and compares Bayesian updating, SCCK/ICCK, reduced LMC and full multivariate Gaussian conditioning. Aggregation can lose useful spatial information when the secondary variables have different covariance structures. Bayesian updating returns pointwise conditional distributions; it does not by itself define the cross-location covariance needed for spatially coherent simulations.

## Examples

In the folder [Examples](Examples), there are detailed examples for each of the mentioned functions, including the ability to utilize custom correlation/variogram models not currently within the package. The examples also demonstrate the creation of custom covariance matrices and corresponding pairwise distances for a user-tailored Kriging analysis.

The public-facing v3.0.0 notebooks are:

| Notebook | Coverage |
|---|---|
| [Variogram and correlation fitting](Examples/VarioCorreKrige_variofit_correfit_examples.ipynb) | Empirical models, pooling, bootstrapping and likelihood fitting |
| [Cross-fitting and LMC](Examples/VarioCorreKrige_crossfit_lmcfit_examples.ipynb) | Cross-variograms, cross-correlograms, two- and six-variable LMC |
| [Anisotropic fitting](Examples/VarioCorreKrige_anisofit_examples.ipynb) | Directional fitting, pooled fields, nested anisotropy, likelihood and 3D rotation |
| [Indicator variograms and correlograms](Examples/VarioCorreKrige_indicator_variogram_examples.ipynb) | Categorical and threshold indicators, sill constraints and directional fitting |
| [Simple kriging](Examples/VarioCorreKrige_skrig_example_v1_3.ipynb) | Spatial prediction, custom covariance models and SGS |
| [Ordinary kriging](Examples/VarioCorreKrige_okrig_example_v1_3.ipynb) | Unknown-mean kriging, custom covariance models and SGS |
| [Universal kriging and LVM-SK](Examples/VarioCorreKrige_ukrig_lvm_examples.ipynb) | Known versus fitted trends, polynomial drift, 3D examples and holdout tests |
| [Cokriging](Examples/VarioCorreKrige_cckrig_examples.ipynb) | Markov collocated methods, multivariate LMC, super-secondary variables, Bayesian updating and benchmark reproduction |
| [Indicator kriging and SIS](Examples/VarioCorreKrige_indicator_kriging_sis_examples.ipynb) | Isotropic/anisotropic indicator SK, OK, LVM, categorical LMC and SIS |
| [Conditional MVN simulation](Examples/VarioCorreKrige_cmvns_examples.ipynb) | CMVNS, conditioning by kriging and observation uncertainty |
| [3D geostatistics](Examples/VarioCorreKrige_3D_examples.ipynb) | Christchurch CPT profiling, 3D kriging and conditional simulation |
| [Kappa0 mapping](Examples/VarioCorreKrige_Kappa0mapping_example_v1_1.ipynb) | Practical geostatistical mapping application |
| [Bayesian MCMC](Examples/VarioCorreKrige_bayesmcmc_example.ipynb) | Posterior-based covariance modelling and spatial prediction |

The example datasets are available from the repository and are not bundled in the minimal PyPI wheel.

Possible future extensions include more scalable exact-likelihood methods and broader non-stationary covariance representations. Universal kriging, Bayesian updating, directional/anisotropic fitting and LMC estimation are included in v3.0.0.

## Citation

If you use VarioCorreKrigE in research, please see [CITATION.cff](CITATION.cff) and the [Zenodo record](https://doi.org/10.5281/zenodo.17070522) for citation information.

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

This repository may contain experimental, incomplete, or evolving features. Nothing here should be considered production‑ready unless explicitly stated.

You are responsible for reviewing and complying with all relevant licenses, data‑use agreements, and third‑party dependencies referenced in this project.
