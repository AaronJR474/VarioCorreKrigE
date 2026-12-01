![VarioCorreKrigE cover](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/output.png)

# VarioCorreKrigE

**Variogram, correlation and kriging estimation**

VarioCorreKrigE is a Python geostatistics package for estimating spatial dependence and making spatial predictions. It combines experimental variograms and correlograms, valid covariance models, kriging, cokriging and conditional simulation in a flexible workflow. The package was developed for engineering applications, particularly ground-motion residuals and site conditions, but accepts general spatial datasets and user-defined covariance models.

Version **3.0.0** extends the original isotropic workflows to directional and 2D/3D anisotropic modelling, nested covariance structures, multivariate linear models of coregionalization (LMC) and Gaussian likelihood estimation. The estimated parameters remain editable dictionaries that can be supplied directly to the existing prediction and simulation functions.

## Installation

```bash
python -m pip install VarioCorreKrigE
```

For an editable installation from the source repository:

```bash
git clone https://github.com/AaronJR474/VarioCorreKrigE.git
cd VarioCorreKrigE
python -m pip install -e .
```

Optional notebook and Bayesian MCMC dependencies are separate from the core installation:

```bash
python -m pip install "VarioCorreKrigE[notebooks]"
python -m pip install "VarioCorreKrigE[bayesmcmc]"
```

The package targets **Python 3.10 or later**. Bayesian MCMC uses JAX/NumPyro, whose platform-specific installation requirements may need additional configuration. Some optional example visualizations use PyGMT, which also requires an installation of GMT.

## Estimating spatial dependence

### Variograms and correlograms

`variofit` and `correfit` estimate empirical semivariance and correlation, respectively, and fit the supported spatial kernels. Grouped and pooled functions are available for independent fields or multiple realizations. Fitting methods include OLS/WLS, Gaussian ML, REML and pairwise composite likelihood, with the statistical limitations of each method retained.

```python
from VarioCorreKrigE.variofit import variofit, variofitmulti, variofitpool, variofitdirect
from VarioCorreKrigE.correfit import correfit, correfitmulti, correfitpool, correfitdirect
```

`variofitdirect` and `correfitdirect` extend these calculations to directional sampling in 2D and 3D. The figures show experimental estimates and continuous fitted models, with the number of contributing pairs displayed above the main panel.

![Directional experimental variograms and fitted models](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_directional_variogram.png)

![Directional experimental correlograms and fitted models](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_directional_correlogram.png)

### Joint anisotropy and nested covariance models

`anisofit` estimates **one valid anisotropic covariance structure** across the supplied directions rather than independently combining directional fits. Its geometry-conditioned fitting evaluates expected experimental bins using the actual contributing spatial pairs. The same fitted model can be evaluated at any separation direction. `fit_nested_anisotropy` extends this to multiple covariance structures, each with its own family, ranges and orientation.

```python
from VarioCorreKrigE.anisofit import anisofit, fit_nested_anisotropy
from VarioCorreKrigE.aniso_utils import variofitdirect, correfitdirect
```

![Pooled directional variograms and a jointly fitted anisotropic model](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_joint_anisotropy.png)

For a detailed introduction to anisotropic fitting, likelihood estimation and rotated 3D sampling, see the [anisofit examples](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_anisofit_examples.ipynb).

### Cross-dependence and multivariate LMC

Cross-variograms and cross-correlograms are available for individual variable pairs and across multiple variables. For a **jointly valid multivariate covariance model**, `fit_lmc_joint` estimates positive-semidefinite coregionalization matrices and spatial structures. The fitted LMC can be used for variogram/covariance evaluation and the supported cokriging methods. Unequal observation locations and parameter restrictions are supported.

```python
from VarioCorreKrigE.variofit import crossvariofit, multicrossvariofit
from VarioCorreKrigE.correfit import crosscorrefit, multicrosscorrefit
from VarioCorreKrigE.lmcfit import fit_lmc_joint, plot_lmc_fit
```

![Six-variable LMC: direct variograms and cross-covariance models](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_multivariate_lmc.png)

See the [cross-fitting and LMC examples](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_crossfit_lmcfit_examples.ipynb) for both two-variable and multiple-variable workflows. The general LMC fitter supports multiple variables; the present public cokriging predictors are bivariate.

## Kriging and conditional simulation

The package supports simple and ordinary kriging, cokriging, collocated cokriging, sequential Gaussian simulation and conditional multivariate Gaussian simulation (CMVNS). Covariance models fitted using the procedures above can be supplied directly to these algorithms. User-specified covariance or correlation functions are also supported where the corresponding solver accepts custom models.

```python
from VarioCorreKrigE.skrig import simple_kriging, sgs_simple_kriging
from VarioCorreKrigE.okrig import ordinary_kriging, sgs_ordinary_kriging
from VarioCorreKrigE.cckrig import simple_cokriging, ordinary_cokriging
from VarioCorreKrigE.cmvns import cmvns
from VarioCorreKrigE.bayes_krig import bayes_krig
```

### Three-dimensional kriging

The [Christchurch CPT example](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_3D_examples.ipynb) demonstrates 3D directional variograms, joint anisotropy fitting, kriging, complete-profile holdout validation and conditional simulation. Different vertical and horizontal sampling resolutions are treated explicitly. The illustrated results are **depth-relative predictions**, not a verified stratigraphic reconstruction; geological alignment and lateral sampling limitations remain important.

![Three-dimensional kriged volume, horizontal slices and vertical sections](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_kriging.png)

![Three-dimensional kriging: depth slices, variance and vertical sections](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_3d_sections.png)

### Conditional multivariate Gaussian simulation

`cmvns` provides conditional Gaussian realizations using a specified covariance model. The [CMVNS examples](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_cmvns_examples.ipynb) compare direct conditional simulation and conditioning by kriging, alongside conditional means, variances and individual realizations.

![Conditional means and Gaussian realizations from CMVNS](https://raw.githubusercontent.com/AaronJR474/VarioCorreKrigE/main/Examples/Data/readme_cmvns.png)

## Example notebooks

The [`Examples/`](https://github.com/AaronJR474/VarioCorreKrigE/tree/main/Examples) directory contains the following workflows, each with its own introduction and saved results:

| Notebook | Main examples |
|---|---|
| [Variogram and correlation fitting](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_variofit_correfit_examples.ipynb) | Experimental statistics, pooling, directional fitting and likelihood methods |
| [Cross-fitting and LMC](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_crossfit_lmcfit_examples.ipynb) | Cross-variograms, cross-correlograms and multivariate LMC fitting |
| [Anisotropic fitting](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_anisofit_examples.ipynb) | Single, pooled, likelihood and 3D anisotropy estimation |
| [Simple kriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_skrig_example_v1_3.ipynb) | Kriging, custom models and SGS |
| [Ordinary kriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_okrig_example_v1_3.ipynb) | Kriging with an unknown constant mean and SGS |
| [Cokriging](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_cckrig_examples.ipynb) | Cokriging, collocated methods, LMC and the Geostatistics Lessons benchmark |
| [Conditional MVN simulation](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_cmvns_examples.ipynb) | Direct CMVNS, conditioning by kriging and observation uncertainty |
| [3D geostatistics](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_3D_examples.ipynb) | Christchurch CPT variograms, 3D predictions and conditional realizations |
| [Kappa0 mapping](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_Kappa0mapping_example_v1_1.ipynb) | Applied kappa0 kriging and spatial uncertainty |
| [Bayesian MCMC](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/Examples/VarioCorreKrige_bayesmcmc_example.ipynb) | Bayesian covariance estimation and posterior-based spatial prediction |

Examples use files in `Examples/Data/` and are not included in the minimal PyPI wheel. Clone the repository to run the complete workflows. Some computationally intensive and optional examples may require additional software or memory.

For a short introduction to empirical semivariance, correlation and selected covariance kernels, see [theory.ipynb](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/theory.ipynb).

## Statistical considerations

A good fit to a small number of empirical lag bins does not guarantee that a model will generalize to unobserved locations. The examples therefore include independent-field handling and, where appropriate, spatial or complete-profile holdouts. A fitted LMC is constrained to be positive semidefinite, but its component ranges and orientations may remain weakly identifiable. Composite likelihood accounts for selected pairs without treating them as independent observations for uncertainty estimation; dependence-aware uncertainty methods should be used when reporting parameter intervals.

## Citation and references

If you use VarioCorreKrigE, please cite the package using [`CITATION.cff`](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/CITATION.cff) and the associated [Zenodo record](https://doi.org/10.5281/zenodo.17070522).

Relevant background resources include [Geostatistics Lessons](https://geostatisticslessons.com/), [GSTools](https://gmd.copernicus.org/articles/15/3161/2022/) and [SciKit-GStat](https://scikit-gstat.readthedocs.io/).

## License and disclaimer

VarioCorreKrigE is distributed under the [Apache License 2.0](https://github.com/AaronJR474/VarioCorreKrigE/blob/main/LICENSE). It is provided **as is**, without warranty. Users are responsible for checking model assumptions, covariance validity, data licenses and the suitability of predictions or uncertainty estimates for their applications.
