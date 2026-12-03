from .variofit import variofit, variofitmulti, crossvariofit, multicrossvariofit
from .correfit import correfit, correfitmulti, crosscorrefit, multicrosscorrefit

from .skrig import (
    simple_kriging,
    simple_kriging_custom_corr,
    simple_kriging_custom_vario,
)

from .okrig import (
    ordinary_kriging,
    ordinary_kriging_custom_corr,
    ordinary_kriging_custom_vario,
)

from .bayes_krig import bayes_krig
from .ukrig import universal_kriging
from .ikrig import (
    indicator_kriging, sequential_indicator_simulation, fit_indicator_lmc,
    multiple_indicator_kriging, gaussian_soft_indicator_cdf,
)

from .cmvns import gaussian_conditioner, cmvns_collocated, markov_lmc_structures
from .rmvns import rmvns_lmc, GaussianSampler
from .blockkrig import block_kriging, weighted_supports, block_rmvns, block_cmvns
from .regkrig import regression_kriging
from .validation import kriging_cv, spatial_cv_splits, prediction_metrics, categorical_metrics, loo_from_covariance
