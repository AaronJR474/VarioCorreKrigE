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
from .ikrig import indicator_kriging, sequential_indicator_simulation, fit_indicator_lmc
