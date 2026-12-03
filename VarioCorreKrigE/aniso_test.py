"""Compatibility imports for the original directional variogram prototype.

New code should import these functions from :mod:`VarioCorreKrigE.aniso_utils`.
The directional calculations are maintained in that module only.
"""
from .aniso_utils import variofitdirect, plot_directional_variograms

__all__ = ["variofitdirect", "plot_directional_variograms"]
