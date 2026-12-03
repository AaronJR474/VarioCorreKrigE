# README figures

Most PNG files are extracted from the saved outputs of the indicated example notebooks. The original cover is retained, and the Bayesian figures are regenerated using the script listed below. Cell and output indices are zero-based. Re-execute the notebook before refreshing a figure if its inputs or implementation change.

| Image | Notebook | Cell | Output |
|---|---|---:|---:|
| output.png | Original repository cover (unchanged from R5) | — | — |
| variofit_bootstrap.png | VarioCorreKrige_variofit_correfit_examples.ipynb | 27 | 0 |
| correfit_bootstrap.png | VarioCorreKrige_variofit_correfit_examples.ipynb | 45 | 0 |
| crossfit.png | VarioCorreKrige_crossfit_lmcfit_examples.ipynb | 24 | 0 |
| sgs.png | VarioCorreKrige_skrig_example_v1_3.ipynb | 40 | 0 |
| cckrig.png | VarioCorreKrige_cckrig_examples.ipynb | 45 | 1 |
| EBK.png | README_bayesian_figures.py (128 saved ESn draws; 9 km grid) | — | — |
| readme_bayesian_covariance.png | README_bayesian_figures.py (all 4,000 saved ESn draws) | — | — |
| readme_directional_variogram.png | VarioCorreKrige_anisofit_examples.ipynb | 4 | 1 |
| readme_directional_correlogram.png | VarioCorreKrige_variofit_correfit_examples.ipynb | 49 | 5 |
| readme_joint_anisotropy.png | VarioCorreKrige_anisofit_examples.ipynb | 6 | 2 |
| readme_multivariate_lmc.png | VarioCorreKrige_crossfit_lmcfit_examples.ipynb | 26 | 2 |
| readme_3d_kriging.png | VarioCorreKrige_3D_examples.ipynb | 23 | 2 |
| readme_3d_sections.png | VarioCorreKrige_3D_examples.ipynb | 23 | 0 |
| readme_3d_qc_slices.png | VarioCorreKrige_3D_examples.ipynb | 27 | 0 |
| readme_cmvns.png | VarioCorreKrige_cmvns_examples.ipynb | 13 | 1 |
| readme_uk_lvm.png | VarioCorreKrige_ukrig_lvm_examples.ipynb | 7 | 0 |
| readme_indicator_variogram.png | VarioCorreKrige_indicator_variogram_examples.ipynb | 15 | 0 |
| readme_indicator_kriging.png | VarioCorreKrige_indicator_kriging_sis_examples.ipynb | 21 | 0 |
| readme_indicator_sis.png | VarioCorreKrige_indicator_kriging_sis_examples.ipynb | 27 | 16 |
| readme_super_secondary.png | VarioCorreKrige_cckrig_examples.ipynb | 71 | 0 |
| readme_rmvns.png | VarioCorreKrige_rmvns_examples.ipynb | 9 | 0 |
| readme_rmvns_lmc.png | VarioCorreKrige_rmvns_examples.ipynb | 12 | 2 |
| readme_blockkrig.png | VarioCorreKrige_blockkrig_examples.ipynb | 10 | 0 |
| readme_block_simulation.png | VarioCorreKrige_blockkrig_examples.ipynb | 12 | 0 |
| readme_regkrig.png | VarioCorreKrige_regkrig_examples.ipynb | 16 | 2 |
| readme_validation.png | VarioCorreKrige_validation_examples.ipynb | 3 | 2 |
| readme_spatial_cv.png | VarioCorreKrige_validation_examples.ipynb | 5 | 0 |
| readme_correlation_invariance.png | VarioCorreKrige_variofit_correfit_examples.ipynb | 38 | 0 |

The Bayesian figures can be regenerated from the repository root with `python Examples/README_bayesian_figures.py`. No new MCMC fit is required.
