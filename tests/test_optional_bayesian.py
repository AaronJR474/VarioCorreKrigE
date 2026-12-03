"""Optional backend release checks; require NumPyro and legacy ArviZ."""
import numpy as np
import pytest

pytest.importorskip('numpyro')
az = pytest.importorskip('arviz')
from VarioCorreKrigE.jax_models import pairwise_distances, modelEXP, run_model, _blockwise_loo_idata


def test_angular_distances():
    angles = np.array([0., 360., 1e-8, 180., -90.])
    a = np.mod(angles, 360.)
    delta = np.abs(a[:, None] - a[None, :])
    np.testing.assert_allclose(pairwise_distances(angles, distance_type='angular'),
                               np.minimum(delta, 360.-delta), atol=1e-12)


def test_blockwise_loo_preserves_chains():
    if int(az.__version__.split('.')[0]) >= 1 or not hasattr(az, 'loo') or not hasattr(az, 'from_numpyro'):
        pytest.skip('Requires legacy ArviZ InferenceData API')
    ll = {'z_a': np.arange(12.), 'z_b': -np.arange(12.)}
    posterior = {'r': np.ones((2, 6))}
    obj = _blockwise_loo_idata(ll, posterior)
    assert obj.log_likelihood['log_lik'].shape == (2, 6, 2)
    np.testing.assert_array_equal(obj.log_likelihood['log_lik'].values[..., 0].ravel(), ll['z_a'])
    assert list(obj.log_likelihood.coords['block'].values) == ['z_a', 'z_b']


@pytest.mark.parametrize("distance_type", ["euclidean", "geographic"])
def test_mcmc_training_loo_and_predictive(distance_type):
    if int(az.__version__.split('.')[0]) >= 1 or not hasattr(az, 'loo') or not hasattr(az, 'from_numpyro'):
        pytest.skip('Requires legacy ArviZ InferenceData API')
    rng = np.random.default_rng(11)
    x = [rng.uniform(0., 5., (6, 2)) for _ in range(3)]
    if distance_type == "geographic":
        x = [np.array([-43.55, 172.60]) + a / 100. for a in x]
    z = [rng.normal(size=6) for _ in x]
    train = dict(X=x, z=z, idx=['a', 'b', 'c'])
    test = dict(X=x[:1], z=z[:1], idx=['heldout'])
    result = run_model(modelEXP(train, distance_type=distance_type), test_data=test, n_warmup=50, n_samples=60,
                       n_chains=1, seeds=[19], chain_method='sequential')
    assert result['LOO']['EXP'] is not None  # test set contains only one block
    pred = result['predictions']['EXP'].posterior_predictive['z_a'].values
    assert pred.shape == (1, 60, 6)
    assert np.std(pred, axis=1).max() > 0.1
    assert np.isfinite(result['LPPD']['LPPD']).all()
